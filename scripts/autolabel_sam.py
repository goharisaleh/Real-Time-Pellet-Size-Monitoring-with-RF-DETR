#!/usr/bin/env python3
"""
autolabel_sam.py -- bootstrap instance masks with SAM2 (or the watershed
baseline) and export COCO-segmentation JSON for RF-DETR-Seg training.

Annotating hundreds of tiny pellets by hand is brutal. This pre-labels them
so a human only has to CORRECT, not draw. Workflow:

  1. python scripts/extract_frames.py --input clipA.mp4 --outdir data/frames
  2. python scripts/autolabel_sam.py --frames data/frames --out data/coco \
         --method watershed         # or --method sam2 --sam-ckpt sam2.pt
  3. Import data/coco into Roboflow / CVAT, FIX masks, export COCO-seg.
  4. python scripts/train_rfdetr_seg.py --dataset data/coco ...

Note: auto-labels are a starting point. Human correction of occluded/merged
pellets is what buys you the "very low error" you asked for.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import cv2

from pellet_psd.segmenter import WatershedSegmenter


def masks_to_coco(frame_paths, segment_fn, category_name="pellet"):
    coco = {
        "info": {"description": "pellet auto-labels (review before training)"},
        "images": [], "annotations": [],
        "categories": [{"id": 1, "name": category_name, "supercategory": "particle"}],
    }
    ann_id = 1
    for img_id, fp in enumerate(frame_paths, start=1):
        img = cv2.imread(str(fp))
        if img is None:
            continue
        h, w = img.shape[:2]
        coco["images"].append({"id": img_id, "file_name": Path(fp).name,
                               "width": w, "height": h})
        masks, conf = segment_fn(img)
        for m in masks:
            m_u8 = m.astype(np.uint8)
            cnts, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(c) < 20 or len(c) < 3:
                continue
            seg = c.flatten().astype(float).tolist()
            x, y, bw, bh = cv2.boundingRect(c)
            coco["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": 1,
                "segmentation": [seg], "area": float(cv2.contourArea(c)),
                "bbox": [int(x), int(y), int(bw), int(bh)], "iscrowd": 0,
            })
            ann_id += 1
    return coco


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", default="data/coco")
    ap.add_argument("--method", default="watershed", choices=["watershed", "sam2"])
    ap.add_argument("--sam-ckpt", default=None)
    args = ap.parse_args()

    frame_paths = sorted(Path(args.frames).glob("*.jpg"))
    if args.method == "watershed":
        seg = WatershedSegmenter()
        segment_fn = seg.segment
    else:
        # SAM2 automatic mask generation (requires `pip install sam2`)
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        sam = build_sam2("sam2_hiera_l.yaml", args.sam_ckpt)
        amg = SAM2AutomaticMaskGenerator(sam, points_per_side=64,
                                         pred_iou_thresh=0.8)

        def segment_fn(img):
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = amg.generate(rgb)
            return [r["segmentation"] for r in res], [r["predicted_iou"] for r in res]

    coco = masks_to_coco(frame_paths, segment_fn)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "_annotations.coco.json").write_text(json.dumps(coco))
    print(f"{len(coco['images'])} images, {len(coco['annotations'])} masks "
          f"-> {out}/_annotations.coco.json  (REVIEW before training)")


if __name__ == "__main__":
    main()
