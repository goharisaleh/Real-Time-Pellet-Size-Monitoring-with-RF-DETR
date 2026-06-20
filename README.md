# pellet-psd-rfdetr

Measure **pellet size** and the **Size-Distribution-Profile (SDP)** from production
video using **RF-DETR-Seg** instance segmentation, with explicit handling of
**pellets partly hidden beneath upper pellets**.

This is the **RF-DETR** edition. A YOLO26 edition with an identical measurement
core lives in a separate repo (`pellet-psd-yolo26`) so you can A/B the two models
on the same footage.

![Annotated frame](assets/demo_output/annotated_frame.jpg)
![SDP plot](assets/demo_output/sdp.png)

> Demo images are the **watershed baseline** on one in-focus frame (275 particles)
> — proof the pipeline runs with zero training. The blurred falling curtain at the
> bottom is correctly excluded; red = occluded/border. A fine-tuned RF-DETR-Seg
> removes the over-merging you see in the densest zones.

## Why RF-DETR-Seg here

- **Apache-2.0** — free for commercial/plant deployment (often the deciding factor
  vs YOLO26's AGPL-3.0).
- Real-time transformer (DINOv2 backbone), **NMS-free** — no NMS to merge/suppress
  valid overlapping instances in a dense bed.
- Slightly higher mask AP than the equivalent YOLO26 size on COCO segmentation at
  matched latency.
- Pick the size by your speed/accuracy budget: `nano`...`2xlarge`.

Trade-offs vs YOLO26: heavier params at small scales and a less mature export path,
so for CPU/edge-only deployment also benchmark `pellet-psd-yolo26`.

## Occlusion: what is and isn't recoverable

- *Partial* occlusion -> recovered via a convex-hull-ellipse amodal fit
  (`occlusion.py`); validated **<0.5%** error on synthetic circles for clean,
  straight-cut and concave occlusion.
- *Full* occlusion (a buried pellet) -> **not recoverable from a 2D view by any
  model.** We re-weight the visible sample by `1/visibility` to de-bias the bulk
  estimate, and recommend a thin monolayer / falling-curtain with a global-shutter
  camera + strobe for reference-grade PSD.

## Calibration required for mm

Your clips have no scale reference, so size is in **pixels** until you set one
(`--field-width-mm`, or a known-width object). Keep camera distance/zoom/focus fixed.

## Install

```bash
pip install -r requirements.txt        # core
pip install rfdetr supervision         # RF-DETR-Seg backend (Python>=3.10)
```

## Quick start (no training, today)

```bash
python scripts/run_video.py --input data/clipA.mp4 --backend watershed --outdir outputs/clipA
```

## Production path (RF-DETR-Seg)

```bash
python scripts/extract_frames.py  --input data/clipA.mp4 --outdir data/frames --every 15
python scripts/autolabel_sam.py   --frames data/frames --out data/coco --method watershed   # then CORRECT in Roboflow/CVAT, export COCO-seg
python scripts/train_rfdetr_seg.py --dataset data/coco --size medium --epochs 60
python scripts/run_video.py --input data/clipA.mp4 --backend rfdetr \
    --weights checkpoints/best.pth --size medium --field-width-mm 250 --outdir outputs/clipA
```

## Outputs

`psd.json` (D10/D50/D90, span, CV, volume-weighted Dv10/50/90, shape descriptors),
`particles.csv` (per-pellet area/ECD/axes/Feret/visibility/amodal diameter),
`sdp.png`, `annotated_frame.jpg`.

## Test

```bash
PYTHONPATH=src python -m pytest tests/ -q     # 6 passing
```

## License

Code: MIT. RF-DETR-Seg package/weights: Apache-2.0 (Roboflow).
