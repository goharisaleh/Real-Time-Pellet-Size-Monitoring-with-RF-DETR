#!/usr/bin/env python3
"""
train_rfdetr_seg.py -- fine-tune RF-DETR-Seg on your pellet dataset.

Dataset layout (COCO segmentation format, as exported by Roboflow/CVAT):

    data/coco/
      train/   _annotations.coco.json  + images
      valid/   _annotations.coco.json  + images
      test/    _annotations.coco.json  + images

Run on a GPU (Colab A100 / local CUDA). Start from `medium`; drop to `small`/
`nano` for edge/real-time, go `large` for max mask quality.

API note: kwargs below match the documented rfdetr training interface; if your
installed version differs, run `help(RFDETRSegMedium.train)` to confirm.
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="COCO-seg dataset dir")
    ap.add_argument("--size", default="medium",
                    choices=["nano", "small", "medium", "large", "xlarge", "2xlarge"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--resolution", type=int, default=None,
                    help="override input resolution (multiple of model patch)")
    ap.add_argument("--output", default="checkpoints")
    args = ap.parse_args()

    import rfdetr
    cls = {
        "nano": "RFDETRSegNano", "small": "RFDETRSegSmall",
        "medium": "RFDETRSegMedium", "large": "RFDETRSegLarge",
        "xlarge": "RFDETRSegXLarge", "2xlarge": "RFDETRSeg2XLarge",
    }[args.size]
    ModelCls = getattr(rfdetr, cls)
    model = ModelCls() if args.resolution is None else ModelCls(resolution=args.resolution)

    model.train(
        dataset_dir=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        output_dir=args.output,
    )
    print(f"Done. Best checkpoint under: {args.output}/")


if __name__ == "__main__":
    main()
