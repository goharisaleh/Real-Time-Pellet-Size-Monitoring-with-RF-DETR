#!/usr/bin/env python3
"""
run_video.py -- measure pellet size + SDP on an image or video.

Examples
--------
# Immediate baseline on your clip (no training, watershed backend):
python scripts/run_video.py --input data/clipA.mp4 --backend watershed \
    --outdir outputs/clipA

# After fine-tuning RF-DETR-Seg:
python scripts/run_video.py --input data/clipA.mp4 --backend rfdetr \
    --weights checkpoints/pellet_seg.pth --size medium \
    --field-width-mm 250 --outdir outputs/clipA
"""
import argparse
from pathlib import Path

import cv2

from pellet_psd.calibration import Calibration
from pellet_psd.segmenter import build_segmenter
from pellet_psd.pipeline import PelletPipeline
from pellet_psd.viz import overlay_particles, plot_sdp
from pellet_psd.io_utils import write_particles_csv, write_psd_json


def build_calibration(args) -> Calibration:
    if args.field_width_mm:
        return Calibration.from_field_width(args.field_width_mm, args.image_width)
    if args.ref_mm and args.ref_px:
        return Calibration.from_reference_object(args.ref_mm, args.ref_px)
    return Calibration.identity()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", default="outputs/run")
    ap.add_argument("--backend", default="watershed",
                    choices=["watershed", "rfdetr"])
    ap.add_argument("--weights", default=None)
    ap.add_argument("--size", default="medium")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-track", action="store_true")
    ap.add_argument("--no-occlusion", action="store_true")
    # calibration
    ap.add_argument("--field-width-mm", type=float, default=None)
    ap.add_argument("--image-width", type=int, default=720)
    ap.add_argument("--ref-mm", type=float, default=None)
    ap.add_argument("--ref-px", type=float, default=None)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    seg = build_segmenter({"backend": args.backend, "weights": args.weights,
                           "size": args.size, "threshold": args.threshold})
    cal = build_calibration(args)
    pipe = PelletPipeline(seg, calibration=cal,
                          occlusion_correction=not args.no_occlusion)

    is_video = Path(args.input).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
    if is_video:
        psd, particles = pipe.process_video(
            args.input, stride=args.stride, max_frames=args.max_frames,
            track=not args.no_track)
        # also render one annotated frame for QA
        cap = cv2.VideoCapture(args.input)
        ok, frame = cap.read(); cap.release()
        if ok:
            fr = pipe.process_frame(frame)
            cv2.imwrite(str(outdir / "annotated_frame.jpg"),
                        overlay_particles(frame, fr.masks, fr.particles))
    else:
        frame = cv2.imread(args.input)
        fr = pipe.process_frame(frame)
        psd = pipe.population_psd(fr.particles)
        particles = fr.particles
        cv2.imwrite(str(outdir / "annotated_frame.jpg"),
                    overlay_particles(frame, fr.masks, fr.particles))

    write_particles_csv(particles, str(outdir / "particles.csv"))
    if psd is not None:
        write_psd_json(psd, str(outdir / "psd.json"))
        plot_sdp(psd, str(outdir / "sdp.png"))
        print(psd.summary())
        print(f"\nWrote: {outdir}/sdp.png, psd.json, particles.csv, annotated_frame.jpg")
    else:
        print("No measurable particles found (check focus/ROI/threshold).")


if __name__ == "__main__":
    main()
