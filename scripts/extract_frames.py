#!/usr/bin/env python3
"""extract_frames.py -- sample frames from a video for annotation."""
import argparse
from pathlib import Path
import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", default="data/frames")
    ap.add_argument("--every", type=int, default=15, help="save 1 of every N frames")
    ap.add_argument("--prefix", default="frame")
    args = ap.parse_args()

    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.input)
    i = saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % args.every == 0:
            cv2.imwrite(str(out / f"{args.prefix}_{saved:04d}.jpg"), frame)
            saved += 1
        i += 1
    cap.release()
    print(f"Saved {saved} frames to {out}")


if __name__ == "__main__":
    main()
