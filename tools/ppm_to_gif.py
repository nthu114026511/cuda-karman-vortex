#!/usr/bin/env python3
"""Convert a dumped PPM frame sequence into a compact animated GIF."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert PPM frames from cuda-fluids into an animated GIF."
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing PPM frames.")
    parser.add_argument("output", type=Path, help="Output GIF path.")
    parser.add_argument(
        "--pattern",
        default="frame_*.ppm",
        help="Glob pattern inside input_dir. Default: frame_*.ppm",
    )
    parser.add_argument("--fps", type=float, default=12.0, help="GIF playback FPS.")
    parser.add_argument(
        "--width",
        type=int,
        default=768,
        help="Resize frames to this width. Use 0 to keep original size.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Use every Nth frame after sorting. Default: 1",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum frames to include. Default: all selected frames.",
    )
    parser.add_argument(
        "--loop",
        type=int,
        default=0,
        help="GIF loop count. 0 means loop forever.",
    )
    return parser.parse_args()


def resized_rgb_frame(path: Path, width: int) -> Image.Image:
    with Image.open(path) as frame:
        image = frame.convert("RGB")

    if width > 0 and image.width != width:
        height = max(1, round(image.height * (width / image.width)))
        resample = getattr(Image, "Resampling", Image).LANCZOS
        image = image.resize((width, height), resample)

    return image


def main() -> int:
    args = parse_args()

    if args.fps <= 0:
        raise SystemExit("--fps must be greater than 0")
    if args.stride <= 0:
        raise SystemExit("--stride must be greater than 0")

    frames = sorted(args.input_dir.glob(args.pattern))[:: args.stride]
    if args.max_frames > 0:
        frames = frames[: args.max_frames]
    if not frames:
        raise SystemExit(f"No frames matched {args.input_dir / args.pattern}")

    images = [resized_rgb_frame(path, args.width) for path in frames]
    duration_ms = max(1, round(1000.0 / args.fps))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        args.output,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=args.loop,
        optimize=True,
    )

    print(
        f"Wrote {args.output} from {len(images)} frames "
        f"({images[0].width}x{images[0].height} @ {args.fps:g} fps)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
