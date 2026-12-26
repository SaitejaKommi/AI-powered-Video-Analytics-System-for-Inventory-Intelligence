"""
Run the real pipeline over a recorded clip and compare it with a hand count.

    python scripts/validate_counting.py clip.mp4 --expect-in 12 --expect-out 3 --output checked.mp4

Uses a temporary database, so your real stock is not touched.
Exits with 1 if the counts do not match.
"""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from src.pipeline import Pipeline
from src.utils.config import load_config
from src.utils.video import FileSource, annotate


class NoNotifier:
    def notify(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--expect-in", type=int)
    parser.add_argument("--expect-out", type=int)
    parser.add_argument("--output", help="save an annotated video here")
    parser.add_argument("--every", type=int, default=1, help="process 1 frame in N, to mimic a slower machine")
    args = parser.parse_args()

    cfg = load_config()
    cfg["alerts"]["business_hours"] = None
    crossing = cfg["line_crossing"]
    source = FileSource(args.video)
    fps = source.cap.get(cv2.CAP_PROP_FPS) or 25
    writer = None
    totals = {"IN": 0, "OUT": 0}

    with tempfile.TemporaryDirectory() as tmp:
        cfg["database"]["path"] = str(Path(tmp) / "validate.db")
        pipeline = Pipeline(cfg, notifier=NoNotifier())
        index = 0
        while (frame := source.read()) is not None:
            index += 1
            if index % args.every:
                continue
            tracks, crossings = pipeline.process(frame)
            for obj_id, direction in crossings:
                totals[direction] += 1
                print(f"{index / fps:7.1f}s  #{obj_id} {direction}")
            if args.output:
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(
                        args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps / args.every, size)
                writer.write(annotate(frame, tracks, crossing["line"], crossing["in_direction"],
                                      totals["IN"] - totals["OUT"]))
        source.release()
        if writer:
            writer.release()

    print(f"\n{index} frames. IN: {totals['IN']}  OUT: {totals['OUT']}")
    ok = True
    for direction, expected in (("IN", args.expect_in), ("OUT", args.expect_out)):
        if expected is not None and expected != totals[direction]:
            print(f"MISMATCH {direction}: expected {expected}, got {totals[direction]}")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
