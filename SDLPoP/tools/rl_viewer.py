#!/usr/bin/env python3
"""Simple viewer for SDLPoP RL capture outputs.

Reads:
- JSONL state file (default: rl_state.jsonl)
- Raw RGB frames file (default: rl_frames.rgb)

Shows frames live (OpenCV) while printing state fields.

This is meant as a quick sanity test that SDLPoP is recording frames + parameters.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time


def _require_cv2():
    try:
        import cv2  # type: ignore

        return cv2
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            "Missing dependency: opencv-python. Install it in your Python env (pip install opencv-python).\n"
            f"Original error: {e}"
        )


def _tail_lines(fp):
    """Yield lines as they appear (like tail -f)."""
    while True:
        line = fp.readline()
        if line:
            yield line
        else:
            time.sleep(0.01)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="rl_state.jsonl")
    ap.add_argument("--frames", default="rl_frames.rgb")
    ap.add_argument("--fps", type=float, default=0.0, help="Optional playback throttle")
    args = ap.parse_args()

    cv2 = _require_cv2()

    # Wait until files exist (handy when you start viewer before the game)
    while not (os.path.exists(args.state) and os.path.exists(args.frames)):
        print("Waiting for capture files to appear...", flush=True)
        time.sleep(0.25)

    with open(args.state, "r", encoding="utf-8") as s:
        header = None
        for raw in _tail_lines(s):
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if obj.get("type") == "header":
                header = obj
                break

        if not header:
            raise SystemExit("Didn't find header line in state file.")

        w = int(header["w"])
        h = int(header["h"])
        frame_bytes = w * h * 3

        with open(args.frames, "rb") as f:
            # Seek to the end minus one whole frame if state is ahead.
            # (Best effort; this is a debug tool.)
            
            while True:
                raw = s.readline()
                if not raw:
                    time.sleep(0.01)
                    continue

                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                if obj.get("type") != "step":
                    continue

                buf = f.read(frame_bytes)
                if len(buf) < frame_bytes:
                    # Wait for the writer to flush more bytes.
                    time.sleep(0.005)
                    continue

                import numpy as np  # type: ignore

                frame = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3))
                # SDLPoP capture writes RGB; OpenCV expects BGR
                frame_bgr = frame[:, :, ::-1]
                cv2.imshow("SDLPoP RL capture", frame_bgr)

                kid = obj.get("kid", {})
                hp = obj.get("hp", {})
                t = obj.get("time", {})
                print(
                    f"tick={obj.get('tick')} level={obj.get('level')} room={obj.get('room')} "
                    f"kid(xy=({kid.get('x')},{kid.get('y')}), colrow=({kid.get('col')},{kid.get('row')}), action={kid.get('action')}, alive={kid.get('alive')}) "
                    f"hp={hp.get('cur')}/{hp.get('max')} time(rem_min={t.get('rem_min')} rem_tick={t.get('rem_tick')})",
                    flush=True,
                )

                # Exit on ESC
                if cv2.waitKey(1) & 0xFF == 27:
                    return 0

                if args.fps and args.fps > 0:
                    time.sleep(1.0 / args.fps)


if __name__ == "__main__":
    raise SystemExit(main())
