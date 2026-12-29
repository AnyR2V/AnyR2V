"""Compare decoded controls in two inference sample directories, indexed by view and time."""

import argparse
from pathlib import Path
import cv2
import numpy as np
import json


def compare(reference, candidate):
    ref = json.loads((reference / "manifest.json").read_text())
    got = json.loads((candidate / "manifest.json").read_text())
    for key in ("camera_order", "frames_per_camera", "resolution_hw", "fps", "scene_id"):
        if ref[key] != got[key]:
            raise ValueError(f"Manifest mismatch for {key}")
    result = {}
    for modality in ("appearance", "depth", "layout"):
        total = exact = maximum = 0
        for camera in ref["camera_order"]:
            file = Path("conditions") / modality / f"{camera}.mp4"
            a, b = (cv2.VideoCapture(str(root / file)) for root in (reference, candidate))
            try:
                for i in range(ref["frames_per_camera"]):
                    ok, x = a.read()
                    good, y = b.read()
                    if not ok or not good or x.shape != y.shape:
                        raise ValueError(f"Stream mismatch at {file}, frame {i}")
                    error = int(np.max(cv2.absdiff(x, y)))
                    maximum = max(maximum, error)
                    total += 1
                    exact += int(error == 0)
                if a.read()[0] or b.read()[0]:
                    raise ValueError(f"Unexpected trailing frame in {file}")
            finally:
                a.release()
                b.release()
        result[modality] = dict(frames=total, identical=exact, maximum_uint8_difference=maximum)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    args = p.parse_args()
    result = compare(args.reference, args.candidate)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(any(row["maximum_uint8_difference"] for row in result.values())))
