"""Export recording-vehicle RGB targets on exactly the capture times of a rendered sample."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import cv2
import numpy as np
from .rig import CAMERAS, WIDTH, HEIGHT, camera_intrinsics


def export(sample, sequence, rig):
    manifest = json.loads((sample / "manifest.json").read_text())
    if (
        manifest.get("target", {}).get("type") != "recording"
        or manifest["scene_id"] != sequence.name.split("_")[0]
    ):
        raise ValueError("Paired supervision requires a recording-target sample from this sequence")
    dest = sample / "reference_onboard"
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(prefix=".supervision-", dir=sample) as tmp:
        folder = Path(tmp) / "encoded"
        folder.mkdir()
        for cid, short in enumerate(("FN", "FW", "FL", "FR", "RL", "RR", "RN"), 1):
            K, D, opt, wh, fish = camera_intrinsics(rig, cid)
            files = {
                round(float(p.stem.split("_")[-1]) * 1e6): p
                for p in (sequence / "car/images" / short).glob("*.jpg")
            }
            if fish:
                maps = cv2.fisheye.initUndistortRectifyMap(K, D[:4], np.eye(3), opt, wh, cv2.CV_16SC2)
            output = folder / f"{CAMERAS[short]}.mp4"
            writer = cv2.VideoWriter(
                str(output), cv2.VideoWriter_fourcc(*"mp4v"), manifest["fps"], (WIDTH, HEIGHT)
            )
            if not writer.isOpened():
                raise OSError(output)
            with ExitStack() as stack:
                stack.callback(writer.release)
                for frame in manifest["frames"]:
                    key = round(frame["cameras"][short]["camera_time_ms"] * 1000)
                    if key not in files:
                        raise ValueError(f"No exact native capture in {short} at {key} us")
                    image = cv2.imread(str(files[key]))
                    if image is None or image.shape[1::-1] != wh:
                        raise ValueError(f"Missing or invalid image: {files[key]}")
                    rectified = (
                        cv2.remap(image, *maps, cv2.INTER_LINEAR)
                        if fish
                        else cv2.undistort(image, K, D, None, opt)
                    )
                    ok, jpg = cv2.imencode(".jpg", rectified, [cv2.IMWRITE_JPEG_QUALITY, 100])
                    if not ok:
                        raise OSError("Failed to encode rectified frame")
                    writer.write(
                        cv2.resize(
                            cv2.imdecode(jpg, cv2.IMREAD_COLOR),
                            (WIDTH, HEIGHT),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    )
        folder.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("sample", "sequence", "rig"):
        p.add_argument("--" + key, required=True, type=Path)
    args = p.parse_args()
    export(args.sample, args.sequence, args.rig)
