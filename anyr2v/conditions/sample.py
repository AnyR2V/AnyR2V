"""Write appearance, depth and layout streams for all seven cameras."""

from contextlib import ExitStack
import json
from pathlib import Path
import cv2
import numpy as np
import torch

from .raster import raster, depth_condition, layout
from .rig import CAMERAS, WIDTH, HEIGHT, Rig, EgoTrajectory, corrected_pose, virtual_pose
from .scene import Scene4D

FRAMES = 29
MODALITIES = ("appearance", "depth", "layout")
VIEW_LABELS = (
    "front wide angle",
    "front right",
    "rear right",
    "rear telephoto",
    "rear left",
    "front left",
    "front telephoto",
)


def checked_times(values):
    times = np.asarray(values, np.float64)
    if times.shape != (FRAMES,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected 29 finite, strictly increasing timestamps in milliseconds")
    return times


def prepare(args):
    req = json.loads(args.request.read_text())
    summary = json.loads((args.scene / "summary.json").read_text())
    scene_id = summary["scene"]
    if req["scene_id"] != scene_id:
        raise ValueError("Request and shared scene refer to different sequences")
    scene = Scene4D(args.scene)
    target = req["target"]
    kind = target["type"]
    clock = {}
    if kind == "recording":
        if not args.poses or not args.calibration:
            raise ValueError("A recording target requires --poses and --calibration")
        theta = json.loads(args.calibration.read_text())
        if theta.get("scene") != scene_id:
            raise ValueError("Calibration and scene IDs differ")
        ego = EgoTrajectory(args.poses)
        if set(req["camera_times_ms"]) != set(CAMERAS):
            raise ValueError("Supply native capture times for each of the seven cameras")
        for cam in CAMERAS:
            vehicle = checked_times(req["camera_times_ms"][cam])
            road = vehicle + float(theta["Delta_ms"])
            clock[cam] = [
                (float(t), float(q), *corrected_pose(*ego.world2lidar(t / 1000), theta))
                for t, q in zip(vehicle, road)
            ]
        selected = [i for i, o in enumerate(scene.objects) if o["is_ego"]]
    elif kind == "tracked":
        if args.calibration or args.poses:
            raise ValueError("Tracked targets use roadside timestamps and a body-mounted virtual rig")
        selected = [
            i
            for i, o in enumerate(scene.objects)
            if o["id"] == target["id"] and o["label"] == target["label"]
        ]
        if len(selected) != 1:
            raise ValueError("Select one unique (id, label) pair from the tracks command")
        if scene.objects[selected[0]]["is_ego"]:
            raise ValueError("Use the recording target for the instrumented vehicle")
        road = checked_times(req["road_times_ms"])
        rows = [(None, float(q), *virtual_pose(scene, selected[0], q)) for q in road]
        clock = dict.fromkeys(CAMERAS, rows)
    else:
        raise ValueError("Unknown target type")
    if len(selected) != 1:
        raise ValueError("Expected one reconstructed target instance")
    bounds = summary.get("road_time_range_ms")
    if bounds and any(
        q < bounds[0] or q > bounds[1] for values in clock.values() for _, q, _, _ in values
    ):
        raise ValueError("Requested times fall outside the roadside sequence")
    captions = req.get("captions", [f"Onboard camera facing {v}." for v in VIEW_LABELS])
    if (
        not isinstance(captions, list)
        or len(captions) != 7
        or not all(isinstance(s, str) and s.strip() for s in captions)
    ):
        raise ValueError("Supply seven nonempty captions in model camera order")
    return (
        scene,
        Rig(args.rig),
        selected[0],
        clock,
        dict(
            scene_id=scene_id,
            sample_id=args.out.name,
            **({"pre_encoding_seed": req["pre_encoding_seed"]} if "pre_encoding_seed" in req else {}),
            target=dict(
                type=kind,
                id=scene.objects[selected[0]]["id"],
                label=scene.objects[selected[0]]["label"],
            ),
            camera_order=list(CAMERAS.values()),
            captions=captions,
            frames_per_camera=FRAMES,
            resolution_hw=[HEIGHT, WIDTH],
            fps=10,
        ),
    )


def write_sample(args, destination):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    scene, rig, index, clock, manifest = prepare(args)
    records = [dict(frame_index=i, cameras={}) for i in range(FRAMES)]
    for short, name in CAMERAS.items():
        outputs = {}
        with ExitStack() as stack:
            for modality in MODALITIES:
                path = destination / "conditions" / modality / f"{name}.mp4"
                path.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (WIDTH, HEIGHT)
                )
                if not writer.isOpened():
                    raise OSError(f"Cannot open encoder for {path}")
                stack.callback(writer.release)
                outputs[modality] = writer
            for i, (capture, road, rotation, translation) in enumerate(clock[short]):
                xyz, rgb, _, _ = scene.points_at(road, exclude_index=index)
                pc = rig.cam_points(xyz, short, rotation, translation)
                app, z, _ = raster(pc, rgb, rig.cams[short]["nK_r"], args.device)
                outputs["appearance"].write(app)
                outputs["depth"].write(depth_condition(z))
                outputs["layout"].write(layout(scene, road, short, rig, rotation, translation, index))
                records[i]["cameras"][short] = dict(
                    camera_time_ms=capture,
                    road_query_ms=road,
                    world_to_rig_rotation=rotation.tolist(),
                    world_to_rig_translation=translation.tolist(),
                )
        print(f"Encoded {name}", flush=True)
    for path in (destination / "conditions").glob("*/*.mp4"):
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != FRAMES:
                raise OSError(f"Incomplete video: {path}")
        finally:
            cap.release()
    manifest["frames"] = records
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2))
