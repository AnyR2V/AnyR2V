"""Build a shared roadside scene, calibrate the recording rig, and render target-view conditions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser(
        "build", help="Aggregate roadside observations and refine traffic tracks"
    )
    align = commands.add_parser("calibrate", help="Refine an initial recording-vehicle trajectory")
    tracks = commands.add_parser("tracks", help="List target IDs and valid roadside time intervals")
    render = commands.add_parser("render", help="Create a model-ready 29-frame sample")
    for command in (build, align):
        command.add_argument("--sequence", required=True, type=Path, help="Native sequence directory")
        command.add_argument(
            "--support", required=True, type=Path, help="Dataset support_info directory"
        )
    build.add_argument("--workers", type=int, default=8)
    build.add_argument("--out", type=Path, required=True, help="New shared-scene directory")
    for command in (align, tracks, render):
        command.add_argument("--scene", required=True, type=Path, help="Shared-scene directory")
    align.add_argument("--poses", required=True, type=Path)
    align.add_argument("--out", required=True, type=Path, help="New calibration JSON")
    render.add_argument(
        "--rig", required=True, type=Path, help="Directory of seven intrinsics/extrinsics YAML pairs"
    )
    render.add_argument(
        "--request", required=True, type=Path, help="Timing, target and optional captions in JSON"
    )
    render.add_argument("--poses", type=Path, help="Initial recording-vehicle trajectory")
    render.add_argument(
        "--calibration", type=Path, help="Sequence-specific clock and spatial correction"
    )
    render.add_argument("--device", default="cpu", help="Rasterization device, e.g. cpu or cuda:0")
    render.add_argument(
        "--out", required=True, type=Path, help="New sample directory, named after the sample"
    )
    args = parser.parse_args()
    from .scene import Scene4D

    if args.command == "tracks":
        for obj in Scene4D(args.scene).objects:
            print(
                obj["id"],
                obj["label"],
                int(obj["times"][0]),
                int(obj["times"][-1]),
                "recording vehicle" if obj["is_ego"] else "",
            )
        return
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command in ("build", "calibrate"):
        from .sources import Sequence

        sequence = Sequence(args.sequence, args.support)
    with TemporaryDirectory(prefix=".anyr2v-", dir=args.out.parent) as temporary:
        destination = Path(temporary) / "result"
        if args.command == "build":
            from .scene import build as build_scene

            build_scene(sequence, destination, args.workers)
        elif args.command == "calibrate":
            import torch
            from .alignment import Problem, prepare, solve

            torch.set_num_threads(1)
            data = prepare(sequence, args.scene, args.poses)
            fit = solve(Problem(data, data["rf"]))
            result = dict(
                scene=sequence.scene,
                Delta_ms=fit["Delta"],
                w_mrad=fit["w"].tolist(),
                t_cm=fit["tc"].tolist(),
                c0=data["c0"].tolist(),
            )
            destination.write_text(json.dumps(result, indent=2))
        else:
            from .sample import write_sample

            write_sample(args, destination)
        destination.rename(args.out)


if __name__ == "__main__":
    main()
