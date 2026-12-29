"""Native R2V360 records. Roadside timestamps are integer milliseconds."""

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Sequence:
    directory: Path
    support: Path

    @property
    def scene(self):
        return self.directory.name.split("_")[0]

    @property
    def ego_id(self):
        with (self.support / "carid.json").open() as stream:
            entries = json.load(stream)["results"]
        matches = [r["nearest_carid"] for r in entries if r["clip_name"] == self.directory.name]
        if len(matches) != 1:
            raise ValueError(f"Expected one recording-vehicle ID for {self.directory.name}")
        return matches[0]

    def times(self):
        return np.array(
            sorted(int(p.stem) for p in (self.directory / "road/lidar/merged_pcd").glob("*.pcd")),
            dtype=np.int64,
        )


class RoadTracks:
    def __init__(self, sequence):
        self.frames = {}
        self.by_id = {}
        for path in sorted((sequence.directory / "road_labels/interpolation_labels").glob("*.json")):
            t = int(path.stem)
            with path.open() as stream:
                self.frames[t] = json.load(stream)["object"]
            for obj in self.frames[t]:
                self.by_id.setdefault((obj["id"], obj["label"]), {})[t] = obj


def box_pose(obj):
    c, s = np.cos(obj["yaw"]), np.sin(obj["yaw"])
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return rotation, np.array([obj[k] for k in ("x", "y", "z")], dtype=np.float64)


def in_box(points, obj, margin):
    rotation, centre = box_pose(obj)
    local = (points - centre) @ rotation
    extent = np.array([obj["length"], obj["width"], obj["height"]]) / 2 + margin
    return (np.abs(local) <= extent).all(axis=1)


def read_pcd(path, columns):
    with Path(path).open("rb") as stream:
        for count, line in enumerate(stream, 1):
            words = line.split()
            if words[:1] == [b"FIELDS"]:
                fields = [f.decode("ascii") for f in words[1:]]
            if words[:1] == [b"DATA"]:
                if words[1:] != [b"ascii"]:
                    raise ValueError(f"Expected ASCII PCD data in {path}")
                break
        else:
            raise ValueError(f"Missing PCD header in {path}")
    return pd.read_csv(path, sep=r"\s+", skiprows=count, names=fields, usecols=columns)[
        columns
    ].to_numpy(dtype=np.float64)
