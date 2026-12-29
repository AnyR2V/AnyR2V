"""Store per-instance arrays without Python object serialization."""

from pathlib import Path
import json
import numpy as np

ARRAYS = ("model", "rgb", "times", "poses", "label_poses", "refined", "icp_resid", "n_pts")


def save_objects(directory, objects):
    folder = Path(directory) / "instances"
    folder.mkdir(exist_ok=True)
    records = []
    for index, obj in enumerate(objects):
        path = f"{index:05}.npz"
        np.savez_compressed(folder / path, **{key: obj[key] for key in ARRAYS})
        records.append(
            dict(
                id=int(obj["id"]),
                label=obj["label"],
                is_ego=bool(obj["is_ego"]),
                moving=bool(obj["moving"]),
                size=list(obj["size"]),
                file=path,
            )
        )
    (folder / "index.json").write_text(json.dumps(records, indent=2))


def read_objects(directory):
    folder = Path(directory) / "instances"
    records = json.loads((folder / "index.json").read_text())
    for index, obj in enumerate(records):
        if obj["file"] != f"{index:05}.npz":
            raise ValueError("Invalid instance array filename")
        with np.load(folder / obj["file"], allow_pickle=False) as src:
            obj.update({key: src[key] for key in ARRAYS})
    return records
