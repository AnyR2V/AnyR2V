"""Train on explicit scene and clip lists with paired onboard supervision."""

from pathlib import Path
import json


def read_train_index(index):
    index = Path(index)
    spec = json.loads(index.read_text())
    split = spec["splits"]
    if set(split) != {"train", "validation", "test"}:
        raise ValueError("Declare train, validation and test scene lists")
    for part, values in split.items():
        if (
            not isinstance(values, list)
            or any(not isinstance(s, str) or not s for s in values)
            or len(values) != len(set(values))
        ):
            raise ValueError(f"Invalid scene list in {part}")
    ids = [scene for part in split.values() for scene in part]
    if any(s.isdecimal() and (not s.isascii() or len(s) != 3) for s in ids):
        raise ValueError("Use three-digit R2V360 scene IDs in every partition")
    if len(ids) != len(set(ids)):
        raise ValueError("A scene occurs in more than one partition")
    train = set(split["train"])
    samples = []
    seen = set()
    for relative in spec["train_samples"]:
        directory = (index.parent / relative).resolve()
        if not directory.is_relative_to(index.parent.resolve()) or directory in seen:
            raise ValueError("Sample directories must be unique and inside the index root")
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest.get("target", {}).get("type", "recording") != "recording":
            raise ValueError("Paired training supervision requires a recording-vehicle target")
        if manifest["scene_id"] not in train or manifest["sample_id"] != directory.name:
            raise ValueError(
                f"Training sample is mislabeled or outside the train partition: {relative}"
            )
        seen.add(directory)
        samples.append(directory)
    if not samples:
        raise ValueError("The training index contains no samples")
    return samples


class TrainingSamples:
    def __init__(self, index):
        self.samples = read_train_index(index)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        import torch
        from .data import CAMERAS, read_manifest, load_condition_video, sample_fields

        directory = self.samples[i]
        manifest = read_manifest(directory)
        sample = sample_fields(directory, manifest, use_placeholder=False)
        frames = [
            load_condition_video(directory / "reference_onboard" / f"{name}.mp4", manifest)
            for name in CAMERAS
        ]
        sample["video"] = torch.cat(frames, dim=0).permute(1, 0, 2, 3).contiguous()
        return sample


def training_loader(index):
    from cosmos_transfer2._src.predict2.datasets.local_datasets.dataset_video import (
        get_sampler,
        get_generic_dataloader,
    )
    from cosmos_transfer2._src.predict2_multiview.datasets.multiview import collate_fn

    ds = TrainingSamples(index)
    return get_generic_dataloader(
        ds, batch_size=1, sampler=get_sampler(ds), num_workers=0, collate_fn=collate_fn
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    print(f"Validated {len(read_train_index(args.index))} training clips.")
