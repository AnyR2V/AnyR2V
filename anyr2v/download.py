# SPDX-License-Identifier: Apache-2.0
"""Install AnyR2V examples and weights from the review archives, a Hub repository or a local mirror."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
CATALOG = Path(__file__).with_name("hub_release.json")
DESTINATIONS = {
    "clip": Path("examples/053_dense"),
    "scene": Path("examples/geometry/053"),
    "tracked20": Path("examples/056_id20_seg01"),
    "tracked9": Path("examples/056_id9_seg01"),
    "weights": Path("checkpoints/AnyR2V-EMA"),
}
GROUPS = {
    "tracked": ("tracked20", "tracked9"),
    "inference": ("clip", "weights"),
}


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def verified_file(path, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing regular release file: {path}")
    if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
        raise ValueError(f"Checksum or size mismatch: {path}")


def relative_name(name):
    path = PurePosixPath(name)
    if (not name or not path.parts or name != path.as_posix() or path.is_absolute()
            or ".." in path.parts or "\\" in name or ":" in name):
        raise ValueError(f"Unsafe archive path: {name!r}")
    return path


def verify_folder(folder, part, record):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Expected a directory: {folder}")
    if part == "weights":
        for name, entry in record.items():
            verified_file(folder / relative_name(name), entry)
        return
    manifest = folder / "SHA256SUMS.txt"
    if not manifest.is_file() or manifest.is_symlink() or digest(manifest) != record["manifest_sha256"]:
        raise ValueError(f"Missing or incorrect file manifest: {manifest}")
    lines = manifest.read_text(encoding="utf-8").splitlines()
    if len(lines) != record["files"]:
        raise ValueError(f"Unexpected file count in {manifest}")
    for line in lines:
        checksum, name = line.split("  ", 1)
        path = folder / relative_name(name)
        if path.is_symlink() or not path.is_file() or digest(path) != checksum:
            raise ValueError(f"Checksum mismatch: {path}")


def unpack(archive, stage, prefix, record):
    verified_file(archive, record)
    with zipfile.ZipFile(archive) as source:
        entries = source.infolist()
        expected_count = record["files"] + (1 if "manifest_sha256" in record else 0)
        if (len(entries) != expected_count
                or sum(entry.file_size for entry in entries) != record["unpacked_bytes"]):
            raise ValueError(f"Unexpected archive inventory: {archive.name}")
        for entry in entries:
            member = relative_name(entry.filename)
            rel = member.relative_to(prefix)
            if not rel.parts or stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError(f"Unexpected archive member: {member}")
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(entry) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, 4 << 20)


def fetch(name, kind, args, catalog):
    if args.from_archives:
        return args.from_archives / name
    if args.from_folders:
        return args.from_folders / kind / name
    owner = args.namespace or os.environ.get("ANYR2V_HF_NAMESPACE") or catalog["namespace"]
    if not owner:
        raise SystemExit(
            "Use --from-archives DIR for the downloaded review ZIPs. For a Hub copy, "
            "pass --namespace or point --from-folders at the mirror containing dataset/ and model/."
        )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", owner):
        raise SystemExit("Pass the Hugging Face account or organization name only.")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub==0.36.0 to download from the Hub.") from exc
    cached = hf_hub_download(
        repo_id=f"{owner}/{catalog['repositories'][kind]}",
        repo_type=kind,
        revision=catalog["revisions"][kind],
        filename=name,
        local_files_only=args.offline,
    )
    return Path(cached).resolve(strict=True)


def weight_archive(directory, temporary, record):
    """Accept the original ZIP or reconstruct it from both web upload parts."""
    archive = directory / record["filename"]
    if archive.exists() or archive.is_symlink():
        return archive
    parts = record["parts"]
    joined = temporary / record["filename"]
    with joined.open("xb") as dst:
        for part in parts:
            path = directory / relative_name(part["filename"])
            verified_file(path, part)
            with path.open("rb") as src:
                shutil.copyfileobj(src, dst, 8 << 20)
    return joined


def install(part, args, catalog):
    dest = args.root.resolve() / DESTINATIONS[part]
    record = catalog[part]
    if dest.exists() or dest.is_symlink() or args.verify_only:
        try:
            verify_folder(dest, part, record)
        except ValueError as exc:
            raise SystemExit(
                f"{exc}. Use --root with a fresh directory to install a clean copy."
            ) from exc
        print(f"Verified {part}: {dest}", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".anyr2v-", dir=dest.parent) as temporary:
        stage = Path(temporary) / "asset"
        stage.mkdir()
        if part == "weights" and args.from_archives:
            archive = catalog["weights_archive"]
            path = weight_archive(args.from_archives, Path(temporary), archive)
            unpack(path, stage, dest.name, archive)
        elif part == "weights":
            for name in record:
                target = stage / relative_name(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(fetch(name, "model", args, catalog), target)
        else:
            prefix = DESTINATIONS[part].relative_to("examples").as_posix()
            unpack(fetch(record["filename"], "dataset", args, catalog), stage, prefix, record)
        verify_folder(stage, part, record)
        try:
            stage.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
            verify_folder(dest, part, record)
    print(f"Installed and verified {part}: {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=(*DESTINATIONS, *GROUPS),
                        help="tracked installs both SUVs in scene 056. inference installs the recording example and weights.")
    parser.add_argument("--root", type=Path, default=ROOT, help="checkout or installation directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-archives", type=Path, metavar="DIR",
                        help="folder containing the review ZIP files, kept compressed")
    source.add_argument("--namespace", help="Hugging Face account or organization owning both repos")
    source.add_argument("--from-folders", type=Path, metavar="DIR",
                        help="local mirror with dataset/ and model/ directories")
    parser.add_argument("--offline", action="store_true", help="use only the existing Hub cache")
    parser.add_argument("--verify-only", action="store_true", help="check installed files locally")
    args = parser.parse_args()
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    for part in GROUPS.get(args.part, (args.part,)):
        install(part, args, catalog)


if __name__ == "__main__":
    main()
