"""Verify a source checkout or an archived bundle against its SHA-256 manifest."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = ROOT / "MANIFEST.sha256"
    if not manifest.exists():
        manifest = ROOT / "SOURCE_MANIFEST.sha256"
    if not manifest.is_file():
        raise SystemExit("No checksum manifest found.")
    count = 0
    for line in manifest.read_text().splitlines():
        expected, relative = line.split("  ", 1)
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT.resolve()):
            raise ValueError(f"Path outside the bundle: {relative}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch: {relative}")
        count += 1
    print(f"Verified {count} files using {manifest.name}.")


if __name__ == "__main__":
    main()
