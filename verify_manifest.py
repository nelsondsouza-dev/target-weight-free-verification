#!/usr/bin/env python3
"""Zero-dependency SHA-256 verifier for the 19 Paper #1 verified run JSON artifacts."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    repo_root = Path(__file__).resolve().parent
    data_dir = repo_root / "data" / "verified_runs"
    manifest_path = data_dir / "MANIFEST.json"
    if not manifest_path.is_file():
        print(f"ERROR: Missing manifest at {manifest_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("files", [])
    if len(entries) != 19:
        print(f"ERROR: Expected 19 manifest entries, found {len(entries)}", file=sys.stderr)
        return 1

    expected_names = {e["filename"] for e in entries}
    actual_jsons = {p.name for p in data_dir.glob("*.json") if p.name != "MANIFEST.json"}
    extra = sorted(actual_jsons - expected_names)
    if extra:
        print(f"ERROR: Unexpected JSON files in {data_dir}: {extra}", file=sys.stderr)
        return 1

    verified = 0
    errors: list[str] = []
    for entry in entries:
        fn = entry["filename"]
        p = data_dir / fn
        if not p.is_file():
            errors.append(f"MISSING {fn}")
            continue
        raw_bytes = p.stat().st_size
        if raw_bytes != entry["bytes"]:
            errors.append(f"SIZE_MISMATCH {fn}: got {raw_bytes}, expected {entry['bytes']}")
            continue
        digest = sha256_file(p)
        if digest != entry["sha256"]:
            errors.append(f"SHA256_MISMATCH {fn}: got {digest}, expected {entry['sha256']}")
            continue
        verified += 1

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(f"{verified}/{len(entries)} SHA-256 OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
