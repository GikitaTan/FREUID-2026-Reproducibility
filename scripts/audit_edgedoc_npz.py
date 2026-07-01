"""Audit EdgeDoc cache NPZ compression methods and size savings."""

from __future__ import annotations

import argparse
import json
import random
import zipfile
from pathlib import Path


def inspect_npz(path: Path) -> tuple[str, int, int, int]:
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
    methods = {info.compress_type for info in infos}
    compressed_payload = sum(info.compress_size for info in infos)
    uncompressed_payload = sum(info.file_size for info in infos)
    if methods == {zipfile.ZIP_DEFLATED}:
        kind = "compressed"
    elif methods == {zipfile.ZIP_STORED}:
        kind = "stored"
    elif zipfile.ZIP_STORED in methods and zipfile.ZIP_DEFLATED in methods:
        kind = "mixed"
    else:
        kind = "other"
    return kind, path.stat().st_size, compressed_payload, uncompressed_payload


def summarize(paths: list[Path], sample_for_projection: int) -> dict[str, object]:
    summary: dict[str, object] = {
        "count": len(paths),
        "bytes": 0,
        "kinds": {},
    }
    kind_stats: dict[str, dict[str, float]] = {}
    for index, path in enumerate(paths, 1):
        kind, size, compressed_payload, uncompressed_payload = inspect_npz(path)
        stats = kind_stats.setdefault(
            kind,
            {
                "count": 0,
                "bytes": 0,
                "compressed_payload": 0,
                "uncompressed_payload": 0,
            },
        )
        stats["count"] += 1
        stats["bytes"] += size
        stats["compressed_payload"] += compressed_payload
        stats["uncompressed_payload"] += uncompressed_payload
        summary["bytes"] = int(summary["bytes"]) + size
        if index % 5000 == 0:
            print(f"inspected {index}/{len(paths)}", flush=True)
    summary["kinds"] = kind_stats

    stored_paths = [
        path for path in paths if inspect_npz(path)[0] == "stored"
    ]
    if stored_paths:
        rng = random.Random(42)
        sample = (
            stored_paths
            if len(stored_paths) <= sample_for_projection
            else rng.sample(stored_paths, sample_for_projection)
        )
        saved_bytes = 0
        original_bytes = 0
        for path in sample:
            original_bytes += path.stat().st_size
            with zipfile.ZipFile(path) as archive:
                payload = archive.read("input.npy")
            compressed_size = len(payload)
            import zlib

            compressed_size = len(zlib.compress(payload, level=6))
            saved_bytes += path.stat().st_size - compressed_size
        summary["stored_projection"] = {
            "sample_count": len(sample),
            "sample_original_bytes": original_bytes,
            "sample_saved_bytes": saved_bytes,
            "estimated_saved_bytes": saved_bytes
            / max(1, len(sample))
            * len(stored_paths),
        }
    else:
        summary["stored_projection"] = {
            "sample_count": 0,
            "sample_original_bytes": 0,
            "sample_saved_bytes": 0,
            "estimated_saved_bytes": 0,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/edgedoc/cache"))
    parser.add_argument("--output", type=Path, default=Path("outputs/edgedoc/logs/npz_audit.json"))
    parser.add_argument("--sample-for-projection", type=int, default=200)
    args = parser.parse_args()

    result = {}
    for split in ("train", "test"):
        split_dir = args.root / split
        paths = sorted(split_dir.glob("*.npz"))
        print(f"{split}: {len(paths)} files", flush=True)
        result[split] = summarize(paths, args.sample_for_projection)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
