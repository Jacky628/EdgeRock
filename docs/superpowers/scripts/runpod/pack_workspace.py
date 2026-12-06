#!/usr/bin/env python3
"""Package the local EdgeRock working tree for Runpod Pod upload.

Verifies frozen runtime/optimizations/*.py SHA-256 hashes against SOURCE.json
before building outputs/runpod-staging/edgerock-workspace.tar.gz.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[4]

EXCLUDED_TOP_DIRS = {
    ".git",
    ".venv",
    "outputs",
    "checkpoints",
    ".superpowers",
    ".pytest_cache",
    "build",
}
EXCLUDED_DIR_NAMES = {"__pycache__", ".pytest_cache"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}
EXCLUDED_FILES = {".DS_Store"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_optimizations(root: Path) -> int:
    source_path = root / "runtime" / "optimizations" / "SOURCE.json"
    meta = json.loads(source_path.read_text(encoding="utf-8"))
    components = meta.get("components", {})
    if len(components) != 8:
        raise RuntimeError(f"Expected 8 components in SOURCE.json, found {len(components)}")
    for filename, info in sorted(components.items()):
        target = root / "runtime" / "optimizations" / filename
        if not target.is_file():
            raise FileNotFoundError(f"Missing frozen optimization file: {target}")
        actual = sha256_file(target)
        expected = info["release_sha256"]
        if actual != expected:
            raise RuntimeError(
                f"Frozen optimization hash mismatch for {filename}: "
                f"expected {expected}, got {actual}"
            )
    ring = meta.get("physical_ring_attention_change", {})
    ik_expected = ring.get("current_inference_kernels_sha256")
    if ik_expected:
        ik_actual = sha256_file(root / "runtime" / "model" / "inference_kernels.py")
        if ik_actual != ik_expected:
            raise RuntimeError(
                f"inference_kernels.py hash mismatch vs SOURCE.json: "
                f"expected {ik_expected}, got {ik_actual}"
            )
    return len(components)


def should_skip(rel_path: Path, is_dir: bool) -> bool:
    parts = rel_path.parts
    if not parts:
        return False
    top = parts[0]
    if top in EXCLUDED_TOP_DIRS or top.endswith(".egg-info"):
        return True
    if any(p in EXCLUDED_DIR_NAMES or p.endswith(".egg-info") for p in parts):
        return True
    if not is_dir:
        if rel_path.name in EXCLUDED_FILES or rel_path.suffix in EXCLUDED_SUFFIXES:
            return True
        if len(parts) == 1 and rel_path.suffix.lower() == ".pdf":
            return True
    return False


def build_archive(root: Path, output_path: Path) -> dict[str, object]:
    verified = verify_frozen_optimizations(root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    files_added: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        dirnames[:] = sorted(
            d for d in dirnames if not should_skip(rel_dir / d, is_dir=True)
        )
        for fname in sorted(filenames):
            rel_file = rel_dir / fname
            if not should_skip(rel_file, is_dir=False):
                files_added.append(rel_file)

    with tarfile.open(tmp_path, "w:gz", compresslevel=6) as tf:
        for rel_file in files_added:
            tf.add(root / rel_file, arcname=str(rel_file), recursive=False)

    tmp_path.replace(output_path)
    digest = sha256_file(output_path)
    sha_path = output_path.with_name(output_path.name.replace(".tar.gz", ".sha256"))
    sha_path.write_text(f"{digest}  {output_path.name}\n", encoding="utf-8")
    return {
        "archive": str(output_path),
        "sha256_file": str(sha_path),
        "bytes": output_path.stat().st_size,
        "files": len(files_added),
        "sha256": digest,
        "optimizations_verified": verified,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack local EdgeRock workspace for Runpod upload.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "runpod-staging" / "edgerock-workspace.tar.gz",
        help="Output .tar.gz path.",
    )
    args = parser.parse_args()
    summary = build_archive(ROOT, args.output.resolve())
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
