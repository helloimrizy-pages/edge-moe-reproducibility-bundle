#!/usr/bin/env python3
"""Download all GGUF models declared in configs/models.yaml.

For each model, the script tries each (repo_id, filename) source in order
until one succeeds. Files land in models/<id>/<filename>. SHA-256 hashes are
recorded in data/processed/model_hashes.txt so any later result file can be
audited against the exact bytes.

Usage:
    python scripts/download_models.py \
        --models-config configs/models.yaml \
        --out models

Auth:
    Some GGUF repos require huggingface-cli login (click-through licenses).
    Run `huggingface-cli login` once and your token will be picked up.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download GGUF models for the study")
    p.add_argument(
        "--models-config",
        default="configs/models.yaml",
        type=Path,
        help="Path to models.yaml",
    )
    p.add_argument(
        "--out",
        default="models",
        type=Path,
        help="Directory under which to place each model subfolder",
    )
    p.add_argument(
        "--include-fallback",
        action="store_true",
        help="Also download the fallback MoE model (Qwen1.5-MoE-A2.7B).",
    )
    p.add_argument(
        "--hashes-file",
        default="data/processed/model_hashes.txt",
        type=Path,
        help="Append SHA-256 hashes here after each successful download.",
    )
    return p.parse_args()


def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def download_one(
    model_id: str,
    sources: list[dict],
    out_dir: Path,
) -> Path | None:
    """Try each source until one succeeds. Return the local path, or None."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print(
            "ERROR: huggingface_hub not installed. Run:\n"
            "  pip install huggingface_hub",
            file=sys.stderr,
        )
        sys.exit(1)

    target_dir = out_dir / model_id
    target_dir.mkdir(parents=True, exist_ok=True)

    for src in sources:
        repo_id = src["repo_id"]
        filename = src["filename"]
        print(f"[download_models] {model_id}: trying {repo_id}/{filename}")
        try:
            local = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(target_dir),
                local_dir_use_symlinks=False,
            )
            local_path = Path(local)
            if local_path.exists() and local_path.stat().st_size > 0:
                print(f"[download_models] {model_id}: OK -> {local_path}")
                return local_path
        except Exception as e:  # noqa: BLE001 — we want to fall through to the next source
            print(f"[download_models] {model_id}: source failed: {e}")
            continue

    print(f"[download_models] {model_id}: ALL SOURCES FAILED", file=sys.stderr)
    return None


def main() -> int:
    args = parse_args()

    if not args.models_config.exists():
        print(f"ERROR: {args.models_config} not found.", file=sys.stderr)
        return 1

    with args.models_config.open() as f:
        cfg = yaml.safe_load(f)

    models = list(cfg.get("models", []))
    if args.include_fallback and "fallback_moe" in cfg:
        models.append(cfg["fallback_moe"])

    if not models:
        print("ERROR: no models in config.", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    args.hashes_file.parent.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []
    hash_lines: list[str] = []

    for m in models:
        model_id = m["id"]
        local = download_one(model_id, m["sources"], args.out)
        if local is None:
            failures.append(model_id)
            continue
        digest = sha256_of_file(local)
        hash_lines.append(f"{digest}  {local}  ({m['display_name']})")

    if hash_lines:
        with args.hashes_file.open("a") as f:
            f.write("\n".join(hash_lines) + "\n")
        print(f"[download_models] hashes appended to {args.hashes_file}")

    if failures:
        print(
            "[download_models] FAILED for: " + ", ".join(failures),
            file=sys.stderr,
        )
        return 2
    print("[download_models] all models downloaded successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
