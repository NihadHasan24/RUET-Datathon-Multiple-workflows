"""Download an open-weight Qwen3.5 VLM locally into d:\\Ruet\\local_lab\\models\\ for local 8 GB prototyping."""

import argparse
import json
import time
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_MODELS_DIR = Path(r"d:\Ruet\local_lab\models")
ALIASES = {
    "9b": ("Qwen/Qwen3.5-9B", "Qwen3.5-9B"),
    "4b": ("Qwen/Qwen3.5-4B", "Qwen3.5-4B"),
    "0.8b": ("Qwen/Qwen3.5-0.8B", "Qwen3.5-0.8B"),
    "2b": ("Qwen/Qwen3.5-2B", "Qwen3.5-2B"),
}


def verify_checkpoint(folder: Path) -> dict:
    cfg_path = folder / "config.json"
    if not cfg_path.is_file():
        raise RuntimeError(f"Missing config.json in {folder}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    index_path = folder / "model.safetensors.index.json"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        missing = [s for s in sorted(set(idx.get("weight_map", {}).values())) if not (folder / s).is_file()]
        if missing:
            raise RuntimeError(f"Missing shards in {folder}: {missing}")

    shards = sorted(folder.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"No .safetensors files found in {folder}")

    total_gb = sum(f.stat().st_size for f in shards) / (1024 ** 3)
    return {
        "path": str(folder),
        "model_type": cfg.get("model_type"),
        "n_shards": len(shards),
        "size_gb": round(total_gb, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="4b", help="Alias (9b, 4b, 2b, 0.8b) or full Hugging Face repo_id")
    parser.add_argument("--dest", default=None, help="Optional destination folder")
    args = parser.parse_args()

    key = args.model.strip().lower()
    if key in ALIASES:
        repo_id, subdir = ALIASES[key]
    else:
        repo_id = args.model.strip()
        subdir = repo_id.split("/")[-1]

    dest = Path(args.dest) if args.dest else (DEFAULT_MODELS_DIR / subdir)
    dest.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {repo_id} -> {dest}", flush=True)
    t0 = time.monotonic()
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest),
        ignore_patterns=["*.bin", "*.pt", "original/*"],
    )
    info = verify_checkpoint(dest)
    el = time.monotonic() - t0
    print(f"\nDownload & verification PASSED in {el:.1f}s:")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
