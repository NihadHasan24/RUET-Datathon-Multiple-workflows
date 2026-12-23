"""Download merged hasanmdsadadul/PaddleOCR-VL-1.6-Bangla (~1.8 GB, skipping GGUF/adapter extras)."""

import time
from pathlib import Path
from huggingface_hub import snapshot_download

REPO_ID = "hasanmdsadadul/PaddleOCR-VL-1.6-Bangla"
DEST = Path(r"d:\Ruet\local_lab\models\PaddleOCR-VL-1.6-Bangla")


def main() -> None:
    t0 = time.monotonic()
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {REPO_ID} -> {DEST} (skipping gguf/ & adapter/ extras)...", flush=True)
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=str(DEST),
        ignore_patterns=["gguf/*", "adapter/*", "eval/*"],
    )
    shards = sorted(DEST.glob("*.safetensors"))
    gb = sum(f.stat().st_size for f in shards) / (1024 ** 3)
    print(f"Download COMPLETE in {time.monotonic() - t0:.1f}s | safetensors={len(shards)} ({gb:.2f} GB)")


if __name__ == "__main__":
    main()
