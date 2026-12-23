"""
Download neulab/CulturalPangea-7B and losslessly remap its 735 safetensors keys
into native transformers 5.x LlavaNextForConditionalGeneration format at:
  d:\\Ruet\\local_lab\\models\\CulturalPangea-7B-hf
"""

import gc
import json
import os
import shutil
import struct
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

OUT_DIR = Path(r"d:\Ruet\local_lab\models\CulturalPangea-7B-hf")
RAW_DIR = OUT_DIR / "_raw_dl"
SRC_REPO = "neulab/CulturalPangea-7B"
HF_META_REPO = "neulab/Pangea-7B-hf"


def load_env_token() -> None:
    env_p = Path(r"d:\Ruet\.env")
    if not env_p.is_file():
        return
    for line in env_p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") and v and not os.environ.get(k):
            os.environ[k] = v


def map_key(k: str) -> str:
    if k == "lm_head.weight":
        return k
    if k == "model.image_newline":
        return k
    if k.startswith("model.mm_projector.0."):
        return k.replace("model.mm_projector.0.", "model.multi_modal_projector.linear_1.", 1)
    if k.startswith("model.mm_projector.2."):
        return k.replace("model.mm_projector.2.", "model.multi_modal_projector.linear_2.", 1)
    if k.startswith("model.vision_tower.vision_tower.vision_model."):
        return k.replace("model.vision_tower.vision_tower.vision_model.", "model.vision_tower.", 1)
    if k.startswith("model."):
        return "model.language_model." + k[len("model."):]
    return k


def remap_safetensors_streaming(src_path: Path, dst_path: Path) -> list[str]:
    """Remap safetensors header keys via 16 MB streaming copy (zero mmap, ~16 MB RAM, bit-exact)."""
    with src_path.open("rb") as fin:
        hdr_len = struct.unpack("<Q", fin.read(8))[0]
        raw_hdr = json.loads(fin.read(hdr_len).decode("utf-8"))
        new_hdr = {}
        new_keys = []
        for k, v in raw_hdr.items():
            if k == "__metadata__":
                new_hdr[k] = v
            else:
                nk = map_key(k)
                new_hdr[nk] = v
                new_keys.append(nk)
        if "__metadata__" not in new_hdr:
            new_hdr["__metadata__"] = {"format": "pt"}
        new_hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
        # Pad header to 8-byte alignment with spaces (standard safetensors convention)
        pad = (8 - (len(new_hdr_bytes) % 8)) % 8
        if pad:
            new_hdr_bytes += b" " * pad

        tmp_dst = dst_path.with_suffix(".safetensors.tmp")
        with tmp_dst.open("wb") as fout:
            fout.write(struct.pack("<Q", len(new_hdr_bytes)))
            fout.write(new_hdr_bytes)
            shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
    tmp_dst.replace(dst_path)
    return new_keys


def main() -> None:
    load_env_token()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    # 1. Fetch metadata/processor/tokenizer files from Pangea-7B-hf (identical Qwen2-7B + CLIP-336 tokenizer & processor)
    meta_files = [
        "added_tokens.json",
        "generation_config.json",
        "merges.txt",
        "preprocessor_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
    ]
    print(f"[1/3] Downloading processor & tokenizer metadata from {HF_META_REPO}...", flush=True)
    for fn in meta_files:
        dst = OUT_DIR / fn
        if not dst.is_file():
            p = hf_hub_download(repo_id=HF_META_REPO, filename=fn, local_dir=str(OUT_DIR))
            print(f"  fetched {fn} -> {p}", flush=True)

    # Fix processor_config.json vision_feature_select_strategy if null
    proc_p = OUT_DIR / "processor_config.json"
    proc_cfg = json.loads(proc_p.read_text(encoding="utf-8"))
    if not proc_cfg.get("vision_feature_select_strategy"):
        proc_cfg["vision_feature_select_strategy"] = "default"
    proc_p.write_text(json.dumps(proc_cfg, indent=2), encoding="utf-8")

    # Build exact HF LlavaNext config matching CulturalPangea-7B (vocab_size=152064, bfloat16)
    pangea_cfg_p = hf_hub_download(repo_id=HF_META_REPO, filename="config.json", local_dir=str(RAW_DIR / "pangea_hf"))
    cp_cfg_p = hf_hub_download(repo_id=SRC_REPO, filename="config.json", local_dir=str(RAW_DIR / "cp7b"))
    hf_cfg = json.loads(Path(pangea_cfg_p).read_text(encoding="utf-8"))
    cp_cfg = json.loads(Path(cp_cfg_p).read_text(encoding="utf-8"))

    hf_cfg["_name_or_path"] = SRC_REPO
    hf_cfg["torch_dtype"] = "bfloat16"
    hf_cfg["image_grid_pinpoints"] = cp_cfg.get("image_grid_pinpoints", hf_cfg["image_grid_pinpoints"])
    hf_cfg["text_config"]["vocab_size"] = int(cp_cfg["vocab_size"])  # 152064
    hf_cfg["text_config"]["torch_dtype"] = "bfloat16"
    hf_cfg["text_config"]["rms_norm_eps"] = cp_cfg.get("rms_norm_eps", 1e-6)
    (OUT_DIR / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")
    print(f"  wrote config.json (vocab_size={hf_cfg['text_config']['vocab_size']})", flush=True)

    # 2. Download index & convert each safetensors shard one-by-one (keeping disk usage minimal)
    idx_raw_p = hf_hub_download(repo_id=SRC_REPO, filename="model.safetensors.index.json", local_dir=str(RAW_DIR))
    raw_idx = json.loads(Path(idx_raw_p).read_text(encoding="utf-8"))
    raw_wmap = raw_idx["weight_map"]
    shards = sorted(set(raw_wmap.values()))
    print(f"[2/3] Converting {len(shards)} shards ({len(raw_wmap)} tensors) from {SRC_REPO}...", flush=True)

    new_wmap = {}
    for i, shard in enumerate(shards, start=1):
        out_shard = OUT_DIR / shard
        if out_shard.is_file() and out_shard.stat().st_size > 100_000_000:
            print(f"  [{i}/{len(shards)}] {shard} already converted, skipping download.", flush=True)
            for k, v in raw_wmap.items():
                if v == shard:
                    new_wmap[map_key(k)] = shard
            continue

        t_s = time.monotonic()
        print(f"  [{i}/{len(shards)}] Downloading {shard}...", flush=True)
        raw_shard_p = Path(
            hf_hub_download(repo_id=SRC_REPO, filename=shard, local_dir=str(RAW_DIR))
        )
        print(f"  [{i}/{len(shards)}] Downloaded {shard} ({raw_shard_p.stat().st_size / (1024**3):.2f} GB) in {time.monotonic() - t_s:.1f}s. Streaming key remap...", flush=True)
        mapped_keys = remap_safetensors_streaming(raw_shard_p, out_shard)
        for k in mapped_keys:
            new_wmap[k] = shard
        gc.collect()
        # Remove raw copy immediately to save disk space
        try:
            raw_shard_p.unlink()
        except OSError:
            pass
        print(f"  [{i}/{len(shards)}] Saved converted {shard} ({time.monotonic() - t_s:.1f}s total)", flush=True)

    new_idx = {
        "metadata": raw_idx.get("metadata", {}),
        "weight_map": dict(sorted(new_wmap.items())),
    }
    (OUT_DIR / "model.safetensors.index.json").write_text(json.dumps(new_idx, indent=2), encoding="utf-8")

    # Clean up _raw_dl and .cache inside OUT_DIR
    shutil.rmtree(RAW_DIR, ignore_errors=True)
    shutil.rmtree(OUT_DIR / ".cache", ignore_errors=True)

    total_gb = sum((OUT_DIR / s).stat().st_size for s in shards) / (1024 ** 3)
    print(f"\n[3/3] DONE in {(time.monotonic() - t0) / 60:.2f} min | {len(new_wmap)} tensors | {total_gb:.2f} GB -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
