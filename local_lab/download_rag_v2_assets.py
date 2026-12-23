"""Download Phase-1 Multimodal Cultural RAG assets:
1. neulab/CulturalGround (bangladesh_enriched.jsonl + CultureGroundImages/bangladesh.tar.gz)
2. NafisAhmed/ShilpoBangla (Image_alt_text.xlsx + ShilpoBangla.zip)
3. Visual Encoders: facebook/dinov2-large & google/siglip2-so400m-patch14-384
"""

import re
import tarfile
import time
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

LAB_DIR = Path(r"d:\Ruet\local_lab")
RAW_DIR = LAB_DIR / "rag_v2_raw"
MODELS_DIR = LAB_DIR / "models"
WIN_BAD_RE = re.compile(r'[<>:"|?*\x00-\x1f]')


def safe_extract_tar(tar_p: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    with tarfile.open(tar_p, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            fname = WIN_BAD_RE.sub("_", Path(m.name).name)
            if len(fname) > 140:
                stem, suf = Path(fname).stem[:120], Path(fname).suffix[:15]
                fname = f"{stem}_{ok}{suf}"
            dst = out_dir / fname
            if not dst.is_file():
                fsrc = tf.extractfile(m)
                if fsrc is None:
                    continue
                try:
                    dst.write_bytes(fsrc.read())
                except OSError:
                    dst = out_dir / f"cg_{ok}{Path(fname).suffix[:10] or '.jpg'}"
                    dst.write_bytes(fsrc.read())
            ok += 1
    return ok


def main() -> None:
    t0 = time.monotonic()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. CulturalGround Bangladesh images tar.gz (1.69 GB)
    cg_dir = RAW_DIR / "culturalground"
    cg_img_dir = cg_dir / "images_clean"
    if not cg_img_dir.is_dir() or len(list(cg_img_dir.glob("*.*"))) < 1000:
        print("[1/4] Checking/downloading neulab/CulturalGround bangladesh.tar.gz (~1.69 GB)...", flush=True)
        tar_p = Path(
            hf_hub_download(
                "neulab/CulturalGround",
                "CultureGroundImages/bangladesh.tar.gz",
                repo_type="dataset",
                local_dir=str(cg_dir),
            )
        )
        print(f"  Extracting Windows-safe images from {tar_p} -> {cg_img_dir}...", flush=True)
        n_ext = safe_extract_tar(tar_p, cg_img_dir)
        print(f"  CulturalGround BD images extracted ({n_ext:,} files)", flush=True)
    else:
        print(f"[1/4] CulturalGround BD images already extracted ({len(list(cg_img_dir.glob('*.*'))):,} files)", flush=True)

    # 2. ShilpoBangla zip (1,200 cultural product images)
    sb_dir = RAW_DIR / "shilpobangla"
    sb_img_dir = sb_dir / "images"
    if not sb_img_dir.is_dir() or len(list(sb_img_dir.rglob("*.jpg"))) < 100:
        print("[2/4] Downloading NafisAhmed/ShilpoBangla ShilpoBangla.zip...", flush=True)
        zip_p = Path(
            hf_hub_download(
                "NafisAhmed/ShilpoBangla",
                "ShilpoBangla.zip",
                repo_type="dataset",
                local_dir=str(sb_dir),
            )
        )
        print(f"  Extracting {zip_p} -> {sb_img_dir}...", flush=True)
        sb_img_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_p, "r") as zf:
            zf.extractall(sb_img_dir)
        print(f"  ShilpoBangla extracted ({len(list(sb_img_dir.rglob('*.*'))):,} files)", flush=True)
    else:
        print(f"[2/4] ShilpoBangla images already extracted", flush=True)

    # 3. facebook/dinov2-large
    dino_dir = MODELS_DIR / "dinov2-large"
    if not (dino_dir / "config.json").is_file():
        print("[3/4] Downloading facebook/dinov2-large (~1.2 GB)...", flush=True)
        snapshot_download(
            repo_id="facebook/dinov2-large",
            local_dir=str(dino_dir),
            ignore_patterns=["*.bin", "*.h5", "*.ot", "*.msgpack"],
        )
    else:
        print(f"[3/4] dinov2-large already cached at {dino_dir}", flush=True)

    # 4. google/siglip2-so400m-patch14-384
    siglip_dir = MODELS_DIR / "siglip2-so400m-patch14-384"
    if not (siglip_dir / "config.json").is_file():
        print("[4/4] Downloading google/siglip2-so400m-patch14-384 (~1.7 GB)...", flush=True)
        snapshot_download(
            repo_id="google/siglip2-so400m-patch14-384",
            local_dir=str(siglip_dir),
            ignore_patterns=["*.bin", "*.h5", "*.ot", "*.msgpack"],
        )
    else:
        print(f"[4/4] siglip2-so400m-patch14-384 already cached at {siglip_dir}", flush=True)

    print(f"\nALL RAG v2 ASSETS READY in {(time.monotonic()-t0)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
