"""One-time download of public EasyOCR (bn+en) weights and Wikimedia Bangla Wikipedia 20231101.bn."""

import time
from pathlib import Path

OCR_MODELS_DIR = Path(r"d:\Ruet\local_lab\models\easyocr_models")
WIKI_PARQUET = Path(r"d:\Ruet\local_lab\cache\bnwiki_20231101.parquet")


def main() -> None:
    t0 = time.monotonic()
    OCR_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    WIKI_PARQUET.parent.mkdir(parents=True, exist_ok=True)

    # 1. Official EasyOCR weights (craft_mlt_25k.pth + bengali.pth, Apache-2.0)
    import easyocr
    print(f"Downloading EasyOCR ['bn', 'en'] models -> {OCR_MODELS_DIR}...", flush=True)
    reader = easyocr.Reader(
        ["bn", "en"],
        gpu=False,
        model_storage_directory=str(OCR_MODELS_DIR),
        user_network_directory=str(OCR_MODELS_DIR / "user_network"),
        download_enabled=True,
        verbose=True,
    )
    del reader
    for f in sorted(OCR_MODELS_DIR.iterdir()):
        print(f"  - {f.name} ({f.stat().st_size / 1e6:.1f} MB)", flush=True)

    # 2. Official public Bangla Wikipedia dump (wikimedia/wikipedia, 20231101.bn, CC-BY-SA 4.0)
    if not WIKI_PARQUET.is_file():
        from datasets import load_dataset
        print("\nDownloading wikimedia/wikipedia (20231101.bn)...", flush=True)
        ds = load_dataset("wikimedia/wikipedia", "20231101.bn", split="train")
        ds.to_parquet(str(WIKI_PARQUET))
        print(f"Saved {len(ds):,} articles -> {WIKI_PARQUET} ({WIKI_PARQUET.stat().st_size / 1e6:.1f} MB)", flush=True)
    else:
        print(f"\nAlready cached: {WIKI_PARQUET} ({WIKI_PARQUET.stat().st_size / 1e6:.1f} MB)", flush=True)

    print(f"\nAll OCR & Bangla Wikipedia public assets downloaded in {time.monotonic() - t0:.1f}s!")


if __name__ == "__main__":
    main()
