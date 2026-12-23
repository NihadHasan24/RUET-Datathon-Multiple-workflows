"""
PHASE 1 — Offline Multimodal Cultural Knowledge Base Construction
=================================================================
Sources:
  1. neulab/CulturalGround (Bangladesh: 5,023 enriched Wikidata entities + 9,844 Wikimedia images)
  2. NafisAhmed/ShilpoBangla (1,200 curated Bangladeshi cultural product images + bn/en alt-text)
  3. Linked to existing 142,629-article Bangla Wikipedia SQLite FTS5 DB (bnwiki_hybrid_fts5.db)

Preprocessing & Safety:
  - Image validation (RGB, >=48px, skip corrupt/SVG)
  - Exact SHA-256 + 64-bit dHash perceptual leakage filter against ALL 6,923 competition train+test images!
  - Internal KB deduplication

Outputs (compact <100 MB offline bundle in d:/Ruet/local_lab/multimodal_kb_v2/):
  - dino_index.faiss   (FAISS IndexFlatIP, DINOv2-Large 1024-d, L2-normalized)
  - siglip_index.faiss (FAISS IndexFlatIP, SigLIP-2-SO400M 1152-d, L2-normalized)
  - dino_emb_fp16.npy  (compact float16 backup for fast option-constrained slicing)
  - siglip_emb_fp16.npy
  - entity_kb.db       (SQLite + FTS5 entity metadata & image-to-entity mapping)
  - kb_stats.json
"""

import gc
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import faiss
import numpy as np
import openpyxl
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel, AutoProcessor

sys.path.insert(0, r"d:\Ruet\local_lab")
from run_adaptive_multi_expert import DATA_DIR, LAB_DIR, load_jsonl

RAW_DIR = LAB_DIR / "rag_v2_raw"
MODELS_DIR = LAB_DIR / "models"
OUT_DIR = LAB_DIR / "multimodal_kb_v2"
DINO_DIR = MODELS_DIR / "dinov2-large"
SIGLIP_DIR = MODELS_DIR / "siglip2-so400m-patch14-384"

WS_RE = re.compile(r"\s+")
QID_PREFIX_RE = re.compile(r"^(Q\d+)_")
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def norm_text(s: str) -> str:
    return WS_RE.sub(" ", unicodedata.normalize("NFC", str(s or ""))).strip()


def compute_dhash64(img: Image.Image) -> int:
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def load_rgb_safe(path: Path, max_side: int = 512) -> Image.Image | None:
    try:
        with Image.open(path) as f:
            img = ImageOps.exif_transpose(f)
            if min(img.size) < 48:
                return None
            if img.mode in ("P", "PA", "LA", "RGBA"):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                img = bg
            elif img.mode != "RGB":
                img = img.convert("RGB")
            else:
                img = img.copy()
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return img
    except Exception:
        return None


def build_competition_leakage_hashes() -> tuple[set[str], np.ndarray]:
    """Compute SHA-256 and 64-bit dHash for ALL 6,923 competition train+test images to guarantee 0 leakage."""
    cache_p = OUT_DIR / "_comp_leakage_hashes.npz"
    sha_p = OUT_DIR / "_comp_leakage_sha.json"
    if cache_p.is_file() and sha_p.is_file():
        shas = set(json.loads(sha_p.read_text(encoding="utf-8")))
        dhashes = np.load(cache_p)["dhashes"]
        print(f"[Leakage Filter] Reused {len(shas):,} competition SHA-256 + {len(dhashes):,} dHashes", flush=True)
        return shas, dhashes

    t0 = time.monotonic()
    rows = load_jsonl(DATA_DIR / "train.jsonl") + load_jsonl(DATA_DIR / "test.jsonl")
    seen_rel = set()
    shas: set[str] = set()
    dhashes: list[int] = []
    for r in rows:
        rel = r["image"]
        if rel in seen_rel:
            continue
        seen_rel.add(rel)
        p = DATA_DIR / rel
        shas.add(hashlib.sha256(p.read_bytes()).hexdigest())
        im = load_rgb_safe(p, max_side=256)
        if im is not None:
            dhashes.append(compute_dhash64(im))
    arr_d = np.array(dhashes, dtype=np.uint64)
    np.savez(cache_p, dhashes=arr_d)
    sha_p.write_text(json.dumps(sorted(shas)), encoding="utf-8")
    print(f"[Leakage Filter] Indexed {len(shas):,} competition images in {time.monotonic()-t0:.1f}s", flush=True)
    return shas, arr_d


def is_near_duplicate_dhash(dh: int, comp_dhashes: np.ndarray, max_hamming: int = 4) -> bool:
    xor = np.bitwise_xor(comp_dhashes, np.uint64(dh))
    # Fast vectorized popcount using uint8 view
    pop = np.unpackbits(xor.view(np.uint8)).reshape(-1, 64).sum(axis=1)
    return bool((pop <= max_hamming).any())


def collect_kb_records(comp_shas: set[str], comp_dhashes: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Collect, validate, deduplicate, and leakage-filter all CulturalGround-BD + ShilpoBangla records."""
    t0 = time.monotonic()
    cg_meta_p = RAW_DIR / "culturalground" / "CulturalGround-Recipes" / "CulturalGround-EnrichedEntities" / "bangladesh_enriched.jsonl"
    cg_img_dir = RAW_DIR / "culturalground" / "images_clean"
    sb_xlsx_p = RAW_DIR / "shilpobangla" / "Image_alt_text.xlsx"
    sb_img_root = RAW_DIR / "shilpobangla" / "images" / "ShilpoBangla"

    # 1. Parse CulturalGround-BD 5,023 Wikidata entities
    qid_meta: dict[str, dict] = {}
    entities_list: list[dict] = []
    for line in cg_meta_p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        qid = str(obj["id"])
        lbls = obj.get("labels", {}).get("languages", {})
        descs = obj.get("descriptions", {}).get("languages", {})
        als = obj.get("aliases", {}).get("languages", {})
        bn_name = norm_text(lbls.get("bn", ""))
        en_name = norm_text(lbls.get("en", "") or obj.get("wikipedia_title", ""))
        bn_desc = norm_text(descs.get("bn", ""))
        en_desc = norm_text(descs.get("en", ""))
        aliases_bn = [norm_text(x) for x in (als.get("bn") or []) if norm_text(x)]
        aliases_en = [norm_text(x) for x in (als.get("en") or []) if norm_text(x)]
        inst = norm_text(obj.get("instance_of", ""))
        rec = {
            "entity_key": f"cg:{qid}",
            "source": "culturalground",
            "qid": qid,
            "bn_name": bn_name,
            "en_name": en_name,
            "aliases_bn": aliases_bn,
            "aliases_en": aliases_en,
            "desc_bn": bn_desc,
            "desc_en": en_desc,
            "instance_of": inst,
        }
        qid_meta[qid] = rec
        entities_list.append(rec)

    # Map CulturalGround images by QID
    cg_files_by_qid: dict[str, list[Path]] = defaultdict(list)
    for fp in sorted(cg_img_dir.glob("*.*")):
        if fp.suffix.lower() not in VALID_EXTS:
            continue
        m = QID_PREFIX_RE.match(fp.name)
        if m and m.group(1) in qid_meta:
            # Skip maps/flags/logos/locator diagrams by filename heuristic
            low = fp.name.lower()
            if any(bad in low for bad in ("locator_map", "_map.", "coat_of_arms", "logo_", "seal_of_", "flag_of_", "signature")):
                continue
            cg_files_by_qid[m.group(1)].append(fp)

    kb_images: list[dict] = []
    seen_kb_sha: set[str] = set()
    stats = defaultdict(int)

    for qid, fps in cg_files_by_qid.items():
        em = qid_meta[qid]
        # Keep up to 4 clean images per entity to avoid over-representation
        kept_for_q = 0
        for fp in fps:
            if kept_for_q >= 4:
                break
            raw_b = fp.read_bytes()
            sha = hashlib.sha256(raw_b).hexdigest()
            if sha in comp_shas:
                stats["dropped_comp_sha"] += 1
                continue
            if sha in seen_kb_sha:
                stats["dropped_internal_dup"] += 1
                continue
            im = load_rgb_safe(fp, max_side=256)
            if im is None:
                stats["dropped_invalid"] += 1
                continue
            dh = compute_dhash64(im)
            if is_near_duplicate_dhash(dh, comp_dhashes, max_hamming=4):
                stats["dropped_comp_dhash"] += 1
                continue
            seen_kb_sha.add(sha)
            kb_images.append({
                "path": str(fp),
                "source": "culturalground",
                "entity_key": em["entity_key"],
                "qid": qid,
                "bn_name": em["bn_name"],
                "en_name": em["en_name"],
                "aliases": em["aliases_bn"] + em["aliases_en"],
                "desc_bn": em["desc_bn"],
                "desc_en": em["desc_en"],
                "instance_of": em["instance_of"],
            })
            kept_for_q += 1
            stats["cg_kept"] += 1

    # 2. Parse ShilpoBangla 1,200 Bangladeshi cultural products
    wb = openpyxl.load_workbook(sb_xlsx_p, read_only=True)
    ws = wb.active
    for idx_r, row in enumerate(ws.iter_rows(values_only=True)):
        if idx_r == 0 or not row or not row[1]:
            continue
        cls_name = norm_text(row[0])
        rel_p = str(row[1]).strip().replace("\\", "/")
        alt_bn = norm_text(row[2])
        alt_en = norm_text(row[3])
        fp = sb_img_root / rel_p
        if not fp.is_file():
            stats["sb_missing"] += 1
            continue
        raw_b = fp.read_bytes()
        sha = hashlib.sha256(raw_b).hexdigest()
        if sha in comp_shas:
            stats["dropped_comp_sha"] += 1
            continue
        if sha in seen_kb_sha:
            stats["dropped_internal_dup"] += 1
            continue
        im = load_rgb_safe(fp, max_side=256)
        if im is None:
            stats["dropped_invalid"] += 1
            continue
        dh = compute_dhash64(im)
        if is_near_duplicate_dhash(dh, comp_dhashes, max_hamming=4):
            stats["dropped_comp_dhash"] += 1
            continue
        seen_kb_sha.add(sha)
        # Extract leading entity phrase from alt_bn (first 1-3 words before হল/হলো/একটি/বাংলাদেশের)
        bn_lead = re.split(r"\s+(?:হল|হলো|হচ্ছে|একটি|বাংলাদেশ|এর|যা)\b", alt_bn)[0].strip(" ।,.")
        en_lead = re.split(r"\s+(?:is|are|was|a|an|the)\b", alt_en, flags=re.I)[0].strip(" ,.")
        ekey = f"sb:{idx_r}"
        ent = {
            "entity_key": ekey,
            "source": "shilpobangla",
            "qid": "",
            "bn_name": bn_lead[:60],
            "en_name": en_lead[:60],
            "aliases_bn": [cls_name],
            "aliases_en": [cls_name],
            "desc_bn": alt_bn,
            "desc_en": alt_en,
            "instance_of": cls_name,
        }
        entities_list.append(ent)
        kb_images.append({
            "path": str(fp),
            "source": "shilpobangla",
            "entity_key": ekey,
            "qid": "",
            "bn_name": ent["bn_name"],
            "en_name": ent["en_name"],
            "aliases": [cls_name],
            "desc_bn": alt_bn,
            "desc_en": alt_en,
            "instance_of": cls_name,
        })
        stats["sb_kept"] += 1
    wb.close()

    print(
        f"[Preprocess] Collected {len(kb_images):,} clean KB images "
        f"(CG={stats['cg_kept']:,}, SB={stats['sb_kept']:,}) in {time.monotonic()-t0:.1f}s | "
        f"dropped: comp_sha={stats['dropped_comp_sha']}, comp_dhash={stats['dropped_comp_dhash']}, "
        f"dup={stats['dropped_internal_dup']}, invalid={stats['dropped_invalid']}",
        flush=True,
    )
    return kb_images, entities_list


@torch.inference_mode()
def encode_dinov2(paths: list[str], batch_size: int = 32) -> np.ndarray:
    t0 = time.monotonic()
    print(f"[Encoder 1/2] Encoding {len(paths):,} images with DINOv2-Large (bf16)...", flush=True)
    proc = AutoImageProcessor.from_pretrained(str(DINO_DIR), local_files_only=True)
    model = AutoModel.from_pretrained(str(DINO_DIR), local_files_only=True, dtype=torch.bfloat16).to("cuda:0").eval()
    vecs = []
    for i in range(0, len(paths), batch_size):
        chunk = paths[i : i + batch_size]
        imgs = [load_rgb_safe(Path(p), max_side=512) or Image.new("RGB", (224, 224)) for p in chunk]
        inp = proc(images=imgs, return_tensors="pt")
        inp = {k: v.to("cuda:0", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda:0") for k, v in inp.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**inp)
            # Concatenate CLS + mean patch token -> even richer fine-grained visual rep, or normalized CLS!
            # Standard DINOv2 retrieval uses CLS token L2-normalized (1024-d)
            cls_v = out.last_hidden_state[:, 0, :].float()
        cls_v = F.normalize(cls_v, dim=-1).cpu().numpy()
        vecs.append(cls_v)
        if (i // batch_size + 1) % 60 == 0 or (i + batch_size) >= len(paths):
            print(f"  [DINOv2] {min(i+batch_size, len(paths)):,}/{len(paths):,} ({time.monotonic()-t0:.1f}s)", flush=True)
    del model, proc
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(vecs, axis=0).astype(np.float32)


@torch.inference_mode()
def encode_siglip2(paths: list[str], batch_size: int = 32) -> np.ndarray:
    t0 = time.monotonic()
    print(f"[Encoder 2/2] Encoding {len(paths):,} images with SigLIP-2-SO400M-384 (bf16)...", flush=True)
    proc = AutoProcessor.from_pretrained(str(SIGLIP_DIR), local_files_only=True)
    model = AutoModel.from_pretrained(str(SIGLIP_DIR), local_files_only=True, dtype=torch.bfloat16).to("cuda:0").eval()
    vecs = []
    for i in range(0, len(paths), batch_size):
        chunk = paths[i : i + batch_size]
        imgs = [load_rgb_safe(Path(p), max_side=512) or Image.new("RGB", (384, 384)) for p in chunk]
        inp = proc(images=imgs, return_tensors="pt")
        inp = {k: v.to("cuda:0", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda:0") for k, v in inp.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feat = model.get_image_features(**inp)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output
            feat = feat.float()
        feat = F.normalize(feat, dim=-1).cpu().numpy()
        vecs.append(feat)
        if (i // batch_size + 1) % 60 == 0 or (i + batch_size) >= len(paths):
            print(f"  [SigLIP2] {min(i+batch_size, len(paths)):,}/{len(paths):,} ({time.monotonic()-t0:.1f}s)", flush=True)
    del model, proc
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(vecs, axis=0).astype(np.float32)


def build_sqlite_kb(kb_images: list[dict], entities_list: list[dict], db_path: Path) -> None:
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode = OFF;")
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute(
        """CREATE TABLE kb_images (
            img_idx INTEGER PRIMARY KEY,
            source TEXT NOT NULL,
            entity_key TEXT NOT NULL,
            qid TEXT,
            bn_name TEXT,
            en_name TEXT,
            aliases TEXT,
            desc_bn TEXT,
            desc_en TEXT,
            instance_of TEXT
        );"""
    )
    conn.execute(
        """CREATE TABLE kb_entities (
            ent_id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_key TEXT UNIQUE NOT NULL,
            source TEXT NOT NULL,
            qid TEXT,
            bn_name TEXT,
            bn_name_norm TEXT,
            en_name TEXT,
            en_name_norm TEXT,
            aliases TEXT,
            desc_bn TEXT,
            desc_en TEXT,
            instance_of TEXT
        );"""
    )
    conn.execute(
        """CREATE VIRTUAL TABLE kb_entities_fts USING fts5(
            bn_name, en_name, aliases, desc_bn, desc_en,
            content='kb_entities', content_rowid='ent_id',
            tokenize='unicode61 remove_diacritics 0'
        );"""
    )
    conn.executemany(
        "INSERT INTO kb_images VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                idx, r["source"], r["entity_key"], r["qid"], r["bn_name"], r["en_name"],
                " | ".join(r["aliases"]), r["desc_bn"], r["desc_en"], r["instance_of"],
            )
            for idx, r in enumerate(kb_images)
        ],
    )
    conn.executemany(
        """INSERT OR IGNORE INTO kb_entities
           (entity_key, source, qid, bn_name, bn_name_norm, en_name, en_name_norm, aliases, desc_bn, desc_en, instance_of)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                e["entity_key"], e["source"], e["qid"], e["bn_name"], e["bn_name"].lower(),
                e["en_name"], e["en_name"].lower(), " | ".join(e["aliases_bn"] + e["aliases_en"]),
                e["desc_bn"], e["desc_en"], e["instance_of"],
            )
            for e in entities_list
        ],
    )
    conn.execute("CREATE INDEX idx_img_ekey ON kb_images(entity_key);")
    conn.execute("CREATE INDEX idx_ent_bn ON kb_entities(bn_name_norm);")
    conn.execute("CREATE INDEX idx_ent_en ON kb_entities(en_name_norm);")
    conn.execute("INSERT INTO kb_entities_fts(kb_entities_fts) VALUES ('rebuild');")
    conn.execute("INSERT INTO kb_entities_fts(kb_entities_fts) VALUES ('optimize');")
    conn.commit()
    conn.execute("VACUUM;")
    conn.close()


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    comp_shas, comp_dhashes = build_competition_leakage_hashes()
    kb_images, entities_list = collect_kb_records(comp_shas, comp_dhashes)

    paths = [r["path"] for r in kb_images]
    dino_emb = encode_dinov2(paths, batch_size=32)
    siglip_emb = encode_siglip2(paths, batch_size=32)

    # Build exact L2-normalized Inner-Product (= Cosine Similarity) FAISS indexes
    idx_dino = faiss.IndexFlatIP(dino_emb.shape[1])
    idx_dino.add(dino_emb)
    faiss.write_index(idx_dino, str(OUT_DIR / "dino_index.faiss"))
    np.save(OUT_DIR / "dino_emb_fp16.npy", dino_emb.astype(np.float16))

    idx_sig = faiss.IndexFlatIP(siglip_emb.shape[1])
    idx_sig.add(siglip_emb)
    faiss.write_index(idx_sig, str(OUT_DIR / "siglip_index.faiss"))
    np.save(OUT_DIR / "siglip_emb_fp16.npy", siglip_emb.astype(np.float16))

    build_sqlite_kb(kb_images, entities_list, OUT_DIR / "entity_kb.db")

    total_mb = sum(f.stat().st_size for f in OUT_DIR.glob("*") if not f.name.startswith("_")) / 1e6
    stats = {
        "n_images": len(kb_images),
        "n_entities": len(entities_list),
        "n_unique_image_entities": len({r["entity_key"] for r in kb_images}),
        "dino_shape": list(dino_emb.shape),
        "siglip_shape": list(siglip_emb.shape),
        "bundle_mb": round(total_mb, 2),
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
    }
    (OUT_DIR / "kb_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n" + "=" * 72)
    print(f"PHASE 1 OFFLINE MULTIMODAL KB COMPLETE -> {OUT_DIR}")
    print(f"  Images={stats['n_images']:,} | Entities={stats['n_entities']:,} ({stats['n_unique_image_entities']:,} with photos)")
    print(f"  DINOv2={stats['dino_shape']} | SigLIP2={stats['siglip_shape']} | Total Bundle={stats['bundle_mb']:.1f} MB | Elapsed={stats['elapsed_min']:.2f}m")
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
