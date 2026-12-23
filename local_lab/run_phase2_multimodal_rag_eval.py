"""
PHASE 2 — Online Multimodal Cultural RAG Retrieval & 5-Fold OOF Fusion Benchmark
================================================================================
Runs on ALL 596 Fold-0 Val rows (and compares strictly against saved 100%-data Qwen3.5-9B:
79.87% Balanced / 79.53% Full / NLL 0.5938):
  1. Encodes 596 Val images with DINOv2-Large & SigLIP-2-SO400M (~25s)
  2. Global Visual Retrieval (FAISS DINOv2 + FAISS SigLIP-2) + Option-Aware Entity Retrieval
  3. Hybrid Candidate Fusion + Confidence Gate (margin, encoder agreement, coverage)
  4. Upgraded Surgical Text+Visual RAG v2 (adds `people`, sculptures, FTS5 Latin scientific
     names, river/entity suffix probes + gated Visual-RAG match hints!)
  5. Evaluates Direct Fusion (Test A + B) with saved 100%-data 9B logits via strict 5-Fold OOF
     AND saves upgraded `rag_v2_val_596.json` + `val_z_visual_rag.npy` for Step 4 (re-scoring 9B)!
"""

import gc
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
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedKFold
from transformers import AutoImageProcessor, AutoModel, AutoProcessor

sys.path.insert(0, r"d:\Ruet\local_lab")
from run_adaptive_multi_expert import (
    DATA_DIR,
    LAB_DIR,
    LETTERS,
    WIKI_DB_PATH,
    SurgicalVisualRAG,
    apply_fusion,
    center_logits_np,
    compute_router_signals,
    eval_metrics,
    fit_fusion_params,
    fit_temp,
    load_jsonl,
    route_mask,
    softmax_np,
)

KB_DIR = LAB_DIR / "multimodal_kb_v2"
MODELS_DIR = LAB_DIR / "models"
DINO_DIR = MODELS_DIR / "dinov2-large"
SIGLIP_DIR = MODELS_DIR / "siglip2-so400m-patch14-384"

VAL_100_PATH = LAB_DIR / "splits" / "split_100pct_val.jsonl"
DIR_9B_100 = LAB_DIR / "adaptive_multi_expert_100pct_9b"
RAG_V1_PATH = LAB_DIR / "cache" / "rag_surgical_100pct.json"
OUT_DIR = LAB_DIR / "rag_v2_eval_9b"

WS_RE = re.compile(r"\s+")
LATIN_PAREN_RE = re.compile(r"\(([A-Za-z][A-Za-z\s.\-]{3,50})\)")
LATIN_ONLY_RE = re.compile(r"^[A-Za-z][A-Za-z\s.\-]{3,60}$")
PUNCT_CLEAN_RE = re.compile(r"[^\w\u0980-\u09FF\s-]+")
RIVER_ENTITY_PROBES = (" নদী", " নদ", " জেলা", " মাছ", " পাখি", " ফুল", " ফল", " গাছ", " ভাস্কর্য")
INDIRECT_Q_RE = re.compile(
    r"কোন জেলা|কোন বিভাগ|কোন উপজেলা|কোন নদীর তীরে|উৎপাদন|বিখ্যাত|স্থপতি|প্রতিষ্ঠাতা|কোন সাল|কোন দেশে|জাতীয় পতাকা|জাতীয় পতাকা|সাইনবোর্ড|লেখা|ব্যানার|বাম|ডান|কয়টি|কয়টি|কতটি"
)
DIRECT_VISUAL_Q_RE = re.compile(
    r"ব্যক্তিটি কে|ইনি কে|সংগীতশিল্পী কে|অভিনেতা|অভিনেত্রী|খেলোয়াড়|খেলোয়াড়|ক্রিকেটার|কবি কে|"
    r"ভাস্কর্যটি|মসজিদটি|মন্দিরটি|প্রাসাদটি|দুর্গটি|স্মৃতিসৌধ|স্থাপনাটি|ভবনটি|সেতুটি|জলপ্রপাত|ঝরনা|"
    r"বাদ্যযন্ত্র|নৌকা|পিঠা|মিষ্টি|শাড়ি|শাড়ি|পোশাক|পাখি|মাছ|ফুল|ফল|গাছ|প্রাণী"
)


def norm_bn(s: str) -> str:
    return WS_RE.sub(" ", unicodedata.normalize("NFC", str(s or ""))).strip()


def canon_bn(s: str) -> str:
    s = norm_bn(s).lower()
    s = (
        s.replace("ী", "ি").replace("ূ", "ু")
         .replace("য়", "য").replace("য়", "য")
         .replace("ড়", "ড").replace("ড়", "ড")
         .replace("ঢ়", "ঢ").replace("ঢ়", "ঢ")
         .replace("ং", "ঙ").replace("ঁ", "")
         .replace("ৎ", "ত").replace("ো", "")
    )
    return PUNCT_CLEAN_RE.sub(" ", s).strip()


def load_rgb_safe(rel_path: str, max_side: int = 512) -> Image.Image:
    with Image.open(DATA_DIR / rel_path) as f:
        img = ImageOps.exif_transpose(f)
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


@torch.inference_mode()
def encode_queries_dino(rows: list[dict], batch_size: int = 32) -> np.ndarray:
    proc = AutoImageProcessor.from_pretrained(str(DINO_DIR), local_files_only=True)
    model = AutoModel.from_pretrained(str(DINO_DIR), local_files_only=True, dtype=torch.bfloat16).to("cuda:0").eval()
    vecs = []
    for i in range(0, len(rows), batch_size):
        imgs = [load_rgb_safe(r["image"], max_side=512) for r in rows[i : i + batch_size]]
        inp = proc(images=imgs, return_tensors="pt")
        inp = {k: v.to("cuda:0", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda:0") for k, v in inp.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(**inp).last_hidden_state[:, 0, :].float()
        vecs.append(F.normalize(v, dim=-1).cpu().numpy())
    del model, proc
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(vecs, axis=0).astype(np.float32)


@torch.inference_mode()
def encode_queries_siglip2(rows: list[dict], option_texts_per_row: list[list[str]], batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Encode query images AND compute direct SigLIP-2 Image-to-Text 5-way cosine similarity for every row."""
    proc = AutoProcessor.from_pretrained(str(SIGLIP_DIR), local_files_only=True)
    model = AutoModel.from_pretrained(str(SIGLIP_DIR), local_files_only=True, dtype=torch.bfloat16).to("cuda:0").eval()

    img_vecs = []
    for i in range(0, len(rows), batch_size):
        imgs = [load_rgb_safe(r["image"], max_side=512) for r in rows[i : i + batch_size]]
        inp = proc(images=imgs, return_tensors="pt")
        inp = {k: v.to("cuda:0", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda:0") for k, v in inp.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feat = model.get_image_features(**inp)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output
            feat = feat.float()
        img_vecs.append(F.normalize(feat, dim=-1).cpu().numpy())
    q_img = np.concatenate(img_vecs, axis=0).astype(np.float32)

    # Encode all unique option texts cleanly in batches
    uniq_texts = sorted({t for sub in option_texts_per_row for t in sub})
    t_to_idx = {t: i for i, t in enumerate(uniq_texts)}
    txt_vecs = []
    for i in range(0, len(uniq_texts), 128):
        chunk = uniq_texts[i : i + 128]
        inp = proc(text=chunk, padding="max_length", truncation=True, max_length=64, return_tensors="pt")
        inp = {k: v.to("cuda:0") for k, v in inp.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feat = model.get_text_features(**inp)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output
            feat = feat.float()
        txt_vecs.append(F.normalize(feat, dim=-1).cpu().numpy())
    all_t = np.concatenate(txt_vecs, axis=0).astype(np.float32)

    # Compute 5-way Image-to-Text cosine similarity (N, 5)
    n = len(rows)
    i2t_scores = np.zeros((n, 5), dtype=np.float32)
    for i in range(n):
        t_idxs = [t_to_idx[t] for t in option_texts_per_row[i]]
        t_mat = all_t[t_idxs]  # (5, D)
        i2t_scores[i] = (t_mat @ q_img[i]).astype(np.float32)

    del model, proc
    gc.collect()
    torch.cuda.empty_cache()
    return q_img, i2t_scores


class MultimodalCulturalRAGv2:
    """Phase-2 Online Dual Visual (FAISS DINOv2+SigLIP2) + Upgraded Bangla Wiki Text RAG Engine."""

    def __init__(self, kb_dir: Path, wiki_db_path: Path, max_chars: int = 920):
        self.max_chars = max_chars
        self.dino_index = faiss.read_index(str(kb_dir / "dino_index.faiss"))
        self.siglip_index = faiss.read_index(str(kb_dir / "siglip_index.faiss"))
        self.dino_emb = np.load(kb_dir / "dino_emb_fp16.npy").astype(np.float32)
        self.siglip_emb = np.load(kb_dir / "siglip_emb_fp16.npy").astype(np.float32)

        self.kb_conn = sqlite3.connect(f"{(kb_dir / 'entity_kb.db').resolve().as_uri()}?mode=ro&immutable=1", uri=True)
        self.wiki_rag = SurgicalVisualRAG(wiki_db_path, max_chars=max_chars)
        # Allow `people` too in upgraded v2!
        self.wiki_rag.ALLOWED_CATEGORIES = {"flora_fauna", "geo_culture", "people"}

        # Load kb_images metadata in RAM (10,576 rows -> ~4 MB)
        self.img_meta: list[dict] = []
        self.ekey_to_img_idxs: dict[str, list[int]] = defaultdict(list)
        self.name_to_ekeys: dict[str, set[str]] = defaultdict(set)
        self.canon_to_ekeys: dict[str, set[str]] = defaultdict(set)

        for row in self.kb_conn.execute(
            "SELECT img_idx, source, entity_key, qid, bn_name, en_name, aliases, desc_bn, desc_en, instance_of "
            "FROM kb_images ORDER BY img_idx"
        ):
            rec = {
                "img_idx": row[0], "source": row[1], "entity_key": row[2], "qid": row[3],
                "bn_name": row[4] or "", "en_name": row[5] or "", "aliases": row[6] or "",
                "desc_bn": row[7] or "", "desc_en": row[8] or "", "instance_of": row[9] or "",
            }
            self.img_meta.append(rec)
            ek = rec["entity_key"]
            self.ekey_to_img_idxs[ek].append(rec["img_idx"])

            names = [rec["bn_name"], rec["en_name"]]
            if rec["aliases"]:
                names.extend([a.strip() for a in rec["aliases"].split("|") if a.strip()])
            for nm in names:
                nl = norm_bn(nm).lower()
                if len(nl) >= 2:
                    self.name_to_ekeys[nl].add(ek)
                    ck = canon_bn(nl)
                    if len(ck) >= 2:
                        self.canon_to_ekeys[ck].add(ek)

        # Also map all kb_entities (even those without photos) for English/Bengali name enrichment!
        self.ekey_info: dict[str, dict] = {}
        for row in self.kb_conn.execute(
            "SELECT entity_key, bn_name, en_name, desc_bn, desc_en, instance_of FROM kb_entities"
        ):
            self.ekey_info[row[0]] = {
                "bn_name": row[1] or "", "en_name": row[2] or "",
                "desc_bn": row[3] or "", "desc_en": row[4] or "", "instance_of": row[5] or "",
            }

    def close(self) -> None:
        self.kb_conn.close()
        self.wiki_rag.close()

    def _option_candidates(self, opt: str) -> list[str]:
        raw = norm_bn(opt).strip(" '\"‘’“”।?!,;:()")
        cands = [raw]
        # Extract parenthetical Latin/English name e.g. "রোজাসি (Rosaceae)" -> ["রোজাসি", "Rosaceae"]
        m_lat = LATIN_PAREN_RE.search(raw)
        if m_lat:
            cands.append(m_lat.group(1).strip())
            before = raw.split("(")[0].strip()
            if len(before) >= 2:
                cands.append(before)
        # Strip trailing noun suffixes ("মাছ", "জেলা", etc.)
        for suf in (" জেলা", " বিভাগ", " উপজেলা", " নদী", " নদ", " মাছ", " পাখি", " ফুল", " ফল", " গাছ", " পিঠা", " মিষ্টি", " ভাস্কর্য", " মসজিদ", " মন্দির"):
            if raw.endswith(suf) and len(raw) - len(suf) >= 2:
                cands.append(raw[: -len(suf)].strip())
        # Add river/entity suffix probes ("তুরাগ" -> "তুরাগ নদ", "তুরাগ নদী")
        if len(raw.split()) <= 2 and not LATIN_ONLY_RE.match(raw):
            for probe in RIVER_ENTITY_PROBES:
                cands.append(raw + probe)
        return cands

    def resolve_option_to_img_idxs(self, opt: str) -> tuple[list[int], dict | None]:
        """Strict exact/canonical entity resolution ONLY (no noisy body-text FTS5!)."""
        raw_s = norm_bn(opt)
        has_lat = bool(LATIN_PAREN_RE.search(raw_s) or LATIN_ONLY_RE.match(raw_s))
        if not self.wiki_rag._is_entity_option(opt) and not has_lat:
            return [], None
        ekeys: list[str] = []
        for c in self._option_candidates(opt):
            cl = c.lower()
            if cl in self.name_to_ekeys:
                ekeys.extend(sorted(self.name_to_ekeys[cl]))
                break
        if not ekeys:
            for c in self._option_candidates(opt):
                ck = canon_bn(c)
                if len(ck) >= 4 and ck in self.canon_to_ekeys:
                    ekeys.extend(sorted(self.canon_to_ekeys[ck]))
                    break

        idxs = []
        seen_idx = set()
        best_info = None
        for ek in ekeys[:3]:
            if best_info is None and ek in self.ekey_info:
                best_info = self.ekey_info[ek]
            for idx in self.ekey_to_img_idxs.get(ek, []):
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    idxs.append(idx)
        return idxs[:8], best_info

    def lookup_wiki_v2(self, opt: str) -> tuple[str, str, str] | None:
        """Upgraded Bangla Wiki lookup: adds suffix probes (নদী/নদ) + FTS5 Latin scientific name lookup!"""
        # 1. Standard exact/canonical lookup
        hit = self.wiki_rag._lookup(opt)
        if hit:
            return hit
        # 2. Suffix probes ("তুরাগ" -> "তুরাগ নদ" / "তুরাগ নদী")
        raw = norm_bn(opt).strip(" '\"‘’“”।?!,;:()")
        if len(raw.split()) <= 2 and not LATIN_ONLY_RE.match(raw):
            for probe in RIVER_ENTITY_PROBES:
                hit = self.wiki_rag._lookup(raw + probe)
                if hit:
                    return hit
        # 3. FTS5 full-text lookup for Latin scientific names (e.g. "Borassus flabellifer" -> "তাল")
        lat_match = LATIN_PAREN_RE.search(raw)
        lat_str = lat_match.group(1).strip() if lat_match else (raw if LATIN_ONLY_RE.match(raw) else "")
        if lat_str and len(lat_str) >= 5:
            toks = [t for t in re.findall(r"[A-Za-z]{3,}", lat_str)][:2]
            if toks:
                fts_q = " AND ".join(f'"{t}"' for t in toks)
                try:
                    row = self.wiki_rag.conn.execute(
                        "SELECT a.title, a.lead, a.visual_facts FROM articles_fts f "
                        "JOIN articles a ON a.doc_id = f.rowid "
                        "WHERE articles_fts MATCH ? LIMIT 1",
                        (fts_q,),
                    ).fetchone()
                    if row:
                        return (row[0], row[1], row[2])
                except Exception:
                    pass
        return None

    def enrich_option_for_siglip_text(self, opt: str) -> str:
        """Build clean bilingual visual phrase for SigLIP-2 Image-to-Text scoring."""
        raw = norm_bn(opt)
        _, info = self.resolve_option_to_img_idxs(raw)
        if info and info.get("en_name"):
            en = info["en_name"]
            desc = info.get("desc_en") or info.get("instance_of") or ""
            return f"A photo of {en} ({raw}), {desc}"[:140]
        hit = self.lookup_wiki_v2(raw)
        if hit:
            return f"{hit[0]}: {hit[1][:90]}"
        return f"A photo of {raw} in Bangladesh"

    def retrieve_row(self, row: dict, q_dino: np.ndarray, q_siglip: np.ndarray) -> dict:
        cat = row.get("category", "general")
        q_bn = row.get("question_bn", "")
        is_direct_visual_q = bool(DIRECT_VISUAL_Q_RE.search(q_bn)) and not bool(INDIRECT_Q_RE.search(q_bn))

        # 1. Global Visual Retrieval (FAISS DINOv2 + SigLIP-2 Top-12)
        d_scores, d_idxs = self.dino_index.search(q_dino[None, :], 12)
        s_scores, s_idxs = self.siglip_index.search(q_siglip[None, :], 12)

        global_dino_med = float(np.median(d_scores[0]))
        global_sig_med = float(np.median(s_scores[0]))

        ent_global = defaultdict(lambda: {"dino": 0.0, "sig": 0.0, "meta": None})
        for sc, idx in zip(d_scores[0], d_idxs[0]):
            if idx < 0:
                continue
            m = self.img_meta[int(idx)]
            ek = m["entity_key"]
            ent_global[ek]["dino"] = max(ent_global[ek]["dino"], float(sc))
            ent_global[ek]["meta"] = m
        for sc, idx in zip(s_scores[0], s_idxs[0]):
            if idx < 0:
                continue
            m = self.img_meta[int(idx)]
            ek = m["entity_key"]
            ent_global[ek]["sig"] = max(ent_global[ek]["sig"], float(sc))
            if ent_global[ek]["meta"] is None:
                ent_global[ek]["meta"] = m

        # 2. Option-Aware Visual Retrieval (STRICTLY gated to Direct Visual-Identity questions!)
        opt_dino = np.full(5, np.nan, dtype=np.float32)
        opt_sig = np.full(5, np.nan, dtype=np.float32)
        opt_infos = []
        covered = 0
        for k, opt in enumerate(row["options_bn"]):
            idxs, info = self.resolve_option_to_img_idxs(opt)
            opt_infos.append(info)
            if is_direct_visual_q and idxs:
                covered += 1
                d_sub = self.dino_emb[idxs] @ q_dino
                s_sub = self.siglip_emb[idxs] @ q_siglip
                opt_dino[k] = float(np.sort(d_sub)[-min(2, len(d_sub)):].mean())
                opt_sig[k] = float(np.sort(s_sub)[-min(2, len(s_sub)):].mean())

        v_logits = np.zeros(5, dtype=np.float32)
        gate_fired = False
        best_vis_hint = ""
        if is_direct_visual_q and covered >= 2:
            d_base = float(np.nanmedian(opt_dino))
            s_base = float(np.nanmedian(opt_sig))
            d_fill = np.where(np.isnan(opt_dino), min(d_base, global_dino_med * 0.85), opt_dino)
            s_fill = np.where(np.isnan(opt_sig), min(s_base, global_sig_med * 0.85), opt_sig)

            d_z = (d_fill - d_fill.mean()) / (d_fill.std() + 1e-4)
            s_z = (s_fill - s_fill.mean()) / (s_fill.std() + 1e-4)
            hybrid = 0.55 * d_z + 0.45 * s_z

            d_top = int(np.argmax(d_fill))
            s_top = int(np.argmax(s_fill))
            agree = (d_top == s_top)
            top2_h = np.sort(hybrid)
            margin_h = float(top2_h[-1] - top2_h[-2])
            top_d_val = float(d_fill[int(np.argmax(hybrid))])
            top_s_val = float(s_fill[int(np.argmax(hybrid))])

            if covered >= 3 or (agree and (top_d_val >= 0.45 or top_s_val >= 0.65) and margin_h >= 0.40):
                conf_scale = (1.0 if agree else 0.5) * (covered / 5.0)
                v_logits = (hybrid * conf_scale).astype(np.float32)
                if agree and (top_d_val >= 0.52 or top_s_val >= 0.72) and margin_h >= 0.50:
                    gate_fired = True
                    winner_k = int(np.argmax(hybrid))
                    best_vis_hint = (
                        f"দৃশ্যমান মিল (Visual KB): '{norm_bn(row['options_bn'][winner_k])}' "
                        f"(DINO={top_d_val:.2f}, SigLIP={top_s_val:.2f})"
                    )

        # Ultra-strict Global Visual Match (only near-exact visual identity on direct visual questions!)
        if is_direct_visual_q and not best_vis_hint and ent_global:
            best_ek, best_g = max(ent_global.items(), key=lambda kv: 0.55 * kv[1]["dino"] + 0.45 * kv[1]["sig"])
            if best_g["dino"] >= 0.72 and best_g["sig"] >= 0.82 and best_g["meta"]:
                m = best_g["meta"]
                nm = m["bn_name"] or m["en_name"]
                ds = m["desc_bn"] or m["desc_en"]
                if nm:
                    best_vis_hint = f"দৃশ্যমান সাদৃশ্যপূর্ণ পরিচিতি (Visual KB): {nm}" + (f" — {ds[:110]}" if ds else "")

        # 3. Upgraded Surgical Cultural Text RAG v2 (flora_fauna + geo_culture + people + Latin FTS5 + river suffixes!)
        rag_v2_text = ""
        if cat in ("flora_fauna", "geo_culture", "people"):
            matched, seen = [], set()
            for k, opt in enumerate(row["options_bn"]):
                raw_o = norm_bn(opt)
                has_lat = bool(LATIN_PAREN_RE.search(raw_o) or LATIN_ONLY_RE.match(raw_o))
                if not self.wiki_rag._is_entity_option(opt) and not has_lat:
                    continue
                hit = self.lookup_wiki_v2(opt)
                if hit and hit[0] not in seen:
                    seen.add(hit[0])
                    matched.append((raw_o, hit[0], hit[1], hit[2]))
                elif opt_infos[k] and opt_infos[k]["desc_bn"]:
                    ek_nm = opt_infos[k]["bn_name"] or raw_o
                    if ek_nm not in seen:
                        seen.add(ek_nm)
                        matched.append((raw_o, ek_nm, opt_infos[k]["desc_bn"], ""))
            if len(matched) >= 2:
                per_budget = max(135, (self.max_chars - 16 * len(matched)) // len(matched))
                lines = []
                for opt_s, t, l, v in matched:
                    hdr = t if t.lower() == opt_s.lower() else f"{opt_s} ({t})"
                    if v and per_budget >= 140:
                        l_lim = int(per_budget * 0.46)
                        v_lim = per_budget - l_lim - 4
                        lines.append(f"- {hdr}: {self.wiki_rag._clip(l, l_lim)} [বৈশিষ্ট্য: {self.wiki_rag._clip(v, v_lim)}]")
                    else:
                        lines.append(f"- {hdr}: {self.wiki_rag._clip(l, per_budget)}")
                rag_v2_text = "\n".join(lines)
                if len(rag_v2_text) > self.max_chars:
                    rag_v2_text = rag_v2_text[:self.max_chars]

        if best_vis_hint:
            rag_v2_text = (best_vis_hint + ("\n" + rag_v2_text if rag_v2_text else ""))[: self.max_chars + 120]

        return {
            "covered": covered,
            "gate_fired": gate_fired,
            "v_logits": v_logits,
            "rag_v2_text": rag_v2_text,
            "vis_hint": best_vis_hint,
        }


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    va_rows = load_jsonl(VAL_100_PATH)
    y = np.array([LETTERS.index(r["answer"]) for r in va_rows], dtype=np.int64)
    rag_v1 = json.loads(RAG_V1_PATH.read_text(encoding="utf-8"))

    print("=" * 78)
    print(f"PHASE 2 — MULTIMODAL CULTURAL RAG v2 EVALUATION ON FOLD-0 VAL (n={len(va_rows)})")
    print("=" * 78, flush=True)

    engine = MultimodalCulturalRAGv2(KB_DIR, WIKI_DB_PATH, max_chars=920)
    opt_texts = [[engine.enrich_option_for_siglip_text(o) for o in r["options_bn"]] for r in va_rows]

    print("[1/3] Encoding 596 Val images with DINOv2-Large + SigLIP-2-SO400M...", flush=True)
    q_dino = encode_queries_dino(va_rows, batch_size=32)
    q_siglip, z_siglip_i2t = encode_queries_siglip2(va_rows, opt_texts, batch_size=32)

    print("[2/3] Running Dual FAISS Visual + Upgraded Surgical Text RAG v2...", flush=True)
    z_vis = np.zeros((len(va_rows), 5), dtype=np.float32)
    rag_v2_map: dict[str, str] = {}
    cov_counts = []
    gate_count = 0
    vis_hint_count = 0
    for i, r in enumerate(va_rows):
        res = engine.retrieve_row(r, q_dino[i], q_siglip[i])
        z_vis[i] = res["v_logits"]
        rag_v2_map[str(r["id"])] = res["rag_v2_text"]
        cov_counts.append(res["covered"])
        gate_count += int(res["gate_fired"])
        vis_hint_count += int(bool(res["vis_hint"]))
    engine.close()

    cov_arr = np.array(cov_counts)
    v_active = np.abs(z_vis).sum(axis=1) > 1e-5
    r1_hits = sum(bool(rag_v1.get(str(r["id"]), "")) for r in va_rows)
    r2_hits = sum(bool(rag_v2_map.get(str(r["id"]), "")) for r in va_rows)
    changed_ids = [str(r["id"]) for r in va_rows if rag_v2_map.get(str(r["id"]), "") != rag_v1.get(str(r["id"]), "")]

    print(f"\n=== PHASE 2 RETRIEVAL DIAGNOSTICS (n={len(va_rows)}) ===")
    print(f"  KB Option Coverage >=2/5 : {(cov_arr >= 2).sum()}/596 ({100*(cov_arr >= 2).mean():.1f}%) | >=3/5: {(cov_arr >= 3).sum()}/596 ({100*(cov_arr >= 3).mean():.1f}%)")
    print(f"  Visual-RAG Active Rows   : {v_active.sum()}/596 ({100*v_active.mean():.1f}%) | High-Conf Gate Fired: {gate_count} | Vis Hints: {vis_hint_count}")
    if v_active.any():
        print(f"  Standalone Visual-RAG Acc (on {v_active.sum()} active rows)  : {(z_vis[v_active].argmax(1) == y[v_active]).mean()*100:.2f}%")
    if (cov_arr >= 3).any():
        m3 = cov_arr >= 3
        print(f"  Standalone Visual-RAG Acc (on {m3.sum()} >=3/5 rows)   : {(z_vis[m3].argmax(1) == y[m3]).mean()*100:.2f}%")
    print(f"  Standalone SigLIP-2 Zero-Shot I2T Acc (all 596): {(z_siglip_i2t.argmax(1) == y).mean()*100:.2f}%")
    print(f"  Text+Visual RAG Coverage : v1={r1_hits}/596 ({100*r1_hits/len(va_rows):.1f}%) -> v2={r2_hits}/596 ({100*r2_hits/len(va_rows):.1f}%) | Changed={len(changed_ids)} rows")

    # Save artifacts for Step 4
    np.save(OUT_DIR / "val_z_visual_rag.npy", z_vis)
    np.save(OUT_DIR / "val_z_siglip_i2t.npy", center_logits_np(z_siglip_i2t * 15.0))
    (OUT_DIR / "rag_v2_val_596.json").write_text(json.dumps(rag_v2_map, ensure_ascii=False, indent=2), encoding="utf-8")

    # [3/3] Strict 5-Fold OOF Direct Fusion Test vs Saved 100%-Data Qwen3.5-9B!
    z0 = np.load(DIR_9B_100 / "val_z0_primary.npy")
    zhr = np.load(DIR_9B_100 / "val_z_highres896.npy")
    zev = np.load(DIR_9B_100 / "val_z_evidence.npy")
    z_i2t = center_logits_np(z_siglip_i2t * 15.0)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_splits = list(skf.split(va_rows, y))

    print("\n=== TEST A & B: STRICT 5-FOLD OOF FUSION WITH SAVED 100%-DATA QWEN3.5-9B (ZERO RETRAINING!) ===")
    configs = [
        ("Baseline 9B Full (HR + EV)",                  [zhr, zev]),
        ("+ Visual-RAG (DINOv2+SigLIP2 FAISS)",         [zhr, zev, z_vis]),
        ("+ SigLIP-2 Zero-Shot I2T",                    [zhr, zev, z_i2t]),
        ("+ Visual-RAG + SigLIP-2 I2T (All 4)",         [zhr, zev, z_vis, z_i2t]),
    ]
    summary = {}
    for name, z_list in configs:
        oof = np.zeros_like(z0)
        for tr_i, va_i in cv_splits:
            ts, ws = fit_fusion_params([z[tr_i] for z in z_list], y[tr_i])
            oof[va_i] = apply_fusion([z[va_i] for z in z_list], ts, ws)
        acc, nll, cats = eval_metrics(oof, va_rows, name)
        t_all, w_all = fit_fusion_params(z_list, y)
        print(f"       weights={[round(x,4) for x in w_all]} | temps={[round(x,3) for x in t_all]}", flush=True)
        summary[name] = {"acc": round(acc * 100, 2), "nll": round(nll, 4), "weights": [round(x, 4) for x in w_all], "cats": {k: round(v * 100, 2) for k, v in cats.items()}}

    # Also test Balanced Router with Visual-RAG + SigLIP2-I2T!
    val_sig = compute_router_signals(z0, va_rows, rag_v2_map)
    rmask = route_mask(val_sig, 0.86, 0.44, 0.60, 0.92)
    for name, z_list in [
        ("Balanced Router Baseline (9B HR + EV)",       [z0, zhr, zev]),
        ("Balanced Router + Visual-RAG + SigLIP2-I2T",  [z0, zhr, zev, z_vis, z_i2t]),
    ]:
        oof = np.zeros_like(z0)
        for tr_i, va_i in cv_splits:
            t0_f = fit_temp(z0[tr_i], y[tr_i])
            tr_r = tr_i[rmask[tr_i]]
            ts, ws = fit_fusion_params([z[tr_r] for z in z_list], y[tr_r])
            va_d, va_r = va_i[~rmask[va_i]], va_i[rmask[va_i]]
            if len(va_d):
                oof[va_d] = np.log(np.clip(softmax_np(z0[va_d] / t0_f), 1e-7, 1.0))
            if len(va_r):
                oof[va_r] = apply_fusion([z[va_r] for z in z_list], ts, ws)
        acc, nll, cats = eval_metrics(oof, va_rows, f"{name} ({100*rmask.mean():.1f}%)")
        summary[name] = {"acc": round(acc * 100, 2), "nll": round(nll, 4), "cats": {k: round(v * 100, 2) for k, v in cats.items()}}

    (OUT_DIR / "phase2_direct_fusion_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPhase 2 completed in {time.monotonic()-t0:.1f}s! Changed RAG rows ready for 9B re-scoring: {len(changed_ids)}/596", flush=True)


if __name__ == "__main__":
    main()
