"""
Upgraded Offline Bangla OCR v3 Engine (Local Windows RTX 5060 Ti 8GB-Safe)
==========================================================================
Upgrades over v1 (hybrid_paddle_ocr_test_full.json):
  1. Multi-Pass Scene Text Detection (EasyOCR CRAFT @ 1600px + automatic LAB-CLAHE
     contrast rescue for faint/colored/low-contrast banners & signboards).
  2. Horizontal Line-Group Merging + IoU NMS so multi-word Bangla headlines are NOT
     chopped into broken single-word crops, plus generous vertical padding (+22%, min 8px)
     so Bangla ascenders/descenders (ই-কার, ঈ-কার, উ-কার, রেফ, চন্দ্রবিন্দু) never clip.
  3. Dual-Pass `PaddleOCR-VL-1.6-Bangla` (0.9B VLM, local offline):
       - Upscaled line crops (min height 64px)
       - Automatic Full-Image Banner Pass on OCR-category images (or sparse-box images)
         so large stylized headlines/posters missed by CRAFT are still read accurately!
  4. Repetition/Hallucination Guard + Fuzzy Near-Duplicate Deduplication (difflib >= 0.78)
     eliminating noisy EasyOCR spelling duplicates that previously truncated banner text.
  5. High-Confidence EasyOCR (`conf >= 0.45`) complementary merge + Option-Relevance
     Ordering so text overlapping question/option terms is never truncated (420-char budget).
  6. Crash-safe resumable JSON checkpointing every 100 rows.

Outputs (computed ONCE, reused across EVERY trained session model):
  - d:/Ruet/local_lab/cache/ocr_v3_val596.json
  - d:/Ruet/local_lab/cache/ocr_v3_test_full.json

Usage:
  d:/Ruet/.venv/Scripts/python.exe d:/Ruet/local_lab/upgrade_ocr_v3.py --split val
  d:/Ruet/.venv/Scripts/python.exe d:/Ruet/local_lab/upgrade_ocr_v3.py --split test
  d:/Ruet/.venv/Scripts/python.exe d:/Ruet/local_lab/upgrade_ocr_v3.py --split test --limit 25  # smoke test
"""

import argparse
import difflib
import gc
import json
import os
import re
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import cv2
import easyocr
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor
import transformers.modeling_utils as _tmu

# Prevent Windows WDDM VRAM warmup spike
_tmu.caching_allocator_warmup = lambda *a, **kw: None

DATA_DIR = Path(r"d:\Ruet\ruet-cse-fest-2-k-27-datathon")
LAB_DIR = Path(r"d:\Ruet\local_lab")
SPLITS_DIR = LAB_DIR / "splits"
CACHE_DIR = LAB_DIR / "cache"
EASY_DIR = LAB_DIR / "models" / "easyocr_models"
PADDLE_DIR = LAB_DIR / "models" / "PaddleOCR-VL-1.6-Bangla"

VAL_596_PATH = SPLITS_DIR / "split_100pct_val.jsonl"
TEST_JSONL_PATH = DATA_DIR / "test.jsonl"

WS_RE = re.compile(r"\s+")
SPECIAL_RE = re.compile(r"<\|[^|]+\|>")
BN_CHAR_RE = re.compile(r"[\u0980-\u09FF]")
VALID_TOKEN_RE = re.compile(r"[\w\u0980-\u09FF]")
REPEAT_LOOP_RE = re.compile(r"(.{4,28}?)(?:\s*\1){2,}")
OCR_CAT_RE = re.compile(
    r"লেখা|লিখিত|ব্যানার|সাইনবোর্ড|ফলক|নামফলক|পোস্টার|অক্ষর|শিরোনাম|স্লোগান|"
    r"বিজ্ঞাপন|জার্সি|বইয়ের নাম|বইয়ের নাম|লোগো|বোর্ড|কী লেখা|কি লেখা|লিখেছে|নামটি কী"
)


def norm_bn(text: str) -> str:
    return WS_RE.sub(" ", unicodedata.normalize("NFC", str(text or ""))).strip()


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_ocr_row(row: dict) -> bool:
    if row.get("category") == "ocr":
        return True
    q = str(row.get("question_bn", ""))
    return bool(OCR_CAT_RE.search(q))


def load_rgb(path: Path, max_side: int = 1600) -> Image.Image:
    with Image.open(path) as f:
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


def apply_clahe_rgb(img: Image.Image) -> Image.Image:
    """Enhance local contrast on faded/red-banner/low-light signboards via LAB CLAHE."""
    arr = np.array(img)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
    # Mild unsharp mask to crisp up Bangla matra strokes
    blur = cv2.GaussianBlur(merged, (0, 0), 1.0)
    sharp = cv2.addWeighted(merged, 1.35, blur, -0.35, 0)
    return Image.fromarray(sharp)


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def merge_horizontal_lines_and_nms(
    raw_boxes: list[tuple[int, int, int, int]],
    img_w: int,
    img_h: int,
    max_boxes: int,
) -> list[tuple[int, int, int, int]]:
    """
    1. Filter tiny noise boxes
    2. Merge horizontally-adjacent boxes on the same text line (prevents chopping Bangla words!)
    3. Apply IoU NMS + generous Bangla diacritic padding (+22% Y, +10% X)
    4. Keep top prominent lines sorted in natural top-to-bottom, left-to-right reading order
    """
    cleaned = []
    for x1, x2, y1, y2 in raw_boxes:
        x1, x2 = int(min(x1, x2)), int(max(x1, x2))
        y1, y2 = int(min(y1, y2)), int(max(y1, y2))
        bw, bh = x2 - x1, y2 - y1
        if bw < 14 or bh < 10:
            continue
        cleaned.append([x1, y1, x2, y2])

    if not cleaned:
        return []

    # Sort left-to-right, top-to-bottom for horizontal line merging
    cleaned.sort(key=lambda b: (b[1], b[0]))
    merged: list[list[int]] = []
    for box in cleaned:
        bx1, by1, bx2, by2 = box
        bh = max(1, by2 - by1)
        did_merge = False
        for m in merged:
            mx1, my1, mx2, my2 = m
            mh = max(1, my2 - my1)
            # Check vertical overlap and horizontal proximity
            v_ov = min(by2, my2) - max(by1, my1)
            min_h = min(bh, mh)
            max_h = max(bh, mh)
            h_gap = max(bx1 - mx2, mx1 - bx2)
            # Merge if same line (high vertical overlap, similar font height, small horizontal gap)
            if v_ov >= 0.55 * min_h and (max_h / max(1, min_h)) <= 1.75 and h_gap <= max(24, int(1.35 * max_h)):
                new_w = max(bx2, mx2) - min(bx1, mx1)
                if new_w <= int(img_w * 0.96):
                    m[0] = min(bx1, mx1)
                    m[1] = min(by1, my1)
                    m[2] = max(bx2, mx2)
                    m[3] = max(by2, my2)
                    did_merge = True
                    break
        if not did_merge:
            merged.append(box)

    # Apply generous Bangla padding (keeps matra / kar-chinha / ref / chandrabindu intact!)
    padded = []
    for x1, y1, x2, y2 in merged:
        bw, bh = x2 - x1, y2 - y1
        pad_x = max(6, int(bw * 0.08))
        pad_y = max(8, int(bh * 0.22))
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(img_w, x2 + pad_x)
        cy2 = min(img_h, y2 + pad_y)
        area = (cx2 - cx1) * (cy2 - cy1)
        padded.append((area, (cx1, cy1, cx2, cy2)))

    # NMS by descending area
    padded.sort(key=lambda x: -x[0])
    kept = []
    for area, box in padded:
        if all(box_iou(box, kb) < 0.48 for _, kb in kept):
            kept.append((area, box))
        if len(kept) >= max_boxes:
            break

    # Natural reading order: line bands of ~32px top-to-bottom, then left-to-right
    kept.sort(key=lambda x: (x[1][1] // 32, x[1][0]))
    return [b for _, b in kept]


def clean_ocr_fragment(raw: str) -> str:
    txt = SPECIAL_RE.sub(" ", str(raw or "")).replace("</s>", " ")
    txt = norm_bn(txt)
    if not txt:
        return ""
    # Suppress VLM repetition loops (e.g. "বাংলা বাংলা বাংলা বাংলা")
    txt = REPEAT_LOOP_RE.sub(r"\1", txt).strip()
    # Remove leading/trailing decorative punctuation
    txt = txt.strip(" |-_=~*•·.,;:'\"`")
    if len(txt) < 2 or not VALID_TOKEN_RE.search(txt):
        return ""
    # Reject gibberish that is >70% symbols/digits noise unless it looks like a year/number
    alnum_bn = len(re.findall(r"[A-Za-z0-9\u0980-\u09FF]", txt))
    if alnum_bn / max(1, len(txt.replace(" ", ""))) < 0.45:
        return ""
    return txt


def is_fuzzy_duplicate(cand: str, existing: list[str], thresh: float = 0.78) -> bool:
    cl = cand.lower()
    for ex in existing:
        el = ex.lower()
        if cl == el:
            return True
        if len(cl) >= 4 and (cl in el):
            return True
        if len(el) >= 4 and len(cl) > len(el) and (el in cl):
            # Cand is a strict superset; let caller handle replacement or skip
            return False
        if abs(len(cl) - len(el)) <= max(4, int(0.35 * max(len(cl), len(el)))):
            if difflib.SequenceMatcher(None, cl, el).ratio() >= thresh:
                return True
    return False


def smart_merge_segments(
    paddle_segs: list[str],
    full_img_segs: list[str],
    easy_segs: list[str],
    row: dict,
    max_chars: int = 420,
) -> str:
    """
    Merge PaddleOCR-VL crop readings, PaddleOCR-VL full-image readings, and high-conf EasyOCR
    with fuzzy deduplication and option-relevance priority (so answer-bearing headlines are never truncated).
    """
    ordered: list[str] = []

    def add_seg(raw: str) -> None:
        seg = clean_ocr_fragment(raw)
        if not seg:
            return
        # If new segment is a cleaner superset of an existing shorter fragment, replace it
        sl = seg.lower()
        for idx, ex in enumerate(ordered):
            el = ex.lower()
            if len(el) >= 3 and el in sl and len(seg) <= len(ex) + 45:
                ordered[idx] = seg
                return
        if not is_fuzzy_duplicate(seg, ordered, thresh=0.78):
            ordered.append(seg)

    # Priority 1: PaddleOCR-VL line crops (highest precision on Bangla conjuncts)
    for s in paddle_segs:
        add_seg(s)
    # Priority 2: PaddleOCR-VL full-image banner pass (catches huge stylized headlines missed by CRAFT)
    for s in full_img_segs:
        add_seg(s)
    # Priority 3: High-confidence EasyOCR rescue
    for s in easy_segs:
        add_seg(s)

    if not ordered:
        return ""

    # Soft prioritization: if total length exceeds max_chars, ensure segments sharing tokens with
    # options/question stay at the front while keeping remaining reading order intact.
    joined_all = " | ".join(ordered)
    if len(joined_all) <= max_chars:
        return joined_all

    opt_tokens = set()
    for o in row.get("options_bn", []):
        for tok in re.findall(r"[\w\u0980-\u09FF]{2,}", norm_bn(o).lower()):
            opt_tokens.add(tok)

    def relevance_score(seg: str) -> tuple[int, int]:
        stoks = set(re.findall(r"[\w\u0980-\u09FF]{2,}", seg.lower()))
        overlap = len(stoks & opt_tokens)
        has_bn = 1 if BN_CHAR_RE.search(seg) else 0
        return (overlap, has_bn)

    ranked = sorted(enumerate(ordered), key=lambda kv: (-relevance_score(kv[1])[0], -relevance_score(kv[1])[1], kv[0]))
    chosen = []
    cur_len = 0
    for idx, seg in ranked:
        add_len = len(seg) + (3 if chosen else 0)
        if cur_len + add_len > max_chars and chosen:
            continue
        chosen.append((idx, seg))
        cur_len += add_len

    # Restore reading order among chosen segments
    chosen.sort(key=lambda x: x[0])
    out = " | ".join(seg for _, seg in chosen)
    if len(out) > max_chars:
        out = out[:max_chars].rsplit(" ", 1)[0]
    return out


def run_ocr_v3(
    rows: list[dict],
    out_path: Path,
    max_chars: int = 420,
    save_every: int = 100,
    force_rebuild: bool = False,
) -> dict[str, str]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    part_path = out_path.with_suffix(".partial.json")
    box_cache_path = out_path.with_suffix(".craft_v3.json")

    if out_path.is_file() and not force_rebuild:
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if len(existing) == len(rows):
            nz = sum(1 for v in existing.values() if v)
            print(f"[OCR-v3] Reusing complete cache {out_path} ({nz}/{len(existing)} non-empty)", flush=True)
            return existing

    done_map: dict[str, str] = {}
    if part_path.is_file() and not force_rebuild:
        done_map = json.loads(part_path.read_text(encoding="utf-8"))
        print(f"[OCR-v3] Resuming partial OCR v3 cache: {len(done_map):,}/{len(rows):,} rows already done", flush=True)

    todo_rows = [r for r in rows if str(r["id"]) not in done_map]
    if not todo_rows:
        out_path.write_text(json.dumps(done_map, ensure_ascii=False, indent=2), encoding="utf-8")
        return done_map

    # ------------------------------------------------------------------
    # STAGE 1: Multi-Pass CRAFT Detection + High-Conf EasyOCR Rescue
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    craft_data: dict[str, dict] = {}
    if box_cache_path.is_file() and not force_rebuild:
        craft_data = json.loads(box_cache_path.read_text(encoding="utf-8"))
        print(f"[OCR-v3 Stage 1] Loaded cached CRAFT boxes for {len(craft_data):,} rows", flush=True)

    craft_todo = [r for r in todo_rows if str(r["id"]) not in craft_data]
    if craft_todo:
        print(f"[OCR-v3 Stage 1/2] Running Multi-Pass CRAFT + CLAHE Rescue on {len(craft_todo):,} images...", flush=True)
        reader = easyocr.Reader(
            ["bn", "en"],
            gpu=torch.cuda.is_available(),
            model_storage_directory=str(EASY_DIR),
            user_network_directory=str(EASY_DIR / "user_network"),
            download_enabled=False,
            verbose=False,
        )
        clahe_rescues = 0
        total_boxes = 0
        for idx, row in enumerate(craft_todo, start=1):
            rid = str(row["id"])
            ocr_cat = is_ocr_row(row)
            t_thresh = 0.48 if ocr_cat else 0.60
            l_thresh = 0.30 if ocr_cat else 0.38
            max_b = 12 if ocr_cat else 6
            easy_segs: list[str] = []
            used_clahe = False

            try:
                img = load_rgb(DATA_DIR / row["image"], max_side=1600)
                w, h = img.size
                img_np = np.array(img)
                h_list, _ = reader.detect(img_np, text_threshold=t_thresh, low_text=l_thresh, link_threshold=0.35)
                raw_boxes = list(h_list[0]) if (h_list and len(h_list[0]) > 0) else []
                boxes = merge_horizontal_lines_and_nms(raw_boxes, w, h, max_boxes=max_b)

                # Automatic CLAHE contrast rescue if OCR-category image has sparse boxes
                box_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
                if ocr_cat and (len(boxes) < 2 or (box_area / max(1, w * h)) < 0.015):
                    enh_img = apply_clahe_rgb(img)
                    enh_np = np.array(enh_img)
                    h_list2, _ = reader.detect(enh_np, text_threshold=0.45, low_text=0.28, link_threshold=0.32)
                    raw_boxes2 = list(h_list2[0]) if (h_list2 and len(h_list2[0]) > 0) else []
                    if raw_boxes2:
                        combined = raw_boxes + raw_boxes2
                        boxes2 = merge_horizontal_lines_and_nms(combined, w, h, max_boxes=max_b)
                        if len(boxes2) > len(boxes):
                            boxes = boxes2
                            used_clahe = True
                            clahe_rescues += 1

                # High-confidence EasyOCR complementary recognition ONLY on OCR-category images
                # (keeps non-OCR rows blazing fast & noise-free)
                if ocr_cat:
                    rec_res = reader.readtext(img_np, detail=1, paragraph=False)
                    for _, txt, conf in rec_res:
                        if float(conf) >= 0.45:
                            c = clean_ocr_fragment(txt)
                            if c:
                                easy_segs.append(c)
            except Exception as exc:
                print(f"  [WARN] CRAFT failed on {rid}: {exc}", flush=True)
                boxes = []

            craft_data[rid] = {
                "boxes": boxes,
                "ocr_cat": ocr_cat,
                "used_clahe": used_clahe,
                "easy": easy_segs,
            }
            total_boxes += len(boxes)

            if idx % 200 == 0 or idx == len(craft_todo):
                el = time.monotonic() - t0
                n_with = sum(1 for v in craft_data.values() if v["boxes"])
                print(
                    f"  [CRAFT-v3] {idx:,}/{len(craft_todo):,} ({el:.1f}s) | "
                    f"with_boxes={n_with:,} | total_merged_crops={total_boxes:,} | clahe_rescues={clahe_rescues}",
                    flush=True,
                )
                box_cache_path.write_text(json.dumps(craft_data, ensure_ascii=False), encoding="utf-8")

        del reader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 2: Dual-Pass PaddleOCR-VL-1.6-Bangla (Line Crops + Full-Image Banner Pass)
    # ------------------------------------------------------------------
    t1 = time.monotonic()
    compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\n[OCR-v3 Stage 2/2] Loading PaddleOCR-VL-1.6-Bangla ({compute_dtype}) for {len(todo_rows):,} rows...", flush=True)

    processor = AutoProcessor.from_pretrained(str(PADDLE_DIR), local_files_only=True)
    load_kw = dict(local_files_only=True, dtype=compute_dtype, use_kernels=False)
    try:
        model = AutoModelForImageTextToText.from_pretrained(str(PADDLE_DIR), **load_kw).to(device).eval()
    except TypeError:
        load_kw.pop("use_kernels", None)
        model = AutoModelForImageTextToText.from_pretrained(str(PADDLE_DIR), **load_kw).to(device).eval()

    @torch.inference_mode()
    def paddle_read(pil_img: Image.Image, max_new_tokens: int = 64) -> list[str]:
        messages = [{"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": "OCR:"}]}]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        with torch.autocast(device_type="cuda", dtype=compute_dtype, enabled=torch.cuda.is_available()):
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        raw = processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        # Split multi-line outputs into clean segments
        segs = []
        for ln in raw.replace("\r", "\n").split("\n"):
            c = clean_ocr_fragment(ln)
            if c:
                segs.append(c)
        return segs

    crops_done = 0
    full_passes = 0
    for idx, row in enumerate(todo_rows, start=1):
        rid = str(row["id"])
        meta = craft_data.get(rid, {"boxes": [], "ocr_cat": is_ocr_row(row), "used_clahe": False, "easy": []})
        boxes = meta["boxes"]
        ocr_cat = bool(meta["ocr_cat"])
        used_clahe = bool(meta.get("used_clahe", False))
        easy_segs = list(meta.get("easy", []))

        paddle_segs: list[str] = []
        full_segs: list[str] = []

        if boxes or ocr_cat:
            try:
                img = load_rgb(DATA_DIR / row["image"], max_side=1600)
                read_img = apply_clahe_rgb(img) if used_clahe else img

                for cx1, cy1, cx2, cy2 in boxes:
                    crop = read_img.crop((cx1, cy1, cx2, cy2))
                    # Upscale short crops so Bangla diacritics are crisp
                    if crop.height < 64:
                        scale = 64.0 / max(1, crop.height)
                        new_w = min(1024, max(24, int(crop.width * scale)))
                        crop = crop.resize((new_w, 64), Image.Resampling.BICUBIC)
                    elif max(crop.size) > 896:
                        crop.thumbnail((896, 896), Image.Resampling.LANCZOS)
                    paddle_segs.extend(paddle_read(crop, max_new_tokens=56))
                    crops_done += 1

                # Full-Image Banner Pass: ALWAYS run on OCR-category images so big headlines/banners
                # missed or split by CRAFT are captured cleanly in full reading context!
                if ocr_cat:
                    full_im = img.copy()
                    if max(full_im.size) > 1024:
                        full_im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                    full_segs.extend(paddle_read(full_im, max_new_tokens=96))
                    full_passes += 1
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
            except Exception as exc:
                print(f"  [WARN] PaddleOCR-VL failed on {rid}: {exc}", flush=True)

        done_map[rid] = smart_merge_segments(paddle_segs, full_segs, easy_segs, row=row, max_chars=max_chars)

        if idx % save_every == 0 or idx == len(todo_rows):
            part_path.write_text(json.dumps(done_map, ensure_ascii=False, indent=2), encoding="utf-8")
            el = time.monotonic() - t1
            rate = idx / max(el, 1e-6)
            eta_m = (len(todo_rows) - idx) / max(rate, 1e-6) / 60.0
            nz = sum(1 for v in done_map.values() if v)
            print(
                f"  [PaddleOCR-VL v3] {idx:,}/{len(todo_rows):,} ({100*idx/len(todo_rows):5.1f}%) | "
                f"{rate:.2f} img/s | ETA {eta_m:.1f}m | crops={crops_done:,} | full_ocr={full_passes:,} | "
                f"non_empty={nz:,}/{len(done_map):,}",
                flush=True,
            )

    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Write final ordered map aligned to input rows
    final_map = {str(r["id"]): done_map.get(str(r["id"]), "") for r in rows}
    out_path.write_text(json.dumps(final_map, ensure_ascii=False, indent=2), encoding="utf-8")
    part_path.unlink(missing_ok=True)
    nz = sum(1 for v in final_map.values() if v)
    print(
        f"[OCR-v3] DONE -> {out_path} | non-empty={nz:,}/{len(final_map):,} ({100*nz/len(final_map):.1f}%) | "
        f"total={(time.monotonic()-t0)/60.0:.1f} min",
        flush=True,
    )
    return final_map


def main() -> None:
    ap = argparse.ArgumentParser(description="Upgraded Offline Bangla OCR v3 (CRAFT+CLAHE -> PaddleOCR-VL-1.6-Bangla)")
    ap.add_argument("--split", choices=["val", "test", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0, help="Optional row limit for quick smoke testing (0 = all rows)")
    ap.add_argument("--max-chars", type=int, default=420)
    ap.add_argument("--force", action="store_true", help="Force rebuild even if cache exists")
    args = ap.parse_args()

    splits = ["val", "test"] if args.split == "both" else [args.split]
    for sp in splits:
        if sp == "val":
            rows = load_jsonl(VAL_596_PATH)
            out_p = CACHE_DIR / ("ocr_v3_val596_smoke.json" if args.limit else "ocr_v3_val596.json")
        else:
            rows = load_jsonl(TEST_JSONL_PATH)
            out_p = CACHE_DIR / ("ocr_v3_test_smoke.json" if args.limit else "ocr_v3_test_full.json")
        if args.limit and args.limit > 0:
            rows = rows[: args.limit]
        print("=" * 80)
        print(f"UPGRADED OFFLINE BANGLA OCR v3 — SPLIT={sp.upper()} (n={len(rows):,})")
        print("=" * 80, flush=True)
        run_ocr_v3(rows, out_p, max_chars=args.max_chars, force_rebuild=args.force)


if __name__ == "__main__":
    main()
