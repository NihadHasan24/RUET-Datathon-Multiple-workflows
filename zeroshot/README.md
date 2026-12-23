# Zero-Shot Model & OCR Benchmark Suite (`RUET CSE Fest 2K27 Datathon`)

Every notebook in this folder evaluates on the **exact same leakage-free Fold-0 validation split (`596` rows, SHA-256 grouped)** used by `kaggle_v5` and `kaggle_v6`, and writes standardized outputs (`metrics.json`, `val_logits.npy`, `predictions.csv`) to `zeroshot/results/<slug>/` (locally) or `/kaggle/working/zeroshot_results/<slug>/` (on Kaggle).

Run **`00_compare_zeroshot_results.ipynb`** anytime to view the ranked leaderboard + pairwise ensemble fusion gains and pick the top-scoring models to fine-tune.

## Notebook Index

| # | Notebook | Model ID | Type | Recommended Hardware |
|---|---|---|---|---|
| 00 | `00_compare_zeroshot_results.ipynb` | *(Leaderboard & Pairwise Fusion)* | Analysis | CPU / Any |
| 01 | `01_gemma4_e4b_it.ipynb` | `google/gemma-4-E4B-it` | VLM (Gemma 4) | Local 8 GB / Kaggle |
| 02 | `02_gemma4_12b_it.ipynb` | `google/gemma-4-12B-it` | VLM (Gemma 4) | Local 8 GB (4-bit) / Kaggle |
| 03 | `03_gemma4_26b_a4b_it.ipynb` | `google/gemma-4-26B-A4B-it` | VLM (Gemma 4 MoE) | Kaggle T4×2 / L4 / A100 |
| 04 | `04_gemma4_31b_it.ipynb` | `google/gemma-4-31B-it` | VLM (Gemma 4 Dense) | Kaggle T4×2 (4-bit) / A100 |
| 05 | `05_gemma3_27b_it.ipynb` | `unsloth/gemma-3-27b-it` | VLM (Gemma 3 Pan-Scan) | Kaggle T4×2 (4-bit) / A100 |
| 06 | `06_internvl3_5_8b.ipynb` | `OpenGVLab/InternVL3_5-8B-HF` | VLM (InternViT) | Local 8 GB (4-bit) / Kaggle |
| 07 | `07_internvl3_5_14b.ipynb` | `OpenGVLab/InternVL3_5-14B-HF` | VLM (InternViT) | Kaggle T4×2 (4-bit) / L4 |
| 08 | `08_aya_vision_8b.ipynb` | `CohereLabs/aya-vision-8b` | VLM (Multilingual) | Local 8 GB (4-bit) / Kaggle* |
| 09 | `09_aya_vision_32b.ipynb` | `CohereLabs/aya-vision-32b` | VLM (Multilingual) | Kaggle T4×2 (4-bit) / A100* |
| 10 | `10_qwen3_vl_8b_instruct.ipynb` | `Qwen/Qwen3-VL-8B-Instruct` | VLM (Qwen3-VL) | Local 8 GB (4-bit) / Kaggle |
| 11 | `11_qwen3_vl_30b_a3b_instruct.ipynb` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | VLM (Qwen3-VL MoE) | Kaggle T4×2 (4-bit) / A100 |
| 12 | `12_qwen3_5_35b_a3b.ipynb` | `Qwen/Qwen3.5-35B-A3B` | VLM (Qwen3.5 MoE) | Kaggle T4×2 (4-bit) / A100 |
| 13 | `13_qwen3_6_35b_a3b.ipynb` | `Qwen/Qwen3.6-35B-A3B` | VLM (Qwen3.6 MoE) | Kaggle T4×2 (4-bit) / A100 |
| 14 | `14_ocr_chandra.ipynb` | `datalab-to/chandra` | OCR Specialist | Local 8 GB (4-bit) / Kaggle |
| 15 | `15_ocr_qwen3_vl_8b_crop.ipynb` | `Qwen/Qwen3-VL-8B-Instruct` | 2-Stage Crop-OCR | Local 8 GB (4-bit) / Kaggle |
| 16 | `16_ocr_paddleocr_vl_1_6_bangla.ipynb` | `hasanmdsadadul/PaddleOCR-VL-1.6-Bangla` | OCR Baseline | Local 8 GB / Kaggle T4 |
| 17 | `17_embed_qwen3_vl_embedding_8b.ipynb` | `Qwen/Qwen3-VL-Embedding-8B` | Multimodal Embedding | Local 8 GB (4-bit) / Kaggle |
| 18 | `18_embed_bge_m3_bangla_rag.ipynb` | `BAAI/bge-m3` | Bangla RAG Retriever | Any GPU / CPU |
| 19 | `19_tigerllm_12b_it.ipynb` | `md-nishat-008/TigerLLM-12B-it` | VLM (Bangla Gemma-3) | Local 8 GB (4-bit) / Kaggle T4×2 |
| 20 | `20_qwen3_5_4b.ipynb` | `Qwen/Qwen3.5-4B` | VLM (Qwen3.5 Dense) | Local 8 GB / Kaggle |
| 21 | `21_qwen3_5_9b.ipynb` | `Qwen/Qwen3.5-9B` | VLM (Qwen3.5 Dense) | Local 8 GB (4-bit) / Kaggle |
| 22 | `22_qwen3_5_27b.ipynb` | `Qwen/Qwen3.5-27B` | VLM (Qwen3.5 Dense) | Kaggle T4×2 (4-bit) / A100 |
| 23 | `23_titullm_3b_text_eval.ipynb` | `hishab/titulm-llama-3.2-3b-v2.0` | Bangla Text LLM (+OCR/RAG opt) | Local 8 GB / Kaggle |
| 24 | `24_banglavlm_smolvlm2_bangla.ipynb` | `SmolVLM2-2.2B` + `smolvlm2-bangla-bayanno-lora` | BanglaVLM (SmolVLM2/Drishti toggle) | Local 8 GB / Kaggle |

*\*Aya Vision may require an `HF_TOKEN` (auto-loaded from `d:\Ruet\.env` or Kaggle Secrets).*

## Quick Tips
- **Fast screening:** Set `CFG["max_samples"] = 100` in Cell 2 for a quick 2–4 min check before running all `596` rows.
- **Crash-safe resume:** All VLM & OCR notebooks auto-checkpoint every 25–50 images.
- **Kaggle workflow:** Attach only the competition dataset (`ruet-cse-fest-2-k-27-datathon`) — every notebook auto-discovers `train.jsonl` and generates the exact Fold-0 split on the fly.
