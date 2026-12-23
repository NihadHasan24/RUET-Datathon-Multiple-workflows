# RUET CSE Fest 2K27 Datathon · Bangla Multimodal MCQ

Workflows for answering Bengali multiple-choice questions from an image and question text. Each test prediction is one choice from `A` to `E`. The repository covers zero-shot benchmarking, LoRA fine-tuning, optical character recognition (OCR), retrieval-augmented generation (RAG), test inference, and probability ensembling across Kaggle, Colab, and a local Windows GPU setup.

| Goal | Start here |
| --- | --- |
| View the submitted predictions | [Final_Submission.csv](Final_Submission.csv), with 3,947 unique test IDs |
| Rebuild the final predictions from saved scores | [Final submission notebook](RUET_Final_Submission_Pipeline.ipynb) and [its input artifacts](ruet_final_probs_artifacts/) |
| Compare zero-shot models | [Zero-shot notebook index](zeroshot/README.md) and [leaderboard and fusion analysis](zeroshot/00_compare_zeroshot_results.ipynb) |
| Train or run a model | [Kaggle workflows](#kaggle-training-and-inference), [Colab workflows](#colab-workflows), or [local scripts](#local-windows-gpu-workflows) |
| Browse saved predictions and metrics | [Outputs and experiment records](#outputs-and-experiment-records) |

## Reproduce the final submission

The final notebook calibrates and blends seven prediction streams from Gemma and Qwen models. It combines a linear probability average with a geometric average, using weights by question category. A Gemma-4-31B judge uses Bangla and English Wikipedia evidence to resolve selected low-margin disagreements. The notebook records a public leaderboard score of **0.872847** for the submitted CSV.

1. Put the competition's `sample_submission.csv` and `test.jsonl` in `ruet-cse-fest-2-k-27-datathon/` beside the README. The [saved artifact directory](ruet_final_probs_artifacts/) contains all seven probability inputs and the judge checkpoint.
2. Open the [final submission notebook](RUET_Final_Submission_Pipeline.ipynb) in a Python environment with NumPy and pandas. Set the working directory to the repository root. The cells that rebuild the submission from saved scores run on CPU, starting with the configuration cell.
3. Replace the existing assignments for these three variables in the configuration cell. This selects the published probability inputs and writes to a new CSV.

   ```python
   SEARCH_ROOTS = [
       Path("ruet_final_probs_artifacts"),
       Path("ruet-cse-fest-2-k-27-datathon"),
   ]
   P_QWEN9B_UNIV_NPY = Path("ruet_final_probs_artifacts/test_probs_qwen35_9b_univ.npy")
   OUT_SUBMISSION_PATH = Path("submission_rebuilt.csv")
   ```

4. Run the remaining cells and compare the output with [Final_Submission.csv](Final_Submission.csv) or [reproduced_Final_Submission.csv](reproduced_Final_Submission.csv). Both checked-in files contain the same bytes. The expected CSV has `id,answer` as its header, 3,947 rows in sample-submission order, and SHA-256 `ea5000414ad7d8e40f4c8bb9331a80be73fd888ac3cb0bc834c8754dfcff2655`. For a byte-for-byte comparison across operating systems, use `lineterminator="\r\n"` in the final `to_csv` call.

## Kaggle training and inference

Attach the competition input, then follow each notebook's setup cells for its base models, GPU setting, and evidence files. The paired Qwen workflows pass `inference_manifest.json` and the trained adapters from the training notebook to the inference notebook. The dual-GPU notebook instructions specify `T4 × 2` where required.

| Workflow | Notebooks | Purpose |
| --- | --- | --- |
| Qwen3.5-27B and Qwen3.5-9B | [Train](ruet_01_train_qwen35b_9b.ipynb) · [Offline inference](ruet_02_infer_qwen35b_9b.ipynb) | Train a vision branch and an OCR/Wikipedia evidence branch. The training notebook has `smoke` and full-training modes. |
| Qwen3.8-27B and Qwen3.5-9B | [Train](ruet_01_train_qwen38_27b_9b.ipynb) · [Resume](ruet_01b_resume_qwen38_27b.ipynb) · [Epoch 3 continuation](ruet_01c_epoch3_polish_qwen38_27b.ipynb) · [27B inference](ruet_02_infer_qwen38_27b.ipynb) | Train the updated vision branch alongside the 9B evidence branch. The two continuation notebooks handle a resumed session and an optional extra epoch. The standalone inference notebook exports a submission and 27B probabilities. |
| Kaggle v5 | [Cross-scale multi-expert workflow](kaggle_v5_cross_scale_27b_multi_expert.ipynb) | All-in-one training, evaluation, and fusion experiment across model scales. |
| TigerLLM-12B training | [Four-epoch vision training](kaggle_tigerllm12b_2xt4_ddp_4ep_train.ipynb) · [v6 evidence training](kaggle_v6_tigerllm12b_evidence_ddp_train.ipynb) | Two-GPU training runs for the vision model and the three-epoch evidence specialist. |
| Kaggle v6 | [TigerLLM and Surgical RAG v2](kaggle_v6_tigerllm12b_surgical_rag_v2.ipynb) | Evaluate TigerLLM with upgraded text and visual retrieval, then fuse predictions from multiple branches. |
| Kaggle v7 | [TigerLLM vision and Qwen 9B evidence](kaggle_v7_tiger12b_vision_qwen9b_evidence_train.ipynb) | Train a two-branch hybrid with TigerLLM-12B for vision and Qwen3.5-9B for evidence. |
| Gemma 4 test inference | [Sharded inference on two T4 GPUs](kaggle_2xt4_gemma4_sharded_test_inference.ipynb) | Process test row ranges and export sharded predictions and option scores for merging. |

## Colab workflows

| Notebook | Purpose |
| --- | --- |
| [Qwen3.5-35B-A3B on A100](colab_a100_zeroshot_qwen35_35b_inference.ipynb) | Zero-shot test inference for the A100 configuration. |
| [Qwen3.5-35B-A3B on L4](colab_l4_zeroshot_test_inference.ipynb) | Zero-shot test inference for the L4 configuration. |
| [Fast Qwen3.6-35B or Qwen3.5-27B inference](colab_pro_qwen35_36_fast_test_inference.ipynb) | Configurable zero-shot test runs on A100 or L4. |
| [Qwen3-VL-8B resume and predict](colab_qwen3vl_8b_resume_and_predict.ipynb) | Resume QLoRA training from `checkpoint-1250` and generate test predictions. Supply the checkpoint separately. |
| [Full Bangla MCQ architecture](colab_bangla_mm_mcq_full_architecture.ipynb) | Experiment with a multi-expert architecture, gated retrieval, and distilled QLoRA. |

## Zero-shot benchmarks

The [zero-shot suite](zeroshot/) contains 24 model, OCR, and retrieval notebooks plus a comparison notebook. The [suite's index](zeroshot/README.md) lists each notebook with its model ID and GPU guidance. The full comparison uses a shared 596-row Fold-0 validation split with images grouped by file hash. The OCR notebooks default to the OCR subset of that split.

- **Vision and text models.** Gemma, InternVL, Aya Vision, and Qwen benchmarks, plus TigerLLM, TituLLM, and BanglaVLM.
- **OCR.** [Chandra](zeroshot/14_ocr_chandra.ipynb), [Qwen3-VL crop OCR](zeroshot/15_ocr_qwen3_vl_8b_crop.ipynb), and [PaddleOCR-VL Bangla](zeroshot/16_ocr_paddleocr_vl_1_6_bangla.ipynb).
- **Retrieval.** [Qwen3-VL multimodal embeddings](zeroshot/17_embed_qwen3_vl_embedding_8b.ipynb) and [BGE-M3 Bangla retrieval](zeroshot/18_embed_bge_m3_bangla_rag.ipynb).
- **Comparison.** Run the [comparison notebook](zeroshot/00_compare_zeroshot_results.ipynb) after generating model outputs such as `metrics.json`, `val_logits.npy`, and `predictions.csv`. It ranks runs and evaluates pairwise fusion.

## Local Windows GPU workflows

Many scripts under [local_lab/](local_lab/) point to `D:/Ruet`. Update their data, model, and output paths if you clone elsewhere. For raw data preparation, put `train.jsonl`, `test.jsonl`, `sample_submission.csv`, and the dataset's `images/` directory under `ruet-cse-fest-2-k-27-datathon/`. Install the dependencies needed for the selected script or notebook. For a gated model, supply your `HF_TOKEN` through the workflow's local environment or notebook secrets.

| Stage | Entry points |
| --- | --- |
| Splits and image caches | [20% and 30% splits](local_lab/prepare_splits.py), [50% split and caches](local_lab/prepare_50pct_and_caches.py), [full-data split and caches](local_lab/prepare_100pct_and_caches.py) |
| Download and inspect assets | [Base models](local_lab/download_model.py), [PaddleOCR-VL](local_lab/download_paddleocr_vl.py), [OCR and wiki assets](local_lab/download_ocr_wiki_assets.py), [RAG v2 assets](local_lab/download_rag_v2_assets.py), [CulturalPangea](local_lab/download_culturalpangea_hf.py), [PaddleOCR inspection](local_lab/inspect_alphaedge_paddle.py), [TigerLLM inspection](local_lab/inspect_tigerllm.py) |
| Build OCR and retrieval evidence | [OCR and hybrid RAG](local_lab/build_ocr_and_hybrid_rag.py), [Hybrid PaddleOCR and Surgical RAG](local_lab/build_hybrid_paddle_ocr_and_surgical_rag.py), [Multimodal knowledge base](local_lab/build_multimodal_cultural_kb.py), [Test evidence extraction](local_lab/extract_test_ocr_rag_full.py), [OCR v3](local_lab/upgrade_ocr_v3.py), [Offline RAG v3](local_lab/upgrade_offline_rag_v3.py), [PaddleOCR probe](local_lab/probe_paddleocr_vl.py), [Hybrid OCR probe](local_lab/probe_hybrid_ocr.py) |
| Benchmark and fine-tune | [Quick benchmark](local_lab/quick_bench.py), [Qwen 9B evidence training](local_lab/train_qwen35_9b_10ep_live.py), [BanglaVLM evidence training](local_lab/train_banglavlm_v2_4ep_live.py), [Live training monitor](local_lab/watch_qwen9b_live.ps1) |
| Evaluate retrieval and adaptive fusion | [Adaptive multi-expert run](local_lab/run_adaptive_multi_expert.py), [Fusion validation](local_lab/eval_adaptive_fusion_val.py), [9B fusion validation](local_lab/eval_adaptive_fusion_val_9b.py), [Full-data 9B fusion validation](local_lab/eval_adaptive_fusion_val_9b_100pct.py), [Multimodal RAG evaluation](local_lab/run_phase2_multimodal_rag_eval.py), [9B RAG v2 retest](local_lab/retest_9b_with_rag_v2.py) |
| Compare model variants | [CulturalPangea on the 50% split](local_lab/run_culturalpangea_50pct.py), [Ornith 1.5 9B on the 40% split](local_lab/run_ornith15_9b_40pct.py), [Ornith 1.5 9B full-data hybrid](local_lab/run_ornith15_9b_100pct_hybrid.py) |
| Generate test predictions | [9B balanced](local_lab/predict_test_9b_100pct_balanced.py), [9B epoch 3 adaptive](local_lab/predict_test_9b_ep3_adaptive.py), [Qwen3-VL-8B adaptive RAG](local_lab/predict_test_qwen3vl8b_adaptive_rag.py), [Universal inference notebook](local_lab/universal_test_inference.ipynb), [Universal inference CLI](local_lab/universal_test_inference.py) |

## Merge predictions and review disagreements

[ensemble_and_verify.py](ensemble_and_verify.py) merges shards by test ID, aligns scores to the submission template, calibrates probabilities, and writes an ensemble CSV. Run the following from the repository root after placing the two competition metadata files as described above. This example blends two saved models. The [final submission notebook](RUET_Final_Submission_Pipeline.ipynb) implements the seven-stream submission.

```sh
python -m pip install numpy pandas
python ensemble_and_verify.py --sample-sub ruet-cse-fest-2-k-27-datathon/sample_submission.csv --test-jsonl ruet-cse-fest-2-k-27-datathon/test.jsonl --model "gemma26=1.0:ruet_final_probs_artifacts/probs_gemma4_26b_a4b_FULL.csv" --model "qwen36=1.0:ruet_final_probs_artifacts/probs_qwen36_35b_a3b_shard_0000_3947.csv" --out submission_ensemble_example.csv --out-probs probs_ensemble_example.csv --out-disagree disagreements_example.jsonl
```

Each `--model` argument takes `NAME=WEIGHT:GLOB`. Quote wildcard arguments so Python can collect the shards. The CSV inputs need `id` and `p_A` through `p_E` covering every test ID. When `--test-jsonl` points to the test metadata, the script also exports disagreement and low-margin rows for review.

[fetch_wiki_disagreement_facts.py](fetch_wiki_disagreement_facts.py) enriches the disagreement JSONL with Bangla and English Wikipedia option facts. It uses `requests` and an internet connection. The [disagreement judge notebook](judge_disagreements_1536_cot.ipynb) scores selected rows and saves judge checkpoints.

## Outputs and experiment records

| Location | Contents |
| --- | --- |
| [Final_Submission.csv](Final_Submission.csv) and [reproduced_Final_Submission.csv](reproduced_Final_Submission.csv) | Submitted predictions and the matching reproduction. |
| [Root submission CSVs](./) | Individual Qwen and Gemma runs, 9B adaptive runs, candidate blends and ensembles (`submission_*.csv`), and other saved submission-format files. |
| [submissions_all_models/](submissions_all_models/) | Per-model submissions from local inference, including Ornith, Qwen vision and evidence runs, and a final adapter run. |
| [final_probs/](final_probs/) | Model and ensemble probabilities, sharded Gemma outputs, disagreement JSONL files, Wikipedia lookups, and judge checkpoints. |
| [ruet_final_probs_artifacts/](ruet_final_probs_artifacts/) | Probability files and the judge checkpoint selected by the final submission pipeline. |
| [ruet_q38_27b_resumed_checkpoint/](ruet_q38_27b_resumed_checkpoint/) | Qwen3.8-27B adapter configuration, training and validation records, asset provenance, and the inference manifest. Bring the adapter weights separately for inference. |
| [Local experiment log](local_lab/experiments.csv), [runs/](local_lab/runs/), and [split metadata](local_lab/splits/splits_meta.json) | Run settings, training summaries, adapter configuration, and the recorded 20% and 30% split sizes. |
| [Adaptive experiments](local_lab/), [Qwen3-VL-8B outputs](local_lab/qwen3_vl_8b_4ep_adaptive_rag/), [RAG v2 evaluation](local_lab/rag_v2_eval_9b/), and [universal inference results](local_lab/universal_inference/) | Validation reports, logits, routing diagnostics, test probabilities, and predictions from the local experiments. The `adaptive_multi_expert*` directories distinguish the split, model, or checkpoint used in each adaptive run. |

Raw competition data, model weights, adapter weights, large retrieval indexes, and generated caches are separate inputs for workflows that need them. See the relevant notebook's setup cells and [`.gitignore`](.gitignore) for expected local files.
