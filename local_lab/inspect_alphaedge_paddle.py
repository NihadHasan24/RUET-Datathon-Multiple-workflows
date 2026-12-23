"""Inspect alphaedge-ai/Qwen3.5-4B-ben-32768 and hasanmdsadadul/PaddleOCR-VL-1.6-Bangla on Hugging Face."""

import json
from huggingface_hub import HfApi, hf_hub_download

api = HfApi()

for repo_id in [
    "alphaedge-ai/Qwen3.5-4B-ben-32768",
    "hasanmdsadadul/PaddleOCR-VL-1.6-Bangla",
    "PaddlePaddle/PaddleOCR-VL-1.5",
]:
    print("\n" + "=" * 68)
    print(f"REPO: {repo_id}")
    try:
        info = api.model_info(repo_id, files_metadata=True)
        sibs = info.siblings or []
        names = [s.rfilename for s in sibs]
        sts = [s for s in sibs if s.rfilename.endswith(".safetensors")]
        gb = sum((s.size or 0) for s in sts) / (1024 ** 3)
        print(f"  EXISTS! gated={info.gated} | safetensors={len(sts)} ({gb:.2f} GB) | downloads={info.downloads}")
        print(f"  files: {names}")
        if "config.json" in names:
            cfg = json.loads(open(hf_hub_download(repo_id, "config.json"), encoding="utf-8").read())
            print(f"  architectures : {cfg.get('architectures')}")
            print(f"  model_type    : {cfg.get('model_type')}")
            print(f"  has vision_cfg: {'vision_config' in cfg}")
            tc = cfg.get("text_config", cfg)
            print(f"  vocab_size    : {tc.get('vocab_size')} | hidden={tc.get('hidden_size')} | layers={tc.get('num_hidden_layers')}")
        if "adapter_config.json" in names:
            ac = json.loads(open(hf_hub_download(repo_id, "adapter_config.json"), encoding="utf-8").read())
            print(f"  ADAPTER! base={ac.get('base_model_name_or_path')} r={ac.get('r')}")
        if "README.md" in names:
            rm = open(hf_hub_download(repo_id, "README.md"), encoding="utf-8").read()
            print("\n--- README.md (first 1200 chars) ---")
            print(rm[:1200])
    except Exception as e:
        print(f"  [ERR] {e}")
