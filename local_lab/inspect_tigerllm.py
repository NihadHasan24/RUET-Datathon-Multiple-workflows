"""Inspect md-nishat-008 TigerLLM repositories on Hugging Face (vision support, size, gating)."""

import json
from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
models = list(api.list_models(author="md-nishat-008"))
print(f"Found {len(models)} models under md-nishat-008:")
for m in models:
    print(f"  - {m.id} | gated={getattr(m, 'gated', None)} | downloads={getattr(m, 'downloads', None)}")

targets = [m.id for m in models if "tigerllm" in m.id.lower()]
for repo_id in targets:
    print("\n" + "=" * 64)
    print(f"REPO: {repo_id}")
    info = api.model_info(repo_id, files_metadata=True)
    siblings = info.siblings or []
    names = [s.rfilename for s in siblings]
    st_files = [s for s in siblings if s.rfilename.endswith(".safetensors")]
    total_gb = sum((s.size or 0) for s in st_files) / (1024 ** 3)
    print(f"  gated={info.gated} | safetensors={len(st_files)} ({total_gb:.2f} GB)")
    print(f"  has config.json             : {'config.json' in names}")
    print(f"  has preprocessor_config.json: {'preprocessor_config.json' in names}")
    print(f"  has processor_config.json   : {'processor_config.json' in names}")
    print(f"  has tokenizer.model / .json : {any('tokenizer' in n for n in names)}")
    if "config.json" in names:
        try:
            cfg_p = hf_hub_download(repo_id=repo_id, filename="config.json")
            cfg = json.loads(open(cfg_p, encoding="utf-8").read())
            print(f"  architectures : {cfg.get('architectures')}")
            print(f"  model_type    : {cfg.get('model_type')}")
            print(f"  has vision_cfg: {'vision_config' in cfg}")
            if "text_config" in cfg:
                tc = cfg["text_config"]
                print(f"  text_config   : hidden={tc.get('hidden_size')}, layers={tc.get('num_hidden_layers')}, vocab={tc.get('vocab_size')}")
            else:
                print(f"  hidden={cfg.get('hidden_size')}, layers={cfg.get('num_hidden_layers')}, vocab={cfg.get('vocab_size')}")
        except Exception as e:
            print(f"  [ERR] reading config.json: {e}")
    if "model.safetensors.index.json" in names:
        try:
            idx_p = hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json")
            idx = json.loads(open(idx_p, encoding="utf-8").read())
            wkeys = list(idx.get("weight_map", {}).keys())
            vis_keys = [k for k in wkeys if "vision" in k or "multi_modal" in k]
            print(f"  total weight keys: {len(wkeys)} | vision/projector keys: {len(vis_keys)}")
            if vis_keys:
                print(f"  sample vision keys: {vis_keys[:3]}")
        except Exception as e:
            print(f"  [ERR] reading index: {e}")
