"""Publish a LoRA adapter with its model card on the Hugging Face Hub.

  python scripts/publish_hf.py --adapter models/lora_mamay --repo KOTAYE/MamayLM-4B-uk-math5-pot-lora --card hf/README.md
"""
import argparse
import os
import shutil
import tempfile

os.environ.setdefault("HF_HOME", "D:/hf_cache")
from huggingface_hub import HfApi  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True)
ap.add_argument("--repo", required=True)
ap.add_argument("--card", required=True)
args = ap.parse_args()

api = HfApi()
api.create_repo(args.repo, exist_ok=True, private=False)
with tempfile.TemporaryDirectory() as d:
    for f in os.listdir(args.adapter):
        if f.endswith((".json", ".safetensors", ".model", ".jinja")):
            shutil.copy(os.path.join(args.adapter, f), d)
    shutil.copy(args.card, os.path.join(d, "README.md"))
    api.upload_folder(folder_path=d, repo_id=args.repo, commit_message="LoRA adapter + model card")
print(f"https://huggingface.co/{args.repo}")
