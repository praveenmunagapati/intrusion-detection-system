"""Optional: deploy to a Hugging Face Docker Space.

  export HF_TOKEN=hf_...
  python -m deploy.push_to_space --space <hf-username>/cloud-ids-fusion [--dry-run]
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

from deploy.stage import MODEL_NAME, stage

DEST = Path("build/space")
SPACE_README = """---
title: CloudIDS-Fusion
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---
Two-Stage Generative-AI Fusion Intrusion Detection System (Ganesh et al., Scientific Reports, 2026).
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, help="e.g. username/cloud-ids-fusion")
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    stage(DEST, args.alias)
    (DEST / "README.md").write_text(SPACE_README)
    if args.dry_run:
        print(f"staged {DEST}/ (dry run, nothing uploaded)")
        return
    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(
        folder_path=str(DEST),
        repo_id=args.space,
        repo_type="space",
        commit_message=f"deploy {MODEL_NAME}@{args.alias}",
    )
    print(f"pushed. Build logs: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
