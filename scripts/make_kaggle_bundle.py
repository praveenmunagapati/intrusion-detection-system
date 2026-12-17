"""Create a lightweight zip bundle of the CloudIDS-Fusion repo for Kaggle Dataset upload.

Usage:
  python -m scripts.make_kaggle_bundle
  python -m scripts.make_kaggle_bundle --include-prepared   # also packs data/prepared/ for offline Kaggle runs
"""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

INCLUDE_DIRS = ("src", "app", "tests", "scripts", "monitoring", "deploy", "docs")
INCLUDE_FILES = (
    "params.yaml",
    "dvc.yaml",
    "pyproject.toml",
    "requirements.txt",
    "requirements-serve.txt",
    "Dockerfile",
    "README.md",
    "data/sample_ids.csv",
)


def build_bundle(out_path: Path, include_prepared: bool = False) -> tuple[int, int]:
    """Package project source and configs into a zip archive for Kaggle."""
    files: list[Path] = []
    for rel in INCLUDE_FILES:
        p = Path(rel)
        if p.is_file():
            files.append(p)

    dirs = list(INCLUDE_DIRS) + (["data/prepared"] if include_prepared else [])
    for d in dirs:
        root = Path(d)
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                files.append(p)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(out_path, "w", compression=ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, arcname=p.as_posix())
    return len(files), out_path.stat().st_size


def main():
    ap = argparse.ArgumentParser(description="Package CloudIDS-Fusion for Kaggle Dataset upload.")
    ap.add_argument("--out", default="build/cloudids_kaggle_bundle.zip", help="Output zip path")
    ap.add_argument(
        "--include-prepared",
        action="store_true",
        help="Include data/prepared/ (~32 MB) so Kaggle can train with Internet OFF",
    )
    args = ap.parse_args()

    out_path = Path(args.out)
    n_files, n_bytes = build_bundle(out_path, include_prepared=args.include_prepared)
    size_mb = n_bytes / (1024 * 1024)
    print(f"wrote {out_path} ({n_files} files, {size_mb:.2f} MB)")
    print("Next: upload this zip as a Private Kaggle Dataset and attach it via '+ Add Input' in Kaggle.")


if __name__ == "__main__":
    main()
