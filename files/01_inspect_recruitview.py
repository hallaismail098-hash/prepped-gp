"""
01_inspect_recruitview.py
Maps how RecruitView is actually laid out on YOUR disk so we can write the
feature extractor against the real structure (no guessed paths).

Run from PyCharm:
  Run -> Edit Configurations -> Parameters:  C:\\path\\to\\recruitview
  (or on mac/linux: /path/to/recruitview)
Run from terminal:
  python 01_inspect_recruitview.py /path/to/recruitview

Then copy the printed report back to the chat and I'll generate the extractor
+ manifest + scoring rubric tailored to it.
"""
import sys
import argparse
from pathlib import Path
from collections import Counter

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a"}
LABEL_EXT = {".csv", ".json", ".parquet", ".pkl", ".pickle", ".tsv", ".jsonl"}


def human_tree(root: Path, max_depth: int = 2):
    """Print top folders and how many files of each type live under them."""
    print(f"\nTOP-LEVEL OF: {root}")
    for child in sorted(root.iterdir()):
        if child.is_dir():
            exts = Counter(p.suffix.lower() for p in child.rglob("*") if p.is_file())
            summary = ", ".join(f"{ext or '<none>'}:{n}" for ext, n in exts.most_common(6))
            print(f"  [dir]  {child.name}/   ({summary})")
        else:
            print(f"  [file] {child.name}")


def find_by_ext(root: Path, exts: set) -> list:
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts]


def peek_labels(path: Path):
    """Print shape, columns and a couple of rows for a label file."""
    print(f"\n--- LABEL FILE: {path}")
    try:
        suf = path.suffix.lower()
        if suf in {".csv", ".tsv"}:
            import pandas as pd
            sep = "\t" if suf == ".tsv" else ","
            df = pd.read_csv(path, sep=sep, nrows=5)
            full = pd.read_csv(path, sep=sep, usecols=[0])
            print(f"  rows (approx): {len(full)}   cols: {len(df.columns)}")
            print(f"  columns: {list(df.columns)}")
            print(df.head(3).to_string(max_colwidth=24))
        elif suf == ".parquet":
            import pandas as pd
            df = pd.read_parquet(path)
            print(f"  rows: {len(df)}   cols: {len(df.columns)}")
            print(f"  columns: {list(df.columns)}")
            print(df.head(3).to_string(max_colwidth=24))
        elif suf in {".json", ".jsonl"}:
            import json
            with open(path, "r", encoding="utf-8") as f:
                if suf == ".jsonl":
                    first = json.loads(f.readline())
                    print(f"  jsonl — first record keys: {list(first.keys())}")
                else:
                    data = json.load(f)
                    if isinstance(data, dict):
                        keys = list(data.keys())
                        print(f"  json dict — {len(keys)} top keys, e.g.: {keys[:8]}")
                        sample = data[keys[0]]
                        print(f"  first value type: {type(sample).__name__} -> {str(sample)[:200]}")
                    elif isinstance(data, list):
                        print(f"  json list — {len(data)} records; first: {str(data[0])[:200]}")
        elif suf in {".pkl", ".pickle"}:
            import pickle
            with open(path, "rb") as f:
                obj = pickle.load(f)
            print(f"  pickle type: {type(obj).__name__}")
            if hasattr(obj, "head"):
                print(f"  columns: {list(obj.columns)}")
                print(obj.head(3).to_string(max_colwidth=24))
    except Exception as e:  # noqa: BLE001
        print(f"  (could not parse: {e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", help="Path to the RecruitView dataset root")
    args = ap.parse_args()

    root = Path(args.data_dir).expanduser()
    if not root.exists():
        print(f"Path does not exist: {root}")
        sys.exit(1)

    human_tree(root)

    videos = find_by_ext(root, VIDEO_EXT)
    audios = find_by_ext(root, AUDIO_EXT)
    labels = find_by_ext(root, LABEL_EXT)

    print("\n=== COUNTS ===")
    print(f"  video files: {len(videos)}")
    print(f"  audio files: {len(audios)}")
    print(f"  label files: {len(labels)}")

    if videos:
        print("\n=== SAMPLE VIDEO PATHS (first 5) ===")
        for p in videos[:5]:
            print(f"  {p.relative_to(root)}   ({p.stat().st_size/1e6:.1f} MB)")

    for lp in labels[:6]:
        peek_labels(lp)

    print("\n=== NEXT STEP ===")
    print("Copy everything above into the chat. From the label columns + clip IDs")
    print("I'll generate: feature_extract.py, build_manifest.py, and the rubric.")


if __name__ == "__main__":
    main()
