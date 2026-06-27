"""build_manifest.py — link RecruitView metadata to videos + participant split."""
import sys
import json
import random
import argparse
from pathlib import Path

import pandas as pd

LABEL_COLS = [
    "openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism",
    "overall_personality",
    "interview_score", "answer_score", "speaking_skills",
    "confidence_score", "facial_expression", "overall_performance",
]


def load_metadata(meta_path: Path) -> pd.DataFrame:
    rows = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def grouped_split(df, group_col="user_no", ratios=(0.70, 0.15, 0.15), seed=42):
    groups = sorted(str(g) for g in df[group_col].dropna().unique())
    rng = random.Random(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    train_g = set(groups[:n_train])
    val_g = set(groups[n_train:n_train + n_val])

    def assign(g):
        g = str(g)
        if g in train_g:
            return "train"
        if g in val_g:
            return "val"
        return "test"

    return df[group_col].map(assign)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    args = ap.parse_args()

    root = Path(args.data_dir).expanduser()
    meta_path = root / "metadata.jsonl"
    videos_dir = root / "videos"

    if not meta_path.exists():
        print(f"metadata.jsonl not found at {meta_path}")
        sys.exit(1)

    df = load_metadata(meta_path)
    print(f"Loaded {len(df)} metadata rows")
    print(f"Unique participants (user_no): {df['user_no'].nunique()}")

    def resolve(fn):
        p = videos_dir / Path(str(fn)).name
        return str(p) if p.exists() else ""

    df["video_path"] = df["file_name"].map(resolve)
    missing = int((df["video_path"] == "").sum())
    print(f"WARNING: {missing} rows have no matching video file" if missing
          else "All rows linked to a video file.")

    df["split"] = grouped_split(df)
    print("\nClips per split:")
    print(df["split"].value_counts().to_string())
    print("\nParticipants per split:")
    print(df.groupby("split")["user_no"].nunique().to_string())

    keep = (["id", "file_name", "video_path", "user_no", "question_id", "question",
             "duration", "video_quality", "transcript", "split"] + LABEL_COLS)
    keep = [c for c in keep if c in df.columns]
    out = df[keep]

    out.to_csv("manifest.csv", index=False)
    print(f"\nWrote manifest.csv  ({len(out)} rows, {len(keep)} cols)")
    try:
        out.to_parquet("manifest.parquet", index=False)
        print("Wrote manifest.parquet")
    except Exception:
        print("(skipped parquet - pyarrow not installed; csv is enough)")

    present = [c for c in LABEL_COLS if c in out.columns]
    print("\nLabel ranges (sanity check):")
    print(out[present].describe().loc[["min", "mean", "max"]].T.to_string())


if __name__ == "__main__":
    main()