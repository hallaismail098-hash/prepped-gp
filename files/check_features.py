"""check_features.py — sanity-check features.csv before calibration."""
import pandas as pd

LABELS = ["openness", "conscientiousness", "extraversion", "agreeableness",
          "neuroticism", "overall_personality", "interview_score", "answer_score",
          "speaking_skills", "confidence_score", "facial_expression", "overall_performance"]
META = {"id", "user_no", "split"} | set(LABELS)

df = pd.read_csv("features.csv")
feat_cols = [c for c in df.columns if c not in META]

print(f"Rows (clips): {len(df)}   Columns: {df.shape[1]}   Features: {len(feat_cols)}")
print(f"(expected ~2011 clips; difference = clips that failed extraction)\n")

print("Clips per split:")
print(df["split"].value_counts().to_string(), "\n")

# dead columns (all zero) — usually a broken extractor
dead = [c for c in feat_cols if (df[c] == 0).all()]
print("All-zero feature columns (BAD if any):", dead if dead else "none ✓", "\n")

# NaNs
nan_counts = df[feat_cols].isna().sum()
nan_counts = nan_counts[nan_counts > 0]
print("Feature columns with NaNs:", "\n" + nan_counts.to_string() if len(nan_counts) else "none ✓", "\n")

# partial-feature clips
no_video = int((df["frames_analyzed"] == 0).sum()) if "frames_analyzed" in df else "?"
no_text = int((df["word_count"] == 0).sum()) if "word_count" in df else "?"
print(f"Clips with no video frames analyzed: {no_video}")
print(f"Clips with empty transcript (word_count=0): {no_text}\n")

# eyeball key feature ranges
key = [c for c in ["word_count", "speaking_rate_wpm", "filler_ratio", "sentiment_compound",
                   "f0_mean", "silence_ratio", "eye_contact_proxy", "face_detect_ratio",
                   "posture_instability", "gesture_ratio", "frames_analyzed"] if c in df]
print("Key feature ranges:")
print(df[key].describe().loc[["min", "mean", "max"]].T.to_string())

# confirm labels present and populated
print("\nLabel columns present:", [c for c in LABELS if c in df.columns])
print("Label NaNs:", int(df[[c for c in LABELS if c in df.columns]].isna().sum().sum()))
