"""
score.py
Calibrate on TRAIN, apply an explainable rubric to turn features into per-dimension
+ overall scores, then VALIDATE against RecruitView's labels on the held-out TEST split
(Spearman correlation + concordance index), with a Ridge-regression baseline for context.

Run:  python score.py
Outputs: scored.csv (all clips + predicted scores), rubric.json (the rubric definition)
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

LABELS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism",
          "overall_personality", "interview_score", "answer_score", "speaking_skills",
          "confidence_score", "facial_expression", "overall_performance"]
META = {"id", "user_no", "split"} | set(LABELS)

# --- the rubric: how each feature should score ---
# high = more is better, low = less is better, band = mid-range is best
DIRECTION = {
    "speaking_rate_wpm": "band", "filler_ratio": "low", "silence_ratio": "band",
    "f0_std": "high", "f0_range": "high", "rms_mean": "high",
    "type_token_ratio": "high", "word_count": "high", "words_per_sentence": "band",
    "star_components": "high", "sentiment_compound": "high",
    "eye_contact_proxy": "high", "face_detect_ratio": "high",
    "posture_instability": "low", "head_movement": "low",
    "facial_expressivity": "high", "gesture_ratio": "high",
}

# which features feed each scored dimension, and their weights
DIMENSIONS = {
    "speaking_skills":   {"speaking_rate_wpm": 1.0, "filler_ratio": 1.5, "silence_ratio": 1.0,
                          "f0_range": 1.0, "words_per_sentence": 0.5},
    "confidence_score":  {"f0_std": 1.0, "rms_mean": 1.0, "filler_ratio": 1.0,
                          "silence_ratio": 1.0, "eye_contact_proxy": 0.5, "posture_instability": 1.0},
    "facial_expression": {"facial_expressivity": 1.5, "eye_contact_proxy": 0.5,
                          "face_detect_ratio": 0.5, "head_movement": 1.0},
    "answer_score":      {"word_count": 1.0, "type_token_ratio": 1.0, "star_components": 1.5,
                          "words_per_sentence": 0.5, "sentiment_compound": 0.5},
}
OVERALL_DIMS = ["speaking_skills", "confidence_score", "facial_expression", "answer_score"]


def pct_rank(value, sorted_vals):
    return float(np.searchsorted(sorted_vals, value, side="right") / len(sorted_vals))


def subscore(value, direction, sorted_vals):
    p = pct_rank(value, sorted_vals)            # 0..1 percentile within TRAIN
    if direction == "high":
        s = p
    elif direction == "low":
        s = 1 - p
    else:                                        # band: peaks at the median
        s = 1 - 2 * abs(p - 0.5)
    return 100.0 * max(0.0, min(1.0, s))


def main():
    df = pd.read_csv("features.csv")
    feats = [c for c in df.columns if c not in META]
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    # calibrate: sorted TRAIN values per feature (for percentile lookup)
    sorted_train = {c: np.sort(train[c].astype(float).values) for c in feats}

    # rubric dimension scores for every clip
    for dim, weights in DIMENSIONS.items():
        def dim_score(row, w=weights):
            num = den = 0.0
            for feat, wt in w.items():
                if feat in sorted_train:
                    num += wt * subscore(row[feat], DIRECTION[feat], sorted_train[feat])
                    den += wt
            return num / den if den else 0.0
        df[f"pred_{dim}"] = df.apply(dim_score, axis=1)
    df["pred_overall"] = df[[f"pred_{d}" for d in OVERALL_DIMS]].mean(axis=1)

    pred_map = {
        "speaking_skills": "pred_speaking_skills",
        "confidence_score": "pred_confidence_score",
        "facial_expression": "pred_facial_expression",
        "answer_score": "pred_answer_score",
        "interview_score": "pred_overall",
        "overall_performance": "pred_overall",
    }

    test = df[df["split"] == "test"]
    print("=== RUBRIC validation on TEST split (predicted vs RecruitView labels) ===")
    print(f"{'metric':22s}{'Spearman':>10s}{'Concordance':>13s}")
    for label, predcol in pred_map.items():
        rho = spearmanr(test[predcol], test[label])[0]
        tau = kendalltau(test[predcol], test[label])[0]
        cidx = (tau + 1) / 2 if tau == tau else float("nan")   # concordance index
        print(f"{label:22s}{rho:>10.3f}{cidx:>13.3f}")

    print("\n=== BASELINE: Ridge regression (fit on TRAIN features) for comparison ===")
    scaler = StandardScaler().fit(train[feats])
    Xtr, Xte = scaler.transform(train[feats]), scaler.transform(test[feats])
    print(f"{'metric':22s}{'Spearman':>10s}")
    for label in ["speaking_skills", "confidence_score", "facial_expression",
                  "answer_score", "interview_score", "overall_performance"]:
        model = Ridge(alpha=1.0).fit(Xtr, train[label])
        rho = spearmanr(model.predict(Xte), test[label])[0]
        print(f"{label:22s}{rho:>10.3f}")

    df.to_csv("scored.csv", index=False)
    json.dump({"directions": DIRECTION, "dimensions": DIMENSIONS},
              open("rubric.json", "w"), indent=2)
    print("\nWrote scored.csv and rubric.json")


if __name__ == "__main__":
    main()
