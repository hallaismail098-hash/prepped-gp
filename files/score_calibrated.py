"""
score_calibrated.py
Explainable rubric whose feature DIRECTIONS and WEIGHTS are learned from train-split
correlations (not hand-guessed). Each feature still scores via a transparent percentile,
and each weight is simply how strongly that feature correlates with the outcome on TRAIN.
Validates on the held-out TEST split, with the same Ridge baseline for comparison.

Run:  python score_calibrated.py
Outputs: scored_calibrated.csv, rubric_learned.json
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

# domain feature groups per dimension; directions/weights are LEARNED from data
DIM_FEATURES = {
    "speaking_skills":   ["speaking_rate_wpm", "filler_ratio", "silence_ratio",
                          "f0_range", "f0_std", "words_per_sentence", "pause_count"],
    "confidence_score":  ["f0_std", "rms_mean", "rms_std", "filler_ratio", "silence_ratio",
                          "eye_contact_proxy", "posture_instability", "head_movement"],
    "facial_expression": ["facial_expressivity", "eye_contact_proxy", "face_detect_ratio",
                          "head_movement", "mouth_open_mean"],
    "answer_score":      ["word_count", "type_token_ratio", "words_per_sentence",
                          "sentiment_compound", "avg_word_len"],
}
OVERALL_DIMS = ["speaking_skills", "confidence_score", "facial_expression", "answer_score"]


def pct(value, sorted_vals):
    return float(np.searchsorted(sorted_vals, value, side="right") / len(sorted_vals))


def main():
    df = pd.read_csv("features.csv")
    feats_all = [c for c in df.columns if c not in META]
    train = df[df["split"] == "train"]
    sorted_train = {c: np.sort(train[c].astype(float).values) for c in feats_all}

    # learn direction (sign) and weight (|corr|) for each feature, per dimension, on TRAIN
    learned, rubric_doc = {}, {}
    for dim, flist in DIM_FEATURES.items():
        learned[dim], rubric_doc[dim] = {}, {}
        for f in flist:
            rho = spearmanr(train[f], train[dim])[0]
            if rho != rho:          # skip constant/NaN
                continue
            learned[dim][f] = (1 if rho >= 0 else -1, abs(rho))
            rubric_doc[dim][f] = round(float(rho), 3)

    def dim_score(row, dim):
        num = den = 0.0
        for f, (sign, w) in learned[dim].items():
            p = pct(row[f], sorted_train[f])
            s = p if sign > 0 else 1 - p
            num += w * 100.0 * s
            den += w
        return num / den if den else 0.0

    for dim in DIM_FEATURES:
        df[f"pred_{dim}"] = df.apply(lambda r, d=dim: dim_score(r, d), axis=1)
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
    print("=== CALIBRATED rubric validation on TEST (predicted vs RecruitView labels) ===")
    print(f"{'metric':22s}{'Spearman':>10s}{'Concordance':>13s}")
    for label, predcol in pred_map.items():
        rho = spearmanr(test[predcol], test[label])[0]
        tau = kendalltau(test[predcol], test[label])[0]
        cidx = (tau + 1) / 2 if tau == tau else float("nan")
        print(f"{label:22s}{rho:>10.3f}{cidx:>13.3f}")

    print("\n=== BASELINE: Ridge regression (fit on TRAIN features) ===")
    scaler = StandardScaler().fit(train[feats_all])
    Xtr, Xte = scaler.transform(train[feats_all]), scaler.transform(test[feats_all])
    print(f"{'metric':22s}{'Spearman':>10s}")
    for label in ["speaking_skills", "confidence_score", "facial_expression",
                  "answer_score", "interview_score", "overall_performance"]:
        rho = spearmanr(Ridge(alpha=1.0).fit(Xtr, train[label]).predict(Xte), test[label])[0]
        print(f"{label:22s}{rho:>10.3f}")

    df.to_csv("scored_calibrated.csv", index=False)
    json.dump(rubric_doc, open("rubric_learned.json", "w"), indent=2)
    print("\nWrote scored_calibrated.csv and rubric_learned.json")
    print("(rubric_learned.json shows each feature's train correlation = its direction + weight)")


if __name__ == "__main__":
    main()
