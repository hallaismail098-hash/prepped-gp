"""
export_model.py
Freeze the trained scorer into a portable scoring_model.json so a single new video can
be scored WITHOUT the training data. Stores, from the TRAIN split:
  - per-feature percentile grid (0..100) -> lets us turn any raw value into a percentile
  - per-dimension learned weights (signed: sign = direction, magnitude = importance)
  - the train distribution of the overall score (to tell a user where they rank)

Run:  python export_model.py
"""
import json
import numpy as np
import pandas as pd

LABELS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism",
          "overall_personality", "interview_score", "answer_score", "speaking_skills",
          "confidence_score", "facial_expression", "overall_performance"]
META = {"id", "user_no", "split"} | set(LABELS)

scored = pd.read_csv("scored_calibrated.csv")
train = scored[scored["split"] == "train"]
rubric = json.load(open("rubric_learned.json"))   # {dim: {feature: signed weight}}

feat_cols = [c for c in scored.columns if c not in META and not c.startswith("pred_")]
grid = list(range(0, 101))

model = {
    "dimensions": rubric,
    "features": {
        f: {"pctiles": [float(x) for x in np.percentile(train[f].astype(float), grid)]}
        for f in feat_cols
    },
    "overall_pctiles": [float(x) for x in np.percentile(train["pred_overall"], grid)],
}

json.dump(model, open("scoring_model.json", "w"))
print(f"Exported scoring_model.json")
print(f"  features: {len(feat_cols)}")
print(f"  dimensions: {list(rubric.keys())}")
