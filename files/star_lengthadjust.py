"""
star_lengthadjust.py
The raw STAR count is confounded with answer length (cues appear in longer answers,
and longer answers score worse here), so STAR inherits a borrowed negative correlation.
This (1) measures STAR's signal AFTER controlling for length (partial correlation), and
(2) builds a length-adjusted STAR by removing the part predictable from word_count
(fit on TRAIN only), then patches features.csv.

Run:  python star_lengthadjust.py
Then re-run:  python score_calibrated.py
"""
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression

df = pd.read_csv("features.csv")
train = df[df["split"] == "train"]


def partial_spearman(a, b, control):
    """corr(a, b | control), on ranks."""
    ra, rb, rc = a.rank(), b.rank(), control.rank()
    X = rc.values.reshape(-1, 1)
    res_a = ra - LinearRegression().fit(X, ra).predict(X)
    res_b = rb - LinearRegression().fit(X, rb).predict(X)
    return spearmanr(res_a, res_b)[0]


print("Does STAR carry signal once answer length is controlled for? (TRAIN)")
for lbl in ["answer_score", "interview_score", "overall_performance"]:
    raw = spearmanr(train["star_components"], train[lbl])[0]
    adj = partial_spearman(train["star_components"], train[lbl], train["word_count"])
    print(f"  {lbl:20s} raw: {raw:+.3f}    length-controlled: {adj:+.3f}")

# build length-adjusted STAR (regress out word_count, fit on TRAIN, apply to all)
reg = LinearRegression().fit(train[["word_count"]], train["star_components"])
df["star_adj"] = df["star_components"] - reg.predict(df[["word_count"]])

check = spearmanr(train["star_adj"] if "star_adj" in train else
                  (train["star_components"] - reg.predict(train[["word_count"]])),
                  train["word_count"])[0]
print(f"\ncorr(length-adjusted STAR, word_count) on train: {check:+.3f}  (should be ~0)")

df["star_components"] = df["star_adj"]
df = df.drop(columns=["star_adj"])
df.to_csv("features.csv", index=False)
print("Patched features.csv: star_components is now the length-adjusted version.")
