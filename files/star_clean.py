"""
star_clean.py
Final, leakage-safe length adjustment for STAR. Recomputes the raw (improved-cue) STAR
from transcripts, then removes its monotonic dependence on answer length using ISOTONIC
regression fit on TRAIN only (a straight line couldn't, because the relationship is curved).
Result: a STAR feature genuinely independent of length, carrying STAR's small positive signal.

Run:  python star_clean.py
Then re-run:  python score_calibrated.py
"""
import re
import pandas as pd
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression

STAR_CUES = {
    "situation": [r"for example", r"for instance", r"at my (previous|last|current)",
                  r"in my (role|position)", r"one time", r"there was a", r"the situation",
                  r"we were working", r"a project where", r"i was working (on|with|at)"],
    "task": [r"my responsibility", r"i was responsible", r"the goal was", r"i was tasked",
             r"my job was", r"the objective", r"we needed to", r"the challenge was",
             r"i was asked to", r"i had to (make|decide|deliver|figure|find)"],
    "action": [r"i decided", r"i implemented", r"i created", r"i developed", r"i organi[sz]ed",
               r"i led", r"i coordinated", r"i analy[sz]ed", r"i proposed", r"i built",
               r"i designed", r"i managed", r"i handled", r"i resolved", r"i reached out",
               r"i took the initiative", r"the steps i took", r"my approach was", r"i started by"],
    "result": [r"as a result", r"in the end", r"the outcome", r"we achieved", r"this led to",
               r"resulted in", r"i learned", r"the result was", r"successfully", r"ended up",
               r"\d+\s?%", r"percent", r"increased", r"decreased", r"reduced", r"improved", r"we saved"],
}


def star_components(transcript):
    if not isinstance(transcript, str):
        return 0
    t = re.sub(r"\[\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}\]", "", transcript).lower()
    return sum(1 for cues in STAR_CUES.values() if any(re.search(p, t) for p in cues))


man = pd.read_csv("manifest.csv")
man["id"] = man["id"].astype(str)
man["star_raw"] = man["transcript"].map(star_components)

df = pd.read_csv("features.csv")
df["id"] = df["id"].astype(str)
df = df.merge(man[["id", "star_raw"]], on="id", how="left")
df["star_raw"] = df["star_raw"].fillna(0)

train = df[df["split"] == "train"]
iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
    train["word_count"].values, train["star_raw"].values)
df["star_components"] = df["star_raw"].values - iso.predict(df["word_count"].values)
df = df.drop(columns=["star_raw"])

tr = df[df["split"] == "train"]
print("Clean length-adjusted STAR (TRAIN):")
print(f"  corr with word_count          : {spearmanr(tr['star_components'], tr['word_count'])[0]:+.3f}  (target ~0)")
for lbl in ["answer_score", "interview_score", "overall_performance"]:
    print(f"  corr with {lbl:20s}: {spearmanr(tr['star_components'], tr[lbl])[0]:+.3f}")

df.to_csv("features.csv", index=False)
print("\nPatched features.csv with the clean (isotonic) length-adjusted STAR.")
