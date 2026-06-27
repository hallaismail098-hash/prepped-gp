"""
fix_star.py
Recompute a more discriminative STAR-structure feature from the manifest transcripts,
VERIFY it no longer just tracks answer length, then patch it into features.csv.

The previous detector fired on generic words ("had to", "when i", "the time") that any
rambling answer contains, so it was really measuring verbosity. This version uses specific,
first-person, structure-bearing cues and counts distinct components (0-4, capped).

Run:  python fix_star.py
Then re-run:  python score_calibrated.py
"""
import re
import pandas as pd
from scipy.stats import spearmanr

STAR_CUES = {
    "situation": [r"for example", r"for instance", r"at my (previous|last|current)",
                  r"in my (role|position)", r"one time", r"there was a",
                  r"the situation", r"we were working", r"a project where",
                  r"i was working (on|with|at)"],
    "task": [r"my responsibility", r"i was responsible", r"the goal was",
             r"i was tasked", r"my job was", r"the objective", r"we needed to",
             r"the challenge was", r"i was asked to", r"i had to (make|decide|deliver|figure|find)"],
    "action": [r"i decided", r"i implemented", r"i created", r"i developed",
               r"i organi[sz]ed", r"i led", r"i coordinated", r"i analy[sz]ed",
               r"i proposed", r"i built", r"i designed", r"i managed", r"i handled",
               r"i resolved", r"i reached out", r"i took the initiative",
               r"the steps i took", r"my approach was", r"i started by"],
    "result": [r"as a result", r"in the end", r"the outcome", r"we achieved",
               r"this led to", r"resulted in", r"i learned", r"the result was",
               r"successfully", r"ended up", r"\d+\s?%", r"percent",
               r"increased", r"decreased", r"reduced", r"improved", r"we saved"],
}


def strip_ts(t):
    return re.sub(r"\[\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}\]", "", t)


def star_components(transcript):
    if not isinstance(transcript, str):
        return 0
    t = strip_ts(transcript).lower()
    return sum(1 for cues in STAR_CUES.values() if any(re.search(p, t) for p in cues))


def main():
    man = pd.read_csv("manifest.csv")
    man["id"] = man["id"].astype(str)
    man["star_new"] = man["transcript"].map(star_components)

    feats = pd.read_csv("features.csv")
    feats["id"] = feats["id"].astype(str)
    merged = feats.merge(man[["id", "star_new"]], on="id", how="left")
    merged["star_new"] = merged["star_new"].fillna(0)

    train = merged[merged["split"] == "train"]

    print("New STAR distribution (0-4 components):")
    print(merged["star_new"].value_counts().sort_index().to_string(), "\n")

    print("Verification — TRAIN Spearman correlations (old vs new):")
    for lbl in ["answer_score", "interview_score", "overall_performance"]:
        old = spearmanr(train["star_components"], train[lbl])[0]
        new = spearmanr(train["star_new"], train[lbl])[0]
        print(f"  vs {lbl:20s} old: {old:+.3f}   new: {new:+.3f}")
    old_wc = spearmanr(train["star_components"], train["word_count"])[0]
    new_wc = spearmanr(train["star_new"], train["word_count"])[0]
    print(f"  vs {'word_count':20s} old: {old_wc:+.3f}   new: {new_wc:+.3f}")
    print("\n(Goal: new-vs-answer_score should move toward 0 or positive, and")
    print(" new-vs-word_count should be much weaker than old — i.e. decoupled from length.)")

    merged["star_components"] = merged["star_new"]
    merged = merged.drop(columns=["star_new"])
    merged.to_csv("features.csv", index=False)
    print("\nPatched features.csv with the improved star_components.")


if __name__ == "__main__":
    main()
