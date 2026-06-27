"""
report.py  (detailed)
Generate a rich, user-facing feedback report for one interview clip.
  - narrative summary
  - per-dimension breakdown that EXPLAINS each score (top helper + top detractor,
    with the clip's actual values and how they compare to other candidates)
  - a plain-language delivery-metrics panel (value vs typical range)
  - prioritized, actionable tips
  - STAR structure as descriptive coaching

Reads scored_calibrated.csv (scores + features), manifest.csv (transcript), and
rubric_learned.json (which features drive each dimension, and their direction/weight).

Run:  python report.py            (first test clip)
      python report.py --id 810   (specific clip)
"""
import re
import json
import argparse
import pandas as pd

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

DIM_LABELS = {
    "speaking_skills": "Speaking skills",
    "confidence_score": "Confidence",
    "facial_expression": "Facial expression & engagement",
    "answer_score": "Answer quality",
}

# plain-language name + value formatter per feature
DESC = {
    "speaking_rate_wpm": ("Speaking pace", lambda v: f"{v:.0f} words/min"),
    "filler_ratio": ("Filler words", lambda v: f"{v*100:.1f}% of words"),
    "filler_count": ("Filler words", lambda v: f"{v:.0f}"),
    "silence_ratio": ("Pause time", lambda v: f"{v*100:.0f}% of answer"),
    "pause_count": ("Number of pauses", lambda v: f"{v:.0f}"),
    "f0_range": ("Pitch variation", lambda v: f"{v:.0f} Hz range"),
    "f0_std": ("Pitch variation", lambda v: f"{v:.0f}"),
    "rms_mean": ("Voice volume", lambda v: f"{v:.3f}"),
    "rms_std": ("Volume variation", lambda v: f"{v:.3f}"),
    "eye_contact_proxy": ("Eye contact", lambda v: f"{v*100:.0f}% facing camera"),
    "face_detect_ratio": ("Face visibility", lambda v: f"{v*100:.0f}% of frames"),
    "posture_instability": ("Posture steadiness", lambda v: f"{v:.4f} sway"),
    "head_movement": ("Head movement", lambda v: f"{v:.4f}"),
    "facial_expressivity": ("Facial expressiveness", lambda v: f"{v:.3f}"),
    "mouth_open_mean": ("Mouth movement", lambda v: f"{v:.3f}"),
    "gesture_ratio": ("Hand gestures", lambda v: f"{v*100:.0f}% of frames"),
    "word_count": ("Answer length", lambda v: f"{v:.0f} words"),
    "words_per_sentence": ("Sentence length", lambda v: f"{v:.0f} words/sentence"),
    "type_token_ratio": ("Vocabulary variety", lambda v: f"{v:.2f}"),
    "avg_word_len": ("Word length", lambda v: f"{v:.1f} letters"),
    "sentiment_compound": ("Tone positivity", lambda v: f"{v:+.2f}"),
}

METRICS_PANEL = ["speaking_rate_wpm", "filler_ratio", "silence_ratio", "pause_count",
                 "f0_range", "eye_contact_proxy", "word_count", "type_token_ratio",
                 "sentiment_compound"]


def band(s):
    if s >= 70:
        return "Strong"
    if s >= 55:
        return "Good"
    if s >= 40:
        return "Fair"
    return "Needs improvement"


def star_presence(transcript):
    t = re.sub(r"\[\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}\]", "", str(transcript)).lower()
    return {c: any(re.search(p, t) for p in cues) for c, cues in STAR_CUES.items()}


def fmt(feature, value):
    if feature in DESC:
        return DESC[feature][1](value)
    return f"{value:.2f}"


def nice(feature):
    return DESC[feature][0] if feature in DESC else feature


def pctile(train, feature, value):
    return float((train[feature] < value).mean())


def drivers(dim, row, train, rubric):
    """Return (helper, detractor) as (feature, goodness_pct), using learned weights."""
    out = []
    for f, rho in rubric.get(dim, {}).items():
        if abs(rho) < 0.05 or f not in train.columns:
            continue
        pc = pctile(train, f, row[f])
        good = pc if rho > 0 else 1 - pc          # percentile of "goodness"
        out.append((f, good))
    if not out:
        return None, None
    out.sort(key=lambda x: x[1])
    return out[-1], out[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default=None)
    args = ap.parse_args()

    scored = pd.read_csv("scored_calibrated.csv")
    scored["id"] = scored["id"].astype(str)
    man = pd.read_csv("manifest.csv")
    man["id"] = man["id"].astype(str)
    rubric = json.load(open("rubric_learned.json"))

    cid = args.id if args.id else scored[scored["split"] == "test"]["id"].iloc[0]
    sel = scored[scored["id"] == cid]
    if sel.empty:
        print(f"No clip with id {cid}")
        return
    row = sel.iloc[0]
    train = scored[scored["split"] == "train"]

    dims = {d: float(row[f"pred_{d}"]) for d in DIM_LABELS}
    overall = float(row["pred_overall"])
    overall_pct = pctile(train, "pred_overall", overall) * 100
    best = max(dims, key=dims.get)
    worst = min(dims, key=dims.get)

    L = []
    L.append(f"# Interview Feedback — clip {cid}\n")

    # summary
    L.append("## Summary")
    L.append(f"Overall this is a **{band(overall).lower()}** performance "
             f"({overall:.0f}/100), ahead of about {overall_pct:.0f}% of practice answers. "
             f"Your strongest area is **{DIM_LABELS[best].lower()}**, and the area with the "
             f"most room to grow is **{DIM_LABELS[worst].lower()}**.\n")

    # overall + per-area
    L.append(f"## Overall score: {band(overall)} ({overall:.0f}/100)\n")
    L.append("## Breakdown by area")
    for d, label in DIM_LABELS.items():
        score = dims[d]
        L.append(f"\n### {label} — {band(score)} ({score:.0f}/100)")
        helper, detractor = drivers(d, row, train, rubric)
        if helper:
            f, g = helper
            L.append(f"- Helped most: **{nice(f)}** ({fmt(f, row[f])}) — "
                     f"ahead of {g*100:.0f}% of candidates here.")
        if detractor and detractor[0] != (helper[0] if helper else None):
            f, g = detractor
            L.append(f"- Held it back: **{nice(f)}** ({fmt(f, row[f])}) — "
                     f"ahead of only {g*100:.0f}% of candidates here.")

    # delivery metrics panel
    L.append("\n## Your delivery metrics")
    for f in METRICS_PANEL:
        if f not in row:
            continue
        p25, p75 = train[f].quantile(0.25), train[f].quantile(0.75)
        L.append(f"- {nice(f)}: **{fmt(f, row[f])}**  (typical: {fmt(f, p25)} – {fmt(f, p75)})")

    # prioritized tips
    def pq(col, q):
        return train[col].quantile(q)

    tips = []
    if row["filler_ratio"] > pq("filler_ratio", 0.75):
        tips.append("Cut down on filler words (um, uh, like) — you're using more than most.")
    if row["speaking_rate_wpm"] < pq("speaking_rate_wpm", 0.15):
        tips.append("Pick up your pace a little — you're speaking quite slowly.")
    elif row["speaking_rate_wpm"] > pq("speaking_rate_wpm", 0.85):
        tips.append("Slow down slightly — you're speaking faster than most.")
    if row["silence_ratio"] > pq("silence_ratio", 0.75):
        tips.append("Trim long pauses to keep your delivery flowing.")
    if row["f0_range"] < pq("f0_range", 0.25):
        tips.append("Vary your tone more — a flat pitch can come across as monotone.")
    if row["eye_contact_proxy"] < pq("eye_contact_proxy", 0.25):
        tips.append("Face the camera more consistently to convey engagement.")
    if row["posture_instability"] > pq("posture_instability", 0.75):
        tips.append("Hold a steadier posture — minimise swaying and fidgeting.")
    if row["type_token_ratio"] < pq("type_token_ratio", 0.25):
        tips.append("Use more varied vocabulary to sound more articulate.")
    if row["word_count"] > pq("word_count", 0.85):
        tips.append("Be more concise — focused answers scored better than long, rambling ones.")
    elif row["word_count"] < pq("word_count", 0.15):
        tips.append("Give fuller answers — very short responses can leave gaps.")
    if not tips:
        tips.append("Nicely balanced across the board — keep practising to stay consistent.")

    L.append("\n## Priority tips")
    for i, t in enumerate(tips, 1):
        L.append(f"{i}. {t}")

    # STAR
    tr = man[man["id"] == cid]["transcript"]
    star = star_presence(tr.iloc[0] if len(tr) else "")
    present = [c.capitalize() for c, v in star.items() if v]
    missing = [c.capitalize() for c, v in star.items() if not v]
    L.append("\n## Answer structure (STAR)")
    if len(present) == 4:
        L.append("Strong structure — all four STAR elements are present "
                 "(Situation, Task, Action, Result).")
    elif present:
        L.append(f"Covered: {', '.join(present)} ({len(present)} of 4). "
                 f"Consider adding: {', '.join(missing)} to make the answer more complete.")
    else:
        L.append("Your answer didn't clearly use STAR structure. Try framing responses "
                 "around Situation, Task, Action, and Result for a more compelling story.")

    report = "\n".join(L)
    out = f"report_{cid}.md"
    with open(out, "w") as fh:
        fh.write(report)
    print(report)
    print(f"\n[saved to {out}]")


if __name__ == "__main__":
    main()