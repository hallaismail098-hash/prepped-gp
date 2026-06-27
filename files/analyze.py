"""
analyze.py
Run the full Prepped pipeline on ONE video (a real recording or a dataset clip):
  extract features (Whisper transcribes if no transcript) -> score with scoring_model.json
  -> detailed feedback report.

This is the reusable core for the FastAPI backend: extract_features(), score(), make_report().

Run:  python analyze.py path/to/video.mp4
      python analyze.py path/to/video.mp4 --transcript "known transcript"   (skip Whisper)

First run downloads the Whisper "base" model (~140 MB), then it's cached.
"""
import os
os.environ["GLOG_minloglevel"] = "3"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # avoid macOS OpenMP double-init abort (torch + mediapipe)
os.environ["OMP_NUM_THREADS"] = "1"

import re
import json
import argparse
import subprocess
import tempfile

import numpy as np
import librosa
import parselmouth
import cv2
import mediapipe as mp
import imageio_ffmpeg
from faster_whisper import WhisperModel
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
VADER = SentimentIntensityAnalyzer()

FILLERS = ["um", "uh", "er", "ah", "like", "basically", "actually", "literally",
           "you know", "i mean", "sort of", "kind of", "well", "right"]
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
    "speaking_skills": "Speaking skills", "confidence_score": "Confidence",
    "facial_expression": "Facial expression & engagement", "answer_score": "Answer quality",
}
DESC = {
    "speaking_rate_wpm": ("Speaking pace", lambda v: f"{v:.0f} words/min"),
    "filler_ratio": ("Filler words", lambda v: f"{v*100:.1f}% of words"),
    "silence_ratio": ("Pause time", lambda v: f"{v*100:.0f}% of answer"),
    "pause_count": ("Number of pauses", lambda v: f"{v:.0f}"),
    "f0_range": ("Pitch variation", lambda v: f"{v:.0f} Hz range"),
    "f0_std": ("Pitch variation", lambda v: f"{v:.0f}"),
    "rms_mean": ("Voice volume", lambda v: f"{v:.3f}"),
    "rms_std": ("Voice volume steadiness", lambda v: f"{v:.3f}"),
    "eye_contact_proxy": ("Eye contact", lambda v: f"{v*100:.0f}% facing camera"),
    "face_detect_ratio": ("Face visibility", lambda v: f"{v*100:.0f}% of frames"),
    "posture_instability": ("Posture steadiness", lambda v: f"{v:.4f} sway"),
    "head_movement": ("Head movement", lambda v: f"{v:.4f}"),
    "facial_expressivity": ("Facial expressiveness", lambda v: f"{v:.3f}"),
    "mouth_open_mean": ("Mouth movement while speaking", lambda v: f"{v:.2f}"),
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

_WHISPER = None


# ---------------- feature extraction (mirrors feature_extract.py) ----------------
def extract_audio(video, wav):
    subprocess.run([FFMPEG, "-y", "-i", video, "-ac", "1", "-ar", "16000", "-vn", wav],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def whisper_transcribe(wav):
    global _WHISPER
    if _WHISPER is None:
        _WHISPER = WhisperModel("base", device="cpu", compute_type="int8")
    segments, _ = _WHISPER.transcribe(wav)
    return " ".join(s.text for s in segments).strip()


def audio_features(wav):
    y, sr = librosa.load(wav, sr=16000)
    f = {}
    rms = librosa.feature.rms(y=y)[0]
    f["rms_mean"] = float(np.mean(rms)); f["rms_std"] = float(np.std(rms))
    try:
        f0 = parselmouth.Sound(wav).to_pitch().selected_array["frequency"]
        f0 = f0[f0 > 0]
        if len(f0):
            f["f0_mean"] = float(np.mean(f0)); f["f0_std"] = float(np.std(f0))
            f["f0_range"] = float(np.percentile(f0, 95) - np.percentile(f0, 5))
        else:
            f["f0_mean"] = f["f0_std"] = f["f0_range"] = 0.0
    except Exception:
        f["f0_mean"] = f["f0_std"] = f["f0_range"] = 0.0
    intervals = librosa.effects.split(y, top_db=30)
    voiced = float(sum((e - s) for s, e in intervals)) / sr if len(intervals) else 0.0
    total = len(y) / sr if sr else 0.0
    f["silence_ratio"] = float(1 - voiced / total) if total > 0 else 0.0
    f["pause_count"] = int(max(0, len(intervals) - 1))
    f["audio_duration"] = float(total)
    return f


def _var(seq):
    return float(np.mean(np.var(np.array(seq), axis=0))) if len(seq) > 1 else 0.0


def video_features(video, target_fps=2, max_frames=200, resize_w=480):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(fps / target_fps)))
    face = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                           refine_landmarks=True, min_detection_confidence=0.5)
    pose = mp.solutions.pose.Pose(static_image_mode=False, min_detection_confidence=0.5)
    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                     min_detection_confidence=0.5)
    nose, shoulder, mouth, sym = [], [], [], []
    hand_f = face_f = total = idx = used = 0
    try:
        while used < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                used += 1; total += 1
                if frame.shape[1] > resize_w:
                    s = resize_w / frame.shape[1]
                    frame = cv2.resize(frame, (resize_w, int(frame.shape[0] * s)))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                fr = face.process(rgb)
                if fr.multi_face_landmarks:
                    face_f += 1
                    lm = fr.multi_face_landmarks[0].landmark
                    nose.append((lm[1].x, lm[1].y))
                    mw = abs(lm[61].x - lm[291].x) + 1e-6
                    mouth.append(abs(lm[13].y - lm[14].y) / mw)
                    sym.append(abs(lm[1].x - (lm[234].x + lm[454].x) / 2))
                pr = pose.process(rgb)
                if pr.pose_landmarks:
                    ls, rs = pr.pose_landmarks.landmark[11], pr.pose_landmarks.landmark[12]
                    shoulder.append(((ls.x + rs.x) / 2, (ls.y + rs.y) / 2))
                if hands.process(rgb).multi_hand_landmarks:
                    hand_f += 1
            idx += 1
    finally:
        cap.release(); face.close(); pose.close(); hands.close()
    ec = (1 - np.mean(sym) * 4) if sym else 0.0
    return {
        "face_detect_ratio": float(face_f / total) if total else 0.0,
        "eye_contact_proxy": float(max(0.0, min(1.0, ec))),
        "head_movement": _var(nose), "posture_instability": _var(shoulder),
        "facial_expressivity": float(np.std(mouth)) if mouth else 0.0,
        "mouth_open_mean": float(np.mean(mouth)) if mouth else 0.0,
        "gesture_ratio": float(hand_f / total) if total else 0.0,
        "frames_analyzed": int(total),
    }


def text_features(transcript, duration_sec):
    if not isinstance(transcript, str):
        transcript = ""
    t = re.sub(r"\[\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}\]", "", transcript).strip()
    words = t.split(); wc = len(words); low = t.lower()
    sc = max(1, len([s for s in re.split(r"[.!?]+", t) if s.strip()]))
    fillers = sum(low.count(w) for w in FILLERS)
    vs = VADER.polarity_scores(t)
    try:
        dur = float(duration_sec)
    except (TypeError, ValueError):
        dur = 0.0
    dur_min = dur / 60.0 if dur > 0 else (wc / 130.0 if wc else 1.0)
    return {
        "word_count": wc, "words_per_sentence": wc / sc, "filler_count": int(fillers),
        "filler_ratio": float(fillers / wc) if wc else 0.0,
        "type_token_ratio": float(len({w.lower() for w in words}) / wc) if wc else 0.0,
        "avg_word_len": float(np.mean([len(w) for w in words])) if wc else 0.0,
        "speaking_rate_wpm": float(wc / dur_min) if dur_min > 0 else 0.0,
        "sentiment_compound": vs["compound"], "sentiment_pos": vs["pos"], "sentiment_neg": vs["neg"],
    }


def extract_features(video, transcript=None):
    wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        extract_audio(video, wav)
        size_kb = os.path.getsize(wav) / 1024
        print(f"[debug] extracted audio: {wav} ({size_kb:.0f} KB)")
        y_dbg, sr_dbg = librosa.load(wav, sr=16000)
        print(f"[debug] audio duration: {len(y_dbg)/sr_dbg:.1f}s, "
              f"max amplitude: {np.max(np.abs(y_dbg)):.4f}, "
              f"mean abs amplitude: {np.mean(np.abs(y_dbg)):.6f}")
        if transcript is None:
            transcript = whisper_transcribe(wav)
            print(f"[debug] whisper transcript ({len(transcript.split())} words): {transcript!r}")
        feats = {}
        af = audio_features(wav)
        feats.update(af)
        feats.update(text_features(transcript, af.get("audio_duration")))
        feats.update(video_features(video))
    finally:
        if os.path.exists(wav):
            os.remove(wav)
    return feats, transcript


# ---------------- scoring (portable model) ----------------
def pct_of(value, pctiles):
    return float(np.interp(value, pctiles, np.linspace(0, 1, len(pctiles))))


def score(feats, model):
    dims = {}
    for dim, fw in model["dimensions"].items():
        num = den = 0.0
        for f, rho in fw.items():
            if f not in feats or f not in model["features"]:
                continue
            p = pct_of(feats[f], model["features"][f]["pctiles"])
            good = p if rho > 0 else 1 - p
            num += abs(rho) * 100 * good; den += abs(rho)
        dims[dim] = num / den if den else 0.0
    overall = sum(dims.values()) / len(dims) if dims else 0.0
    return dims, overall


# ---------------- report ----------------
def band(s):
    return "Strong" if s >= 70 else "Good" if s >= 55 else "Fair" if s >= 40 else "Needs improvement"


def fmt(f, v):
    return DESC[f][1](v) if f in DESC else f"{v:.2f}"


def nice(f):
    return DESC[f][0] if f in DESC else f


def make_report(feats, dims, overall, transcript, model, name):
    def P(f, q):
        return model["features"][f]["pctiles"][q]

    wc = feats.get("word_count", 0)
    dur = feats.get("audio_duration", 0)
    if wc < 8 or dur < 4:
        return (
            f"# Interview Feedback — {name}\n\n"
            "## Not enough to score\n\n"
            f"This recording only contains {wc} word(s) over {dur:.1f} seconds of audio — "
            "too little spoken content to generate reliable feedback. This usually means "
            "the response was cut short, the mic didn't pick up speech, or the question wasn't "
            "answered. Try recording again with a fuller answer (aim for at least 30 seconds).\n\n"
            f"What was detected: \"{transcript.strip() or '(nothing)'}\""
        )

    L = [f"# Interview Feedback — {name}\n"]
    opct = pct_of(overall, model["overall_pctiles"]) * 100
    best = max(dims, key=dims.get); worst = min(dims, key=dims.get)
    L.append("## Summary")
    L.append(f"Overall a **{band(overall).lower()}** performance ({overall:.0f}/100), ahead of "
             f"about {opct:.0f}% of practice answers. Strongest area: "
             f"**{DIM_LABELS[best].lower()}**; most room to grow: **{DIM_LABELS[worst].lower()}**.\n")
    L.append(f"## Overall score: {band(overall)} ({overall:.0f}/100)\n")

    L.append("## Breakdown by area")
    for d, label in DIM_LABELS.items():
        L.append(f"\n### {label} — {band(dims[d])} ({dims[d]:.0f}/100)")
        drv = []
        for f, rho in model["dimensions"].get(d, {}).items():
            if abs(rho) < 0.05 or f not in feats:
                continue
            p = pct_of(feats[f], model["features"][f]["pctiles"])
            drv.append((f, p if rho > 0 else 1 - p))
        if drv:
            drv.sort(key=lambda x: x[1])
            hf, hg = drv[-1]
            L.append(f"- Helped most: **{nice(hf)}** — ahead of {hg*100:.0f}% of practice answers here.")
            lf, lg = drv[0]
            if lf != hf:
                L.append(f"- Held it back: **{nice(lf)}** — ahead of only {lg*100:.0f}% here.")

    L.append("\n## Your delivery metrics")
    for f in METRICS_PANEL:
        if f in feats and f in model["features"]:
            v = feats[f]
            lo, hi = P(f, 25), P(f, 75)
            tag = "Low" if v < lo else "High" if v > hi else "Typical"
            L.append(f"- {nice(f)}: **{fmt(f, v)}** ({tag} — typical range: {fmt(f, lo)} – {fmt(f, hi)})")

    tips = []
    if feats["filler_ratio"] > P("filler_ratio", 75):
        tips.append("Cut down on filler words (um, uh, like) — you're using more than most.")
    if feats["speaking_rate_wpm"] < P("speaking_rate_wpm", 15):
        tips.append("Pick up your pace a little — you're speaking quite slowly.")
    elif feats["speaking_rate_wpm"] > P("speaking_rate_wpm", 85):
        tips.append("Slow down slightly — you're speaking faster than most.")
    if feats["silence_ratio"] > P("silence_ratio", 75):
        tips.append("Trim long pauses to keep your delivery flowing.")
    if feats["f0_range"] < P("f0_range", 25):
        tips.append("Vary your tone more — a flat pitch can sound monotone.")
    if feats["eye_contact_proxy"] < P("eye_contact_proxy", 25):
        tips.append("Face the camera more consistently to convey engagement.")
    if feats["type_token_ratio"] < P("type_token_ratio", 25):
        tips.append("Use more varied vocabulary to sound more articulate.")
    if feats["word_count"] > P("word_count", 85):
        tips.append("Be more concise — focused answers land better than long, rambling ones.")
    elif feats["word_count"] < P("word_count", 15):
        tips.append("Give fuller answers — very short responses can leave gaps.")
    if not tips:
        tips.append("Nicely balanced across the board — keep practising to stay consistent.")
    L.append("\n## Priority tips")
    for i, t in enumerate(tips, 1):
        L.append(f"{i}. {t}")

    star = {c: any(re.search(p, re.sub(r'\[\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}\]', '', str(transcript)).lower())
                   for p in cues) for c, cues in STAR_CUES.items()}
    present = [c.capitalize() for c, v in star.items() if v]
    missing = [c.capitalize() for c, v in star.items() if not v]
    L.append("\n## Answer structure (STAR)")
    if len(present) == 4:
        L.append("Strong structure — all four STAR elements present.")
    elif present:
        L.append(f"Covered: {', '.join(present)} ({len(present)} of 4). Consider adding: {', '.join(missing)}.")
    else:
        L.append("No clear STAR structure — try framing around Situation, Task, Action, Result.")
    return "\n".join(L)


def compute_report_data(feats, dims, overall, transcript, model):
    """
    JSON-serialisable structured result for the frontend (/analyze endpoint).
    Same logic as make_report() but returns a dict instead of markdown.
    """
    def P(f, q):
        return model["features"][f]["pctiles"][q]

    wc = feats.get("word_count", 0)
    dur = feats.get("audio_duration", 0)

    if wc < 8 or dur < 4:
        return {
            "scoreable": False,
            "overall_score": None,
            "overall_band": None,
            "overall_percentile": None,
            "transcript": transcript,
            "message": (
                f"Only {wc} word(s) over {dur:.1f}s — too short to score reliably. "
                "Aim for at least 30 seconds."
            ),
        }

    opct = round(pct_of(overall, model["overall_pctiles"]) * 100, 1)

    dimension_data = {}
    for d, label in DIM_LABELS.items():
        drv = []
        for f, rho in model["dimensions"].get(d, {}).items():
            if abs(rho) < 0.05 or f not in feats:
                continue
            p = pct_of(feats[f], model["features"][f]["pctiles"])
            drv.append((f, p if rho > 0 else 1 - p))
        drv.sort(key=lambda x: x[1])
        helped = held = None
        if drv:
            hf, hg = drv[-1]
            helped = {"feature": hf, "label": nice(hf), "percentile": round(hg * 100, 1)}
            lf, lg = drv[0]
            if lf != hf:
                held = {"feature": lf, "label": nice(lf), "percentile": round(lg * 100, 1)}
        dimension_data[d] = {
            "label": label,
            "score": round(dims[d], 1),
            "band": band(dims[d]),
            "helped_by": helped,
            "held_back": held,
        }

    metrics_data = {}
    for f in METRICS_PANEL:
        if f in feats and f in model["features"]:
            v = feats[f]
            lo, hi = P(f, 25), P(f, 75)
            tag = "Low" if v < lo else "High" if v > hi else "Typical"
            metrics_data[f] = {
                "label": nice(f),
                "value": round(float(v), 4),
                "formatted": fmt(f, v),
                "tag": tag,
                "typical_lo": fmt(f, lo),
                "typical_hi": fmt(f, hi),
            }

    tips = []
    if feats["filler_ratio"] > P("filler_ratio", 75):
        tips.append("Cut down on filler words (um, uh, like) — you're using more than most.")
    if feats["speaking_rate_wpm"] < P("speaking_rate_wpm", 15):
        tips.append("Pick up your pace a little — you're speaking quite slowly.")
    elif feats["speaking_rate_wpm"] > P("speaking_rate_wpm", 85):
        tips.append("Slow down slightly — you're speaking faster than most.")
    if feats["silence_ratio"] > P("silence_ratio", 75):
        tips.append("Trim long pauses to keep your delivery flowing.")
    if feats["f0_range"] < P("f0_range", 25):
        tips.append("Vary your tone more — a flat pitch can sound monotone.")
    if feats["eye_contact_proxy"] < P("eye_contact_proxy", 25):
        tips.append("Face the camera more consistently to convey engagement.")
    if feats["type_token_ratio"] < P("type_token_ratio", 25):
        tips.append("Use more varied vocabulary to sound more articulate.")
    if feats["word_count"] > P("word_count", 85):
        tips.append("Be more concise — focused answers land better than long, rambling ones.")
    elif feats["word_count"] < P("word_count", 15):
        tips.append("Give fuller answers — very short responses can leave gaps.")
    if not tips:
        tips.append("Nicely balanced across the board — keep practising to stay consistent.")

    clean_t = re.sub(r'\[\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}\]', '', str(transcript)).lower()
    star = {c: any(re.search(p, clean_t) for p in cues) for c, cues in STAR_CUES.items()}
    present = [c.capitalize() for c, v in star.items() if v]
    missing = [c.capitalize() for c, v in star.items() if not v]

    return {
        "scoreable": True,
        "overall_score": round(overall, 1),
        "overall_band": band(overall),
        "overall_percentile": opct,
        "dimensions": dimension_data,
        "metrics": metrics_data,
        "tips": tips,
        "star": {"present": present, "missing": missing, "count": len(present)},
        "transcript": transcript,
        "word_count": wc,
        "audio_duration_sec": round(float(dur), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--transcript", default=None)
    args = ap.parse_args()

    model = json.load(open("scoring_model.json"))
    print("Extracting features (transcribing with Whisper if needed)...")
    feats, transcript = extract_features(args.video, args.transcript)
    dims, overall = score(feats, model)
    name = os.path.basename(args.video)
    report = make_report(feats, dims, overall, transcript, model, name)

    out = "report_" + re.sub(r"\W+", "_", os.path.splitext(name)[0]) + ".md"
    with open(out, "w") as f:
        f.write(report)
    print("\n" + report)
    print(f"\n[saved to {out}]")


if __name__ == "__main__":
    main()
