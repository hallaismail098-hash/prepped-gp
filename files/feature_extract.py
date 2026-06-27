"""
feature_extract.py
Turns each RecruitView clip into a compact feature vector and caches it.
  - audio prosody  (librosa + parselmouth)
  - non-verbal     (mediapipe face/pose/hands)
  - verbal/content (transcript from manifest + VADER)
No Whisper, no torch.

Resumable: re-running skips clips already cached in --out.

SMOKE TEST FIRST (times itself on a few clips):
    python feature_extract.py --limit 5
FULL RUN:
    python feature_extract.py
Tune speed if needed:
    python feature_extract.py --fps 1 --max-frames 120

Outputs:
    features/<id>.json   one per clip (cache)
    features.csv         merged features + labels + split  (written at the end)
"""
import os
os.environ["GLOG_minloglevel"] = "3"      # quiet mediapipe logging

import re
import json
import time
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import librosa
import parselmouth
import cv2
import mediapipe as mp
import imageio_ffmpeg
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
VADER = SentimentIntensityAnalyzer()

FILLERS = ["um", "uh", "er", "ah", "like", "basically", "actually", "literally",
           "you know", "i mean", "sort of", "kind of", "well", "right"]
STAR = {
    "situation": ["situation", "when i", "at my", "during", "while working", "the time"],
    "task": ["task", "needed to", "responsible", "goal", "had to", "my job"],
    "action": ["i did", "i decided", "i implemented", "i created", "i led",
               "i organized", "approached", "steps"],
    "result": ["result", "outcome", "as a result", "achieved", "increased",
               "reduced", "improved", "success", "learned"],
}
LABEL_COLS = ["openness", "conscientiousness", "extraversion", "agreeableness",
              "neuroticism", "overall_personality", "interview_score", "answer_score",
              "speaking_skills", "confidence_score", "facial_expression",
              "overall_performance"]


def extract_audio(video_path, wav_path):
    subprocess.run([FFMPEG, "-y", "-i", video_path, "-ac", "1", "-ar", "16000",
                    "-vn", wav_path], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def audio_features(wav_path):
    y, sr = librosa.load(wav_path, sr=16000)
    f = {}
    rms = librosa.feature.rms(y=y)[0]
    f["rms_mean"] = float(np.mean(rms))
    f["rms_std"] = float(np.std(rms))
    try:
        f0 = parselmouth.Sound(wav_path).to_pitch().selected_array["frequency"]
        f0 = f0[f0 > 0]
        if len(f0):
            f["f0_mean"] = float(np.mean(f0))
            f["f0_std"] = float(np.std(f0))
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


def _var_motion(seq):
    if len(seq) < 2:
        return 0.0
    return float(np.mean(np.var(np.array(seq), axis=0)))


def video_features(video_path, target_fps=2, max_frames=200, resize_w=480):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(fps / target_fps)))
    face = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                           refine_landmarks=True, min_detection_confidence=0.5)
    pose = mp.solutions.pose.Pose(static_image_mode=False, min_detection_confidence=0.5)
    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                     min_detection_confidence=0.5)
    nose_xy, shoulder_xy, mouth_open, face_sym = [], [], [], []
    hand_frames = face_frames = total = idx = used = 0
    try:
        while used < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                used += 1
                total += 1
                if frame.shape[1] > resize_w:
                    scale = resize_w / frame.shape[1]
                    frame = cv2.resize(frame, (resize_w, int(frame.shape[0] * scale)))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                fr = face.process(rgb)
                if fr.multi_face_landmarks:
                    face_frames += 1
                    lm = fr.multi_face_landmarks[0].landmark
                    nose_xy.append((lm[1].x, lm[1].y))
                    mw = abs(lm[61].x - lm[291].x) + 1e-6
                    mouth_open.append(abs(lm[13].y - lm[14].y) / mw)
                    center = (lm[234].x + lm[454].x) / 2
                    face_sym.append(abs(lm[1].x - center))
                pr = pose.process(rgb)
                if pr.pose_landmarks:
                    ls = pr.pose_landmarks.landmark[11]
                    rs = pr.pose_landmarks.landmark[12]
                    shoulder_xy.append(((ls.x + rs.x) / 2, (ls.y + rs.y) / 2))
                if hands.process(rgb).multi_hand_landmarks:
                    hand_frames += 1
            idx += 1
    finally:
        cap.release()
        face.close(); pose.close(); hands.close()

    ec = (1 - np.mean(face_sym) * 4) if face_sym else 0.0
    return {
        "face_detect_ratio": float(face_frames / total) if total else 0.0,
        "eye_contact_proxy": float(max(0.0, min(1.0, ec))),
        "head_movement": _var_motion(nose_xy),
        "posture_instability": _var_motion(shoulder_xy),
        "facial_expressivity": float(np.std(mouth_open)) if mouth_open else 0.0,
        "mouth_open_mean": float(np.mean(mouth_open)) if mouth_open else 0.0,
        "gesture_ratio": float(hand_frames / total) if total else 0.0,
        "frames_analyzed": int(total),
    }


def text_features(transcript, duration_sec):
    t = re.sub(r"\[\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}\]", "", transcript if isinstance(transcript, str) else "").strip()
    words = t.split()
    wc = len(words)
    low = t.lower()
    sc = max(1, len([s for s in re.split(r"[.!?]+", t) if s.strip()]))
    fillers = sum(low.count(w) for w in FILLERS)
    vs = VADER.polarity_scores(t)
    star = sum(1 for kws in STAR.values() if any(p in low for p in kws))
    try:
        dur_sec = float(duration_sec)
    except (TypeError, ValueError):
        dur_sec = 0.0
    dur_min = dur_sec / 60.0 if dur_sec > 0 else (wc / 130.0 if wc else 1.0)
    return {
        "word_count": wc,
        "words_per_sentence": wc / sc,
        "filler_count": int(fillers),
        "filler_ratio": float(fillers / wc) if wc else 0.0,
        "type_token_ratio": float(len({w.lower() for w in words}) / wc) if wc else 0.0,
        "avg_word_len": float(np.mean([len(w) for w in words])) if wc else 0.0,
        "speaking_rate_wpm": float(wc / dur_min) if dur_min > 0 else 0.0,
        "sentiment_compound": vs["compound"],
        "sentiment_pos": vs["pos"],
        "sentiment_neg": vs["neg"],
        "star_components": int(star),
    }


def process_clip(row, fps, max_frames):
    feats = {}
    wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        extract_audio(row["video_path"], wav)
        feats.update(audio_features(wav))
    finally:
        if os.path.exists(wav):
            os.remove(wav)
    feats.update(text_features(row.get("transcript", ""), feats.get("audio_duration")))
    feats.update(video_features(row["video_path"], target_fps=fps, max_frames=max_frames))
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--out", default="features")
    ap.add_argument("--limit", type=int, default=None, help="process only first N clips")
    ap.add_argument("--fps", type=float, default=2.0, help="frames per second to sample")
    ap.add_argument("--max-frames", type=int, default=200, help="cap frames per clip")
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    df["id"] = df["id"].astype(str)
    if args.limit:
        df = df.head(args.limit)
    outdir = Path(args.out)
    outdir.mkdir(exist_ok=True)

    failed = []
    t0 = time.time()
    for _, row in tqdm(df.iterrows(), total=len(df)):
        cid = str(row["id"])
        fp = outdir / f"{cid}.json"
        if fp.exists():
            continue
        try:
            feats = process_clip(row.to_dict(), args.fps, args.max_frames)
            feats["id"] = cid
            with open(fp, "w") as fh:
                json.dump(feats, fh)
        except Exception as e:
            failed.append((cid, str(e)[:120]))

    done = len(list(outdir.glob("*.json")))
    elapsed = time.time() - t0
    print(f"\nProcessed this run in {elapsed:.1f}s. Cache now holds {done} clips.")
    if failed:
        print(f"{len(failed)} failed, e.g.: {failed[:3]}")

    # merge cache with labels
    recs = [json.load(open(fp)) for fp in outdir.glob("*.json")]
    feat_df = pd.DataFrame(recs)
    feat_df["id"] = feat_df["id"].astype(str)
    merged = df.merge(feat_df, on="id", how="inner")
    meta = ["id", "user_no", "split"] + [c for c in LABEL_COLS if c in merged.columns]
    feat_cols = [c for c in feat_df.columns if c != "id"]
    merged[meta + feat_cols].to_csv("features.csv", index=False)
    print(f"Wrote features.csv  ({len(merged)} clips, {len(feat_cols)} features)")


if __name__ == "__main__":
    main()