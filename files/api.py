"""
api.py — Prepped backend.

Three jobs:
  1. Hand the frontend a question to ask the user (GET /questions, /questions/random) —
     pulled from RecruitView's question bank, for generic practice.
  2. Generate questions tailored to the user's CV + target job (POST /questions/generate) —
     calls the Claude API.
  3. Take the user's recorded answer video, run it through the pipeline, return
     structured feedback (POST /analyze).

Run:  uvicorn api:app --reload --port 8000
Then open http://127.0.0.1:8000/docs to try it in the browser.

Requires an Anthropic API key for /questions/generate:
  export ANTHROPIC_API_KEY="your-key-here"
Get a key at console.anthropic.com — never commit it or paste it anywhere shared.

The Whisper model loads once on first request and stays cached for the life of
this process — much faster than the CLI's one-shot-per-run approach.
"""
import io
import json
import os
import random
import re
import shutil
import tempfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from anthropic import Anthropic

import analyze  # the pipeline: extract_features, score, compute_report_data, make_report

app = FastAPI(title="Prepped API")

# Dev-friendly CORS: lets the React frontend (likely on localhost:3000/5173) call this freely.
# Before shipping for real, narrow allow_origins to your actual frontend's URL.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = json.load(open("scoring_model.json"))
QUESTIONS = json.load(open("questions.json")) if os.path.exists("questions.json") else []
claude = Anthropic()  # reads ANTHROPIC_API_KEY from the environment automatically


def extract_text_from_upload(upload: UploadFile) -> str:
    """Pull plain text out of an uploaded CV, whatever format it's in."""
    name = (upload.filename or "").lower()
    raw = upload.file.read()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith(".docx"):
        from docx import Document
        doc = Document(io.BytesIO(raw))
        return "\n".join(p.text for p in doc.paragraphs)
    return raw.decode("utf-8", errors="ignore")  # assume plain text


@app.get("/health")
def health():
    return {"status": "ok", "questions_loaded": len(QUESTIONS)}


@app.get("/questions")
def list_questions():
    """All available generic interview questions, for a question picker / practice menu."""
    if not QUESTIONS:
        raise HTTPException(500, "questions.json not found — run export_questions.py first.")
    return {"questions": QUESTIONS}


@app.get("/questions/random")
def random_question():
    """One random generic question to ask the user before they record their answer."""
    if not QUESTIONS:
        raise HTTPException(500, "questions.json not found — run export_questions.py first.")
    return random.choice(QUESTIONS)


@app.post("/questions/generate")
async def generate_questions(
    job_title: str = Form(..., description="The job the user is applying to"),
    job_description: str | None = Form(None, description="Optional full job posting text"),
    cv_text: str | None = Form(None, description="CV text, if not uploading a file"),
    cv_file: UploadFile | None = File(None, description="CV as PDF, DOCX, or plain text"),
    num_questions: int = Form(6),
):
    """Generate interview questions tailored to this user's CV and the job they're applying to."""
    cv_content = cv_text or ""
    if cv_file is not None:
        try:
            cv_content = extract_text_from_upload(cv_file) + "\n" + cv_content
        except Exception as e:
            raise HTTPException(400, f"Could not read CV file: {e}")
    cv_content = cv_content.strip()
    if not cv_content:
        raise HTTPException(400, "Provide cv_text or cv_file.")

    prompt = f"""You are an experienced technical interviewer preparing practice questions for a candidate.

CANDIDATE CV:
{cv_content[:6000]}

TARGET JOB TITLE: {job_title}
{f"JOB DESCRIPTION: {job_description[:3000]}" if job_description else ""}

Generate exactly {num_questions} interview questions for this candidate to practice with, tailored
to their actual background and this specific job. Mix behavioral questions (answerable with STAR:
Situation, Task, Action, Result, referencing specifics from their CV) and role-relevant
technical/situational questions for this job title.

Respond with ONLY a JSON array, no other text, no markdown code fences. Each item:
{{"question": "...", "type": "behavioral" or "technical"}}"""

    try:
        resp = claude.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = resp.content[0].text.strip()
        raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.MULTILINE).strip()
        questions = json.loads(raw)
    except json.JSONDecodeError:
        raise HTTPException(502, "Claude didn't return valid JSON — try again.")
    except Exception as e:
        raise HTTPException(502, f"Question generation failed: {e}")

    for i, q in enumerate(questions):
        q["id"] = f"generated_{i}"
    return {"questions": questions, "job_title": job_title}


@app.post("/analyze")
async def analyze_answer(
    video: UploadFile = File(..., description="The user's recorded answer (mp4/mov/webm/etc.)"),
    question_id: str | None = Form(None),
    question_text: str | None = Form(None),
):
    """
    Analyze one recorded answer. Send the video as multipart/form-data, optionally
    including which question it was answering (for the frontend to display alongside
    the result — the question itself doesn't affect scoring).
    """
    suffix = os.path.splitext(video.filename or "")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(video.file, tmp)
        tmp_path = tmp.name

    try:
        feats, transcript = analyze.extract_features(tmp_path)
        dims, overall = analyze.score(feats, MODEL)
        data = analyze.compute_report_data(feats, dims, overall, transcript, MODEL)
    except Exception as e:
        raise HTTPException(500, f"Analysis failed: {e}")
    finally:
        os.remove(tmp_path)

    return {
        "question_id": question_id,
        "question_text": question_text,
        **data,
    }
