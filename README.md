# Prepped — Backend

The backend and scoring engine for **Prepped**, an explainable, sentiment-aware 
multimodal assessment system for automated interview and presentation competency 
evaluation.

The system analyzes speech, vocal delivery, facial expression, and answer content 
to produce a weighted competency score, with each sub-score explainable and 
traceable back to its metric.

## Scoring Model
Four weighted dimensions:
- Answer Quality — 40%
- Speaking Skills — 20%
- Confidence — 20%
- Facial Expression — 20%

## Tech Stack
- FastAPI (orchestration layer)
- PostgreSQL (SQLAlchemy + Alembic)
- Whisper (faster-whisper) — speech transcription
- Librosa — audio/vocal feature extraction
- MediaPipe — facial expression analysis
- HuggingFace NLP — answer content analysis

## Validation
Achieved a Kendall τ ≈ 0.61 against 317 expert-rated samples.

## Related Repo
Frontend (React/Vite): [prepped-frontend](https://github.com/hallaismail098-hash/prepped-frontend)
