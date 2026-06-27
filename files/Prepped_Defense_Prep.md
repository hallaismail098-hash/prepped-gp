# Prepped — Defense Prep Sheet

*Interview-competency assessment pipeline. Use these as talking points, in your own words.*

---

## One-line summary

An explainable system that turns a recorded interview answer into measurable features
(voice, body language, content), scores them against patterns learned from a labelled
interview dataset, and produces feedback — without a black-box model.

---

## Key concepts (quick definitions)

- **Feature extraction** — reducing raw video/audio/text into a fixed set of meaningful
  numbers (we use 27). The interpretable alternative to letting a neural net learn its own.
- **Modality** — a data type: audio, video, or text. Ours is *multimodal* (all three).
- **Supervised learning** — learning a mapping from inputs (features) to known target
  outputs (the dataset's labels).
- **Labels (z-scored)** — RecruitView scores are centred at 0, i.e. *relative* quality
  ("vs. average candidate"), not absolute grades. So we evaluate by *ranking*.
- **Train / validation / test split** — we build on train, never evaluate on data we
  learned from. The test set is the honest measure of generalisation.
- **Participant-level split** — we split by *person*, not by clip, so no one appears in
  both train and test (prevents **data leakage**).
- **Overfitting** — when a model memorises training data instead of learning general
  patterns; the reason we didn't train a deep model on only ~2,000 clips.
- **Rubric** — our transparent scorer: each feature → a percentile-based sub-score with a
  direction and weight, combined into per-dimension and overall scores.
- **Calibration** — using the training data to set what "good" looks like (reference
  distribution) and each feature's direction + weight.
- **Spearman correlation** — agreement between our ranking and the true ranking
  (+1 perfect, 0 none, negative inverted).
- **Concordance index** — probability we order a random pair correctly (0.5 = chance).
- **Baseline (Ridge regression)** — a simple fitted model that estimates the predictive
  ceiling of our features, used to judge whether being explainable costs accuracy.

---

## Likely examiner questions + answers

**Q: Why didn't you train a deep model from scratch?**
Deep models need hundreds of thousands of examples; with ~2,000 clips that would overfit.
We used pre-trained extractors plus a transparent scoring layer — right for the data scale
and aligned with our explainability goal.

**Q: Why RecruitView, and why not RAVDESS?**
RAVDESS is acted, scripted, and labelled with categorical emotions — misaligned with
spontaneous interview competency. RecruitView has real interview answers labelled with the
exact six performance metrics we score, and is multimodal (video, audio, transcript).

**Q: How do you prevent data leakage?**
We split by participant, not by clip. If one person's clips were in both train and test,
the system could exploit person-specific cues instead of general skill and inflate results.

**Q: What are your features?**
27 features across three modalities: audio prosody (librosa/Praat — pitch, loudness,
pauses, speaking rate); non-verbal (MediaPipe — eye contact, posture, gestures,
expressivity); and text (transcript — word count, fillers, vocabulary, STAR structure,
sentiment).

**Q: Why is it "explainable"?**
Every score traces back to interpretable features with known directions and weights
(e.g. "fewer filler words → higher speaking score"). A user sees *why* they scored as they
did — essential for coaching — unlike a black-box network.

**Q: How did you validate, and is ~0.45 correlation good?**
On a held-out test set of unseen participants, using Spearman correlation and concordance
against expert labels. ~0.45 is modest but respectable for automated interview
assessment — a hard, subjective task — and it matches a fitted ML baseline, so our
transparent rubric loses little accuracy.

**Q: Why rank correlation instead of accuracy?**
The labels are relative (z-scored), and for coaching what matters is ordering — who is
stronger or weaker — not predicting an exact number.

**Q: What is the Ridge baseline for?**
It estimates how much predictive signal the features carry. Comparing our explainable
rubric to it shows whether explainability costs accuracy.

**Q: Your rubric first produced negative correlations — what happened?**
The initial feature directions were set by intuition and several were inverted for this
data. Calibrating the directions from training correlations corrected them — a concrete
demonstration that empirical calibration beats assumptions.

**Q: What are the limitations?**
Scores are proxies, not ground truth; the eye-contact feature is weak (nearly everyone
faces the camera); labels are relative; English-only; validated on a single dataset;
correlations are modest.

**Q: Ethical considerations?**
It's a self-practice coaching tool, explicitly *not* an automated hiring decision-maker.
We treat outputs as explainable estimates, acknowledge bias risk in any AI assessment, and
keep recordings private to the user.

**Q: How does the live system work?**
A user records a session → the same feature extraction runs → the calibrated rubric scores
it → a feedback report (overall score, strengths, weaknesses, tips). Live sessions use
Whisper for transcription (the dataset already provided transcripts; real users won't).

**Q: Future work?**
A true gaze-based eye-contact measure (using iris landmarks), more datasets, per-question
content relevance, real-time feedback, and multilingual support.
