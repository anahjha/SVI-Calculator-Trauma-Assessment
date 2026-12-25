# SVI Calculator – Speech and Voice Intelligence Module

A speech and voice analysis module developed as part of a broader trauma-assessment system for the **Smart India Hackathon (SIH)**.

The SVI Calculator combines speech transcription, emotion analysis and voice-stress indicators to generate a Speech and Voice Intelligence (SVI) score. It was designed to contribute an additional speech-based assessment signal to the larger system.

## Project Overview

The module analyses speech and voice characteristics to identify indicators associated with emotional distress.

It integrates:
- Speech-to-text processing using Faster-Whisper.
- Emotion analysis using GoEmotions.
- Voice feature analysis, including tremor, pauses and pitch.
- A weighted scoring framework to calculate the SVI score.

The calculator was developed as one component of a larger assessment system, not as an independent diagnostic tool.

## System Architecture

**1. Audio Processing**
- Processes recorded speech.
- Uses Faster-Whisper (Tiny model) for speech transcription.
- Uses CPU-based inference with INT8 quantization.

**2. Emotion Analysis**
- Uses the GoEmotions model for emotion classification.
- Focuses on fear, sadness and anger as weighted emotional indicators.

**3. Voice Stress Analysis**
- Evaluates three voice-related indicators:
  - Tremor
  - Pauses
  - Pitch

**4. SVI Calculation**
- Combines the emotional and voice-stress indicators through a weighted scoring framework.
- Produces an overall SVI score for the larger assessment system.

## Scoring Methodology

### Emotional Weight (EW)

The emotional weight is calculated using:

`EW = (0.50 × Fear + 0.35 × Sadness + 0.15 × Anger) × 100`

### Voice Stress Score (VS)

`VS = (0.40 × Tremor + 0.40 × Pause + 0.20 × Pitch) × 100`

### Speech and Voice Intelligence Score (SVI)

`SVI = (0.45 × EW) + (0.35 × V) + (0.20 × TS)`

Where:
- EW = Emotional Weight
- V = Voice-related indicator score
- TS = Transcription-related score

The final score is designed to contribute to the larger system's assessment and escalation framework.

### Assessment Categories

The scoring framework uses the following thresholds:

| SVI Score | Category |
|---|---|
| Below 46 | Self-help |
| 46–75.99 | Routine |
| 76 and above | Urgent |

These are project-defined thresholds and should not be interpreted as clinically validated diagnostic categories.

## Technology Stack

- **Language:** Python
- **Speech Recognition:** Faster-Whisper
- **Emotion Analysis:** GoEmotions
- **Processing:** CPU, INT8 inference
- **Core Concepts:** Speech Processing, NLP, Emotion Recognition, Voice Feature Analysis, Weighted Scoring Models

## Repository Structure

```text
SVI-Calculator-Trauma-Assessment/
│
├── README.md
├── calculate_voice_ew.py
├── emotion_model.py
├── prepare_emotions.py
├── svi_calc.py
├── test_emotion_model.py
├── test_microphone.py
├── test_whisper.py
├── voice_emotion.py
├── voice_stress.py
└── vulnerability.py
```

## Key Components

| File | Purpose |
|---|---|
| `svi_calc.py` | Core SVI score calculation |
| `emotion_model.py` | Emotion model integration |
| `prepare_emotions.py` | Emotion data preparation |
| `calculate_voice_ew.py` | Emotional weight calculation |
| `voice_emotion.py` | Voice emotion processing |
| `voice_stress.py` | Voice stress indicators |
| `vulnerability.py` | Vulnerability-related processing |
| `test_emotion_model.py` | Emotion model testing |
| `test_microphone.py` | Microphone input testing |
| `test_whisper.py` | Whisper integration testing |

## Project Context

This module was developed as part of a team-based Smart India Hackathon project focused on trauma assessment.

Its purpose was to contribute speech-derived indicators to a broader assessment workflow, supporting the system's decision-making and escalation logic.

## Limitations

- The scoring framework uses project-defined weights and thresholds.
- Voice and emotion indicators are not definitive measures of psychological or clinical conditions.
- The SVI score is intended as a supporting computational signal within the larger system.
- The framework requires further validation before any real-world clinical application.

## Author's Contribution

My contribution focused on the speech and voice intelligence component, including emotion-model integration, speech processing workflows, voice-stress indicators and the SVI scoring framework.

---

**Note:** This repository documents an experimental project module developed in the context of a Smart India Hackathon team project. It is not a clinically validated diagnostic system.
