"""
voice_stress.py

BASIC (v1) Voice Stress component for Kairos SIH26093.

Deliberately excludes (deferred to a later version):
  - speech-rate deviation
  - baseline/neutral-turn comparison for pitch
Both need a reliable "neutral turn" wired into the IVR flow first; this
version works on a single answer clip in isolation.

Computes three raw features per clip:
  - Pause    RMS-relative silence ratio
  - Pitch    F0 coefficient of variation (pyin, not yin)
  - Tremor   jitter + shimmer (via parselmouth/Praat; librosa has no
             equivalent function)

Combines them using the architecture's fixed weights:
  VS = (0.40*Tremor + 0.40*Pause + 0.20*Pitch) * 100

Install:
  pip install librosa numpy praat-parselmouth
  pip install sounddevice soundfile      # only needed for --record mode

Usage:
  python voice_stress.py path/to/clip.wav      # analyze an existing file
  python voice_stress.py --record 6             # record 6s from your mic, then analyze
"""

import sys
import time
import numpy as np
import librosa
import parselmouth
from parselmouth.praat import call

# Recording is optional and platform-dependent (needs the native PortAudio
# library, not just the Python package) -- broad except on purpose, since
# the failure here is an OSError at import time, not a plain ImportError.
try:
    import sounddevice as sd
    import soundfile as sf
    _RECORDING_AVAILABLE = True
    _RECORDING_ERROR = None
except Exception as e:
    _RECORDING_AVAILABLE = False
    _RECORDING_ERROR = e


# ---- Calibration constants -------------------------------------------------
# Design-choice divisors, not derived values -- each maps a "clearly high"
# raw measurement to a normalized score of 1.0. Treat as starting points to
# tune against real Exotel call recordings, not laptop-mic test audio --
# phone compression shifts these numbers meaningfully.

PAUSE_SILENCE_DB_THRESHOLD = -35   # dB relative to the clip's loudest frame
PAUSE_MAX_RATIO             = 0.50  # fraction of frames silent -> max score
PITCH_MAX_CV                = 0.40  # F0 coefficient of variation -> max score
JITTER_MAX                  = 0.03  # local jitter -> max score
SHIMMER_MAX                 = 0.15  # local shimmer -> max score


def load_and_trim(path, top_db=30):
    """Load a clip and strip leading/trailing silence (IVR wait-time etc.)."""
    y, sr = librosa.load(path, sr=None)
    y, _ = librosa.effects.trim(y, top_db=top_db)
    return y, sr


def compute_pause(y, sr, hop_length=80):
    """
    Fraction of frames quieter than PAUSE_SILENCE_DB_THRESHOLD, measured
    relative to the clip's OWN loudest frame -- not an absolute dB level.
    This is what stops a quiet mic/phone line from reading as constant
    silence.
    """
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    db = librosa.amplitude_to_db(rms, ref=np.max)
    pause_ratio = float(np.mean(db < PAUSE_SILENCE_DB_THRESHOLD))
    return min(pause_ratio / PAUSE_MAX_RATIO, 1.0)


def compute_pitch(y, sr, hop_length=80):
    """
    F0 coefficient of variation (std / mean), via pyin -- not yin. pyin
    marks unvoiced frames with a voiced_flag instead of returning spurious
    zero-crossings, so they can be excluded rather than polluting the
    pitch series. Returns None if too little voiced speech was found.
    """
    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=75, fmax=400, sr=sr, hop_length=hop_length
    )
    f0_voiced = f0[voiced_flag]
    if len(f0_voiced) < 5:
        return None
    cv = float(np.std(f0_voiced) / np.mean(f0_voiced))
    return min(cv / PITCH_MAX_CV, 1.0)


def compute_tremor(path):
    """
    Jitter (cycle-to-cycle pitch irregularity) and shimmer (cycle-to-cycle
    loudness irregularity), via Praat through parselmouth -- librosa has no
    equivalent. Averaged 50/50 into one tremor score. Returns None on very
    short/noisy clips where Praat can't measure it.
    """
    snd = parselmouth.Sound(path)
    point_process = call(snd, "To PointProcess (periodic, cc)", 75, 400)

    jitter = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer = call(
        [snd, point_process], "Get shimmer (local)",
        0, 0, 0.0001, 0.02, 1.3, 1.6
    )

    if np.isnan(jitter) or np.isnan(shimmer):
        return None

    jitter_norm = min(jitter / JITTER_MAX, 1.0)
    shimmer_norm = min(shimmer / SHIMMER_MAX, 1.0)
    return 0.5 * jitter_norm + 0.5 * shimmer_norm


def calculate_vs(tremor, pause, pitch):
    """
    VS = (0.40*Tremor + 0.40*Pause + 0.20*Pitch) * 100

    If a component came back None (too little usable audio), drop it and
    renormalize the remaining weights so they still sum to 1. Silently
    treating a missing measurement as 0 would wrongly read as "no stress
    detected" instead of "couldn't measure this."
    """
    weights = {"tremor": 0.40, "pause": 0.40, "pitch": 0.20}
    values = {"tremor": tremor, "pause": pause, "pitch": pitch}

    available = {k: v for k, v in values.items() if v is not None}
    if not available:
        return None

    used_weights = {k: weights[k] for k in available}
    total = sum(used_weights.values())
    used_weights = {k: w / total for k, w in used_weights.items()}

    return round(sum(used_weights[k] * available[k] for k in available) * 100, 2)


def extract_voice_stress(path):
    """Full pipeline for ONE clip: load -> trim -> three features -> VS."""
    y, sr = load_and_trim(path)

    pause = compute_pause(y, sr)
    pitch = compute_pitch(y, sr)
    tremor = compute_tremor(path)   # parselmouth reads the file itself

    vs = calculate_vs(tremor, pause, pitch)

    return {
        "tremor": tremor,
        "pause": pause,
        "pitch": pitch,
        "voice_stress": vs,
    }


def record_from_microphone(duration=6, samplerate=16000, out_path="mic_test_clip.wav"):
    """
    Records `duration` seconds from the default microphone and saves it as
    a wav, so the exact same pipeline used on IVR call clips can be tested
    live on your own voice.
    """
    if not _RECORDING_AVAILABLE:
        raise RuntimeError(
            "Recording isn't available in this environment "
            f"({type(_RECORDING_ERROR).__name__}: {_RECORDING_ERROR}).\n"
            "If the packages aren't installed:\n"
            "  pip install sounddevice soundfile\n"
            "If they ARE installed and you're still seeing this, the native "
            "PortAudio library itself is missing on this machine (common in "
            "headless/sandboxed environments with no audio hardware) -- "
            "on macOS: brew install portaudio; on Ubuntu/Debian: "
            "sudo apt-get install portaudio19-dev, then reinstall sounddevice."
        )
    print("Recording in 3... 2... 1...")
    time.sleep(1)
    print(f"Speak now -- recording for {duration} seconds.")
    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype="float32")
    sd.wait()
    sf.write(out_path, audio, samplerate)
    print(f"Saved recording to {out_path}")
    return out_path


def print_report(result):
    print("\n--- Voice Stress Report ---")
    for key in ("tremor", "pause", "pitch"):
        val = result[key]
        shown = "n/a (not enough signal)" if val is None else f"{val:.3f}"
        print(f"  {key.capitalize():8s}: {shown}")
    vs = result["voice_stress"]
    print(f"  {'VS':8s}: {'n/a' if vs is None else vs}")
    print("----------------------------\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Voice stress extraction (basic v1).")
    parser.add_argument("wav_path", nargs="?", help="Path to an existing wav file to analyze.")
    parser.add_argument("--record", type=int, metavar="SECONDS",
                         help="Record SECONDS from your microphone instead of using a file.")
    args = parser.parse_args()

    if args.record:
        clip_path = record_from_microphone(duration=args.record)
    elif args.wav_path:
        clip_path = args.wav_path
    else:
        parser.error("Provide a wav file path, or use --record SECONDS to use your mic.")

    print_report(extract_voice_stress(clip_path))