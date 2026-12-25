from faster_whisper import WhisperModel
from emotion_model import calculate_emotional_weight
from voice_stress import extract_voice_stress


AUDIO_FILE = "test_recording.wav"


def analyze_voice_emotion(audio_file):

    # ==========================================
    # 1. FASTER-WHISPER → GOEMOTIONS
    # ==========================================

    print("Loading Faster-Whisper...")

    whisper = WhisperModel(
        "tiny",
        device="cpu",
        compute_type="int8"
    )

    print("Transcribing audio...\n")

    segments, info = whisper.transcribe(
        audio_file,
        temperature=0.8
    )

    transcript = " ".join(
        segment.text for segment in segments
    ).strip()

    print("===== TRANSCRIPT =====")
    print(transcript)
    print("======================\n")

    print("Analyzing emotions...\n")

    emotion_result = calculate_emotional_weight(transcript)

    ew_text = emotion_result["Emotional Weight"]

    print("===== TEXT EMOTIONAL ANALYSIS =====")
    print(f"Fear:             {emotion_result['Fear']:.4f}")
    print(f"Sadness:          {emotion_result['Sadness']:.4f}")
    print(f"Anger:            {emotion_result['Anger']:.4f}")
    print(f"EW (Text):        {ew_text:.2f}")
    print("===================================\n")


    # ==========================================
    # 2. RAW AUDIO → VOICE STRESS
    # ==========================================

    print("Analyzing voice stress...\n")

    voice_result = extract_voice_stress(audio_file)

    vs = voice_result["voice_stress"]

    print("===== VOICE STRESS ANALYSIS =====")
    print(f"Tremor:           {voice_result['tremor']:.4f}")
    print(f"Pause:            {voice_result['pause']:.4f}")
    print(f"Pitch:            {voice_result['pitch']:.4f}")
    print(f"VS:               {vs:.2f}")
    print("=================================\n")


    # ==========================================
    # 3. COMBINED EMOTIONAL WEIGHT
    # ==========================================

    text_weight = 0.40
    voice_weight = 0.60

    ew_final = (
        text_weight * ew_text
        + voice_weight * vs
    )

    print("===== COMBINED EMOTIONAL WEIGHT =====")
    print(f"Text EW:          {ew_text:.2f}")
    print(f"Voice Stress:     {vs:.2f}")
    print(f"Final EW:         {ew_final:.2f}")
    print("======================================\n")


    return {
        "Transcript": transcript,
        "Fear": emotion_result["Fear"],
        "Sadness": emotion_result["Sadness"],
        "Anger": emotion_result["Anger"],
        "EW Text": ew_text,
        "Voice Stress": vs,
        "Emotional Weight": ew_final
    }


if __name__ == "__main__":

    result = analyze_voice_emotion(AUDIO_FILE)

    print("\nEW value returned to SVI system:")
    print(f"{result['Emotional Weight']:.2f}")