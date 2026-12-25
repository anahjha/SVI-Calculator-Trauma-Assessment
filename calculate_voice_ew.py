from transformers import pipeline
from emotion_model import calculate_emotional_weight


AUDIO_FILE = "mic_test_clip3.mp3.mpeg"


def calculate_voice_ew(audio_file):

    print("\nLoading Whisper...")

    whisper = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny"
    )

    print("Transcribing audio...\n")

    result = whisper(audio_file)

    transcript = result["text"].strip()

    print("===== TRANSCRIPT =====")
    print(transcript)
    print("======================\n")

    print("Analyzing emotional content...\n")

    emotion_result = calculate_emotional_weight(transcript)

    print("===== EMOTIONAL ANALYSIS =====")
    print(f"Fear:             {emotion_result['Fear']:.4f}")
    print(f"Sadness:          {emotion_result['Sadness']:.4f}")
    print(f"Anger:            {emotion_result['Anger']:.4f}")
    print(f"Emotional Weight: {emotion_result['Emotional Weight']:.2f}")
    print("==============================")

    return emotion_result["Emotional Weight"]


if __name__ == "__main__":
    calculate_voice_ew(AUDIO_FILE)