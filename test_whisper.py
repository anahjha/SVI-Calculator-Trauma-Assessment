from transformers import pipeline

AUDIO_FILE = "test_recording.wav"

print("Loading Whisper...")
print("This may take a little while the first time.\n")

whisper = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-tiny"
)

print("Transcribing audio...\n")

result = whisper(AUDIO_FILE)

print("===== WHISPER TRANSCRIPTION =====")
print(result["text"])
print("=================================")