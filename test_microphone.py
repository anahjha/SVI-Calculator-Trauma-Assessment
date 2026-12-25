import sounddevice as sd
import soundfile as sf


SAMPLE_RATE = 16000
DURATION = 5
OUTPUT_FILE = "test_recording.wav"


print("Recording will start now...")
print("Speak normally for 5 seconds.\n")

recording = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32",
    device=1
)

sd.wait()

sf.write(
    OUTPUT_FILE,
    recording,
    SAMPLE_RATE
)

print("\nRecording complete!")
print(f"Saved as: {OUTPUT_FILE}")