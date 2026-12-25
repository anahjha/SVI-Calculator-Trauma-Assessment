from voice_emotion import analyze_voice_emotion


AUDIO_FILE = "mic_test_clip3.mp3.mpeg"


def main():

    print("\n===== SVI CALCULATOR =====")

    # ==========================================
    # 1. EMOTIONAL WEIGHT
    # ==========================================

    print("\nAnalyzing audio and emotional state...\n")

    emotion_result = analyze_voice_emotion(AUDIO_FILE)

    ew = emotion_result["Emotional Weight"]


    # ==========================================
    # 2. SVI
    # ==========================================

    # Vulnerability (V) and Trauma Severity (TS)
    # are handled by the separate NLP system.

    # Original SVI architecture:
    #
    # SVI = 0.45*EW + 0.35*V + 0.20*TS
    #
    # Only EW is calculated in this module.

    print("\n===== EMOTIONAL WEIGHT RESULT =====")

    print(f"Emotional Weight: {ew:.2f}")

    print("======================")


if __name__ == "__main__":
    main()