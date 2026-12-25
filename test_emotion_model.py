from transformers import pipeline


MODEL_NAME = "djonuzi/goemotions-emotion-model"


print("Loading emotion model...")

emotion_model = pipeline(
    "text-classification",
    model=MODEL_NAME,
    top_k=None
)


test_texts = [
    "I am terrified and I don't know what to do.",
    "I feel completely hopeless and sad.",
    "I am so angry about what happened.",
    "I am scared, sad, and angry about everything."
]


for text in test_texts:

    print("\n" + "=" * 60)
    print("TEXT:", text)

    results = emotion_model(text)[0]

    scores = {
        item["label"].lower(): item["score"]
        for item in results
    }

    fear = scores.get("fear", 0.0)
    sadness = scores.get("sadness", 0.0)
    anger = scores.get("anger", 0.0)

    emotional_weight = (
        0.5 * fear
        + 0.35 * sadness
        + 0.15 * anger
    ) * 100

    print(f"Fear:            {fear:.4f}")
    print(f"Sadness:         {sadness:.4f}")
    print(f"Anger:           {anger:.4f}")
    print(f"Emotional Weight: {emotional_weight:.2f}")