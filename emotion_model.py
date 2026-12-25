from transformers import pipeline


MODEL_NAME = "djonuzi/goemotions-emotion-model"


# Load the pretrained GoEmotions model
emotion_model = pipeline(
    "text-classification",
    model=MODEL_NAME,
    top_k=None
)


def calculate_emotional_weight(text):
    """
    Analyze text and calculate Emotional Weight (EW).

    Returns:
        fear: Fear score
        sadness: Sadness score
        anger: Anger score
        emotional_weight: EW score from 0 to 100
    """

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

    return {
        "Fear": fear,
        "Sadness": sadness,
        "Anger": anger,
        "Emotional Weight": emotional_weight
    }


if __name__ == "__main__":

    text = input("\nEnter text: ")

    result = calculate_emotional_weight(text)

    print("\n===== EMOTIONAL ANALYSIS =====")
    print(f"Fear:             {result['Fear']:.4f}")
    print(f"Sadness:          {result['Sadness']:.4f}")
    print(f"Anger:            {result['Anger']:.4f}")
    print(f"Emotional Weight: {result['Emotional Weight']:.2f}")
    print("==============================")