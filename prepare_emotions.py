from datasets import load_dataset


# Load GoEmotions
dataset = load_dataset("google-research-datasets/go_emotions")


# GoEmotions label names
label_names = [
    'admiration', 'amusement', 'anger', 'annoyance', 'approval',
    'caring', 'confusion', 'curiosity', 'desire', 'disappointment',
    'disapproval', 'disgust', 'embarrassment', 'excitement', 'fear',
    'gratitude', 'grief', 'joy', 'love', 'nervousness', 'optimism',
    'pride', 'realization', 'relief', 'remorse', 'sadness',
    'surprise', 'neutral'
]


# Find the label IDs we need
anger_id = label_names.index("anger")
fear_id = label_names.index("fear")
sadness_id = label_names.index("sadness")


def create_targets(example):
    """
    Convert GoEmotions labels into three binary targets:
    anger, fear, sadness.
    """

    labels = example["labels"]

    example["anger"] = int(anger_id in labels)
    example["fear"] = int(fear_id in labels)
    example["sadness"] = int(sadness_id in labels)

    return example


# Apply target creation to every split
dataset = dataset.map(create_targets)


# Show a few examples
print("\n===== EMOTION TARGET TEST =====")

for i in range(10):
    example = dataset["train"][i]

    print("\nText:", example["text"])
    print(
        f"Anger={example['anger']}  "
        f"Fear={example['fear']}  "
        f"Sadness={example['sadness']}"
    )

print("\n==============================")
print("Dataset preparation complete.")