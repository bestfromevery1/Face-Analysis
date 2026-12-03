
import os
import cv2
import numpy as np
from deepface import DeepFace
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATASET_PATH = r"C:\IMAGE\Dataset\test"

EMOTIONS = [
    "angry", "disgust", "fear",
    "happy", "neutral", "sad", "surprise"
]

actual_labels = []
predicted_labels = []

for emotion in EMOTIONS:
    folder = os.path.join(DATASET_PATH, emotion)

    if not os.path.isdir(folder):
        print(f"Folder not found: {folder}")
        continue

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    print(f"\nTesting {emotion}: {len(files)} images")

    for filename in files:
        image_path = os.path.join(folder, filename)

        try:
            results = DeepFace.analyze(
                img_path=image_path,
                actions=["emotion"],
                enforce_detection=True,
                detector_backend="opencv",
                silent=True
            )

            if isinstance(results, list):
                result = results[0]
            else:
                result = results

            predicted = result["dominant_emotion"].lower()

            if predicted in EMOTIONS:
                actual_labels.append(emotion)
                predicted_labels.append(predicted)

        except Exception:
            # Skip images where no face can be analyzed
            continue

print("\n========== EVALUATION RESULTS ==========")
print(f"Successfully evaluated: {len(actual_labels)} images")

if actual_labels:
    accuracy = accuracy_score(actual_labels, predicted_labels)
    print(f"\nAccuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(
        actual_labels,
        predicted_labels,
        labels=EMOTIONS,
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=EMOTIONS
    ))
else:
    print("No images were successfully evaluated.")
