
import os
import csv
from collections import Counter
from deepface import DeepFace

# Dataset folder path
DATASET_PATH = r"C:\IMAGE\LNS Human Face Dataset\LNS Human Face Dataset\LNSONI Human Face Dataset"

# Output files
CSV_FILE = "lns_dataset_results.csv"
ERROR_FILE = "lns_dataset_errors.csv"

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

def main():
    if not os.path.isdir(DATASET_PATH):
        print("ERROR: Dataset folder not found!")
        print("Check DATASET_PATH in this file.")
        return

    images = [
        os.path.join(DATASET_PATH, name)
        for name in os.listdir(DATASET_PATH)
        if name.lower().endswith(VALID_EXTENSIONS)
        and os.path.isfile(os.path.join(DATASET_PATH, name))
    ]

    print(f"Total images found: {len(images)}")
    print("Starting face and emotion analysis...")
    print("Please wait; processing may take time.\n")

    emotion_counts = Counter()
    faces_detected = 0
    faces_not_detected = 0
    failed_images = 0

    with open(CSV_FILE, "w", newline="", encoding="utf-8-sig") as result_file, \
         open(ERROR_FILE, "w", newline="", encoding="utf-8-sig") as error_file:

        results = csv.writer(result_file)
        errors = csv.writer(error_file)

        results.writerow([
            "image_name", "face_detected",
            "predicted_emotion", "confidence_percent"
        ])
        errors.writerow(["image_name", "error"])

        for index, image_path in enumerate(images, start=1):
            image_name = os.path.basename(image_path)

            try:
                analysis = DeepFace.analyze(
                    img_path=image_path,
                    actions=["emotion"],
                    detector_backend="opencv",
                    enforce_detection=True,
                    silent=True
                )

                if isinstance(analysis, dict):
                    analysis = [analysis]

                detected_faces = [
                    face for face in analysis
                    if face.get("region", {}).get("w", 0) > 0
                ]

                if not detected_faces:
                    faces_not_detected += 1
                    results.writerow([image_name, "No", "", ""])
                else:
                    faces_detected += 1

                    # Save the strongest predicted emotion for the first face
                    face = detected_faces[0]
                    emotion_scores = face.get("emotion", {})
                    emotion = face.get("dominant_emotion", "unknown")
                    confidence = emotion_scores.get(emotion, 0)

                    emotion_counts[emotion] += 1

                    results.writerow([
                        image_name,
                        "Yes",
                        emotion,
                        round(float(confidence), 2)
                    ])

            except Exception as exc:
                failed_images += 1
                faces_not_detected += 1
                results.writerow([image_name, "No", "", ""])
                errors.writerow([image_name, str(exc)[:300]])

            if index % 100 == 0 or index == len(images):
                print(
                    f"Progress: {index}/{len(images)} | "
                    f"Faces found: {faces_detected} | "
                    f"Failed/no face: {faces_not_detected}"
                )

    print("\n========== DATASET TEST SUMMARY ==========")
    print(f"Total images: {len(images)}")
    print(f"Images with detected faces: {faces_detected}")
    print(f"No face / failed analysis: {faces_not_detected}")
    print(f"Errors: {failed_images}")

    print("\nPredicted emotion counts:")
    for emotion, count in emotion_counts.most_common():
        print(f"{emotion}: {count}")

    print(f"\nResults saved to: {os.path.abspath(CSV_FILE)}")
    print(f"Error details saved to: {os.path.abspath(ERROR_FILE)}")
    print("\nNote: These are predictions, not accuracy scores.")
    
if __name__ == "__main__":
    main()
