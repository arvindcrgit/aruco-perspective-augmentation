import cv2
import os
import csv
from pathlib import Path


# ------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "/home/arvind/cv_task1/data/Room with ArUco Markers-20261209"

OUTPUT_DIR = PROJECT_DIR / "/home/arvind/cv_task1/output/dictionary_tests"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------
# 2. AVAILABLE ARUCO DICTIONARIES
# ------------------------------------------------

DICTIONARY_NAMES = [
    "DICT_4X4_50",
    "DICT_4X4_100",
    "DICT_4X4_250",
    "DICT_4X4_1000",

    "DICT_5X5_50",
    "DICT_5X5_100",
    "DICT_5X5_250",
    "DICT_5X5_1000",

    "DICT_6X6_50",
    "DICT_6X6_100",
    "DICT_6X6_250",
    "DICT_6X6_1000",

    "DICT_7X7_50",
    "DICT_7X7_100",
    "DICT_7X7_250",
    "DICT_7X7_1000"
]


# ------------------------------------------------
# 3. LOAD DATASET
# ------------------------------------------------

image_files = []

for extension in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
    image_files.extend(DATA_DIR.rglob(extension))

image_files = sorted(set(image_files))

print("\n========== DATASET ==========")
print("Images found:", len(image_files))


if not image_files:
    raise RuntimeError("No images found inside the data folder.")


# ------------------------------------------------
# 4. CREATE CSV REPORT
# ------------------------------------------------

csv_path = OUTPUT_DIR / "dictionary_results.csv"

results = []


# ------------------------------------------------
# 5. TEST EACH DICTIONARY
# ------------------------------------------------

for dictionary_name in DICTIONARY_NAMES:

    print("\nTesting:", dictionary_name)

    dictionary_id = getattr(
        cv2.aruco,
        dictionary_name
    )

    dictionary = cv2.aruco.getPredefinedDictionary(
        dictionary_id
    )

    parameters = cv2.aruco.DetectorParameters()

    detector = cv2.aruco.ArucoDetector(
        dictionary,
        parameters
    )

    dictionary_output = OUTPUT_DIR / dictionary_name

    dictionary_output.mkdir(
        parents=True,
        exist_ok=True
    )

    total_detections = 0

    unique_ids = set()

    images_with_detections = 0

    # Process every image

    for image_path in image_files:

        image = cv2.imread(str(image_path))

        if image is None:
            print("Could not read:", image_path)
            continue

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        corners, ids, rejected = detector.detectMarkers(gray)

        annotated = image.copy()

        detected_ids = []

        if ids is not None and len(ids) > 0:

            detected_ids = ids.flatten().tolist()

            total_detections += len(detected_ids)

            unique_ids.update(detected_ids)

            images_with_detections += 1

            cv2.aruco.drawDetectedMarkers(
                annotated,
                corners,
                ids
            )

        # Save annotated image

        output_path = dictionary_output / image_path.name

        cv2.imwrite(
            str(output_path),
            annotated
        )

        print(
            image_path.name,
            "->",
            detected_ids
        )

    # Store dictionary results

    results.append({

        "dictionary": dictionary_name,

        "total_detections": total_detections,

        "unique_marker_ids": sorted(unique_ids),

        "number_of_unique_ids": len(unique_ids),

        "images_with_detections": images_with_detections,

        "total_images": len(image_files)

    })


# ------------------------------------------------
# 6. SAVE RESULTS TO CSV
# ------------------------------------------------

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "dictionary",
            "total_detections",
            "unique_marker_ids",
            "number_of_unique_ids",
            "images_with_detections",
            "total_images"
        ]
    )

    writer.writeheader()

    for result in results:

        row = result.copy()

        row["unique_marker_ids"] = str(
            row["unique_marker_ids"]
        )

        writer.writerow(row)


# ------------------------------------------------
# 7. PRINT FINAL REPORT
# ------------------------------------------------

print("\n========== FINAL DICTIONARY REPORT ==========")

for result in results:

    print(
        f"{result['dictionary']}: "
        f"{result['total_detections']} detections, "
        f"{result['number_of_unique_ids']} unique IDs, "
        f"{result['images_with_detections']}/"
        f"{result['total_images']} images"
    )


print("\nResults saved to:", csv_path)