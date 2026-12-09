import cv2
import csv
from pathlib import Path

# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "/home/arvind/cv_task1/data/Room with ArUco Markers-20261209"

OUTPUT_DIR = PROJECT_DIR / "/home/arvind/cv_task1/output/detection"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Select the ArUco dictionary
# --------------------------------------------------

ARUCO_DICT = cv2.aruco.DICT_6X6_50

aruco_dictionary = cv2.aruco.getPredefinedDictionary(
    ARUCO_DICT
)

detector_parameters = cv2.aruco.DetectorParameters()

detector = cv2.aruco.ArucoDetector(
    aruco_dictionary,
    detector_parameters
)

# --------------------------------------------------
# 3. Find all input images
# --------------------------------------------------

image_extensions = ["*.jpg", "*.jpeg", "*.png"]

image_paths = []

for extension in image_extensions:
    image_paths.extend(DATA_DIR.rglob(extension))

image_paths = sorted(image_paths)

print(f"Total images found: {len(image_paths)}")

# --------------------------------------------------
# 4. Prepare CSV file
# --------------------------------------------------

csv_path = OUTPUT_DIR / "marker_coordinates.csv"

csv_columns = [
    "image",
    "marker_id",
    "image_width",
    "image_height",
    "top_left_x",
    "top_left_y",
    "top_right_x",
    "top_right_y",
    "bottom_right_x",
    "bottom_right_y",
    "bottom_left_x",
    "bottom_left_y",
    "center_x",
    "center_y"
]

# --------------------------------------------------
# 5. Detect markers in every image
# --------------------------------------------------

total_detections = 0

with open(csv_path, "w", newline="") as csv_file:

    writer = csv.DictWriter(
        csv_file,
        fieldnames=csv_columns
    )

    writer.writeheader()

    for image_path in image_paths:

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not load: {image_path}")
            continue

        height, width = image.shape[:2]

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        corners, ids, rejected = detector.detectMarkers(gray)

        print(f"\nImage: {image_path.name}")

        if ids is not None and len(ids) > 0:

            cv2.aruco.drawDetectedMarkers(
                image,
                corners,
                ids
            )

            for i, marker_id in enumerate(ids.flatten()):

                points = corners[i].reshape(4, 2)

                top_left = points[0]
                top_right = points[1]
                bottom_right = points[2]
                bottom_left = points[3]

                center_x = points[:, 0].mean()
                center_y = points[:, 1].mean()

                # Draw marker centre
                cv2.circle(
                    image,
                    (int(center_x), int(center_y)),
                    10,
                    (0, 0, 255),
                    -1
                )

                # Write marker information to CSV
                writer.writerow({
                    "image": image_path.name,
                    "marker_id": int(marker_id),
                    "image_width": width,
                    "image_height": height,

                    "top_left_x": top_left[0],
                    "top_left_y": top_left[1],

                    "top_right_x": top_right[0],
                    "top_right_y": top_right[1],

                    "bottom_right_x": bottom_right[0],
                    "bottom_right_y": bottom_right[1],

                    "bottom_left_x": bottom_left[0],
                    "bottom_left_y": bottom_left[1],

                    "center_x": center_x,
                    "center_y": center_y
                })

                total_detections += 1

                print(f"Marker ID: {marker_id}")
                print(f"Centre: ({center_x:.2f}, {center_y:.2f})")

        else:
            print("No marker detected.")

        # Save annotated image
        output_path = OUTPUT_DIR / image_path.name

        cv2.imwrite(
            str(output_path),
            image
        )

# --------------------------------------------------
# 6. Final summary
# --------------------------------------------------

print("\n========== DETECTION SUMMARY ==========")

print(f"Images processed: {len(image_paths)}")
print(f"Total markers detected: {total_detections}")

print(f"Annotated images saved in: {OUTPUT_DIR}")
print(f"Coordinates saved in: {csv_path}")