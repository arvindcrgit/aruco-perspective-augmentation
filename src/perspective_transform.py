import cv2
from pathlib import Path
import csv
import numpy as np

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "Room with ArUco Markers-20261209"
POSTER_PATH = PROJECT_DIR / "posters" / "poster.jpg"
COORDINATES_PATH = PROJECT_DIR / "output" / "detection" / "marker_coordinates.csv"
OUTPUT_DIR = PROJECT_DIR / "output" / "augmented"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load poster
poster = cv2.imread(str(POSTER_PATH))

if poster is None:
    raise FileNotFoundError(f"Poster not found: {POSTER_PATH}")

poster_height, poster_width = poster.shape[:2]

print(f"Poster loaded successfully: {poster_width} x {poster_height}")
print(f"Output directory: {OUTPUT_DIR}")




# Read ArUco marker coordinates
with open(COORDINATES_PATH, newline="") as file:
    marker_rows = list(csv.DictReader(file))

print(f"\nMarker records found: {len(marker_rows)}")


# Configure poster size
POSTER_WIDTH_SCALE = 6.0
POSTER_HEIGHT_SCALE = POSTER_WIDTH_SCALE / 1.5

# Centre poster on ArUco marker
center_x, center_y = 0.5, 0.5

half_width = POSTER_WIDTH_SCALE / 2
half_height = POSTER_HEIGHT_SCALE / 2

poster_local_corners = np.array([
    [center_x - half_width, center_y - half_height],
    [center_x + half_width, center_y - half_height],
    [center_x + half_width, center_y + half_height],
    [center_x - half_width, center_y + half_height]
], dtype=np.float32)

# Display detected marker information

for row in marker_rows:

    image_name = row["image"]
    room = cv2.imread(str(DATA_DIR / image_name))

    if room is None:
        print(f"Could not load image: {image_name}")
        continue

    # Extract detected ArUco marker corners
    marker_corners = np.array([
        [float(row["top_left_x"]), float(row["top_left_y"])],
        [float(row["top_right_x"]), float(row["top_right_y"])],
        [float(row["bottom_right_x"]), float(row["bottom_right_y"])],
        [float(row["bottom_left_x"]), float(row["bottom_left_y"])]
    ], dtype=np.float32)

    # Normalized marker coordinates
    marker_plane = np.array([
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1]
    ], dtype=np.float32)

    # Calculate homography
    homography = cv2.getPerspectiveTransform(
        marker_plane,
        marker_corners
    )

    # Project poster corners into room image
    destination_points = cv2.perspectiveTransform(
        poster_local_corners.reshape(1, 4, 2),
        homography
    ).reshape(4, 2)


    # Original poster corners
source_points = np.array([
    [0, 0],
    [poster_width - 1, 0],
    [poster_width - 1, poster_height - 1],
    [0, poster_height - 1]
], dtype=np.float32)

# Calculate poster transformation
poster_homography = cv2.getPerspectiveTransform(
    source_points,
    destination_points.astype(np.float32)
)

# Warp poster into room perspective
room_height, room_width = room.shape[:2]

warped_poster = cv2.warpPerspective(
    poster,
    poster_homography,
    (room_width, room_height)
)

# Create poster mask
original_mask = np.full(
    (poster_height, poster_width), 255, dtype=np.uint8
)

warped_mask = cv2.warpPerspective(
    original_mask,
    poster_homography,
    (room_width, room_height)
)

# Overlay poster onto room image
result = room.copy()
result[warped_mask > 0] = warped_poster[warped_mask > 0]

# Save augmented image
output_path = OUTPUT_DIR / image_name
cv2.imwrite(str(output_path), result)

print(f"Augmented image saved: {output_path}")
print(f"\nHomography calculated for: {image_name}")
print("Poster destination corners:")

for i, point in enumerate(destination_points):
        print(f"P{i + 1}: ({point[0]:.2f}, {point[1]:.2f})")




