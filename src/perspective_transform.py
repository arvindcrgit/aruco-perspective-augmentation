import cv2
from pathlib import Path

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