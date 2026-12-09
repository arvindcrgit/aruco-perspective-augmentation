# Marker-Based Perspective-Aware Poster Augmentation Using OpenCV

## 1. Project Overview

This project implements a marker-based image augmentation system using Python and OpenCV.

The objective is to detect an ArUco marker in room photographs and use its four corner coordinates to place a poster onto the same planar surface while adapting it to the camera perspective.

Instead of manually positioning the poster in every image, the system automatically calculates its position and orientation using projective geometry.

The project demonstrates practical applications of:
- Computer Vision
- ArUco marker detection
- Image processing
- Homography estimation
- Perspective transformation
- Image augmentation

## 2. Project Objectives

- Detect ArUco markers in room photographs.
- Identify a suitable ArUco dictionary.
- Extract the four marker corner coordinates.
- Calculate a perspective transformation using homography.
- Position and scale a poster relative to the detected marker.
- Automatically augment multiple images.
- Save the resulting augmented images.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing and computer vision |
| OpenCV ArUco | Fiducial marker detection |
| NumPy | Numerical operations and coordinate calculations |
| Git | Version control |
| Linux / Ubuntu | Development environment |

## 4. Project Structure

```text
cv_task1/
│
├── data/
│   └── Room with ArUco Markers-20261209/
│       └── Room photographs
│
├── docs/
│
├── posters/
│   └── poster.jpg
│
├── src/
│   ├── dictionary_test.py
│   ├── detect_aruco.py
│   └── perspective_transform.py
│
├── output/
│   ├── dictionary_tests/
│   ├── detection/
│   ├── augmented/
│   └── evaluation/
│
├── tests/
│
└── README.md
```

## 5. Implementation Workflow

The project consists of three main processing stages.

### Stage 1: ArUco Dictionary Identification

Different predefined ArUco dictionaries were tested against the input photographs.

The dictionary comparison identified `DICT_6X6_50` as a working dictionary for detecting the marker.

Detection results:

| Metric | Result |
|---|---:|
| Input photographs | 11 |
| Images containing detected markers | 10 |
| Total detections | 10 |
| Unique marker IDs | 1 |
| Detected marker ID | 0 |

The selected dictionary was used for the subsequent detection stage.

### Stage 2: ArUco Marker Detection

The marker detection script processes the room photographs using OpenCV.

For each detected marker, the system extracts four corner coordinates:

- Top-left
- Top-right
- Bottom-right
- Bottom-left

The coordinates are stored in:

`output/detection/marker_coordinates.csv`

Annotated images are also saved to visualize the detected markers.

### Stage 3: Perspective Transformation and Poster Augmentation

The detected marker coordinates are used to calculate a homography.

First, the marker corners are represented in normalized coordinates:

```python
marker_plane = np.array([
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1]
], dtype=np.float32)
```

The normalized marker coordinates are mapped to their corresponding image coordinates using:

```python
homography = cv2.getPerspectiveTransform(
    marker_plane,
    marker_corners
)
```

The poster position is defined relative to the marker centre.

A scale factor controls its dimensions while preserving the original poster aspect ratio.

The poster corners are then projected into the room photograph using:

```python
destination_points = cv2.perspectiveTransform(
    poster_local_corners.reshape(1, 4, 2),
    homography
)
```

Finally, the poster is warped into the camera perspective using:

```python
cv2.warpPerspective()
```

A mask is used to overlay the transformed poster onto the original photograph.

The augmented images are saved in:

`output/augmented/`

## 6. Results

The system successfully generated augmented results for 10 photographs.

One photograph did not contain a detected marker and was therefore excluded from augmentation.

### ArUco Detection

Example detection result:

![ArUco Detection](output/detection/20221115_113319.jpg)

### Before and After Augmentation

| Original Image | Augmented Image |
|---|---|
| ![Original](data/Room%20with%20ArUco%20Markers-20261209/20221115_113319.jpg) | ![Augmented](output/augmented/20221115_113319.jpg) |

The poster placement is calculated automatically using the detected marker coordinates and perspective transformation.

## 7. Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd cv_task1
```

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install numpy opencv-contrib-python
```

## 8. Execution

Run the scripts in the following order.

### Step 1: Test ArUco dictionaries

```bash
python src/dictionary_test.py
```

### Step 2: Detect ArUco markers

```bash
python src/detect_aruco.py
```

This generates marker annotations and the marker coordinate CSV file.

### Step 3: Perform perspective transformation

```bash
python src/perspective_transform.py
```

The augmented images are generated in:

```text
output/augmented/
```

## 9. Important Parameters

The poster dimensions can be adjusted using the scale factor in `perspective_transform.py`:

```python
POSTER_WIDTH_SCALE = 4.0
POSTER_HEIGHT_SCALE = POSTER_WIDTH_SCALE / 1.5
```

Increasing `POSTER_WIDTH_SCALE` increases the poster dimensions while preserving its aspect ratio.

The poster is positioned relative to the centre of the detected ArUco marker.

## 10. Limitations

- The transformation assumes that the poster and ArUco marker lie on the same planar surface.
- The system relies on successful marker detection.
- The current implementation does not estimate real-world dimensions.
- The poster is overlaid as an opaque image; realistic lighting, shadows and occlusion are not simulated.
- The poster placement is marker-relative rather than based on a complete reconstruction of the room geometry.

## 11. Future Improvements

Potential extensions include:

- Real-time poster augmentation using a webcam.
- Automatic estimation of physical dimensions.
- More advanced image blending and lighting adaptation.
- Occlusion handling for realistic augmented reality.
- Multiple marker support.
- Evaluation of transformation accuracy.

## 12. Conclusion

This project demonstrates a practical application of computer vision by combining ArUco marker detection with projective geometry.

Using marker corner coordinates and homography estimation, a poster can be automatically positioned and transformed to match the perspective of multiple room photographs.

The implementation provides a foundation for further exploration of augmented reality, camera geometry and computer-vision applications in automotive and industrial environments.