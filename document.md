# Real-Time Face Recognition & Attendance Logger

A desktop application built with Python, **InsightFace**, **OpenCV**, and **CustomTkinter** for real-time face detection, identity recognition, and automated CSV logging. The project leverages **DirectML** for GPU acceleration on Windows and uses multi-threading to maintain a smooth, high-FPS video interface.

---

## 📋 Project Overview

This repository contains the core source files for a real-time facial recognition system designed to identify known individuals from a live webcam feed, display their associated metadata, and log attendance/detection events without duplicate spam.

### Key Features
* **GPU-Accelerated Inference:** Utilizes `onnxruntime-directml` with InsightFace's `buffalo_s` model for fast face detection and embedding extraction.
* **Multi-Threaded Pipeline:** Separates camera frame capture (`CameraStream`), AI inference (`FaceRecognizerWorker`), and GUI rendering (`FaceRecognitionUI`) across threads to prevent UI freezing.
* **Performance Optimizations:**
  * Downscales frames during detection (`FRAME_SCALE = 0.5`) to reduce inference latency.
  * Caches identity labels between full embedding passes (`ENCODING_INTERVAL = 0.75s`) to keep CPU/GPU overhead low.
  * Applies exponential moving average smoothing (`smooth_boxes`) to bounding boxes for jitter-free visual tracking.
* **Modern Desktop GUI:** Built with `customtkinter`, allowing live camera selection, real-time similarity threshold adjustment (`0.20` – `0.80`), and instant display of matched user details.
* **Automated CSV Logging:** Records timestamps, matched labels, full names, IDs, and similarity scores to `detection_log.csv` with a built-in 30-second cooldown per person.

---

## 📂 Repository Structure

```text
├── UI.py               # Main GUI entry point, metadata lookup, and CSV logging logic
├── face_test.py        # Core computer vision engine, DirectML setup, and threaded workers
├── demo_data.json      # Database mapping folder/match names to full person details
├── known_faces/        # (User-created) Directory containing reference images for recognition
├── .insightface/       # (Auto-generated) Local cache for downloaded InsightFace models
└── detection_log.csv   # (Auto-generated) Output log of detected individuals
```

### File Breakdown

1. **`face_test.py` (Core Recognition Engine)**
   * Configures ONNX Runtime to use `DmlExecutionProvider` with sequential execution and disabled memory patterns for DirectML stability.
   * `load_known_faces()`: Scans `known_faces/` (supporting both per-person subdirectories and standalone image files) to pre-compute normalized face embeddings.
   * `CameraStream`: Continuously reads frames in a background thread using DirectShow (`cv2.CAP_DSHOW`) and MJPG compression.
   * `FaceRecognizerWorker`: Runs periodic detection and cosine similarity matching (via dot product on normalized embeddings) against known faces.
   * *Note:* Can also be run standalone (`python face_test.py`) for a lightweight OpenCV window displaying loop FPS and GPU inference time.

2. **`UI.py` (Graphical User Interface & Logger)**
   * Wraps the recognition engine in a dark-mode `customtkinter` window.
   * Loads `demo_data.json` into a case-insensitive lookup dictionary keyed by `match_name`.
   * Dynamically updates `face.SIMILARITY_THRESHOLD` via an interactive slider.
   * Appends detection events to `detection_log.csv` while enforcing `LOG_COOLDOWN_SECONDS = 30` to prevent redundant entries.

3. **`demo_data.json` (Person Metadata)**
   * Maps the identifier name used in `known_faces/` to formal records:
     ```json
     [
       {
         "match_name": "Ahmad",
         "person_name": "Ahmad Al-Ramahi",
         "Person_id": "202320173"
       }
     ]
     ```

---

## ⚙️ Prerequisites & Installation

### System Requirements
* **OS:** Windows 10/11 (Required for `DmlExecutionProvider` and `cv2.CAP_DSHOW`)
* **Python:** Python 3.9 – 3.11 recommended
* **Hardware:** DirectX 12 compatible GPU and a connected webcam

### Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/your-repo-name.git
   cd your-repo-name
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install required dependencies:**
   ```bash
   pip install opencv-python numpy insightface onnxruntime-directml customtkinter pillow
   ```
   *(Note: Ensure standard `onnxruntime` is not installed alongside `onnxruntime-directml` to avoid provider conflicts.)*

---

## 🚀 Usage

### 1. Add Reference Faces
Create a `known_faces` folder in the project root directory. You can organize reference photos in two ways:
* **By Subfolder (Recommended for multiple angles):**
  ```text
  known_faces/
  └── Ahmad/
      ├── photo1.jpg
      └── photo2.png
  ```
* **By Single Image:**
  ```text
  known_faces/
  └── Ahmad.jpg
  ```
*(Supported formats: `.jpg`, `.jpeg`, `.png`, `.webp`)*

### 2. Configure Metadata
Ensure each person's folder/file name matches a `"match_name"` entry in `demo_data.json` so their full name and ID appear in the UI and CSV log.

### 3. Run the Application
Launch the full GUI application:
```bash
python UI.py
```
1. Enter your **Camera number** (usually `0` for built-in webcams or `1` for external USB cameras).
2. Click **Start** and wait a few seconds for the `buffalo_s` model to initialize.
3. Adjust the **Match threshold** slider if needed (default is `0.40`; higher values require stricter facial similarity).
4. Click **Stop** or close the window to safely release the camera thread.

---

## 📊 Output Log Format

When faces are detected, `detection_log.csv` is automatically created and populated with the following columns:

| Column | Description | Example |
| :--- | :--- | :--- |
| `timestamp` | ISO-8601 local timestamp | `2026-12-16T23:05:12+03:00` |
| `match_label` | Detected name and similarity score | `Ahmad (0.68)` |
| `person_name` | Full name from `demo_data.json` | `Ahmad Al-Ramahi` |
| `person_id` | ID from `demo_data.json` | `202320173` |
| `similarity` | Cosine similarity score (`0.0` – `1.0`) | `0.68` |
