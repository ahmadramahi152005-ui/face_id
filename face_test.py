from collections import deque
from pathlib import Path
import threading
import time
import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis

KNOWN_FACES_DIR = Path("known_faces")
MODEL_ROOT = Path(".insightface")
MODEL_NAME = "buffalo_s"
SIMILARITY_THRESHOLD = 0.40
FRAME_SCALE = 0.5
DETECTION_INTERVAL = 0.12  # About 8 detection passes per second
ENCODING_INTERVAL = 0.75  # Refresh identity matches about once per second
DETECTION_SIZE = (320, 320)
WORKER_IDLE_SLEEP = 0.01
TARGET_FPS = 60.0


def create_face_app():
    providers = ort.get_available_providers()
    if "DmlExecutionProvider" not in providers:
        raise RuntimeError(
            "DirectML GPU support is unavailable. Install onnxruntime-directml "
            "in this project's virtual environment."
        )

    _configure_directml_sessions()
    face_app = FaceAnalysis(
        name=MODEL_NAME,
        root=str(MODEL_ROOT),
        providers=["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    face_app.prepare(ctx_id=0, det_size=DETECTION_SIZE)
    print("Face recognition is using the DirectML GPU provider.")
    return face_app


def _configure_directml_sessions():
    def directml_options(options):
        options = options or ort.SessionOptions()
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return options

    original_session = ort.InferenceSession

    def create_session(path, sess_options=None, **kwargs):
        if "DmlExecutionProvider" in (kwargs.get("providers") or []):
            sess_options = directml_options(sess_options)
        return original_session(path, sess_options=sess_options, **kwargs)

    ort.InferenceSession = create_session

    from insightface.model_zoo import model_zoo

    original_pickable_init = model_zoo.PickableInferenceSession.__init__

    def initialize_pickable(self, model_path, **kwargs):
        if "DmlExecutionProvider" in (kwargs.get("providers") or []):
            kwargs["sess_options"] = directml_options(kwargs.get("sess_options"))
        original_pickable_init(self, model_path, **kwargs)

    model_zoo.PickableInferenceSession.__init__ = initialize_pickable


def load_known_faces(folder: Path, face_app):
    known_encodings, known_names = [], []
    valid_extensions = {".jpg", ".jpeg", ".png", ".webp"}

    if not folder.exists():
        return known_encodings, known_names

    for item in sorted(folder.iterdir()):
        if item.is_dir():
            # Use the folder name as the person's match name.
            person_name = item.name
            photos = sorted(item.iterdir())
        elif item.is_file():
            # Keep supporting photos stored directly in known_faces.
            person_name = item.stem
            photos = [item]
        else:
            continue

        for photo in photos:
            if not photo.is_file() or photo.suffix.lower() not in valid_extensions:
                continue

            image = cv2.imread(str(photo))
            faces = face_app.get(image) if image is not None else []

            if faces:
                known_encodings.append(
                    faces[0].normed_embedding.astype(np.float32)
                )
                known_names.append(person_name)

    return known_encodings, known_names


def _box_center_dist(box_a, box_b):
    top_a, right_a, bottom_a, left_a = box_a
    top_b, right_b, bottom_b, left_b = box_b
    ca_x, ca_y = (left_a + right_a) * 0.5, (top_a + bottom_a) * 0.5
    cb_x, cb_y = (left_b + right_b) * 0.5, (top_b + bottom_b) * 0.5
    return ((ca_x - cb_x) ** 2 + (ca_y - cb_y) ** 2) ** 0.5

def smooth_boxes(boxes, previous_boxes, alpha=0.35, max_center_distance=160.0):
    if not previous_boxes:
        return list(boxes)

    used_previous = set()
    smoothed = []
    for box in boxes:
        best_index = None
        best_distance = max_center_distance
        for index, previous in enumerate(previous_boxes):
            if index in used_previous:
                continue
            distance = _box_center_dist(box[:4], previous[:4])
            if distance < best_distance:
                best_distance = distance
                best_index = index

        if best_index is None:
            smoothed.append(box)
            continue

        used_previous.add(best_index)
        previous = previous_boxes[best_index]
        coordinates = tuple(
            round((1.0 - alpha) * old + alpha * new)
            for old, new in zip(previous[:4], box[:4])
        )
        smoothed.append((*coordinates, box[4]))

    return smoothed



class CameraStream:
    def __init__(self, index=0, width=1280, height=720, fps=60):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.lock = threading.Lock()
        self.latest_frame = None
        self.running = False
        self.thread = None

    def start(self):
        if not self.cap.isOpened():
            return False
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()
        return True

    def _reader(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.latest_frame = frame

    def read(self):
        with self.lock:
            return None if self.latest_frame is None else self.latest_frame.copy()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        self.cap.release()


class FaceRecognizerWorker:
    def __init__(self, stream: CameraStream, known_encodings, known_names, face_app):
        self.stream = stream
        self.known_encodings = known_encodings
        self.known_names = known_names
        self.face_app = face_app
        self.lock = threading.Lock()
        self.results = []         # (top, right, bottom, left, label)
        self.last_labels = []     # (box_scaled, label) for reuse between full encodings
        self.last_pass_ms = 0.0
        self.last_encode_time = 0.0
        self.running = False
        self.thread = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _match_cached_label(self, box):
        best_label = None
        best_dist = 80.0  # Max pixel distance in scaled coordinates to reuse label
        for prev_box, prev_label in self.last_labels:
            d = _box_center_dist(box, prev_box)
            if d < best_dist:
                best_dist = d
                best_label = prev_label
        return best_label

    def _worker(self):
        inv_scale = 1.0 / FRAME_SCALE
        while self.running:
            if not self.known_encodings:
                time.sleep(0.1)
                continue

            frame = self.stream.read()
            if frame is None:
                time.sleep(WORKER_IDLE_SLEEP)
                continue

            t0 = time.perf_counter()
            small = cv2.resize(frame, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)
            faces = self.face_app.get(small)
            locs = []
            for face in faces:
                left, top, right, bottom = face.bbox.astype(int)
                locs.append(((top, right, bottom, left), face.normed_embedding))

            should_encode = (
                len(locs) > 0
                and (
                    time.perf_counter() - self.last_encode_time >= ENCODING_INTERVAL
                )
            )

            updated = []
            new_cached_labels = []

            if should_encode:
                self.last_encode_time = time.perf_counter()
                for box, enc in locs:
                    top, right, bottom, left = box
                    label = "Unknown"
                    if self.known_encodings:
                        similarities = np.dot(self.known_encodings, enc)
                        idx = int(np.argmax(similarities))
                        score = float(similarities[idx])
                        if score >= SIMILARITY_THRESHOLD:
                            label = f"{self.known_names[idx]} ({score:.2f})"
                    new_cached_labels.append((box, label))
                    updated.append((
                        int(top * inv_scale),
                        int(right * inv_scale),
                        int(bottom * inv_scale),
                        int(left * inv_scale),
                        label,
                    ))
                self.last_labels = new_cached_labels
            else:
                for box, _enc in locs:
                    top, right, bottom, left = box
                    label = self._match_cached_label(box) or "Unknown"
                    new_cached_labels.append((box, label))
                    updated.append((
                        int(top * inv_scale),
                        int(right * inv_scale),
                        int(bottom * inv_scale),
                        int(left * inv_scale),
                        label,
                    ))
                if locs:
                    self.last_labels = new_cached_labels
                else:
                    self.last_labels = []

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self.lock:
                self.results = updated
                self.last_pass_ms = elapsed_ms

            time.sleep(max(0.0, DETECTION_INTERVAL - (time.perf_counter() - t0)))

    def get_snapshot(self):
        with self.lock:
            return list(self.results), self.last_pass_ms

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)


def main():
    face_app = create_face_app()
    known_encodings, known_names = load_known_faces(KNOWN_FACES_DIR, face_app)
    stream = CameraStream(index=1, width=1280, height=720, fps=60)
    if not stream.start():
        print("Could not open camera.")
        return

    worker = FaceRecognizerWorker(stream, known_encodings, known_names, face_app)
    worker.start()

    frame_times = deque(maxlen=30)
    frame_interval = 1.0 / TARGET_FPS
    smoothed_boxes = []

    try:
        while True:
            loop_start = time.perf_counter()

            frame = stream.read()
            if frame is None:
                time.sleep(0.005)
                continue

            boxes, pass_ms = worker.get_snapshot()
            boxes = smooth_boxes(boxes, smoothed_boxes)
            smoothed_boxes = boxes
            for top, right, bottom, left, label in boxes:
                color = (0, 200, 0) if not label.startswith("Unknown") else (0, 0, 220)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (left, max(20, top - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

            now = time.perf_counter()
            frame_times.append(now)
            if len(frame_times) >= 2:
                span = frame_times[-1] - frame_times[0]
                fps_display = (len(frame_times) - 1) / span if span > 0 else 0.0
            else:
                fps_display = 0.0

            cv2.putText(
                frame,
                f"Loop FPS: {fps_display:.1f} | GPU: {pass_ms:.0f} ms",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
            )
            cv2.imshow("Face ID", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            elapsed = time.perf_counter() - loop_start
            sleep_time = frame_interval - elapsed
            if sleep_time > 0.001:
                time.sleep(sleep_time - 0.0005)
    finally:
        worker.stop()
        stream.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
