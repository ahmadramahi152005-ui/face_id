import json
import threading
import tkinter as tk
from pathlib import Path
import customtkinter as ctk
import cv2
from PIL import Image, ImageTk
import face_test as face
import csv
import time
from datetime import datetime

PROJECT_DIR = Path(__file__).resolve().parent

# Make paths independent of the folder you launch the program from.
face.KNOWN_FACES_DIR = PROJECT_DIR / "known_faces"
face.MODEL_ROOT = PROJECT_DIR / ".insightface"
DATA_FILE = PROJECT_DIR / "demo_data.json"
LOG_FILE = PROJECT_DIR / "detection_log.csv"
LOG_COOLDOWN_SECONDS = 30


def load_demo_data():
    """Load the JSON records and index them by the face-folder name."""
    with DATA_FILE.open(encoding="utf-8") as file:
        records = json.load(file)

    return {
        record["match_name"].strip().casefold(): record
        for record in records
    }


class FaceRecognitionUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Recognition")
        self.root.geometry("1000x720")
        self.root.minsize(800, 600)

        self.stream = None
        self.worker = None
        self.smoothed_boxes = []

        self.camera_number = tk.StringVar(value="0")
        self.threshold_value = face.SIMILARITY_THRESHOLD
        self.status = tk.StringVar(value="Ready")

        try:
            self.people_by_match = load_demo_data()
            self.data_error = None
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
            self.people_by_match = {}
            self.data_error = str(error)

        # Top controls
        controls = ctk.CTkFrame(root, corner_radius=14)
        controls.pack(fill="x", padx=18, pady=(18, 10))

        ctk.CTkLabel(
            controls,
            text="Camera number",
        ).pack(side="left", padx=(14, 6), pady=12)

        ctk.CTkEntry(
            controls,
            textvariable=self.camera_number,
            width=70,
        ).pack(side="left", padx=4, pady=12)

        self.start_button = ctk.CTkButton(
            controls,
            text="Start",
            command=self.start_clicked,
        )
        self.start_button.pack(side="left", padx=8, pady=12)

        self.stop_button = ctk.CTkButton(
            controls,
            text="Stop",
            command=self.stop_clicked,
            state="disabled",
            fg_color="#b42318",
            hover_color="#8f1d14",
        )
        self.stop_button.pack(side="left", padx=4, pady=12)

        ctk.CTkLabel(
            controls,
            text="Match threshold",
        ).pack(side="left", padx=(20, 6), pady=12)

        self.threshold_slider = ctk.CTkSlider(
            controls,
            from_=0.20,
            to=0.80,
            number_of_steps=30,
            command=self.threshold_changed,
            width=160,
        )
        self.threshold_slider.set(self.threshold_value)
        self.threshold_slider.pack(side="left", padx=6, pady=12)

        self.threshold_label = ctk.CTkLabel(
            controls,
            text=f"{self.threshold_value:.2f}",
            width=40,
        )
        self.threshold_label.pack(side="left", padx=(2, 12), pady=12)

        # Status and person information
        self.status_label = ctk.CTkLabel(
            root,
            textvariable=self.status,
            anchor="w",
        )
        self.status_label.pack(fill="x", padx=22, pady=(0, 4))

        self.person_info_label = ctk.CTkLabel(
            root,
            text="Person details will appear here",
            anchor="w",
            justify="left",
        )
        self.person_info_label.pack(fill="x", padx=22, pady=(0, 8))

        # Rounded card surrounding the video preview
        self.video_card = ctk.CTkFrame(
            root,
            corner_radius=22,
            border_width=1,
            fg_color=("#f8fafc", "#111827"),
        )
        self.video_card.pack(
            fill="both",
            expand=True,
            padx=18,
            pady=(4, 18),
        )

        self.video_label = ctk.CTkLabel(
            self.video_card,
            text="Press Start",
            corner_radius=12,
            fg_color="transparent",
        )
        self.video_label.pack(
            fill="both",
            expand=True,
            padx=12,
            pady=12,
        )

        if self.data_error:
            self.status.set(f"Could not load demo_data.json: {self.data_error}")

        self.root.protocol("WM_DELETE_WINDOW", self.close_window)
        self.root.after(30, self.update_video)

        self.last_log_time = {}

        if not LOG_FILE.exists():
            with LOG_FILE.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow([
                    "timestamp",
                    "match_label",
                    "person_name",
                    "person_id",
                    "similarity",
                ])

    def log_person(self, label, person):
        match_name = label.rsplit(" (", 1)[0].strip()
        now = time.monotonic()

        # Avoid writing a row for this label more often than every 30 seconds.
        if now - self.last_log_time.get(match_name, 0) < LOG_COOLDOWN_SECONDS:
            return

        similarity = ""
        if label.endswith(")") and " (" in label:
            similarity = label.rsplit(" (", 1)[1][:-1]

        if person:
            person_name = person.get("person_name", "")
            person_id = person.get("person_id", person.get("Person_id", ""))
        elif label.startswith("Unknown"):
            person_name = "Unknown"
            person_id = ""
        else:
            person_name = "No JSON record"
            person_id = ""

        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

        with LOG_FILE.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                timestamp,
                label,
                person_name,
                person_id,
                similarity,
            ])

        self.last_log_time[match_name] = now
    
    def threshold_changed(self, value):
        """Update the match threshold used by face_test.py."""
        self.threshold_value = float(value)
        face.SIMILARITY_THRESHOLD = self.threshold_value
        self.threshold_label.configure(text=f"{self.threshold_value:.2f}")

    def start_clicked(self):
        """Start model loading and camera setup without freezing the UI."""
        try:
            camera_index = int(self.camera_number.get())
        except ValueError:
            self.status.set("Camera number must be a whole number, such as 0 or 1.")
            return

        self.start_button.configure(state="disabled")
        self.status.set("Loading model and known-face photos…")

        threading.Thread(
            target=self.start_pipeline,
            args=(camera_index,),
            daemon=True,
        ).start()

    def start_pipeline(self, camera_index):
        """Create the model, load reference faces, then start the camera worker."""
        stream = None
        worker = None

        try:
            face_app = face.create_face_app()
            encodings, names = face.load_known_faces(
                face.KNOWN_FACES_DIR,
                face_app,
            )

            stream = face.CameraStream(
                index=camera_index,
                width=1920, # 1280
                height=1080, # 720
                fps=60,
            )

            if not stream.start():
                stream.stop()
                raise RuntimeError(f"Could not open camera {camera_index}.")

            worker = face.FaceRecognizerWorker(
                stream,
                encodings,
                names,
                face_app,
            )
            worker.start()

            self.stream = stream
            self.worker = worker

            self.root.after(
                0,
                lambda: self.pipeline_started(len(encodings)),
            )

        except Exception as error:
            if worker is not None:
                worker.stop()
            if stream is not None:
                stream.stop()

            self.root.after(
                0,
                lambda message=str(error): self.pipeline_failed(message),
            )

    def pipeline_started(self, photo_count):
        self.stop_button.configure(state="normal")

        if photo_count == 0:
            self.status.set(
                "Camera running, but no reference faces loaded. Check known_faces."
            )
        else:
            self.status.set(
                f"Camera running. Loaded {photo_count} reference photos."
            )

    def pipeline_failed(self, message):
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.status.set(f"Could not start: {message}")

    def update_video(self):
        """Read the latest frame, draw results, and refresh the preview."""
        stream = self.stream
        worker = self.worker

        if stream is not None and worker is not None:
            frame = stream.read()

            if frame is not None:
                boxes, _pass_time_ms = worker.get_snapshot()
                boxes = face.smooth_boxes(boxes, self.smoothed_boxes)
                self.smoothed_boxes = boxes

                matched_details = []

                for top, right, bottom, left, label in boxes:
                    color = (
                        (0, 200, 0)
                        if not label.startswith("Unknown")
                        else (0, 0, 220)
                    )

                    cv2.rectangle(
                        frame,
                        (left, top),
                        (right, bottom),
                        color,
                        2,
                    )

                    cv2.putText(
                        frame,
                        label,
                        (left, max(20, top - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                    )

                    person = None
                    if not label.startswith("Unknown"):
                        match_name = (
                            label.rsplit(" (", 1)[0]
                            .strip()
                            .casefold()
                        )
                        person = self.people_by_match.get(match_name)

                        if person:
                            person_id = person.get(
                                "person_id",
                                person.get("Person_id", ""),
                            )
                            matched_details.append(
                                f"{person['person_name']} | ID: {person_id}"
                            )
                    self.log_person(label, person)

                if matched_details:
                    details_text = "\n".join(dict.fromkeys(matched_details))
                elif boxes:
                    details_text = (
                        "Face detected, but no matching JSON record was found."
                    )
                else:
                    details_text = "No face detected."

                self.person_info_label.configure(text=details_text)

                # OpenCV gives BGR; Tkinter image widgets expect RGB.
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb_frame)
                image.thumbnail((1920, 1080)) #960x540

                photo = ImageTk.PhotoImage(image=image)
                self.video_label.configure(image=photo, text="")
                self.video_label.image = photo

        self.root.after(30, self.update_video)

    def stop_clicked(self):
        self.stop_button.configure(state="disabled")
        self.status.set("Stopping camera…")

        threading.Thread(
            target=self.stop_pipeline,
            daemon=True,
        ).start()

    def stop_pipeline(self):
        worker = self.worker
        stream = self.stream

        self.worker = None
        self.stream = None
        self.smoothed_boxes = []

        if worker is not None:
            worker.stop()

        if stream is not None:
            stream.stop()

        self.root.after(0, self.pipeline_stopped)

    def pipeline_stopped(self):
        self.video_label.configure(image=None, text="Press Start")
        self.video_label.image = None
        self.person_info_label.configure(
            text="Person details will appear here"
        )
        self.start_button.configure(state="normal")
        self.status.set("Stopped")

    def close_window(self):
        """Stop the camera and recognition worker before closing."""
        worker = self.worker
        stream = self.stream

        self.worker = None
        self.stream = None

        if worker is not None:
            worker.stop()

        if stream is not None:
            stream.stop()

        self.root.destroy()


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")

    window = ctk.CTk()
    app = FaceRecognitionUI(window)
    window.mainloop()