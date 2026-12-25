"""Looks for signs of cheating in one webcam frame.

Objects come from EfficientDet-D0 trained on COCO; faces, identity and head direction come from
the face_recognition library. The heavy imports happen when a model is loaded, so the web app
and its tests can start without them.
"""

from typing import NamedTuple

import cv2
import numpy as np

# COCO class ids that EfficientDet reports.
PERSON, CELL_PHONE, BOOK = 1, 77, 84
BANNED_OBJECTS = {CELL_PHONE: "Cell phone", BOOK: "Book"}

MODEL_SIZE = 512
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

SAME_FACE_DISTANCE = 0.6  # the limit face_recognition recommends
# Slope of the line between the eyes, 15 and 24 degrees. A turned head also slopes it when the camera is above or
# below the eyes, so small slopes are ignored; the change between the two is gradual so the label does not flicker.
LEVEL, TILTED = 0.27, 0.45
DARK_PICTURE = 25  # average brightness, 0 to 255; a rough choice, not a measured one


class Finding(NamedTuple):
    label: str
    confidence: float  # 0 to 1


def letterbox(rgb: np.ndarray, size: int = MODEL_SIZE) -> np.ndarray:
    """Fit an image into the top-left of a square without stretching, then normalise it."""
    scale = size / max(rgb.shape[:2])
    height, width = (max(1, round(side * scale)) for side in rgb.shape[:2])
    square = np.zeros((size, size, 3), np.float32)  # zero is the mean colour after normalising
    square[:height, :width] = (cv2.resize(rgb, (width, height)) / 255.0 - MEAN) / STD
    return square


def head_direction(landmarks: dict) -> Finding:
    """Judge from where the nose sits between the eyes, with left and right as the student sees them.

    Centred means facing the camera. The confidence grows with the turn and reaches 1 when the
    nose is halfway to the outer corner of an eye. When the head is tilted to a shoulder, the
    position is measured along the line between the eyes, so that the tilt does not count as turning.
    """
    image_left = np.array(min(landmarks["left_eye"]), float)
    image_right = np.array(max(landmarks["right_eye"]), float)
    if image_right[0] <= image_left[0]:
        return Finding("Looking Forward", 1.0)
    eye_line = image_right - image_left
    eye_line[1] *= np.clip((abs(eye_line[1]) / eye_line[0] - LEVEL) / (TILTED - LEVEL), 0, 1)
    nose = np.mean(landmarks["nose_tip"], axis=0)
    offset = np.dot(nose - (image_left + image_right) / 2, eye_line) / np.dot(eye_line, eye_line)
    if abs(offset) < 0.1:
        return Finding("Looking Forward", 1.0)
    # The camera image is not mirrored, so the student's left is on the right of the picture.
    label = "Looking Left" if offset > 0 else "Looking Right"
    return Finding(label, min(1.0, abs(offset) / 0.25))


class Detector:
    """Loads the models once. Not thread-safe; the web app calls it under a lock."""

    def __init__(self):
        import face_recognition
        import torch
        from effdet import create_model

        self._torch = torch
        self._faces = face_recognition
        # Downloads the pretrained weights on first use.
        self._model = create_model("tf_efficientdet_d0", bench_task="predict", pretrained=True).eval()

    def objects(self, rgb: np.ndarray) -> list[tuple[int, float]]:
        """(COCO class id, score) for everything found, best first."""
        batch = self._torch.from_numpy(letterbox(rgb).transpose(2, 0, 1)[None])
        with self._torch.no_grad():
            found = self._model(batch)[0].numpy()  # x1, y1, x2, y2, score, class
        return [(int(row[5]), float(row[4])) for row in found]

    def face_boxes(self, rgb: np.ndarray) -> list[tuple]:
        """Faces at least about 80 pixels wide, the size of someone sitting at a webcam.

        The library normally enlarges the picture to find smaller ones, but that also turns up
        faces that are not there. People further back are left to EfficientDet.
        """
        return self._faces.face_locations(rgb, number_of_times_to_upsample=0)

    def encode_face(self, rgb: np.ndarray) -> np.ndarray:
        """Encoding of the single face in a reference photo."""
        boxes = self.face_boxes(rgb)
        if len(boxes) != 1:
            raise ValueError(f"the photo must show exactly one face, found {len(boxes)}")
        return self._faces.face_encodings(rgb, boxes)[0]

    def analyse(self, rgb: np.ndarray, reference: np.ndarray | None = None) -> list[Finding]:
        """Everything suspicious in a frame. ``reference`` is the registered student's face."""
        findings = []
        objects = self.objects(rgb)
        for class_id, label in BANNED_OBJECTS.items():
            scores = [score for found, score in objects if found == class_id]
            if scores:
                findings.append(Finding(label, max(scores)))

        # The second-best person is how sure we are that someone else is there.
        people = sorted((score for found, score in objects if found == PERSON), reverse=True)
        boxes = self.face_boxes(rgb)
        extra_person = 1.0 if len(boxes) > 1 else people[1] if len(people) > 1 else 0.0
        if extra_person:
            findings.append(Finding("Another person", extra_person))

        if not boxes:
            # A covered camera or an unlit room is worth a look, but it does not show that the student left.
            label = "Picture too dark" if rgb.mean() < DARK_PICTURE else "No face visible"
            findings.append(Finding(label, 1.0))
        elif len(boxes) == 1:
            direction = head_direction(self._faces.face_landmarks(rgb, boxes)[0])
            if direction.label != "Looking Forward":
                findings.append(direction)
            if reference is not None:
                encoding = self._faces.face_encodings(rgb, boxes)[0]
                if self._faces.face_distance([reference], encoding)[0] > SAME_FACE_DISTANCE:
                    findings.append(Finding("Face does not match", 1.0))
        return findings
