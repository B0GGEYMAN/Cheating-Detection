"""Checks the real models on a public-domain NASA portrait. Skipped when they are not installed."""

import numpy as np
import pytest

pytest.importorskip("effdet")
pytest.importorskip("face_recognition")
data = pytest.importorskip("skimage.data")

from detector import PERSON, Detector  # noqa: E402


@pytest.fixture(scope="module")
def detector():
    return Detector()


@pytest.fixture(scope="module")
def portrait():
    return np.ascontiguousarray(data.astronaut())


def test_finds_a_person(detector, portrait):
    assert max(score for found, score in detector.objects(portrait) if found == PERSON) > 0.5


def test_registered_student_is_recognised(detector, portrait):
    labels = {f.label for f in detector.analyse(portrait, detector.encode_face(portrait)) if f.confidence >= 0.7}
    assert not labels & {"No face visible", "Another person", "Face does not match", "Cell phone"}


def test_a_different_face_is_reported(detector, portrait):
    stranger = -detector.encode_face(portrait)
    assert "Face does not match" in {f.label for f in detector.analyse(portrait, stranger)}


def test_a_second_person_is_reported(detector, portrait):
    pair = np.hstack([portrait, portrait])
    assert ("Another person", 1.0) in detector.analyse(pair)


def test_an_empty_room_is_reported(detector):
    labels = {f.label for f in detector.analyse(np.full((480, 640, 3), 200, np.uint8)) if f.confidence >= 0.7}
    assert labels == {"No face visible"}
