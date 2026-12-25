"""Web app tests. A stand-in detector is used, so no model is needed."""

import io
import ssl
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

import app as guardian
from detector import Detector, Finding, head_direction, letterbox

JPEG = cv2.imencode(".jpg", np.full((48, 64, 3), 128, np.uint8))[1].tobytes()
ASHA = {"student_id": "S1", "student_name": "Asha Rao", "student_email": "asha@example.com"}
BEN = {"student_id": "S2", "student_name": "Ben", "student_email": "ben@example.com"}


class FakeDetector:
    def __init__(self):
        self.findings = []
        self.references = []

    def encode_face(self, image):
        return np.ones(128)

    def analyse(self, image, reference=None):
        self.references.append(reference)
        return self.findings


@pytest.fixture
def detector():
    return FakeDetector()


@pytest.fixture
def web(tmp_path, detector):
    return guardian.create_app(tmp_path, detector)


@pytest.fixture
def client(web):
    assert web.test_cli_runner().invoke(args=["add-student", "S1", "Asha Rao", "asha@example.com"]).exit_code == 0
    return web.test_client()


@pytest.fixture
def other(web, client):
    """A second student, already verified."""
    web.test_cli_runner().invoke(args=["add-student", *BEN.values()])
    other = web.test_client()
    assert other.post("/verify_student", json=BEN).status_code == 200
    return other


def send(client, data=JPEG):
    return client.post("/analyze_frame", data=data, content_type="image/jpeg")


def labels(client):
    return [row["label"] for row in client.get("/detections").json]


def test_page_loads(client):
    page = client.get("/").text
    assert 'value="0.7"' in page and page.rstrip().endswith("</html>")


def test_verification(client):
    assert client.post("/verify_student", json=ASHA | {"student_name": "asha rao"}).status_code == 200
    for wrong in (ASHA | {"student_id": "S2"}, ASHA | {"student_email": "x@example.com"}, {}, []):
        assert client.post("/verify_student", json=wrong).status_code == 403


def test_signing_in_returns_the_students_threshold(client):
    assert client.post("/verify_student", json=ASHA).json["threshold"] == guardian.DEFAULT_THRESHOLD
    client.post("/set_threshold", json={"threshold": 0.5})
    assert client.post("/verify_student", json=ASHA).json["threshold"] == 0.5


def test_wrong_guesses_do_not_stop_a_signed_in_student_from_restarting(web, client):
    client.post("/verify_student", json=ASHA)
    stranger = web.test_client()
    for _ in range(guardian.MAX_FAILURES):
        stranger.post("/verify_student", json=ASHA | {"student_name": "?"})
    assert stranger.post("/verify_student", json=ASHA).status_code == 429
    assert client.post("/verify_student", json=ASHA).status_code == 200


@pytest.mark.parametrize("student_id", ["\ud800", "S1\0", "x" * 100_000, ["S1"], None, 1e400])
def test_strange_student_ids_are_refused(client, student_id):
    assert client.post("/verify_student", json=ASHA | {"student_id": student_id}).status_code == 403


def test_guessing_a_students_details_is_slowed_down(client, other, monkeypatch):
    for guess in range(guardian.MAX_FAILURES):
        assert client.post("/verify_student", json=ASHA | {"student_email": f"{guess}@example.com"}).status_code == 403
    assert client.post("/verify_student", json=ASHA).status_code == 429
    assert other.post("/verify_student", json=BEN).status_code == 200  # only the guessed id has to wait
    monkeypatch.setattr(guardian, "FAILURE_WINDOW", 0)
    assert client.post("/verify_student", json=ASHA).status_code == 200


def test_frames_and_events_need_a_verified_student(client):
    assert send(client).status_code == 401
    assert client.get("/detections").status_code == 401


def test_event_is_confirmed_logged_once_and_saved(client, detector, tmp_path):
    client.post("/verify_student", json=ASHA)
    detector.findings = [Finding("Cell phone", 0.9)]
    assert send(client).json == {"findings": [{"label": "Cell phone", "confidence": 0.9}]}
    assert labels(client) == []  # one frame is not enough
    send(client), send(client)
    assert labels(client) == ["Cell phone"]
    assert len(list((tmp_path / "frames").iterdir())) == 1


def test_verifying_again_does_not_reset_what_was_seen(client, detector):
    detector.findings = [Finding("Cell phone", 0.9)]
    for _ in range(6):
        client.post("/verify_student", json=ASHA)
        send(client)
    assert labels(client) == ["Cell phone"]


def test_a_student_has_one_picture_checked_at_a_time(web, client, other, detector):
    client.post("/verify_student", json=ASHA)
    started, release = threading.Event(), threading.Event()

    def slow_analyse(image, reference=None):
        started.set()
        release.wait(5)
        return []

    detector.analyse = slow_analyse
    answers = []
    first = threading.Thread(target=lambda: answers.append(send(client).status_code))
    first.start()
    assert started.wait(5)
    second_tab = web.test_client()
    assert second_tab.post("/verify_student", json=ASHA).status_code == 200  # does not wait for the models
    assert send(second_tab).status_code == 429
    release.set()
    first.join()
    assert answers == [200] and send(second_tab).status_code == 200


def test_a_stalled_upload_does_not_block_the_next_picture(web, client):
    client.post("/verify_student", json=ASHA)
    reading, release = threading.Event(), threading.Event()

    class Stalled(io.BytesIO):
        def readinto(self, buffer):
            reading.set()
            release.wait(5)
            return super().readinto(buffer)

    stalled_tab = web.test_client()
    stalled_tab.post("/verify_student", json=ASHA)
    first = threading.Thread(target=lambda: stalled_tab.post("/analyze_frame", input_stream=Stalled(JPEG)))
    first.start()
    assert reading.wait(5)
    answer = send(client).status_code
    release.set()
    first.join()
    assert answer == 200


def test_the_next_picture_is_checked_after_a_failed_one(client, detector):
    client.post("/verify_student", json=ASHA)
    working = detector.analyse
    detector.analyse = lambda image, reference=None: 1 / 0
    assert send(client).status_code == 500
    detector.analyse = working
    assert send(client, b"not an image").status_code == 400
    assert send(client).status_code == 200


def test_event_time_is_when_the_picture_arrived(client, detector, tmp_path, monkeypatch):
    clock = [guardian.datetime.datetime(2026, 1, 2, 9, 59, 58)]

    class Clock(guardian.datetime.datetime):
        @classmethod
        def now(cls):
            return clock[0]

    def slow_analyse(image, reference=None):
        clock[0] += guardian.datetime.timedelta(seconds=5)
        return [Finding("Book", 0.9)]

    client.post("/verify_student", json=ASHA)
    monkeypatch.setattr(guardian.datetime, "datetime", Clock)
    detector.analyse = slow_analyse
    send(client), send(client)
    assert client.get("/detections").json[0]["timestamp"] == "2026-01-02 10:00:03"
    assert [frame.name for frame in (tmp_path / "frames").iterdir()] == ["S1-20260102-100003-000000.jpg"]


def test_threshold_decides_what_counts(client, detector):
    client.post("/verify_student", json=ASHA)
    detector.findings = [Finding("Book", 0.6)]
    assert send(client).json == {"findings": []}
    assert client.post("/set_threshold", json={"threshold": 0.5}).status_code == 200
    assert len(send(client).json["findings"]) == 1


def test_threshold_is_changed_only_by_the_student_it_applies_to(web, client, other, detector):
    client.post("/verify_student", json=ASHA)
    assert web.test_client().post("/set_threshold", json={"threshold": 1}).status_code == 401
    assert other.post("/set_threshold", json={"threshold": 1}).status_code == 200
    assert 'value="1.0"' in other.get("/").text and 'value="0.7"' in client.get("/").text
    detector.findings = [Finding("Cell phone", 0.9)]
    assert send(other).json == {"findings": []}
    assert len(send(client).json["findings"]) == 1


@pytest.mark.parametrize("value", [-0.1, 1.1, "0.5", None, True, float("nan")])
def test_bad_thresholds_are_refused(client, value):
    client.post("/verify_student", json=ASHA)
    assert client.post("/set_threshold", json={"threshold": value}).status_code == 400


@pytest.mark.parametrize("data", [b"", b"not an image"])
def test_bad_frames_are_refused(client, data):
    client.post("/verify_student", json=ASHA)
    assert send(client, data).status_code == 400


def test_huge_frames_do_not_reach_the_models(client, detector):
    client.post("/verify_student", json=ASHA)
    huge = cv2.imencode(".jpg", np.zeros((3000, 4000, 3), np.uint8))[1].tobytes()
    assert send(client, huge).status_code == 400
    assert detector.references == []


@pytest.mark.parametrize("width, height, read", [(8192, 6144, True), (8000, 8000, False)])
def test_a_50_megapixel_photo_is_read_but_a_larger_image_is_not_decoded(width, height, read):
    image = cv2.imencode(".png", np.zeros((height, width), np.uint8))[1].tobytes()
    assert len(image) < 200_000  # small files can unpack to a lot
    # OpenCV reads its limit when it is first imported, so this needs a new process.
    code = "import app, sys; print(app.read_image(sys.stdin.buffer.read()) is not None)"
    run = subprocess.run([sys.executable, "-c", code], input=image, capture_output=True, cwd=Path(guardian.__file__).parent)
    assert run.stdout.decode().strip() == str(read), run.stderr.decode()


def test_students_see_only_their_own_events(client, other, detector):
    client.post("/verify_student", json=ASHA)
    detector.findings = [Finding("Book", 0.9)]
    send(client), send(client)
    assert labels(client) == ["Book"] and labels(other) == []


def test_photo_is_used_for_matching(web, detector, tmp_path):
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(JPEG)
    add = web.test_cli_runner().invoke
    assert add(args=["add-student", "S1", "Asha Rao", "asha@example.com", "--photo", str(photo)]).exit_code == 0
    client = web.test_client()
    client.post("/verify_student", json=ASHA)
    send(client)
    assert detector.references[0] is not None


def test_add_student_refuses_bad_and_repeated_ids(web, client):
    add = web.test_cli_runner().invoke
    assert add(args=["add-student", "../S3", "Eve", "eve@example.com"]).exit_code != 0
    assert "already registered" in add(args=["add-student", "S1", "Eve", "eve@example.com"]).output


def test_mail_password_is_sent_only_to_a_checked_server(monkeypatch):
    calls = []

    class FakeSMTP:
        def __init__(self, host, port, timeout):
            calls.append((host, port))

        def __enter__(self):
            return self

        def __exit__(self, *error):
            pass

        def starttls(self, context=None):
            calls.append(context and (context.verify_mode, context.check_hostname))

        def login(self, user, password):
            calls.append((user, password))

        def send_message(self, mail):
            calls.append((mail["To"], mail["Subject"]))

    monkeypatch.setattr(guardian.smtplib, "SMTP", FakeSMTP)
    settings = {"EMAIL_HOST": "mail.example.com", "ADMIN_EMAIL": "admin@example.com", "EMAIL_USER": "u", "EMAIL_PASSWORD": "p"}
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("EMAIL_PORT", raising=False)
    guardian.send_email_alert("Check S1", "Book (0.90)")
    assert calls == [("mail.example.com", 587), (ssl.CERT_REQUIRED, True), ("u", "p"), ("admin@example.com", "Check S1")]


def test_event_filter():
    events, phone = guardian.EventFilter(), [Finding("Cell phone", 0.9)]
    assert events.update(phone, 0) == []
    assert events.update([], 2) == []  # a gap starts the count again
    assert events.update(phone, 4) == []
    assert events.update(phone, 6) == phone
    assert events.update(phone, 20) == []
    assert events.update(phone, 36) == phone


@pytest.mark.parametrize(
    "nose, label", [(50, "Looking Forward"), (55, "Looking Forward"), (70, "Looking Left"), (30, "Looking Right")]
)
def test_head_direction(nose, label):
    face = {"left_eye": [(0, 0), (30, 0)], "right_eye": [(70, 0), (100, 0)], "nose_tip": [(nose, 40)]}
    assert head_direction(face).label == label


@pytest.mark.parametrize("nose, label", [(50, "Looking Forward"), (75, "Looking Left"), (25, "Looking Right")])
@pytest.mark.parametrize("tilt", [-30, -20, 0, 20, 30])
def test_tilting_the_head_is_not_looking_away(nose, label, tilt):
    face = {"left_eye": [(0, 0), (30, 0)], "right_eye": [(70, 0), (100, 0)], "nose_tip": [(nose, 55)]}
    cos, sin = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    tilted = {part: [(x * cos - y * sin, x * sin + y * cos) for x, y in points] for part, points in face.items()}
    assert head_direction(tilted).label == label


def confidence_seen_by_camera(turn, camera=0, tilt=0):
    """Confidence of looking away for a simple 3D face, in degrees: ``camera`` is its height above the eyes."""
    face = {"left_eye": [(-50, 0, 0), (-20, 0, -5)], "right_eye": [(20, 0, -5), (50, 0, 0)], "nose_tip": [(0, 55, -32)]}
    (ct, cc, cr), (st, sc, sr) = np.cos(np.radians([turn, camera, tilt])), np.sin(np.radians([turn, camera, tilt]))
    turned = np.array([[ct, 0, -st], [0, 1, 0], [st, 0, ct]]) @ [[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]
    seen = np.array([[1, 0, 0], [0, cc, -sc], [0, sc, cc]]) @ turned
    finding = head_direction({part: [tuple((seen @ point)[:2]) for point in points] for part, points in face.items()})
    return 0.4 if finding.label == "Looking Forward" else finding.confidence  # looking away starts at 0.4


@pytest.mark.parametrize("camera", [-20, -15, -10, 0, 10, 15, 20])
def test_a_turn_counts_whatever_the_camera_height(camera):
    assert confidence_seen_by_camera(20, camera) < guardian.DEFAULT_THRESHOLD
    for turn in (32, 36, 40, 44):
        assert confidence_seen_by_camera(turn, camera) >= guardian.DEFAULT_THRESHOLD, turn
        assert confidence_seen_by_camera(-turn, camera) >= guardian.DEFAULT_THRESHOLD, -turn


def test_a_small_movement_does_not_flip_the_direction():
    held = [confidence_seen_by_camera(40, camera=20, tilt=tilt) for tilt in np.arange(-10, 10, 0.5)]
    assert max(abs(np.diff(held))) < 0.25  # half a degree at a time


def test_facing_the_camera_is_never_logged_however_the_head_is_tilted():
    tilted = [confidence_seen_by_camera(0, tilt=tilt) for tilt in range(-35, 36)]
    assert max(tilted) < guardian.DEFAULT_THRESHOLD


@pytest.mark.parametrize("brightness, label", [(0, "Picture too dark"), (10, "Picture too dark"), (128, "No face visible")])
def test_a_dark_picture_is_not_reported_as_a_missing_student(brightness, label):
    detector = Detector.__new__(Detector)  # without loading the models
    detector.objects = lambda rgb: []
    detector.face_boxes = lambda rgb: []
    assert detector.analyse(np.full((48, 64, 3), brightness, np.uint8)) == [Finding(label, 1.0)]


def test_letterbox_keeps_the_shape():
    out = letterbox(np.full((240, 320, 3), 255, np.uint8))
    assert out.shape == (512, 512, 3) and out.dtype == np.float32
    assert out[383, 511].min() > 0 and not out[384:].any()


def test_event_filter_does_not_join_findings_far_apart():
    events, phone = guardian.EventFilter(), [Finding("Cell phone", 0.9)]
    assert events.update(phone, 0) == []
    assert events.update(phone, 3600) == []
    assert events.update(phone, 3602) == phone


def test_a_half_dark_picture_does_not_restart_the_count():
    events = guardian.EventFilter()
    findings = [[Finding("Picture too dark", 1.0)], [Finding("No face visible", 1.0)]]
    logged = [events.update(findings[i % 2], 2 * i) for i in range(60)]
    assert sum(map(len, logged)) == 4  # two minutes, once every 30 seconds


def test_a_phone_is_logged_when_pictures_are_checked_slowly():
    events, phone = guardian.EventFilter(), [Finding("Cell phone", 0.9)]
    assert events.update(phone, 0) == []
    assert events.update(phone, 31) == phone
