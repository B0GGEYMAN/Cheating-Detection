"""Web app tests. A stand-in detector is used, so no model is needed."""

import datetime
import gc
import io
import itertools
import os
import re
import runpy
import sqlite3
import ssl
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import app as guardian
from detector import Detector, Finding, head_direction, letterbox

numbers = itertools.count()


def picture(brightness=128):
    """A JPEG that is never the same twice, as from a real camera: a number follows the end of the image."""
    image = cv2.imencode(".jpg", np.full((48, 64, 3), brightness, np.uint8))[1].tobytes()
    return image + str(next(numbers)).encode()


JPEG = picture()


def add(web, student_id="S1", name="Asha Rao", *options) -> str:
    """Register a student and return the access code that the examiner sees."""
    result = web.test_cli_runner().invoke(args=["add-student", student_id, name, f"{student_id}@example.com", *options])
    assert result.exit_code == 0, result.output
    return re.search(r"\b[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}\b", result.output)[0]


def try_code(client, code, student_id="S1"):
    return client.post("/verify_student", json={"student_id": student_id, "access_code": code})


def sign_in(web, code, student_id="S1"):
    """A page in which the student has signed in. It sends the number of its sign-in with every picture."""
    client = web.test_client()
    answer = try_code(client, code, student_id)
    assert answer.status_code == 200
    client.environ_base["HTTP_X_SIGN_IN"] = str(answer.json["sign_in"])
    return client


def in_background(call, *args):
    """Start a request that will wait, and return the function that waits for its status code."""
    answers = []
    thread = threading.Thread(target=lambda: answers.append(call(*args).status_code))
    thread.start()
    return lambda: thread.join(5) or answers[0]


class FakeDetector:
    def __init__(self):
        self.findings = []
        self.references = []

    def encode_face(self, image):
        return np.ones(128)

    def analyse(self, image, reference=None):
        self.references.append(reference)
        return self.findings

    def hold(self):
        """Make the next pictures wait. Returns an event for "one has started" and one that lets them go on."""
        started, release = threading.Event(), threading.Event()
        analyse = self.analyse

        def held(image, reference=None):
            started.set()
            release.wait(5)
            return analyse(image, reference)

        self.analyse = held
        return started, release


@pytest.fixture
def detector():
    return FakeDetector()


@pytest.fixture
def web(tmp_path, detector):
    return guardian.create_app(tmp_path, detector)


@pytest.fixture
def code(web):
    """Asha's access code. Her id is S1."""
    return add(web)


@pytest.fixture
def client(web, code):
    """Asha, signed in."""
    return sign_in(web, code)


@pytest.fixture
def other(web):
    """A second student, signed in."""
    return sign_in(web, add(web, "S2", "Ben"), "S2")


@pytest.fixture
def clock(monkeypatch):
    """The time that the app reads. Tests move ``clock.moment``."""

    class Clock(datetime.datetime):
        moment = datetime.datetime(2026, 1, 2, 10, 0, 0)

        @classmethod
        def now(cls):
            return cls.moment

        @classmethod
        def wait(cls, seconds):
            cls.moment += datetime.timedelta(seconds=seconds)

    monkeypatch.setattr(guardian.datetime, "datetime", Clock)
    return Clock


def report(web, tmp_path, *student_id):
    """The report that the examiner opens, with runs of spaces and line ends made one space."""
    result = web.test_cli_runner().invoke(args=["report", *student_id])
    assert result.exit_code == 0, result.output
    page = tmp_path / ("report-" + student_id[0] + ".html" if student_id else "report.html")
    assert str(page) in result.output
    return " ".join(page.read_text(encoding="utf-8").split())


def send(client, data=None):
    return client.post("/analyze_frame", data=picture() if data is None else data, content_type="image/jpeg")


def rows(web, sql):
    """What the server stored."""
    with web.app_context():
        return [tuple(row) for row in guardian.query(sql)]


def labels(web, student_id="S1"):
    return [label for label, who in rows(web, "SELECT label, student_id FROM detections ORDER BY id") if who == student_id]


def test_page_loads(client):
    assert client.get("/").text.rstrip().endswith("</html>")


def test_knowing_a_classmates_details_is_not_enough_to_sign_in(web, code):
    details = {"student_id": "S1", "student_name": "Asha Rao", "student_email": "S1@example.com"}
    assert web.test_client().post("/verify_student", json=details).status_code == 403
    for wrong in ("", "Asha Rao", "S1@example.com", code[:-1], add(web, "S2", "Ben")):
        assert try_code(web.test_client(), wrong).status_code == 403


@pytest.mark.parametrize("body", [{}, [], None, {"student_id": "S1"}, {"access_code": "x"}])
def test_incomplete_sign_ins_are_refused(web, code, body):
    assert web.test_client().post("/verify_student", json=body).status_code == 403


def test_the_code_may_be_typed_with_capitals_spaces_or_without_hyphens(web, code):
    for typed in (code, code.upper(), code.replace("-", ""), f" {code.replace('-', ' ')} ", code.replace("-", "\u2013")):
        assert try_code(web.test_client(), typed).status_code == 200


def test_wrong_tries_cannot_lock_a_student_out(web, code):
    for _ in range(50):
        assert try_code(web.test_client(), "0000-0000-0000").status_code == 403
    assert try_code(web.test_client(), code).status_code == 200


def test_the_code_is_not_stored(web, code, tmp_path):
    stored = (tmp_path / "proctoring.db").read_bytes()
    assert code.encode() not in stored and code.replace("-", "").encode() not in stored


def test_a_new_code_replaces_the_old_one_and_ends_its_sign_ins(web, code, client):
    result = web.test_cli_runner().invoke(args=["new-code", "S1"])
    new = re.search(r"\b[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}\b", result.output)[0]
    assert try_code(web.test_client(), code).status_code == 403
    assert send(client).status_code == 401  # whoever knew the old code is out
    assert send(sign_in(web, new)).status_code == 200
    assert web.test_cli_runner().invoke(args=["new-code", "S9"]).exit_code != 0


def test_students_from_an_older_database_need_only_a_new_code(tmp_path, detector):
    with sqlite3.connect(tmp_path / "proctoring.db") as db:
        db.execute("CREATE TABLE students (id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL)")
        db.execute("INSERT INTO students VALUES ('OLD', 'Old', 'old@example.com')")
    db.close()
    web = guardian.create_app(tmp_path, detector)
    assert try_code(web.test_client(), "", "OLD").status_code == 403
    result = web.test_cli_runner().invoke(args=["new-code", "OLD"])
    assert send(sign_in(web, re.search(r"\w{4}-\w{4}-\w{4}", result.output)[0], "OLD")).status_code == 200


@pytest.mark.parametrize("strange", ["\ud800", "S1\0", "x" * 100_000, ["S1"], None, 1e400], ids=range(6))
def test_strange_student_ids_and_codes_are_refused(web, code, strange):
    assert try_code(web.test_client(), code, strange).status_code == 403
    assert try_code(web.test_client(), strange).status_code == 403


def test_frames_need_a_verified_student(web):
    assert send(web.test_client()).status_code == 401


@pytest.mark.parametrize("problem", ["No face visible", "Picture too dark", None])
def test_the_student_is_told_only_what_they_can_correct(client, detector, problem):
    detector.findings = [Finding("Cell phone", 0.9), Finding("Another person", 1.0)]
    if problem:
        detector.findings.append(Finding(problem, 1.0))
    for _ in range(3):
        assert send(client).json == {"problem": problem}
    assert client.get("/detections").status_code == 404


def test_event_is_confirmed_logged_once_and_saved(web, client, detector, tmp_path):
    detector.findings = [Finding("Cell phone", 0.9)]
    send(client)
    assert labels(web) == []  # one frame is not enough
    send(client), send(client)
    assert labels(web) == ["Cell phone"]
    assert len(list((tmp_path / "frames").iterdir())) == 1


def test_verifying_again_does_not_reset_what_was_seen(web, client, code, detector):
    detector.findings = [Finding("Cell phone", 0.9)]
    for _ in range(6):
        client.environ_base["HTTP_X_SIGN_IN"] = str(try_code(client, code).json["sign_in"])
        send(client)
    assert labels(web) == ["Cell phone"]


def test_a_sign_in_has_one_picture_checked_at_a_time(client, detector):
    started, release = detector.hold()
    first = in_background(send, client)
    assert started.wait(5)
    assert send(client).status_code == 429
    release.set()
    assert first() == 200 and send(client).status_code == 200


def test_a_stalled_upload_does_not_block_the_next_picture(client):
    reading, release = threading.Event(), threading.Event()

    class Stalled(io.BytesIO):
        def readinto(self, buffer):
            reading.set()
            release.wait(5)
            return super().readinto(buffer)

    first = in_background(lambda: client.post("/analyze_frame", input_stream=Stalled(JPEG)))
    assert reading.wait(5)
    answer = send(client).status_code
    release.set()
    first()
    assert answer == 200


@pytest.mark.parametrize("same_browser", [False, True])
def test_clean_pictures_from_a_second_window_cannot_hide_a_phone(web, code, detector, same_browser):
    detector.analyse = lambda image, reference=None: [Finding("Cell phone", 0.9)] if image.mean() < 100 else []
    real, second = sign_in(web, code), sign_in(web, code)
    if same_browser:
        second.environ_base["HTTP_X_SIGN_IN"] = str(try_code(real, code).json["sign_in"])
        second._cookies = real._cookies
    for _ in range(50):
        assert send(real, picture(20)).status_code == send(second, picture(200)).status_code == 200
    assert labels(web) == ["Cell phone"]


def test_a_second_window_cannot_block_the_real_camera(web, code, detector):
    real, second = sign_in(web, code), sign_in(web, code)
    started, release = detector.hold()
    first = in_background(send, second)
    assert started.wait(5)
    answer = in_background(send, real)
    time.sleep(0.2)  # it waits for its turn instead of being refused
    release.set()
    assert first() == answer() == 200


def test_a_new_window_does_not_wait_for_the_picture_of_an_older_one(web, client, code, detector):
    started, release = detector.hold()
    first = in_background(send, client)
    assert started.wait(5)
    second = web.test_client()
    second._cookies = client._cookies  # another window of the same browser
    second.environ_base["HTTP_X_SIGN_IN"] = str(try_code(second, code).json["sign_in"])
    answer = in_background(send, second)
    time.sleep(0.2)
    release.set()
    assert first() == answer() == 200


def test_the_next_student_at_the_same_computer_starts_from_zero(web, client, detector):
    ben = add(web, "S2", "Ben")
    detector.findings = [Finding("Cell phone", 0.9)]
    send(client)
    client.environ_base["HTTP_X_SIGN_IN"] = str(try_code(client, ben, "S2").json["sign_in"])
    send(client)
    assert labels(web, "S2") == []  # Asha's picture is not the first of two in a row for Ben
    send(client)
    assert labels(web, "S2") == ["Cell phone"]


def test_a_student_can_always_sign_in_again_and_the_oldest_sign_in_ends(web, code, other):
    pages = [sign_in(web, code) for _ in range(guardian.ACTIVE_SIGN_INS + 1)]
    assert [send(page).status_code for page in pages] == [401] + [200] * guardian.ACTIVE_SIGN_INS
    other.environ_base["HTTP_X_SIGN_IN"] = pages[-1].environ_base["HTTP_X_SIGN_IN"]
    assert send(other).status_code == 401  # nobody can use the sign-in of somebody else


def test_sign_ins_at_the_same_moment_get_different_numbers(web, code):
    answers = []
    threads = [threading.Thread(target=lambda: answers.append(try_code(web.test_client(), code).json)) for _ in range(8)]
    [thread.start() for thread in threads], [thread.join() for thread in threads]
    assert len({answer["sign_in"] for answer in answers}) == 8


def test_old_sign_ins_do_not_pile_up_in_memory(web, code):
    gc.collect()
    before = sum(isinstance(thing, guardian.Monitor) for thing in gc.get_objects())
    for _ in range(20):
        assert send(sign_in(web, code)).status_code == 200
    gc.collect()
    after = sum(isinstance(thing, guardian.Monitor) for thing in gc.get_objects())
    assert after - before <= guardian.ACTIVE_SIGN_INS


def test_signing_in_again_and_again_does_not_fill_the_queue(web, code, other, detector):
    checked = []
    analyse, detector.analyse = detector.analyse, lambda image, reference=None: checked.append(1) or analyse(image)
    started, release = detector.hold()
    waiting = [in_background(send, other)]
    assert started.wait(5)
    for _ in range(10):  # each of these pictures is waiting when the next sign-in ends an older one
        waiting.append(in_background(send, sign_in(web, code)))
        time.sleep(0.05)
    release.set()
    answers = [answer() for answer in waiting]
    assert answers[0] == 200 and len(checked) == 1 + guardian.ACTIVE_SIGN_INS
    assert answers.count(401) == 10 - guardian.ACTIVE_SIGN_INS


def test_the_next_picture_is_checked_after_a_failed_one(client, detector):
    working = detector.analyse
    detector.analyse = lambda image, reference=None: 1 / 0
    assert send(client).status_code == 500
    detector.analyse = working
    assert send(client, b"not an image").status_code == 400
    assert send(client).status_code == 200


def test_event_time_is_when_the_picture_arrived(web, client, detector, tmp_path, clock):
    def slow_analyse(image, reference=None):
        clock.wait(5)
        return [Finding("Book", 0.9)]

    detector.analyse = slow_analyse
    send(client), send(client)
    assert rows(web, "SELECT timestamp FROM detections") == [("2026-01-02 10:00:05",)]
    assert [frame.name for frame in (tmp_path / "frames").iterdir()] == ["S1-20260102-100005-000000.jpg"]


def test_twenty_short_pauses_add_up_in_the_report(clock, web, client, tmp_path):
    for number in range(21):
        send(client, picture(number))
        clock.wait(29)
    page = report(web, tmp_path)
    assert "Signed in at 10:00:00." in page
    assert "21 pictures, the first at 10:00:00 and the last at 10:09:40." in page
    assert "Not seen for 9 min 40 s in 20 gaps. The longest began at 10:00:00 and lasted 29 s." in page


def test_a_frozen_camera_is_time_not_seen(clock, web, client, tmp_path):
    for number in range(10):
        send(client, picture(number))
        clock.wait(2)
    frozen = picture()
    for _ in range(301):
        send(client, frozen)
        clock.wait(2)
    send(client)
    page = report(web, tmp_path)
    assert "Not seen for 10 min 2 s in 1 gap. The longest began at 10:00:20" in page and "No findings" in page


def test_a_frozen_picture_is_checked_once_and_the_student_is_told(web, client, detector):
    detector.findings = [Finding("Looking Left", 0.9)]
    assert send(client, JPEG).json == {"problem": None}
    for _ in range(20):
        assert send(client, JPEG).json == {"problem": "Picture does not change"}
    assert len(detector.references) == 1 and labels(web) == []
    send(client)  # the camera works again, and the student still looks away
    assert labels(web) == ["Looking Left"]


def test_a_picture_that_could_not_be_checked_may_be_sent_again(client, detector):
    analyse, detector.analyse = detector.analyse, lambda image, reference=None: 1 / 0
    assert send(client, JPEG).status_code == 500
    detector.analyse = analyse
    assert send(client, JPEG).json == {"problem": None}


def test_signing_in_again_does_not_make_a_frozen_picture_new(web, client, code, tmp_path, clock):
    for _ in range(10):
        client.environ_base["HTTP_X_SIGN_IN"] = str(try_code(client, code).json["sign_in"])
        send(client, JPEG)
        clock.wait(8)
    assert len(rows(web, "SELECT * FROM pictures")) == 1


def test_an_honest_student_with_a_slow_connection_has_no_gaps(clock, web, client, tmp_path):
    for number in range(50):
        send(client, picture(number))
        clock.wait(9)
    page = report(web, tmp_path)
    assert "No gap of more than 10 seconds." in page and "Not seen for" not in page and "at once" not in page


def test_waiting_for_the_camera_is_time_not_seen(clock, web, client, tmp_path):
    clock.wait(40 * 60)
    send(client)
    clock.wait(2)
    send(client)
    page = report(web, tmp_path)
    assert "Signed in at 10:00:00." in page and "the first at 10:40:00" in page
    assert "Not seen for 40 min 0 s in 1 gap. The longest began at 10:00:00 and lasted 40 min 0 s." in page


def test_one_picture_and_then_nothing_is_visible(clock, web, client, code, tmp_path):
    clock.wait(5)
    send(client)
    clock.wait(3600)
    try_code(client, code)
    page = report(web, tmp_path)
    assert "Signed in at 10:00:00, 11:00:05." in page and "1 picture, at 10:00:05, and none after it." in page
    assert "No gap" not in page


def test_exams_on_two_days_are_reported_apart(clock, web, client, tmp_path):
    for number in range(4):
        send(client)
        clock.wait(5 if number % 2 == 0 else 86400)
    page = report(web, tmp_path)
    first, second = page.split("<h3>")[1:]
    assert first.startswith("2026-01-02") and "the first at 10:00:00 and the last at 10:00:05" in first
    assert second.startswith("2026-01-03") and "the first at 10:00:05 and the last at 10:00:10" in second
    assert "Not seen for" not in page and "No sign-in is stored for this day." in second


def test_two_windows_at_once_are_in_the_report(web, code, tmp_path, clock):
    first, second = sign_in(web, code), sign_in(web, code)
    for page in (first, second) * 30:
        send(page)
        clock.wait(2)
    page = report(web, tmp_path)
    assert "from two sign-ins at once for 1 min 54 s, between 10:00:02 and 10:01:56" in page
    assert "second tab" in page and "clock" in page  # it does not have to be a second person


def test_moving_to_another_computer_is_not_two_at_once(web, code, tmp_path, clock):
    first, second = sign_in(web, code), sign_in(web, code)
    for page in (first, first, second, second):
        send(page)
        clock.wait(2)
    page = report(web, tmp_path)
    assert "Signed in at 10:00:00, 10:00:00." in page and "at once" not in page


def test_findings_from_an_older_version_are_not_called_an_absence(web, code, tmp_path):
    with web.app_context():  # older versions stored no times of pictures, and sign-ins may be deleted
        guardian.query("INSERT INTO detections VALUES (NULL, '2026-01-02 10:00:00', 'S1', 'x.jpg', 'Book', 0.9)")
    page = report(web, tmp_path)
    assert "2026-01-02" in page and "Book" in page
    assert "No times of pictures are stored for this day. Data is kept for 30 days." in page
    assert "Never" not in page and "No picture came" not in page


def test_nothing_stored_is_not_called_never_signed_in(web, code, tmp_path, monkeypatch):
    monkeypatch.setenv("KEEP_DAYS", "14")
    page = report(guardian.create_app(tmp_path), tmp_path)
    assert "No times and no findings are stored. Data is kept for 14 days." in page and "Never" not in page


def test_the_report_lists_every_student_and_shows_the_pictures(web, client, detector, tmp_path):
    add(web, "S2", "<script>alert(1)</script>")
    detector.findings = [Finding("Cell phone", 0.9)]
    send(client), send(client)
    page = report(web, tmp_path)
    frame = next((tmp_path / "frames").iterdir()).name
    assert f'src="frames/{frame}"' in page and "Cell phone" in page and "confidence" not in page
    assert page.index("not proof") < page.index("Asha Rao") < page.index("&lt;script&gt;") < page.index("No times")
    assert "<script>" not in page


def test_one_students_copy_holds_its_own_pictures_and_nobody_else(web, client, other, detector, tmp_path):
    detector.findings = [Finding("Book", 0.9)]
    send(client), send(client), send(other), send(other)
    page = report(web, tmp_path, "S1")
    assert "Asha Rao" in page and "Ben" not in page
    assert page.count("data:image/jpeg;base64,/9j/") == 1 and "frames/" not in page
    for unknown in ("S9", "", "../S1"):
        assert "not registered" in web.test_cli_runner().invoke(args=["report", unknown]).output


def test_the_report_can_be_made_while_the_server_works(web, client, tmp_path):
    stop, answers = threading.Event(), []

    def keep_sending():
        while not stop.is_set():
            answers.append(send(client, picture(len(answers) % 200)).status_code)

    sender = threading.Thread(target=keep_sending)
    sender.start()
    code = f"import app; app.create_app({str(tmp_path)!r}).test_cli_runner().invoke(args=['report'], catch_exceptions=False)"
    for _ in range(3):  # each in a process of its own, as when the examiner types the command
        subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(guardian.__file__).parent)
    stop.set()
    sender.join()
    assert set(answers) == {200} and "Asha Rao" in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_a_student_cannot_hide_a_phone_by_raising_the_threshold(web, client, detector):
    client.post("/set_threshold", json={"threshold": 1})
    detector.findings = [Finding("Cell phone", 0.98)]
    send(client), send(client)
    assert labels(web) == ["Cell phone"]


def test_the_examiner_sets_the_threshold(tmp_path, detector, monkeypatch):
    detector.findings = [Finding("Book", 0.6)]
    for threshold, logged in (("", []), ("0.5", ["Book"])):  # empty means the default
        monkeypatch.setenv("THRESHOLD", threshold)
        web = guardian.create_app(tmp_path / f"at{threshold}", detector)
        client = sign_in(web, add(web))
        send(client), send(client)
        assert labels(web) == logged


@pytest.mark.parametrize("value", ["-0.1", "1.1", "0,5", "nan", "high", " "])
def test_a_wrong_threshold_stops_the_server(tmp_path, monkeypatch, value):
    monkeypatch.setenv("THRESHOLD", value)
    with pytest.raises(SystemExit, match="THRESHOLD must be a number from 0 to 1"):
        guardian.create_app(tmp_path)


@pytest.mark.parametrize("data", [b"", b"not an image"])
def test_bad_frames_are_refused(client, data):
    assert send(client, data).status_code == 400


def test_huge_frames_do_not_reach_the_models(client, detector):
    huge = cv2.imencode(".jpg", np.zeros((3000, 4000, 3), np.uint8))[1].tobytes()
    assert send(client, huge).status_code == 400
    assert detector.references == []


def test_pictures_are_unpacked_one_at_a_time(web, monkeypatch):
    """A 787 KB JPEG can need 300 MB, so eight at once could fill the memory of a small server."""
    read_image, unpacking, most = guardian.read_image, [], []

    def slow_read(data):
        unpacking.append(1)
        most.append(len(unpacking))
        time.sleep(0.05)
        unpacking.pop()
        return read_image(data)

    monkeypatch.setattr(guardian, "read_image", slow_read)
    pages = [sign_in(web, add(web, f"S{number}"), f"S{number}") for number in range(8)]
    answers = [in_background(send, page) for page in pages]
    assert [answer() for answer in answers] == [200] * 8
    assert max(most) == 1


@pytest.mark.parametrize("width, height, read", [(8192, 6144, True), (8000, 8000, False)])
def test_a_50_megapixel_photo_is_read_but_a_larger_image_is_not_decoded(width, height, read):
    image = cv2.imencode(".png", np.zeros((height, width), np.uint8))[1].tobytes()
    assert len(image) < 200_000  # small files can unpack to a lot
    # OpenCV reads its limit when it is first imported, so this needs a new process.
    code = "import app, sys; print(app.read_image(sys.stdin.buffer.read()) is not None)"
    run = subprocess.run([sys.executable, "-c", code], input=image, capture_output=True, cwd=Path(guardian.__file__).parent)
    assert run.stdout.decode().strip() == str(read), run.stderr.decode()


def test_events_belong_to_the_student_who_sent_the_picture(web, client, other, detector):
    detector.findings = [Finding("Book", 0.9)]
    send(client), send(client)
    assert labels(web) == ["Book"] and labels(web, "S2") == []


def test_photo_is_used_for_matching(web, detector, tmp_path):
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(JPEG)
    send(sign_in(web, add(web, "S1", "Asha Rao", "--photo", str(photo))))
    assert detector.references[0] is not None


def test_a_registered_photo_is_saved_without_its_metadata(web, tmp_path):
    secret = b"GPS 28.6 N 77.2 E"
    details = b"Exif\0\0MM\0*\0\0\0\x08\0\0\0\0\0\0" + secret  # what a phone writes into the file, with no fields
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(JPEG[:2] + b"\xff\xe1" + (len(details) + 2).to_bytes(2, "big") + details + JPEG[2:])
    add(web, "S1", "Asha Rao", "--photo", str(photo))
    saved = (tmp_path / "faces" / "S1").read_bytes()
    assert secret in photo.read_bytes() and secret not in saved and b"Exif" not in saved
    assert guardian.read_image(saved).shape == (48, 64, 3)


def test_the_saved_photo_is_the_one_that_was_checked(web, detector, tmp_path):
    checked = []
    detector.encode_face = lambda image: checked.append(image) or np.ones(128)
    photo = tmp_path / "photo.png"
    photo.write_bytes(cv2.imencode(".png", np.random.default_rng(1).integers(0, 255, (48, 64, 3), np.uint8))[1].tobytes())
    add(web, "S1", "Asha Rao", "--photo", str(photo))
    assert (checked[0] == guardian.read_image((tmp_path / "faces" / "S1").read_bytes())).all()


def test_a_replaced_photo_is_used_without_a_restart(web, detector, tmp_path):
    detector.encode_face = lambda image: image.mean()
    for brightness in (50, 200):
        photo = tmp_path / "photo.jpg"
        photo.write_bytes(picture(brightness))
        send(sign_in(web, add(web, "S1", "Asha Rao", "--photo", str(photo))), picture(brightness))
    assert [round(reference) for reference in detector.references] == [50, 200]
    details = ["add-student", "S1", "Asha Rao", "new@example.com"]
    assert "without a photo" not in web.test_cli_runner().invoke(args=details).output  # the old one is still used


@pytest.mark.skipif(os.name == "nt", reason="chmod has no effect on Windows")
def test_other_accounts_on_the_computer_cannot_open_the_data(tmp_path):
    (tmp_path / "dataset").mkdir(mode=0o755)
    guardian.create_app(tmp_path / "dataset")
    assert (tmp_path / "dataset").stat().st_mode & 0o777 == 0o700


def everything_in(folder):
    """The content of all files, and their names."""
    return b"\n".join(str(file).encode() + file.read_bytes() for file in folder.rglob("*") if file.is_file())


@pytest.fixture
def questions(monkeypatch):
    """What the server asked before it deleted something. Everything is answered with ``questions.answer``."""

    class Questions(list):
        answer = True

        def confirm(self, text, **options):
            self.append(text)
            return self.answer

    questions = Questions()
    monkeypatch.setattr(guardian.click, "confirm", questions.confirm)
    return questions


def start_server(folder, monkeypatch):
    """Run ``python app.py`` in a folder, up to the moment when it would wait for students."""
    started = []
    monkeypatch.chdir(folder)
    monkeypatch.setattr("detector.Detector", FakeDetector)
    monkeypatch.setattr(guardian.Flask, "run", lambda app, **options: started.append(options["host"]))
    runpy.run_path(guardian.__file__, run_name="__main__")
    return started


def test_the_server_asks_before_it_deletes_old_findings(tmp_path, detector, clock, questions, monkeypatch):
    web = guardian.create_app(tmp_path / "dataset", detector)
    detector.findings = [Finding("Book", 0.9), Finding("Cell phone", 0.9)]
    page = sign_in(web, add(web))
    send(page), send(page)
    report(web, tmp_path / "dataset")
    clock.wait(29 * 86400)
    assert start_server(tmp_path, monkeypatch) == ["127.0.0.1"] and questions == []  # nothing is old

    clock.wait(2 * 86400)
    before, questions.answer = everything_in(tmp_path), False
    with pytest.raises(SystemExit, match="Nothing was deleted"):
        start_server(tmp_path, monkeypatch)
    assert everything_in(tmp_path) == before
    for part in ("2 findings", "30 days", "for good", "KEEP_DAYS"):
        assert part in questions[0]

    questions.answer = True
    assert start_server(tmp_path, monkeypatch) == ["127.0.0.1"]
    assert labels(web) == [] and not list((tmp_path / "dataset" / "frames").iterdir())
    assert start_server(tmp_path, monkeypatch) == ["127.0.0.1"] and len(questions) == 2  # it asks once


def test_old_times_without_findings_are_not_deleted_silently_either(web, client, clock, questions):
    send(client)
    clock.wait(31 * 86400)
    questions.answer = False
    with pytest.raises(SystemExit):
        guardian.delete_old_data(web)
    assert "0 findings" in questions[0] and len(rows(web, "SELECT * FROM pictures")) == 1


def test_a_server_that_nobody_can_answer_deletes_nothing(web, client, detector, clock, monkeypatch):
    detector.findings = [Finding("Book", 0.9)]
    send(client), send(client)
    clock.wait(31 * 86400)
    monkeypatch.setattr(sys, "stdin", io.StringIO())  # as when a service starts it
    with pytest.raises(SystemExit, match="Nothing was deleted"):
        guardian.delete_old_data(web)
    assert labels(web) == ["Book"]


def test_old_data_is_deleted_when_the_server_starts(tmp_path, detector, clock, questions, monkeypatch):
    web = guardian.create_app(tmp_path, detector)
    code = add(web)
    detector.findings = [Finding("Book", 0.9)]
    page = sign_in(web, code)
    send(page), send(page)
    clock.wait(20 * 86400)
    page = sign_in(web, code)
    send(page, picture(1)), send(page, picture(2))
    report(web, tmp_path), report(web, tmp_path, "S1")
    guardian.delete_old_data(guardian.create_app(tmp_path, detector))
    assert len(list((tmp_path / "frames").iterdir())) == 2 and (tmp_path / "report.html").exists()  # nothing is old yet
    clock.wait(11 * 86400)
    monkeypatch.setenv("KEEP_DAYS", "40")
    guardian.delete_old_data(guardian.create_app(tmp_path, detector))
    assert len(list((tmp_path / "frames").iterdir())) == 2
    monkeypatch.setenv("KEEP_DAYS", "30")
    web = guardian.create_app(tmp_path, detector)
    report(web, tmp_path)  # a command only reads; another terminal may not know the server's KEEP_DAYS
    assert len(list((tmp_path / "frames").iterdir())) == 2
    guardian.delete_old_data(web)
    assert [frame.name[:11] for frame in (tmp_path / "frames").iterdir()] == ["S1-20260122"]
    for table in ("detections", "logs"):
        assert [when[:10] for (when,) in rows(web, f"SELECT timestamp FROM {table}")] == ["2026-01-22"]
    assert len(rows(web, "SELECT * FROM pictures")) == 2
    assert not list(tmp_path.glob("report*.html"))  # they showed the deleted finding
    assert rows(web, "SELECT id FROM students") == [("S1",)]


@pytest.mark.parametrize("value", ["0", "-1", "soon", "nan", "1e9"])
def test_a_wrong_keep_days_deletes_nothing(web, client, tmp_path, monkeypatch, value):
    monkeypatch.setenv("KEEP_DAYS", value)
    with pytest.raises(SystemExit, match="KEEP_DAYS must be a number from 1 to 3650"):
        guardian.create_app(tmp_path)
    assert len(rows(web, "SELECT * FROM logs")) == 1


def test_removing_a_student_leaves_nothing_about_them(web, detector, tmp_path):
    detector.findings = [Finding("Book", 0.9)]
    photo = tmp_path.parent / f"{tmp_path.name}.jpg"
    photo.write_bytes(JPEG)
    students = {"S_1": "Asha Rao", "SA1": "Ben", "S_1-2": "Chi"}  # ids that a careless search would mix up
    pages = {who: sign_in(web, add(web, who, name, "--photo", str(photo)), who) for who, name in students.items()}
    for who, page in pages.items():
        send(page), send(page)
        report(web, tmp_path, who)
    report(web, tmp_path)
    assert web.test_cli_runner().invoke(args=["remove-student", "S_1"]).exit_code == 0
    left = everything_in(tmp_path)
    assert b"Asha" not in left and not re.search(rb"S_1(?!-2)", left)
    assert not list(tmp_path.glob("report*.html"))  # the page about all students named the removed one
    for who in ("SA1", "S_1-2"):
        assert labels(web, who) == ["Book"] and (tmp_path / "faces" / who).exists()
        assert send(pages[who]).status_code == 200
        assert "Signed in at" in report(web, tmp_path, who)
    assert send(pages["S_1"]).status_code == 401  # the server is still running


def test_removing_a_student_also_removes_details_that_were_replaced(web, tmp_path):
    command = web.test_cli_runner().invoke
    for email in ("a.long.first.address@example.com", "x@y.z"):  # the shorter row leaves a rest of the longer one
        assert command(args=["add-student", "S1", "Asha Rao", email]).exit_code == 0
    assert command(args=["remove-student", "S1"]).exit_code == 0
    left = everything_in(tmp_path)
    assert b"Asha" not in left and b"address" not in left


@pytest.mark.parametrize("student_id", ["S9", "../secret_key", "", "%"])
def test_removing_an_unknown_student_is_an_error(web, client, tmp_path, student_id):
    before = everything_in(tmp_path)
    assert web.test_cli_runner().invoke(args=["remove-student", student_id]).exit_code != 0
    assert everything_in(tmp_path) == before


def test_the_page_says_what_is_recorded_and_for_how_long(tmp_path, detector, monkeypatch):
    monkeypatch.setenv("KEEP_DAYS", "14")
    page = " ".join(guardian.create_app(tmp_path, detector).test_client().get("/").text.split())
    for part in ("every 2 seconds", "14 days", "examiner", "email with your ID", "makes mistakes", "another arrangement"):
        assert part in page


def test_a_student_stays_signed_in_when_the_server_restarts(web, client, detector, tmp_path, monkeypatch):
    monkeypatch.delenv("SECRET_KEY", raising=False)
    key = (tmp_path / "secret_key").read_text()
    assert len(key) == 64 and guardian.create_app(tmp_path / "other").secret_key != key
    client.application = guardian.create_app(tmp_path, detector)
    assert send(client).status_code == 200


def test_the_secret_key_from_the_environment_is_not_written_down(tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_KEY", "from the environment")
    assert guardian.create_app(tmp_path).secret_key == "from the environment"
    assert not (tmp_path / "secret_key").exists()


def test_an_empty_key_file_is_replaced(tmp_path, monkeypatch):
    monkeypatch.delenv("SECRET_KEY", raising=False)
    (tmp_path / "secret_key").touch()  # as after a full disk
    assert len(guardian.create_app(tmp_path).secret_key) == 64


@pytest.mark.parametrize("site, status", [("cross-site", 403), ("same-site", 403), ("none", 403), ("same-origin", 200)])
def test_other_sites_cannot_use_the_students_cookie(client, code, site, status):
    client.environ_base["HTTP_SEC_FETCH_SITE"] = site
    assert send(client).status_code == try_code(client, code).status_code == status
    assert client.get("/").status_code == 200  # a link from another site still opens the page


def test_pages_cannot_be_framed_or_stored(client):
    for answer in (client.get("/"), send(client), client.get("/nothing")):
        assert answer.headers["Content-Security-Policy"] == "frame-ancestors 'none'"
        assert answer.headers["X-Content-Type-Options"] == "nosniff"
        assert answer.headers["Cache-Control"] == "no-store"


def test_one_email_for_each_student_in_ten_minutes(web, code, other, detector, monkeypatch):
    mails, now = [], [0.0]
    texts = []
    monkeypatch.setattr(guardian, "send_email_alert", lambda who, text: mails.append(who[-2:]) or texts.append(text))
    monkeypatch.setattr(guardian.time, "monotonic", lambda: now[0])
    detector.findings = [Finding("Cell phone", 0.9)]
    first, second = sign_in(web, code), sign_in(web, code)

    def ten_minutes():
        for _ in range(300):
            send(first), send(second)
            now[0] += 2
        time.sleep(0.2)  # emails are sent in the background

    ten_minutes()
    assert len(labels(web)) == 40 and mails == ["S1"]  # one finding every 30 seconds in each window
    send(other), send(other)
    ten_minutes()
    assert mails == ["S1", "S2", "S1"]
    assert "Cell phone" in texts[0] and "not proof" in texts[0] and "0.9" not in texts[0]


def test_bad_ids_are_refused(web):
    assert web.test_cli_runner().invoke(args=["add-student", "../S3", "Eve", "eve@example.com"]).exit_code != 0


def test_an_id_cannot_be_given_to_somebody_else(web, code):
    result = web.test_cli_runner().invoke(args=["add-student", "S1", "Eve", "eve@example.com"])
    assert result.exit_code != 0 and "Asha Rao" in result.output  # or Asha's findings would carry Eve's name
    assert try_code(web.test_client(), code).status_code == 200
    assert add(web, "S1", "asha rao") != code  # the same student again: a new code
    assert try_code(web.test_client(), code).status_code == 403


def test_capitals_in_an_id_do_not_matter(web, code, detector, tmp_path):
    detector.findings = [Finding("Book", 0.9)]
    page = sign_in(web, code, "s1")
    send(page), send(page)
    assert labels(web, "S1") == ["Book"] and [name[:3] for name in os.listdir(tmp_path / "frames")] == ["S1-"]
    assert {who for (who,) in rows(web, "SELECT student_id FROM pictures")} == {"S1"}
    command = web.test_cli_runner().invoke
    assert command(args=["report", "s1"]).exit_code == 0 and "Book" in (tmp_path / "report-S1.html").read_text()
    new = re.search(r"\w{4}-\w{4}-\w{4}", command(args=["new-code", "s1"]).output)[0]
    assert send(page).status_code == 401 and send(sign_in(web, new, "S1")).status_code == 200
    assert command(args=["remove-student", "s1"]).exit_code == 0
    assert rows(web, "SELECT * FROM students") == rows(web, "SELECT * FROM logs") == []


def test_an_id_that_differs_only_in_capitals_is_the_same_student(web, code, tmp_path):
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(JPEG)
    assert web.test_cli_runner().invoke(args=["add-student", "s1", "Ben", "ben@example.com"]).exit_code != 0
    new = add(web, "s1", "Asha Rao", "--photo", str(photo))
    assert rows(web, "SELECT id FROM students") == [("S1",)] and os.listdir(tmp_path / "faces") == ["S1"]
    assert try_code(web.test_client(), new).status_code == 200


def test_ids_that_differ_only_in_capitals_in_an_older_database_stay_apart(web, code):
    with web.app_context():
        guardian.query("INSERT INTO students (id, name, email) VALUES ('s1', 'Ben', 'ben@example.com')")
    new = re.search(r"\w{4}-\w{4}-\w{4}", web.test_cli_runner().invoke(args=["new-code", "s1"]).output)[0]
    assert "Asha" in try_code(web.test_client(), code).json["message"]
    assert "Ben" in try_code(web.test_client(), new).json["message"]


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


def test_findings_become_events_when_they_are_confirmed():
    events, phone = guardian.Monitor(), [Finding("Cell phone", 0.9)]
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


def test_findings_far_apart_are_not_in_a_row():
    events, phone = guardian.Monitor(), [Finding("Cell phone", 0.9)]
    assert events.update(phone, 0) == []
    assert events.update(phone, 3600) == []
    assert events.update(phone, 3602) == phone


def test_a_half_dark_picture_does_not_restart_the_count():
    events = guardian.Monitor()
    findings = [[Finding("Picture too dark", 1.0)], [Finding("No face visible", 1.0)]]
    logged = [events.update(findings[i % 2], 2 * i) for i in range(60)]
    assert sum(map(len, logged)) == 4  # two minutes, once every 30 seconds


def test_a_phone_is_logged_when_pictures_are_checked_slowly():
    events, phone = guardian.Monitor(), [Finding("Cell phone", 0.9)]
    assert events.update(phone, 0) == []
    assert events.update(phone, 31) == phone


def test_looking_left_and_right_in_turns_is_looking_away():
    events = guardian.Monitor()
    logged = [events.update([Finding(("Looking Left", "Looking Right")[i % 2], 1.0)], 2 * i) for i in range(300)]
    assert sum(map(len, logged)) == 20  # ten minutes, once every 30 seconds
    assert logged[1] == [Finding("Looking Right", 1.0)]  # it says what this picture shows
