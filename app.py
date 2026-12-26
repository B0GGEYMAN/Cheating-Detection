"""AI Guardian: a small web app that watches a webcam during an online exam."""

import base64
import copy
import datetime
import hashlib
import math
import os
import re
import secrets
import smtplib
import sqlite3
import ssl
import threading
import time
from contextlib import closing
from email.message import EmailMessage
from pathlib import Path

# A small file can unpack to gigabytes. OpenCV reads this limit when it is imported; 60 million
# pixels still fits the largest photo of a 50 megapixel phone, 8192 x 6144.
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "60000000")

import click
import cv2
import numpy as np
from flask import Flask, current_app, jsonify, render_template, request, session

from detector import Detector

DEFAULT_THRESHOLD = 0.7
MAX_FRAME_PIXELS = 1920 * 1080  # the page sends about 640 x 480; bigger ones hold up the models
CONFIRM_FRAMES = 2  # a finding must appear in this many frames in a row before it is logged
REPEAT_AFTER = 30  # seconds before the same finding is logged again
MAX_GAP = 300  # seconds without a frame after which "in a row" starts again; a crowded server can take a minute
ACTIVE_SIGN_INS = 3  # for one student; a new one ends the oldest, so that nobody can fill the queue for the models
MAIL_EVERY = 600  # seconds between two emails about one student
STUDENT_ID = re.compile(r"[A-Za-z0-9_-]{1,32}")

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS logs (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, event TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS logs_event ON logs (event);
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, student_id TEXT NOT NULL,
    frame_path TEXT NOT NULL, label TEXT NOT NULL, confidence REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS pictures (student_id TEXT NOT NULL, sign_in INTEGER NOT NULL, time REAL NOT NULL);
CREATE INDEX IF NOT EXISTS pictures_student ON pictures (student_id);
"""

# When a student was seen on each day. ``gap`` is the time since the picture before. A picture from an older sign-in
# after one from a newer sign-in means that both are in use.
DAYS_SEEN = """
SELECT day, time(min(time), 'unixepoch', 'localtime') AS first, time(max(time), 'unixepoch', 'localtime') AS last,
    total(gap) FILTER (WHERE gap > 10) AS unseen, count(*) FILTER (WHERE gap > 10) AS gaps, max(gap) AS longest,
    max(sign_in < sign_in_before) AS several
FROM (SELECT *, time - lag(time) OVER same_day AS gap, lag(sign_in) OVER same_day AS sign_in_before
      FROM (SELECT *, date(time, 'unixepoch', 'localtime') AS day FROM pictures WHERE student_id = ?)
      WINDOW same_day AS (PARTITION BY day ORDER BY time))
GROUP BY day
"""


def streak_name(finding) -> str:
    """Labels that can take turns while a student does one thing count as one: dim light, or looking left and right."""
    together = {"Picture too dark": "No face visible", "Looking Right": "Looking Left"}
    return together.get(finding.label, finding.label)


class Monitor:
    """One sign-in. Turns findings from single frames into events: confirmed first, then not repeated too often."""

    def __init__(self):
        self.streaks: dict[str, int] = {}
        self.logged_at: dict[str, float] = {}
        self.last_frame = -math.inf
        self.last_picture = b""  # its hash
        self.checking = threading.Lock()  # held while a picture of this sign-in is checked

    def update(self, findings: list, now: float) -> list:
        if now - self.last_frame > MAX_GAP:
            self.streaks = {}
        self.last_frame = now
        self.streaks = {name: self.streaks.get(name, 0) + 1 for name in map(streak_name, findings)}
        events = [
            f for f in findings
            if self.streaks[streak_name(f)] >= CONFIRM_FRAMES
            and now - self.logged_at.get(streak_name(f), -math.inf) >= REPEAT_AFTER
        ]
        self.logged_at = self.logged_at | {streak_name(f): now for f in events}
        return events


def open_database(data_dir: Path) -> sqlite3.Connection:
    db = sqlite3.connect(data_dir / "proctoring.db")
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA secure_delete = ON")  # or deleted and replaced text could still be found in the file
    return db


def query(sql: str, args: tuple = ()) -> list[sqlite3.Row]:
    """Run one statement and commit it."""
    with closing(open_database(current_app.config["DATA_DIR"])) as db, db:
        return db.execute(sql, args).fetchall()


def timestamp(moment: datetime.datetime | None = None) -> str:
    """How a time is stored and shown. Without a moment it is now."""
    return (moment or datetime.datetime.now()).strftime("%Y-%m-%d %H:%M:%S")


def find_student(student_id: str) -> sqlite3.Row | None:
    """Capitals do not matter. An older database can hold both S1 and s1; then the exact spelling comes first."""
    rows = query("SELECT * FROM students WHERE id = ? COLLATE NOCASE ORDER BY id = ? DESC", (student_id, student_id))
    return rows[0] if rows else None


def stored_id(student_id: str) -> str:
    """The ID as it was registered, for commands. They stop here when nobody has it."""
    student = find_student(student_id)
    if not student:
        raise click.ClickException(f"Student {student_id} is not registered.")
    return student["id"]


def setting(name: str, default: float, low: float, high: float) -> float:
    """A number from an environment variable. A typing mistake stops the server instead of changing the rules."""
    text = os.environ.get(name) or str(default)
    if not re.fullmatch(r"\d*\.?\d+", text) or not low <= float(text) <= high:
        raise SystemExit(f"{name} must be a number from {low} to {high}.")
    return float(text)


def digest(code: str) -> str:
    """Access codes are stored as this hash. Capitals, spaces and hyphens do not matter when a student types one."""
    return hashlib.sha256(re.sub(r"[\W_]", "", code).lower().encode()).hexdigest()


def give_new_code(student_id: str) -> None:
    """Replace the student's access code and show the new one to the examiner, once."""
    code = secrets.token_hex(6)
    query("UPDATE students SET code = ? WHERE id = ?", (digest(code), student_id))
    click.echo(f"Access code for {student_id}: {code[:4]}-{code[4:8]}-{code[8:]} (it is not shown again)")


def delete_data(data_dir: Path, value: str, detections: str, **others: str) -> None:
    """Delete the rows that match a condition, the pictures they name, and the reports, which may show both."""
    with closing(open_database(data_dir)) as db, db:
        named = db.execute(f"DELETE FROM detections WHERE {detections} RETURNING frame_path", (value,)).fetchall()
        for (frame,) in named:
            (data_dir / "frames" / frame).unlink(missing_ok=True)
        for table, condition in others.items():
            db.execute(f"DELETE FROM {table} WHERE {condition}", (value,))
        if db.total_changes:
            for page in data_dir.glob("report*.html"):
                page.unlink()


def delete_old_data(app: Flask) -> None:
    """Called when the server starts, and not by the commands: they may run in a terminal without its KEEP_DAYS."""
    days = app.config["KEEP_DAYS"]
    oldest = timestamp(datetime.datetime.now() - datetime.timedelta(days=days))
    old = {name: "timestamp < ?" for name in ("detections", "logs")}
    old["pictures"] = "datetime(time, 'unixepoch', 'localtime') < ?"
    with app.app_context():
        counts = [query(f"SELECT count(*) FROM {name} WHERE {which}", (oldest,))[0][0] for name, which in old.items()]
    if not any(counts):
        return
    try:
        agreed = click.confirm(
            f"{counts[0]} findings with their pictures, and {sum(counts[1:])} times of sign-ins and pictures, are older"
            f" than {days:g} days. They will be deleted for good. To keep them, answer no and set KEEP_DAYS to more days."
            " Delete them now?"
        )
    except click.Abort:  # Ctrl+C, or nobody is there to answer
        agreed = False
    if not agreed:
        raise SystemExit("Nothing was deleted. The server did not start.")
    delete_data(app.config["DATA_DIR"], oldest, **old)


def sign_ins(student_id: str, limit: int = -1) -> list[int]:
    """The numbers of the student's sign-ins, newest first. Each sign-in is one row in ``logs``."""
    event = f"Student {student_id} verified"
    return [row["id"] for row in query("SELECT id FROM logs WHERE event = ? ORDER BY id DESC LIMIT ?", (event, limit))]


def send_email_alert(subject: str, message: str) -> None:
    """Email the examiner. Does nothing unless EMAIL_HOST and ADMIN_EMAIL are set."""
    host, admin = os.environ.get("EMAIL_HOST"), os.environ.get("ADMIN_EMAIL")
    if not host or not admin:
        return
    user, password = os.environ.get("EMAIL_USER", ""), os.environ.get("EMAIL_PASSWORD", "")
    mail = EmailMessage()
    mail["Subject"], mail["From"], mail["To"] = subject, user or admin, admin
    mail.set_content(message)
    try:
        with smtplib.SMTP(host, int(os.environ.get("EMAIL_PORT", "587")), timeout=15) as server:
            server.starttls(context=ssl.create_default_context())  # checks the certificate
            if user:
                server.login(user, password)
            server.send_message(mail)
    except (OSError, smtplib.SMTPException) as error:
        print(f"Could not send the email alert: {error}")


def read_image(data: bytes) -> np.ndarray | None:
    """Decode a JPEG or PNG to RGB, or None if it is not an image or is far too large."""
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    except cv2.error:
        return None
    return None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def jpeg(rgb: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()


def create_app(data_dir: str | Path = "dataset", detector=None) -> Flask:
    """Build the app. Tests pass their own ``detector``; otherwise the models load on first use."""
    threshold = setting("THRESHOLD", DEFAULT_THRESHOLD, 0, 1)
    keep_days = setting("KEEP_DAYS", 30, 1, 3650)
    app = Flask(__name__)
    data_dir = Path(data_dir)
    for folder in ("faces", "frames"):
        (data_dir / folder).mkdir(parents=True, exist_ok=True)
    data_dir.chmod(0o700)  # closed to other accounts on this computer; has no effect on Windows
    key_file = data_dir / "secret_key"  # signs the cookies; kept, so that students stay signed in after a restart
    if not os.environ.get("SECRET_KEY") and not (key_file.exists() and key_file.read_text()):
        key_file.write_text(secrets.token_hex(32))
    app.config.update(
        DATA_DIR=data_dir,
        KEEP_DAYS=keep_days,
        SECRET_KEY=os.environ.get("SECRET_KEY") or key_file.read_text(),
        SESSION_COOKIE_SAMESITE="Lax",
        MAX_CONTENT_LENGTH=2 * 1024 * 1024,
    )
    with closing(open_database(data_dir)) as db, db:
        db.executescript(SCHEMA)
        if "code" not in [column[1] for column in db.execute("PRAGMA table_info(students)")]:
            db.execute("ALTER TABLE students ADD COLUMN code TEXT NOT NULL DEFAULT ''")  # matches no code

    lock = threading.Lock()  # guards ``state``: the models check one picture at a time
    state = {"detector": detector, "faces": {}}  # faces by student id and time of the photo
    monitors: dict[int, Monitor] = {}  # by number of the sign-in
    mailed: dict[str, float] = {}  # by student id, when the last email about them was sent

    def reference_face(student_id: str):
        """The registered face, or None when no photo was added."""
        photo = data_dir / "faces" / student_id
        if not photo.exists():
            return None
        version = student_id, photo.stat().st_mtime_ns  # a replaced photo is read again
        if version not in state["faces"]:
            state["faces"][version] = state["detector"].encode_face(read_image(photo.read_bytes()))
        return state["faces"][version]

    def active_sign_in() -> int | None:
        """The number of the sign-in that sent this picture, or None if it has ended."""
        # The cookie says which student. The page adds the number, because windows of one browser share the cookie.
        student_id, number = session.get("student_id"), request.headers.get("X-Sign-In", type=int)
        known = query("SELECT 1 FROM students WHERE id = ? AND code = ?", (student_id, session.get("code")))
        return number if known and number in sign_ins(student_id, ACTIVE_SIGN_INS) else None

    @app.before_request
    def refuse_other_sites():
        if request.method == "POST" and request.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin":
            return jsonify(message="Requests from other sites are refused."), 403  # they would carry the cookie

    @app.after_request
    def add_headers(response):
        response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"  # no other site can show the page
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    def index():
        return render_template("index.html", keep_days=f"{keep_days:g}")

    @app.post("/verify_student")
    def verify_student():
        data = request.get_json(silent=True)
        data = data if isinstance(data, dict) else {}
        student_id, code = str(data.get("student_id", "")).strip(), digest(str(data.get("access_code", "")))
        right = "SELECT id, name FROM students WHERE id = ? COLLATE NOCASE AND code = ?"
        known = STUDENT_ID.fullmatch(student_id) and query(right, (student_id, code))
        if not known:  # Tries are not limited: nobody can guess 48 random bits, but a limit could lock the student out.
            return jsonify(message="This ID and access code do not match. Your examiner can give you a new code."), 403
        student_id, name = known[0]
        # Signing in again in the same browser does not start "in a row" from zero. It is a copy, so that the pictures
        # of an older window that is still open do not mix with the new ones.
        previous = monitors.get(session.get("sign_in")) if session.get("student_id") == student_id else None
        monitor = copy.copy(previous or Monitor())
        monitor.checking = threading.Lock()
        row = timestamp(), f"Student {student_id} verified"
        number = query("INSERT INTO logs VALUES (NULL, ?, ?) RETURNING id", row)[0]["id"]
        monitors[number] = monitor
        for ended in sign_ins(student_id)[ACTIVE_SIGN_INS:]:
            monitors.pop(ended, None)
        session.update(student_id=student_id, code=code, sign_in=number)
        return jsonify(message=f"Verified. Good luck, {name}.", sign_in=number)

    @app.post("/analyze_frame")
    def analyze_frame():
        """Check one JPEG frame sent by the page."""
        taken = datetime.datetime.now()  # before waiting for the models
        sign_in = active_sign_in()
        if not sign_in:
            return jsonify(message="This sign-in has ended. Sign in again."), 401
        student_id = session["student_id"]
        data = request.get_data()  # before taking the lock, so a stalled upload cannot hold it
        monitor = monitors.setdefault(sign_in, Monitor())
        # Refused, not queued: otherwise one student's pictures could pile up and delay everyone's.
        if not monitor.checking.acquire(blocking=False):
            return jsonify(message="Your last picture is still being checked."), 429
        try:
            shown = hashlib.sha256(data).digest()
            if shown == monitor.last_picture:  # a frozen camera; it shows nothing new, so it is not seeing the student
                return jsonify(problem="Picture does not change")
            with lock:
                if not active_sign_in():  # newer ones came while this picture waited
                    return jsonify(message="This sign-in has ended. Sign in again."), 401
                image = read_image(data)  # one at a time, because a small file can unpack to 300 MB
                if image is None or image.shape[0] * image.shape[1] > MAX_FRAME_PIXELS:
                    return jsonify(message="That is not a picture, or it is too large."), 400
                state["detector"] = state["detector"] or Detector()
                findings = state["detector"].analyse(image, reference_face(student_id))
                findings = [f for f in findings if f.confidence >= threshold]
                now = time.monotonic()
                events = monitor.update(findings, now)
                alert = events and now - mailed.get(student_id, -math.inf) >= MAIL_EVERY
                if alert:
                    mailed[student_id] = now
            query("INSERT INTO pictures VALUES (?, ?, ?)", (student_id, sign_in, taken.timestamp()))
            monitor.last_picture = shown
        finally:
            monitor.checking.release()

        if events:
            name = f"{student_id}-{taken:%Y%m%d-%H%M%S-%f}.jpg"
            for event in events:
                row = timestamp(taken), student_id, name, event.label, round(event.confidence, 2)
                query("INSERT INTO detections VALUES (NULL, ?, ?, ?, ?, ?)", row)
            # After its rows, because a picture that no row names would never be deleted.
            (data_dir / "frames" / name).write_bytes(jpeg(image))
        if alert:
            seen = ", ".join(f"{e.label} ({e.confidence:.2f})" for e in events)
            text = f"{timestamp(taken)}: {seen}\nPicture: {name}\nThis is not proof. To see everything: flask report"
            mail = f"AI Guardian: check student {student_id}", text
            threading.Thread(target=send_email_alert, args=mail, daemon=True).start()
        # Only what an honest student can correct. The rest would tell a cheater what the camera does not notice.
        return jsonify(problem=next((f.label for f in findings if streak_name(f) == "No face visible"), None))

    @app.cli.command("add-student")
    @click.argument("student_id")
    @click.argument("name")
    @click.argument("email")
    @click.option("--photo", type=click.Path(exists=True, dir_okay=False), help="Clear photo showing only this student.")
    def add_student(student_id, name, email, photo):
        """Register a student, optionally with a photo for face matching."""
        if not STUDENT_ID.fullmatch(student_id):
            raise click.BadParameter("use 1 to 32 letters, digits, hyphens or underscores", param_hint="STUDENT_ID")
        if photo:
            image = read_image(Path(photo).read_bytes())
            if image is None:
                raise click.BadParameter("not a readable image of at most 60 megapixels", param_hint="--photo")
            photo = jpeg(image)  # without what a phone adds, such as the place; the new file is what gets checked
            try:
                (detector or Detector()).encode_face(read_image(photo))
            except ValueError as error:
                raise click.BadParameter(str(error), param_hint="--photo") from error
        name, known = name.strip(), find_student(student_id)
        if known and known["name"].casefold() != name.casefold():  # old findings would get the new name
            raise click.ClickException(f"{known['id']} already belongs to {known['name']}.")
        student_id = known["id"] if known else student_id
        query("INSERT OR REPLACE INTO students (id, name, email) VALUES (?, ?, ?)", (student_id, name, email.strip()))
        if photo:
            (data_dir / "faces" / student_id).write_bytes(photo)
        has_photo = (data_dir / "faces" / student_id).exists()
        click.echo(f"Registered {student_id}{'' if has_photo else ' without a photo, so faces will not be matched'}.")
        give_new_code(student_id)

    @app.cli.command("new-code")
    @click.argument("student_id")
    def new_code(student_id):
        """Replace a student's access code. Whoever signed in with the old one has to sign in again."""
        give_new_code(stored_id(student_id))

    @app.cli.command("remove-student")
    @click.argument("student_id")
    def remove_student(student_id):
        """Delete a student and everything stored about them, and all reports."""
        student_id = stored_id(student_id)
        (data_dir / "faces" / student_id).unlink(missing_ok=True)
        theirs = "student_id = ?"
        named = "event GLOB 'Student ' || ? || ' *'"  # LIKE would take the _ in S_1 for any letter
        delete_data(data_dir, student_id, detections=theirs, pictures=theirs, students="id = ?", logs=named)
        click.echo(f"Deleted everything about {student_id}. Make a new report with: flask report")

    @app.cli.command("report")
    @click.argument("student_id", required=False)
    def report(student_id):
        """Write a page about all students for the examiner, or a copy about one that holds its own pictures."""
        if student_id is not None:
            student_id = stored_id(student_id)

        def source(frame: str) -> str:
            file = data_dir / "frames" / frame
            if student_id and file.exists():
                return "data:image/jpeg;base64," + base64.b64encode(file.read_bytes()).decode()
            return f"frames/{frame}"

        students = []
        for student in query("SELECT * FROM students WHERE id = ? OR ? IS NULL ORDER BY id", (student_id, student_id)):
            who = (student["id"],)
            findings = query("SELECT * FROM detections WHERE student_id = ? ORDER BY id", who)
            students.append((student, len(sign_ins(*who)), query(DAYS_SEEN, who), findings))
        page = data_dir / (f"report-{student_id}.html" if student_id else "report.html")
        text = render_template("report.html", students=students, source=source, made=timestamp())
        page.write_text(text, encoding="utf-8")
        click.echo(f"Open {page.resolve()} in a browser.")

    return app


if __name__ == "__main__":
    print("Loading the models. The first run downloads the EfficientDet weights.")
    server = create_app(detector=Detector())
    delete_old_data(server)
    server.run(host="127.0.0.1", port=5000)
