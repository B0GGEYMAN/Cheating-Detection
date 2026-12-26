# AI Guardian: Cheating Detection for Online Exams

A small web app that watches a student's webcam during an online exam and logs moments an examiner should look at.

Exams are critical for measuring students' knowledge, skills and academic performance. They are used to assess competency, issue credentials and promote merit-based advancement in education and the workplace. But exam fraud is a growing problem, especially with online and remote assessments. Cheating has evolved, from hidden notes and cell phones to impersonation and outside help.

Traditional proctoring methods, such as physical invigilation and online human monitoring, have several limitations:

- **Labour-intensive:** large exams need a large number of invigilators.
- **Human error:** proctors may miss subtle cheating, leading to inconsistent monitoring.
- **Scalability:** monitoring thousands of participants at once is very challenging.
- **Privacy:** some online proctoring solutions collect excessive data and monitor intrusively.

## What it detects

| Logged as | How |
|---|---|
| Cell phone, Book | EfficientDet-D0 trained on COCO |
| Another person | a second face, or a second person found by EfficientDet |
| No face visible | face_recognition finds no face |
| Picture too dark | no face is found and the picture is almost black, as with a covered camera or no light |
| Face does not match | the face differs from the student's registered photo |
| Looking Left, Looking Right | position of the nose between the eyes |

The page sends one picture every 2 seconds. A finding is logged when its confidence reaches the threshold in two pictures in a row, and at most once every 30 seconds. The picture is saved with it. A picture that is exactly the same as the last one comes from a frozen camera and is not checked again. The page tells the student only what they can correct: that their face is not visible, that the picture is too dark or that the camera keeps sending the same picture. Everything else is only for the examiner. When the camera stops, a button starts it again without the code.

"In a row" is counted for each sign-in, so clean pictures from a second window cannot interrupt the count of the first. A student can always sign in again. The newest three sign-ins stay active and a fourth ends the oldest, so one student has at most three pictures waiting to be checked.

## The report

`flask report` lists every registered student. For each day it shows:

- **When the student signed in.** Opening the page again counts as a new sign-in.
- **The pictures:** how many, and when the first and the last one came. A picture that is the same as the one before does not count.
- **Time not seen:** all gaps of more than 10 seconds without a new picture, from the first sign-in of the day to the last picture, and when the longest one began. A closed page, a camera that is not allowed yet, stopped or frozen, a slow network and a busy server all look the same here. It is a fact and not a finding.
- **Two sign-ins at once,** and for how long. This can be a second person, but also a second tab or a clock that was changed on the computer.
- **Findings** with their pictures. A finding is not proof. Talk to the student first.

Data is deleted after some time, so the report never says that a student did not sign in, only that nothing is stored. Each day stands alone, so a gap over midnight is not counted.

## Setup

You need Python 3.11 to 3.13, plus CMake and a C++ compiler, because `face_recognition` compiles dlib. That step can take several minutes. Macs with an Intel processor cannot run it, because PyTorch no longer supports them.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

flask add-student S1 "Asha Rao" asha@example.com --photo asha.jpg
python app.py
```

`flask add-student` prints an access code, for example `3f9a-1c2e-77b0`. Give it to the student in private: whoever has the ID and the code can sign in as that student. Capitals, spaces and hyphens do not matter when it is typed. Capitals do not matter in an ID either, so `s1` and `S1` are the same student.

Open <http://127.0.0.1:5000>, enter the ID and the code and allow the camera. The first start downloads the EfficientDet weights. Without `--photo`, everything works except face matching.

### Commands

| Command | What it does |
|---|---|
| `flask add-student ID NAME EMAIL [--photo FILE]` | registers a student and prints the access code. For an ID that exists it replaces the email, the photo and the code, but only if the name is the same |
| `flask new-code ID` | replaces a lost or shared code. Whoever signed in with the old one has to sign in again |
| `flask report` | writes `dataset/report.html` about all students, for the examiner to open in a browser. It works while the server runs, and only on the computer with `dataset/` |
| `flask report ID` | writes `dataset/report-ID.html` about one student. The pictures are inside the file, so it can be given to the student |
| `flask remove-student ID` | deletes the student, their photo, findings, pictures and times, and all reports, because those may show them. Close the student's page first |

### Updating from an older version

- **Older versions kept everything. This one deletes findings, their pictures and all times that are older than 30 days when the server starts.** It says how many there are and asks first. Answer no to keep them: nothing is deleted and the server stops. Then set `KEEP_DAYS` to more days and start it again.
- Students stay registered, but each needs an access code: run `flask new-code ID` once for each.

### Optional settings

Set these as environment variables.

| Variable | Meaning |
|---|---|
| `THRESHOLD` | from 0 to 1, the default is 0.7. A lower value finds more and is wrong more often. It works for a phone, a book and a second person found by EfficientDet, where it is how sure the model is, and for looking left or right, where it is how far the head is turned. The other findings are yes or no, so it does not change them |
| `KEEP_DAYS` | days after which findings, saved pictures and times are deleted; the default is 30. The report names this number, so set it for `flask report`, too |
| `SECRET_KEY` | signs the cookies of students who are signed in. Without it, a random key is made once and kept in `dataset/secret_key` |
| `EMAIL_HOST`, `ADMIN_EMAIL` | turn on email alerts and say who gets them: at most one about each student in 10 minutes |
| `EMAIL_PORT`, `EMAIL_USER`, `EMAIL_PASSWORD` | mail server login; the port defaults to 587 |

### Personal data

`dataset/` holds the students' details and photos, the saved pictures, the database, the reports and the key for the cookies.

- Before the camera starts, the page says what is recorded, who sees it, for how long, that the software makes mistakes and whom to ask for another arrangement. The student has to tick a box to go on.
- A registered photo is saved as a new file, so the place and other details that a phone writes into a photo are not kept. A photo from an older version still has them until you add it again with `flask add-student`, which also makes a new code.
- Data older than `KEEP_DAYS` is deleted when you start the server with `python app.py`, together with the reports that may show it. The server asks first, and stops if you answer no or if nobody can answer. The `flask` commands never do this. To keep data longer than 30 days, set `KEEP_DAYS` before every start. Registrations and photos stay until `flask remove-student`.
- Copies of a report that you moved out of `dataset/` or gave away are yours to delete.
- On Linux and macOS only your own account can open `dataset/`. On Windows the program cannot set this, so keep the folder in your user folder, which other accounts normally cannot open.

## Files

```
app.py                 web server, database and email alerts
detector.py            EfficientDet, face matching and head direction
report.py              what the report says about each day
templates/index.html   the page the student sees
templates/report.html  the report for the examiner
tests/                 pytest suite
dataset/               created on first run: database, photos, saved pictures, reports and key
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

`tests/test_app.py` uses a stand-in for the models. `tests/test_page.py` opens the page in Chromium with a fake camera and is skipped without Playwright (`pip install playwright && playwright install chromium`). `tests/test_models.py` runs the real ones on a sample portrait and is skipped if they are not installed.

## Limits

- This is a prototype. Its accuracy has not been measured on real exams.
- A finding is a reason to look at the saved picture, not proof of cheating. Reading, thinking or poor light can trigger one.
- Wrong access codes are not counted or limited, so nobody can lock a student out. A code has 48 random bits, too many to guess over a network.
- The student's face must be at least about 80 pixels wide in the 640-pixel picture, so they need to sit fairly close.
- Head direction is a rough guess and does not track the eyes.
- A photo held up to the camera can pass the face check.
- These cannot be detected: a program that sends pictures instead of the page, a video that is played in a loop as the camera, a student who gives their ID and code to somebody else (unless a photo is registered and the faces differ), and anything outside the picture, such as notes behind the camera or a second device.
- The page needs the student to leave it open. When it is closed, the report shows the time that was not seen, but not why.
- The server listens on this computer only. Other computers would need HTTPS, because browsers allow the camera only on secure pages.
