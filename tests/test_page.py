"""Runs the page in Chromium with a fake camera. Skipped when Playwright or its browser is not installed."""

import sqlite3
import threading
import time

import pytest
from werkzeug.serving import make_server

import app as guardian
from detector import Finding
from test_app import FakeDetector, add, sign_in

pytest.importorskip("playwright")
from playwright.sync_api import Error, sync_playwright  # noqa: E402

# Waits in the page are 10 times shorter, and the tests can see every camera that was opened.
SETUP = """
const timer = window.setTimeout, limit = AbortSignal.timeout, camera = navigator.mediaDevices;
window.setTimeout = (call, ms) => timer(call, ms / 10);
AbortSignal.timeout = (ms) => limit.call(AbortSignal, ms / 60);
const open = camera.getUserMedia.bind(camera);
window.cameras = [];
camera.getUserMedia = async (wanted) => {
  await new Promise((resolve) => timer(resolve, window.promptDelay || 0));
  const stream = await open(wanted);
  cameras.push(stream.getVideoTracks()[0]);
  return stream;
};
"""


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(
                args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"]
            )
        except Error as error:
            if "Executable doesn't exist" not in str(error):
                raise
            pytest.skip("Chromium is not installed: run playwright install chromium")
        yield browser
        browser.close()


@pytest.fixture
def detector():
    return FakeDetector()


@pytest.fixture
def page(browser, tmp_path, detector):
    """The page with the student's ID and code filled in, on a phone-sized screen."""
    web = guardian.create_app(tmp_path, detector)
    code = add(web)
    server = make_server("127.0.0.1", 0, web, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    context = browser.new_context(viewport={"width": 320, "height": 640})
    page = context.new_page()
    page.add_init_script(SETUP)
    page.goto(f"http://127.0.0.1:{server.server_port}")
    fill_in(page, code)
    page.code = code
    page.server = web
    yield page
    context.close()
    server.shutdown()
    server.server_close()


def fill_in(page, code):
    page.get_by_label("Student ID").fill("S1")
    page.get_by_label("Access code").fill(code)
    page.get_by_role("checkbox").check()


def verify(page):
    page.get_by_role("button", name="Verify and start camera").click()


def restart(page):
    page.get_by_role("button", name="Start the camera again").click()


def status(page, text):
    page.locator("#status", has_text=text).wait_for(timeout=5000)


def pictures_sent_in_two_seconds(page, detector):
    detector.references.clear()
    page.wait_for_timeout(2000)  # one loop sends at most 10: one, then a 0.2 s wait
    return len(detector.references)


def test_a_double_click_starts_one_camera(page, detector):
    page.evaluate("window.promptDelay = 500")
    page.get_by_role("button", name="Verify and start camera").dblclick()
    page.wait_for_timeout(200)
    assert page.locator("button:visible").count() == 0  # nothing to click while the browser asks for the camera
    status(page, "Your pictures are being checked")
    page.evaluate("cameras[0].stop(); cameras[0].dispatchEvent(new Event('ended'))")
    page.get_by_role("button", name="Start the camera again").dblclick()
    status(page, "Your pictures are being checked")
    page.wait_for_timeout(500)
    assert page.evaluate("cameras.length") == 2
    assert 3 <= pictures_sent_in_two_seconds(page, detector) <= 10


@pytest.mark.parametrize("width, height", [(1366, 650), (390, 700)])
def test_after_signing_in_the_code_is_gone_and_messages_are_on_the_screen(page, detector, width, height):
    def on_screen(selector):
        box = page.locator(selector).bounding_box()
        return box["y"] >= 0 and box["y"] + box["height"] <= height

    page.set_viewport_size({"width": width, "height": height})
    fill_in(page, "wrong")
    verify(page)
    page.locator("#verifyMessage", has_text="do not match").wait_for(timeout=5000)
    assert on_screen("#verifyMessage")
    fill_in(page, page.code)
    verify(page)
    status(page, "Your pictures are being checked")
    assert page.locator("#accessCode").input_value() == "" and not page.locator("#studentForm").is_visible()
    assert on_screen("#status") and on_screen("#videoStream")
    detector.findings = [Finding("No face visible", 1.0)]
    status(page, "Your face is not visible")
    assert on_screen("#status")
    page.evaluate("cameras[0].stop(); cameras[0].dispatchEvent(new Event('ended'))")
    assert on_screen("#status") and on_screen("#restart")


def test_a_dropped_camera_starts_again_without_the_code_and_without_double_pictures(page, detector):
    sign_ins = []
    page.on("request", lambda request: request.url.endswith("/verify_student") and sign_ins.append(1))
    verify(page)
    status(page, "Your pictures are being checked")
    assert not page.locator("#restart").is_visible()
    analyse, detector.analyse = detector.analyse, lambda *args: time.sleep(1) or []
    page.wait_for_timeout(500)  # a picture is being checked when the camera drops
    page.evaluate("cameras[0].stop(); cameras[0].dispatchEvent(new Event('ended'))")
    status(page, "The camera stopped")
    restart(page)
    page.wait_for_function("cameras.length == 2")
    detector.analyse = analyse
    status(page, "Your pictures are being checked")
    assert not page.locator("#restart").is_visible() and sign_ins == [1]
    assert 3 <= pictures_sent_in_two_seconds(page, detector) <= 10


def test_a_refused_camera_can_be_allowed_later_without_the_code(page):
    page.evaluate("""() => {
        window.allowed = navigator.mediaDevices.getUserMedia;
        navigator.mediaDevices.getUserMedia = async () => { throw new DOMException('no', 'NotAllowedError'); };
    }""")
    verify(page)
    status(page, "The camera could not start")
    page.evaluate("() => { navigator.mediaDevices.getUserMedia = allowed; }")
    restart(page)
    status(page, "Your pictures are being checked")


def test_the_form_comes_back_only_when_the_sign_in_has_ended(page):
    verify(page)
    status(page, "Your pictures are being checked")
    for _ in range(guardian.ACTIVE_SIGN_INS):
        sign_in(page.server, page.code)
    status(page, "This sign-in has ended. Sign in again.")
    assert page.evaluate("cameras[0].readyState") == "ended"  # nothing is checked, so the camera is off
    assert not page.locator("#videoStream").is_visible() and not page.locator("#restart").is_visible()
    assert not page.get_by_role("checkbox").is_checked()  # it may be another student now
    fill_in(page, page.code)
    verify(page)
    status(page, "Your pictures are being checked")


def test_lost_and_silent_server_are_explained_and_recovered_from(page):
    verify(page)
    status(page, "Your pictures are being checked")
    page.route("**/analyze_frame", lambda route: route.abort())
    status(page, "The last picture was not checked: The server could not be reached.")
    page.unroute("**/analyze_frame")
    status(page, "Your pictures are being checked")
    page.route("**/analyze_frame", lambda route: None)  # never answers
    status(page, "The last picture was not checked: The server could not be reached.")


def test_an_unchanged_status_is_not_announced_again(page, detector):
    verify(page)
    status(page, "Your pictures are being checked")
    page.evaluate(
        "window.changes = 0; new MutationObserver(() => changes++)"
        ".observe(document.getElementById('status'), { childList: true })"
    )
    assert pictures_sent_in_two_seconds(page, detector) >= 3
    assert page.evaluate("changes") == 0


def test_page_fits_a_small_phone(page):
    verify(page)
    status(page, "Your pictures are being checked")
    assert page.evaluate("document.documentElement.scrollWidth") == 320
    # The message is as wide as the space inside the white box; nothing may stick out of it.
    sticking_out = page.evaluate(
        "() => { const edge = (e) => e.getBoundingClientRect().right, limit = edge(document.getElementById('status')) + 0.5;"
        " return [...document.querySelectorAll('.container *')].filter((e) => edge(e) > limit).map((e) => e.id); }"
    )
    assert sticking_out == []


def test_an_unanswered_camera_prompt_says_what_to_do(page):
    page.evaluate("window.promptDelay = 100000")
    verify(page)
    status(page, "If nothing happens, reload the page")


def test_a_browser_without_abort_signal_timeout_works(page):
    page.evaluate("AbortSignal.timeout = undefined")
    verify(page)
    status(page, "Your pictures are being checked")


def test_the_page_does_not_tell_a_cheater_what_was_noticed(page, detector):
    verify(page)
    status(page, "Your pictures are being checked")
    detector.findings = [Finding("Cell phone", 0.9)]
    assert pictures_sent_in_two_seconds(page, detector) >= 3
    assert page.locator("#status").inner_text() == "Your pictures are being checked."
    detector.findings = [Finding("Cell phone", 0.9), Finding("No face visible", 1.0)]
    status(page, "Your face is not visible")
    detector.findings = [Finding("Picture too dark", 1.0)]
    status(page, "too dark")


def test_a_stopped_camera_is_not_shown_as_watching(page, detector):
    verify(page)
    status(page, "Your pictures are being checked")
    detector.analyse = lambda *args: time.sleep(0.5) or []
    page.wait_for_timeout(300)  # a picture is being checked when the camera is unplugged
    page.evaluate("cameras[0].stop(); cameras[0].dispatchEvent(new Event('ended'))")
    status(page, "The camera stopped")
    page.wait_for_timeout(1000)  # its answer must not bring the old message back
    assert "The camera stopped" in page.locator("#status").inner_text()
    assert not page.locator("#videoStream").is_visible()  # it would show the last picture for ever
    restart(page)
    status(page, "Your pictures are being checked")
    assert page.locator("#videoStream").is_visible()


def test_a_paused_camera_is_not_shown_as_working(page):
    verify(page)
    status(page, "Your pictures are being checked")
    page.evaluate("Object.defineProperty(cameras[0], 'muted', { value: true })")  # as a switch on the laptop does
    status(page, "Your camera sends no picture")


def test_the_camera_does_not_start_before_the_student_agrees(page):
    page.get_by_role("checkbox").uncheck()
    verify(page)
    page.wait_for_timeout(500)
    assert page.evaluate("cameras.length") == 0 and page.locator("#verifyMessage").inner_text() == ""
    page.get_by_role("checkbox").check()
    verify(page)
    status(page, "Your pictures are being checked")


def test_two_tabs_of_one_browser_do_not_block_each_other(page, detector):
    verify(page)
    status(page, "Your pictures are being checked")
    second = page.context.new_page()
    second.add_init_script(SETUP)
    second.goto(page.url)
    fill_in(second, page.code)
    verify(second)
    status(second, "Your pictures are being checked")
    analyse, detector.analyse = detector.analyse, lambda *args: time.sleep(0.05) or analyse(*args)
    problems = []
    for tab in (page, second):
        tab.on("response", lambda answer: answer.ok or problems.append(answer.status))
    assert pictures_sent_in_two_seconds(page, detector) >= 6
    assert problems == []


def test_a_frozen_camera_is_noticed_and_the_student_is_told(page, detector, tmp_path):
    """This works only because a browser sends exactly the same bytes for a picture that did not change."""
    page.evaluate("""
        const canvas = document.createElement('canvas'), pen = canvas.getContext('2d');
        [canvas.width, canvas.height] = [640, 480];
        pen.fillStyle = 'teal';
        pen.fillRect(50, 50, 300, 200);
        const stream = canvas.captureStream();
        navigator.mediaDevices.getUserMedia = async () => { setTimeout(() => pen.fillRect(0, 0, 9, 9), 500); return stream; };
    """)
    sent = []
    page.on("request", lambda request: request.url.endswith("/analyze_frame") and sent.append(1))
    verify(page)
    status(page, "Your camera keeps sending the same picture")
    page.wait_for_timeout(2000)
    assert len(sent) >= 5 and len(detector.references) <= 2  # before and after the small change
    with sqlite3.connect(tmp_path / "proctoring.db") as db:
        assert db.execute("SELECT count(*) FROM pictures").fetchone()[0] <= 2
    db.close()
