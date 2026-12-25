"""Runs the page in Chromium with a fake camera. Skipped when Playwright or its browser is not installed."""

import threading
import time

import pytest
from werkzeug.serving import make_server

import app as guardian
from test_app import ASHA, FakeDetector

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
    """The page with the student's details filled in, on a phone-sized screen."""
    web = guardian.create_app(tmp_path, detector)
    web.test_cli_runner().invoke(args=["add-student", *ASHA.values()])
    server = make_server("127.0.0.1", 0, web, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    page = browser.new_page(viewport={"width": 320, "height": 640})
    page.add_init_script(SETUP)
    page.goto(f"http://127.0.0.1:{server.server_port}")
    page.get_by_label("Student ID").fill(ASHA["student_id"])
    page.get_by_label("Name").fill(ASHA["student_name"])
    page.get_by_label("Email").fill(ASHA["student_email"])
    yield page
    page.close()
    server.shutdown()
    server.server_close()


def verify(page):
    page.get_by_role("button", name="Verify and start camera").click()


def status(page, text):
    page.locator("#status", has_text=text).wait_for(timeout=5000)


def pictures_sent_in_two_seconds(page, detector):
    detector.references.clear()
    page.wait_for_timeout(2000)  # one loop sends at most 10: one, then a 0.2 s wait
    return len(detector.references)


def test_second_click_during_the_camera_prompt_starts_one_camera(page, detector):
    page.evaluate("window.promptDelay = 500")
    verify(page)
    page.wait_for_timeout(200)
    verify(page)
    status(page, "All clear")
    page.wait_for_timeout(500)
    assert page.evaluate("cameras.length") == 1
    assert 3 <= pictures_sent_in_two_seconds(page, detector) <= 10


def test_restarting_a_dropped_camera_does_not_double_the_pictures(page, detector):
    verify(page)
    status(page, "All clear")
    analyse, detector.analyse = detector.analyse, lambda *args: time.sleep(1) or []
    page.wait_for_timeout(500)  # a picture is being checked when the camera drops
    page.evaluate("cameras[0].stop(); cameras[0].dispatchEvent(new Event('ended'))")
    status(page, "The camera stopped")
    verify(page)
    page.wait_for_function("cameras.length == 2")
    detector.analyse = analyse
    status(page, "All clear")
    assert 3 <= pictures_sent_in_two_seconds(page, detector) <= 10


def test_lost_and_silent_server_are_explained_and_recovered_from(page):
    verify(page)
    status(page, "All clear")
    page.route("**/analyze_frame", lambda route: route.abort())
    status(page, "The last picture was not checked: The server could not be reached.")
    page.unroute("**/analyze_frame")
    status(page, "All clear")
    page.route("**/analyze_frame", lambda route: None)  # never answers
    status(page, "The last picture was not checked: The server could not be reached.")


def test_an_unchanged_status_is_not_announced_again(page, detector):
    verify(page)
    status(page, "All clear")
    page.evaluate(
        "window.changes = 0; new MutationObserver(() => changes++)"
        ".observe(document.getElementById('status'), { childList: true })"
    )
    assert pictures_sent_in_two_seconds(page, detector) >= 3
    assert page.evaluate("changes") == 0


def test_page_fits_a_small_phone(page):
    verify(page)
    status(page, "All clear")
    assert page.evaluate("document.documentElement.scrollWidth") == 320
    # The form is as wide as the space inside the white box; nothing may stick out of it.
    sticking_out = page.evaluate(
        "() => { const edge = (e) => e.getBoundingClientRect().right, limit = edge(document.forms[0]) + 0.5;"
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
    status(page, "All clear")


def test_the_threshold_box_shows_the_students_own_value_after_a_new_sign_in(page):
    verify(page)
    status(page, "All clear")
    page.locator("#threshold").fill("0.5")
    page.get_by_role("button", name="Set Threshold").click()
    page.locator("#thresholdMessage", has_text="0.5").wait_for(timeout=5000)
    page.context.clear_cookies()
    page.reload()
    assert page.locator("#threshold").input_value() == "0.7"
    page.get_by_label("Student ID").fill(ASHA["student_id"])
    page.get_by_label("Name").fill(ASHA["student_name"])
    page.get_by_label("Email").fill(ASHA["student_email"])
    verify(page)
    status(page, "All clear")
    assert page.locator("#threshold").input_value() == "0.5"
