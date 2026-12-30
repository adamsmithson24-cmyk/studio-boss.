from __future__ import annotations

import functools
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from playwright.sync_api import sync_playwright

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import dashboard, make_project_files, make_web_starter
from starlette.requests import Request


def run_generated_taskboard_in_real_chromium():
    import tempfile
    from pathlib import Path
    tmp_path = Path(tempfile.mkdtemp(prefix='studio-boss-browser-'))
    files = make_web_starter("Build a task tracker web app")
    assert files, "The supported task-tracker brief must generate a project"
    for item in files:
        (tmp_path / item["path"]).write_text(item["content"], encoding="utf-8")

    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 390, "height": 844})
            page.goto(base_url, wait_until="networkidle")

            page.locator("#taskInput").fill("QA task one")
            page.locator("#taskInput").press("Enter")
            assert page.locator("#taskList .task").count() == 1
            assert page.locator("#taskList label").inner_text() == "QA task one"

            page.locator("#taskList .task input[type=checkbox]").check()
            assert page.locator("#taskList .task.done").count() == 1

            page.locator('[data-filter="active"]').click()
            assert page.locator("#taskList .task").count() == 0
            page.locator('[data-filter="done"]').click()
            assert page.locator("#taskList .task").count() == 1
            page.locator('[data-filter="all"]').click()

            page.locator("#taskList .delete").click()
            assert page.locator("#taskList .task").count() == 0

            page.locator("#taskInput").fill("Persist across reload")
            page.locator("#taskForm button[type=submit]").click()
            page.reload(wait_until="networkidle")
            assert page.locator("#taskList label").inner_text() == "Persist across reload"

            page.locator("#taskList .task input[type=checkbox]").check()
            page.locator("#clearDone").click()
            assert page.locator("#taskList .task").count() == 0

            hostile_text = '<img src=x onerror=alert(1)>'
            page.locator("#taskInput").fill(hostile_text)
            page.locator("#taskForm button[type=submit]").click()
            assert page.locator("#taskList img").count() == 0
            assert page.locator("#taskList label").inner_text() == hostile_text

            dimensions = page.evaluate(
                "() => ({viewport: document.documentElement.clientWidth, page: document.documentElement.scrollWidth})"
            )
            assert dimensions["page"] <= dimensions["viewport"], dimensions

            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def run_generated_landing_page_in_real_chromium():
    import tempfile
    from pathlib import Path
    tmp_path = Path(tempfile.mkdtemp(prefix='studio-boss-landing-'))
    project_files, project_kind = make_project_files("Build a business website")
    assert project_kind == "business_landing_page"
    for item in project_files:
        (tmp_path / item["path"]).write_text(item["content"], encoding="utf-8")
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 390, "height": 844})
            page.goto(f"http://127.0.0.1:{server.server_port}", wait_until="networkidle")
            assert page.title() == "Your business | Welcome"
            assert page.get_by_role("link", name="What we do").get_attribute("href") == "#offer"
            page.get_by_role("link", name="What we do").click()
            assert page.locator("#offer").is_visible()
            page.get_by_role("link", name="Contact").click()
            assert page.locator("#contact").is_visible()
            assert page.get_by_role("link", name="Email us").get_attribute("href") == "mailto:hello@example.com"
            dimensions = page.evaluate(
                "() => ({viewport: document.documentElement.clientWidth, page: document.documentElement.scrollWidth})"
            )
            assert dimensions["page"] <= dimensions["viewport"], dimensions
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def run_studio_dashboard_in_real_chromium():
    """Exercise the actual dashboard HTML/CSS at desktop and mobile sizes."""
    import tempfile
    from pathlib import Path

    request = {
        "type": "http", "method": "GET", "scheme": "http", "path": "/",
        "raw_path": b"/", "query_string": b"", "headers": [],
        "server": ("127.0.0.1", 80), "client": ("127.0.0.1", 50000),
    }
    dashboard_request = Request(request)
    dashboard_request.state.csp_nonce = "studio-boss-browser-qa"
    page_html = dashboard(dashboard_request).body.decode("utf-8")
    tmp_path = Path(tempfile.mkdtemp(prefix="studio-boss-dashboard-"))
    (tmp_path / "index.html").write_text(page_html, encoding="utf-8")
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.route("**/capabilities", lambda route: route.fulfill(
                status=200, content_type="application/json", body=(
                    '{"mode":"offline_local_templates","billing_enabled":false,'
                    '"capabilities":[{"id":"task_tracker","name":"Task tracker",'
                    '"description":"A working browser-based task tracker.",'
                    '"outputs":["index.html","styles.css","app.js"],'
                    '"limitations":["Local browser storage only."]}]}'
                )
            ))
            page.route("**/jobs", lambda route: route.fulfill(
                status=200, content_type="application/json", body="[]"
            ))
            page.goto(f"http://127.0.0.1:{server.server_port}", wait_until="networkidle")

            assert page.title() == "Studio Boss"
            assert page.get_by_role("heading", name="Studio Boss").is_visible()
            assert page.get_by_role("button", name="Ask the Boss").is_visible()
            assert page.locator("#token").get_attribute("type") == "password"

            page.locator("#token").fill("browser-qa-token")
            page.locator("#token").press("Tab")
            assert page.get_by_role("heading", name="Task tracker").wait_for(state="visible") is None

            design = page.evaluate("""() => ({
                accent: getComputedStyle(document.documentElement).getPropertyValue('--accent').trim(),
                surface: getComputedStyle(document.documentElement).getPropertyValue('--surface').trim(),
                buttonRadius: getComputedStyle(document.querySelector('button')).borderRadius,
                pageWidth: document.documentElement.scrollWidth,
                viewportWidth: document.documentElement.clientWidth
            })""")
            assert design["accent"] == "#f29a45", design
            assert design["surface"] == "#131923", design
            assert design["buttonRadius"] == "10px", design
            assert design["pageWidth"] <= design["viewportWidth"], design

            page.set_viewport_size({"width": 390, "height": 844})
            mobile = page.evaluate("""() => ({
                pageWidth: document.documentElement.scrollWidth,
                viewportWidth: document.documentElement.clientWidth,
                textareaWidth: document.querySelector('#instruction').getBoundingClientRect().width,
                contentWidth: document.body.getBoundingClientRect().width
            })""")
            assert mobile["pageWidth"] <= mobile["viewportWidth"], mobile
            assert mobile["textareaWidth"] <= mobile["contentWidth"], mobile

            page.locator("#token").focus()
            page.wait_for_function(
                "() => getComputedStyle(document.querySelector('#token')).borderTopColor === 'rgb(242, 154, 69)'"
            )
            focus = page.locator("#token").evaluate(
                "(element) => ({active: document.activeElement === element, border: getComputedStyle(element).borderTopColor})"
            )
            assert focus == {"active": True, "border": "rgb(242, 154, 69)"}, focus

            page.emulate_media(reduced_motion="reduce")
            reduced_motion = page.locator("#askBoss").evaluate(
                "(element) => getComputedStyle(element).transitionDuration"
            )
            assert reduced_motion in {"0s", "0s, 0s, 0s, 0s"}, reduced_motion
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


if __name__ == '__main__':
    run_studio_dashboard_in_real_chromium()
    print('PASS: Studio Boss dashboard desktop/mobile Chromium acceptance checks')
    run_generated_taskboard_in_real_chromium()
    print('PASS: generated Taskboard Chromium acceptance checks')
    run_generated_landing_page_in_real_chromium()
    print('PASS: generated business landing page Chromium acceptance checks')
