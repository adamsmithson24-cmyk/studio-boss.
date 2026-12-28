from __future__ import annotations

import functools
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from playwright.sync_api import sync_playwright

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import make_project_files, make_web_starter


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


if __name__ == '__main__':
    run_generated_taskboard_in_real_chromium()
    print('PASS: generated Taskboard Chromium acceptance checks')
    run_generated_landing_page_in_real_chromium()
    print('PASS: generated business landing page Chromium acceptance checks')
