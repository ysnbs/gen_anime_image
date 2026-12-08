import socket
import subprocess
import sys
import time

import httpx
import pytest
from playwright.sync_api import expect

pytestmark = pytest.mark.ui


@pytest.fixture(scope="module")
def server_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port)]
    )
    try:
        for _ in range(100):  # wait up to ~20 s for the server to come up
            try:
                if httpx.get(f"{url}/health").status_code == 200:
                    break
            except httpx.TransportError:
                time.sleep(0.2)
        yield url
    finally:
        proc.terminate()
        proc.wait()


def loaded(img):
    return img.evaluate("el => el.complete && el.naturalWidth > 0")


def test_studio_page(page, server_url):
    page.goto(server_url)
    expect(page.get_by_role("heading", name="Anime Character Studio")).to_be_visible()

    page.get_by_role("button", name="Random").click()
    preview = page.locator("#preview")
    expect(preview).to_have_attribute("src", f"/generate?seed={page.locator('#seed').input_value()}")
    page.wait_for_function("document.getElementById('preview').naturalWidth > 0")
    assert loaded(preview)

    page.locator("#alpha").fill("0.8")
    expect(page.locator("#alpha-out")).to_have_text("80%")
    expect(page.locator("#img-mix")).to_have_attribute("src", "/mix?seed_a=7&seed_b=2024&alpha=0.8")
    page.wait_for_function("document.getElementById('img-mix').naturalWidth > 0")
    assert page.locator(".gallery button").count() == 8
