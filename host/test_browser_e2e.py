#!/usr/bin/env python3
"""Headless Playwright browser E2E smoke tests for ZUBoard 1CG live web cockpits.

Boots `host/imu_live_web.py --mock` and `host/radar_live_web.py --mock` on
ephemeral localhost ports, loads each UI in headless Chromium, asserts Plotly
charts render, live telemetry streams, interactive controls respond, and zero
uncaught JS exceptions or local HTTP >=400 errors occur.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
sync_playwright = playwright_sync.sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
IGNORED_EXTERNAL_TILE_PATTERNS = (
    "tile.openstreetmap.org",
    "basemaps.cartocdn.com",
    "arcgisonline.com",
    "unpkg.com/maki",
    "favicon.ico",
)
IGNORED_MAPLIBRE_PAGE_ERRORS = (
    "Map error.",
    "Style is not done loading.",
)


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_http_ready(url: str, proc: subprocess.Popen[str], timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5)
            raise RuntimeError(f"Server exited early (rc={proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError) as exc:
            last_err = str(exc)
        time.sleep(0.25)
    raise TimeoutError(f"Timed out waiting for {url} (last error: {last_err})")


@contextmanager
def _run_web_server(script_rel: str, extra_args: list[str]) -> Iterator[str]:
    port = _free_tcp_port()
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    cmd = [
        sys.executable,
        str(REPO_ROOT / script_rel),
        "--mock",
        "--no-browser",
        "--web-port",
        str(port),
        *extra_args,
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_http_ready(url, proc)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _launch_chromium(pw):
    kwargs: dict[str, object] = {"headless": True}
    exec_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
    if exec_path:
        kwargs["executable_path"] = exec_path
    return pw.chromium.launch(**kwargs)


def _attach_error_listeners(page, base_url: str) -> tuple[list[str], list[str], list[str]]:
    page_errors: list[str] = []
    console_errors: list[str] = []
    local_http_errors: list[str] = []

    def _on_pageerror(err) -> None:
        msg = str(err)
        if msg in IGNORED_MAPLIBRE_PAGE_ERRORS:
            return
        page_errors.append(msg)

    page.on("pageerror", _on_pageerror)

    def _on_console(msg) -> None:
        if msg.type != "error":
            return
        txt = msg.text
        if any(pat in txt for pat in IGNORED_EXTERNAL_TILE_PATTERNS):
            return
        if "Failed to load resource" in txt and not local_http_errors:
            # Ignore external map tile / favicon network errors when zero local requests failed
            return
        console_errors.append(txt)

    def _on_response(resp) -> None:
        if resp.url.startswith(base_url) and resp.status >= 400 and not resp.url.endswith("/favicon.ico"):
            local_http_errors.append(f"{resp.url} -> HTTP {resp.status}")

    page.on("console", _on_console)
    page.on("response", _on_response)
    return page_errors, console_errors, local_http_errors


def test_imu_live_web_playwright_smoke() -> None:
    with _run_web_server("host/imu_live_web.py", []) as base_url:
        with sync_playwright() as pw:
            browser = _launch_chromium(pw)
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 960})
                page_errors, console_errors, local_http_errors = _attach_error_listeners(page, base_url)

                page.goto(base_url, wait_until="domcontentloaded", timeout=30_000)

                # Wait for Plotly + initial mock telemetry render across core charts
                page.wait_for_function(
                    """() => {
                        const mode = (document.getElementById('pillMode')?.textContent || '').trim();
                        const hasMap = document.querySelector('#plotMap .plot-container') !== null;
                        const hasErr = document.querySelector('#plotErr .plot-container') !== null;
                        const hasPl = document.querySelector('#plotPl .plot-container') !== null;
                        return typeof window.Plotly !== 'undefined' && mode.length > 0 && hasMap && hasErr && hasPl;
                    }""",
                    timeout=35_000,
                )

                # Verify live KPIs populated and controls respond cleanly
                k_rate = (page.locator("#kRate").text_content() or "").strip()
                assert k_rate and k_rate != "—", f"Expected live rate KPI, got: {k_rate!r}"

                page.click("#btnPause")
                page.wait_for_function(
                    "() => (document.getElementById('btnPause')?.textContent || '').trim() === 'Resume'",
                    timeout=10_000,
                )
                page.click("#btnThermal")
                page.wait_for_timeout(300)
                page.click("#btnTheme")
                page.wait_for_timeout(300)
                page.click("#btnPause")
                page.wait_for_function(
                    "() => (document.getElementById('btnPause')?.textContent || '').trim() === 'Pause'",
                    timeout=10_000,
                )

                # Verify live keyboard shortcuts (2 -> Telemetry tab, 1 -> Flight Deck, Space -> Pause/Resume, R -> Rewind)
                # Ensure focus is not on a <button>, since the Space hotkey intentionally ignores focused buttons.
                page.evaluate("() => { if (document.activeElement && document.activeElement.blur) document.activeElement.blur(); }")
                page.keyboard.press("2")
                page.wait_for_function(
                    "() => document.getElementById('tabBtnTelemetry')?.getAttribute('aria-selected') === 'true'",
                    timeout=10_000,
                )
                page.keyboard.press("1")
                page.wait_for_function(
                    "() => document.getElementById('tabBtnFlight')?.getAttribute('aria-selected') === 'true'",
                    timeout=10_000,
                )
                page.keyboard.press("Space")
                page.wait_for_function(
                    "() => (document.getElementById('btnPause')?.textContent || '').trim() === 'Resume'",
                    timeout=10_000,
                )
                page.keyboard.press("Space")
                page.wait_for_function(
                    "() => (document.getElementById('btnPause')?.textContent || '').trim() === 'Pause'",
                    timeout=10_000,
                )
                page.keyboard.press("r")
                page.wait_for_timeout(300)

                assert local_http_errors == [], f"Local HTTP errors: {local_http_errors}"
                assert page_errors == [], f"Uncaught JS page errors: {page_errors}"
                assert console_errors == [], f"Console errors: {console_errors}"
            finally:
                browser.close()


def test_radar_live_web_playwright_smoke() -> None:
    with _run_web_server(
        "host/radar_live_web.py",
        ["--m-pulses", "64", "--interval-ms", "200"],
    ) as base_url:
        with sync_playwright() as pw:
            browser = _launch_chromium(pw)
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 960})
                page_errors, console_errors, local_http_errors = _attach_error_listeners(page, base_url)

                page.goto(base_url, wait_until="domcontentloaded", timeout=30_000)

                # Wait for Plotly + primary live RDM render
                page.wait_for_function(
                    """() => {
                        const mode = (document.getElementById('badgeMode')?.textContent || '').trim();
                        const hasRdm = document.querySelector('#plotRdm .plot-container') !== null;
                        return typeof window.Plotly !== 'undefined' && mode.length > 0 && hasRdm;
                    }""",
                    timeout=35_000,
                )

                # Scroll trajectory panel into view (IntersectionObserver lazy-renders it)
                page.locator("#plotTraj2D").scroll_into_view_if_needed()
                page.wait_for_function(
                    "() => document.querySelector('#plotTraj2D .plot-container') !== null",
                    timeout=20_000,
                )

                # Exercise pause, deterministic single CPI step, and reset
                page.click("#btnPause")
                page.wait_for_timeout(300)
                page.click("#btnStep")
                page.wait_for_timeout(600)
                page.click("#btnReset")
                page.wait_for_timeout(500)

                assert local_http_errors == [], f"Local HTTP errors: {local_http_errors}"
                assert page_errors == [], f"Uncaught JS page errors: {page_errors}"
                assert console_errors == [], f"Console errors: {console_errors}"
            finally:
                browser.close()
