"""Optional offline browser smoke test. Run from the repository root."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

from evalforge.board import build, render

data = Path("data")
files = [data / "synthetic_qa.jsonl", data / "before.jsonl", data / "after.jsonl"]
with TemporaryDirectory() as tmp, sync_playwright() as p:
    root = Path(tmp)
    source = root / "sample.html"
    source.write_text(render(build(files[0], files[1:])), encoding="utf8")
    browser = p.chromium.launch(channel="msedge", headless=True)
    tab = browser.new_page(offline=True)
    tab.set_default_timeout(4000)
    errors = []
    tab.on("pageerror", lambda exc: errors.append(str(exc)))
    tab.goto(source.as_uri())
    tab.set_input_files("#files", data / "alternate.jsonl")
    tab.wait_for_selector(".strip:nth-child(3)")
    tab.locator(".strip:nth-child(3) button").last.click()
    assert tab.locator("article").count() == 1
    tab.set_input_files("#files", files[1])
    tab.get_by_text("Use a unique run filename", exact=False).wait_for()
    assert "unique" in tab.inner_text("#notice")
    assert tab.locator(".strip").count() == 3
    attack = "</script><script>alert(1)</script>"
    for filename, record in [
        ("qa", dict(id="1", question=attack, references=["Straße"])),
        ("baseline", dict(id="1", answer="wrong")),
        ("candidate", dict(id="1", answer="STRASSE")),
    ]:
        (root / (filename + ".jsonl")).write_text(json.dumps(record), encoding="utf8")
    tab.set_input_files("#files", list(root.glob("*.jsonl")))
    tab.get_by_text("Fixed 1", exact=True).wait_for()
    assert tab.inner_text("h2") == attack
    with tab.expect_download() as f:
        tab.click("#save")
    saved = root / "saved.html"
    f.value.save_as(saved)
    tab.goto(saved.as_uri())
    assert tab.inner_text("h2") == attack
    assert "plant-06" not in saved.read_text(encoding="utf8")
    assert not errors, errors
    browser.close()
