"""Capture a reproducible local demo after Streamlit is running on port 8501."""

from pathlib import Path

from playwright.sync_api import sync_playwright


OUTPUT = Path("chat_with_pdfs/assets/chat-demo.png")


def ask_and_wait(page, question: str, timeout: int = 600_000) -> None:
    source_panels = page.get_by_text("Sources and retrieval details", exact=True)
    expected_count = source_panels.count() + 1
    chat = page.get_by_placeholder("Ask something about your documents...")
    chat.fill(question)
    chat.press("Enter")
    source_panels.nth(expected_count - 1).wait_for(state="visible", timeout=timeout)


with sync_playwright() as playwright:
    browser = playwright.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1100}, device_scale_factor=1)
    page.set_default_timeout(600_000)
    page.goto("http://127.0.0.1:8501", wait_until="networkidle", timeout=60_000)

    page.get_by_role("button", name="Save and index").click()
    page.get_by_text("Indexed:", exact=False).wait_for(timeout=600_000)
    print("Document indexed", flush=True)

    questions = [
        "¿Cómo reduce este sistema las alucinaciones, qué técnicas de recuperación usa y cuál es la configuración recomendada?",
    ]
    for question in questions:
        ask_and_wait(page, question)
        print(f"Answered: {question}", flush=True)

    page.get_by_text("Sources and retrieval details").last.click()
    page.wait_for_timeout(1_000)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(OUTPUT), full_page=True)
    print(f"Saved {OUTPUT}", flush=True)
    browser.close()

