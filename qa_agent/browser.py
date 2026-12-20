"""Playwright wrapper: observes the page, performs actions, and listens for errors."""

import os
from dataclasses import dataclass, field

from playwright.sync_api import sync_playwright

# Runs inside the page. Tags every visible interactive element with a number
# (data-qa-id) and returns a short description of each one, plus a CSS selector
# that the replay script can use later.
_SNAPSHOT_JS = r"""
() => {
  const sel = 'a, button, input, select, textarea, [role=button], [onclick]';
  const out = [];
  let n = 0;
  for (const el of document.querySelectorAll(sel)) {
    const r = el.getBoundingClientRect();
    const style = getComputedStyle(el);
    if (r.width === 0 || r.height === 0 || style.visibility === 'hidden' || style.display === 'none') continue;
    n += 1;
    el.setAttribute('data-qa-id', String(n));
    const tag = el.tagName.toLowerCase();
    let label = '';
    if (['input', 'select', 'textarea'].includes(tag)) {
      const lab = (el.id && document.querySelector(`label[for="${el.id}"]`)) || el.closest('label');
      if (lab) label = lab.innerText.trim();
    }
    if (!label) label = (el.innerText || el.value || el.getAttribute('aria-label') || el.placeholder || '').trim();
    let selector;
    if (el.id) selector = '#' + CSS.escape(el.id);
    else if (el.name) selector = `${tag}[name="${el.name}"]`;
    else selector = `${tag}:has-text("${label.slice(0, 40).replace(/"/g, '\\"')}")`;
    out.push({ id: n, tag, type: el.type || '', label: label.slice(0, 80), selector });
  }
  return out;
}
"""


@dataclass
class Observation:
    url: str
    title: str
    text: str
    elements: list

    def to_prompt(self) -> str:
        """The page as compact text for the model (much shorter than raw HTML)."""
        lines = [f"URL: {self.url}", f"Title: {self.title}", "", "Visible text:", self.text, "", "Interactive elements:"]
        for e in self.elements:
            kind = e["tag"] + (f"[{e['type']}]" if e["tag"] == "input" and e["type"] else "")
            lines.append(f"  [{e['id']}] {kind} \"{e['label']}\"")
        return "\n".join(lines)


@dataclass
class Signal:
    """Something the listeners caught without the model's help."""

    kind: str          # page_error | console_error | http_error | request_failed
    message: str


@dataclass
class Browser:
    headed: bool = False
    signals: list = field(default_factory=list)

    def __enter__(self):
        self._pw = sync_playwright().start()
        launch = {"headless": not self.headed}
        exe = os.environ.get("QA_BROWSER_EXECUTABLE")
        if exe:
            launch["executable_path"] = exe
        self._browser = self._pw.chromium.launch(**launch)
        self.page = self._browser.new_page()
        self.page.on("pageerror", lambda err: self.signals.append(
            Signal("page_error", f"{getattr(err, 'name', 'Error')}: {getattr(err, 'message', err)}")))
        self.page.on("console", self._on_console)
        self.page.on("response", self._on_response)
        self.page.on("requestfailed", lambda req: self.signals.append(
            Signal("request_failed", f"{req.method} {req.url}: {req.failure}")))
        return self

    def __exit__(self, *exc):
        self._browser.close()
        self._pw.stop()

    def _on_console(self, msg):
        if msg.type == "error" and "Failed to load resource" not in msg.text:
            self.signals.append(Signal("console_error", msg.text))

    def _on_response(self, resp):
        if resp.status >= 400:
            self.signals.append(Signal("http_error", f"{resp.request.method} {resp.url} -> HTTP {resp.status}"))

    # --- observing -------------------------------------------------------
    def observe(self) -> Observation:
        elements = self.page.evaluate(_SNAPSHOT_JS)
        text = self.page.inner_text("body")[:3000]
        return Observation(self.page.url, self.page.title(), text, elements)

    def screenshot(self, path: str):
        self.page.screenshot(path=path, full_page=True)

    # --- acting ----------------------------------------------------------
    def navigate(self, url: str):
        self.page.goto(url)
        self.page.wait_for_load_state("networkidle")

    def click(self, element_id: int):
        self.page.click(f'[data-qa-id="{element_id}"]', timeout=5000)
        self._settle()

    def type_text(self, element_id: int, text: str):
        self.page.fill(f'[data-qa-id="{element_id}"]', text, timeout=5000)

    def _settle(self):
        """Give fetches and re-renders a moment to finish after a click."""
        try:
            self.page.wait_for_load_state("networkidle", timeout=3000)
        except Exception:
            pass
        self.page.wait_for_timeout(300)
