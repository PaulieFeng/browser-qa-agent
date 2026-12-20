import functools
import http.server
import threading
from pathlib import Path

import pytest

DEMO = Path(__file__).resolve().parent.parent / "demo_site"


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="session")
def demo_url():
    """Serve demo_site/ on a free port. POST requests get HTTP 501, which is bug 3."""
    handler = functools.partial(_QuietHandler, directory=str(DEMO))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/index.html"
    server.shutdown()
