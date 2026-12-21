"""Serve the demo shop from a background thread, so tests and evals need no second terminal."""

import contextlib
import functools
import http.server
import threading
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent.parent / "demo_site"


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@contextlib.contextmanager
def serve_demo(port=0):
    """Yield the demo shop's URL. POST requests get HTTP 501 (that is seeded bug order_501)."""
    handler = functools.partial(_QuietHandler, directory=str(DEMO_DIR))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/index.html"
    finally:
        server.shutdown()
        server.server_close()
