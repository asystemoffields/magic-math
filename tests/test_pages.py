"""Run outside the checkout with the built wheel installed. No checkpoint needed."""
from http.server import ThreadingHTTPServer
from threading import Thread
import unittest
from urllib.request import urlopen

from magicmath.chat import CHAT_HTML
from magicmath.web import AppState, EventHub, make_handler


class Pages(unittest.TestCase):
    def test_served_html(self):
        state = AppState(EventHub())
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.shutdown)
        for path, title in [(state.page, "live training"), (CHAT_HTML, "playground")]:
            with self.subTest(page=title):
                state.page = path
                with urlopen(f"http://127.0.0.1:{server.server_port}/", timeout=5) as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(response.headers.get_content_type(), "text/html")
                    html = response.read().decode("utf-8")
                    self.assertIn(f"<title>magic-math · {title}</title>", html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
