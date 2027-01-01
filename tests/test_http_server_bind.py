"""Verify HTTP server binding with IPv4 and IPv6 addresses."""

import http.client
import socket
import sys
import threading
import unittest
from contextlib import closing
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from http_server import ReusePortThreadingHTTPServer, _http_address


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, format, *args):
        pass


class ServerBindTest(unittest.TestCase):
    def check_request(self, bind_host, connect_host, family):
        with ReusePortThreadingHTTPServer((bind_host, 0), Handler) as server:
            self.assertEqual(server.socket.family, family)
            server.timeout = 3
            thread = threading.Thread(target=server.handle_request, daemon=True)
            thread.start()
            try:
                with closing(http.client.HTTPConnection(connect_host, server.server_port, timeout=3)) as client:
                    client.request("GET", "/")
                    response = client.getresponse()
                    self.assertEqual(response.status, 200)
                    self.assertEqual(response.read(), b"ok")
            finally:
                thread.join(timeout=4)
            self.assertFalse(thread.is_alive())

    def test_ipv4_wildcard(self):
        self.check_request("0.0.0.0", "127.0.0.1", socket.AF_INET)
        self.assertEqual(_http_address("0.0.0.0", 8888), "http://0.0.0.0:8888")

    def test_ipv6_wildcard(self):
        if not socket.has_ipv6:
            self.skipTest("IPv6 is unavailable")
        try:
            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
                probe.bind(("::1", 0))
        except OSError as exc:
            self.skipTest(f"IPv6 loopback is unavailable: {exc}")
        self.check_request("::", "::1", socket.AF_INET6)
        self.assertEqual(_http_address("::", 8888), "http://[::]:8888")


if __name__ == "__main__":
    unittest.main()
