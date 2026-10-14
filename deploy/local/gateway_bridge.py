"""Docker Desktop: a Linux Unix socket relaying only the scoped Mac gateway."""

import http.client
import os
import socketserver
from http.server import BaseHTTPRequestHandler


class Handler(BaseHTTPRequestHandler):
    def forward(self):
        if not (self.path == "/v1/inference" or self.path.startswith("/v1/inference/")):
            self.send_error(404)
            return
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 <= size <= 65536:
            self.send_error(413)
            return
        connection = http.client.HTTPConnection("host.docker.internal", int(os.environ["CHESS_GATEWAY_PORT"]), timeout=30)
        try:
            connection.request(self.command, self.path, body=self.rfile.read(size), headers={
                "Authorization": self.headers.get("Authorization", ""),
                "Content-Type": "application/json",
            })
            response = connection.getresponse()
            body = response.read()
            self.send_response(response.status)
            self.send_header("Content-Type", response.getheader("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (OSError, http.client.HTTPException):
            self.send_error(502, "Organizer gateway unavailable")
        finally:
            connection.close()

    do_GET = do_POST = do_DELETE = forward

    def log_message(self, *args):
        pass


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


path = "/run/inference/gateway.sock"
if os.path.exists(path):
    os.unlink(path)
with Server(path, Handler) as server:
    os.chmod(path, 0o666)
    server.serve_forever()
