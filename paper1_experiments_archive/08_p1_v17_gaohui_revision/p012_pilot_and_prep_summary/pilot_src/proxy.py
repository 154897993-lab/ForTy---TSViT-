#!/usr/bin/env python3
"""Loopback HTTP Range proxy for GDAL /vsicurl COG reads with body-byte accounting."""
from __future__ import annotations

import base64
import http.server
import json
import socketserver
import threading
import time
import urllib.parse

import requests

_local = threading.local()


def _session():
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        _local.session = s
    return s


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _target(self):
        prefix = "/fetch/"
        if not self.path.startswith(prefix):
            return None
        token = self.path[len(prefix):].split("?", 1)[0]
        if token.endswith(".tif"):
            token = token[:-4]
        try:
            url = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)).decode("utf-8")
        except Exception:
            return None
        if not url.startswith("https://"):
            return None
        return url

    def _headers(self, url):
        h = {"User-Agent": "p012-a1-proxy/1.0"}
        if "Range" in self.headers:
            h["Range"] = self.headers["Range"]
        return h

    def do_HEAD(self):
        url = self._target()
        if not url:
            self.send_error(400)
            return
        t0 = time.monotonic()
        try:
            r = _session().head(url, headers=self._headers(url), timeout=60, allow_redirects=True)
            self.send_response(r.status_code)
            for k in ("Content-Type", "Content-Length", "Accept-Ranges", "Content-Range",
                      "ETag", "Last-Modified"):
                if k in r.headers:
                    self.send_header(k, r.headers[k])
            self.end_headers()
            self.server.record("HEAD", url, self.headers.get("Range", ""), r.status_code, 0,
                               time.monotonic() - t0, int(r.headers.get("Content-Length", 0) or 0))
        except Exception as e:
            self.server.record("HEAD", url, self.headers.get("Range", ""), 599, 0,
                               time.monotonic() - t0, 0, error=type(e).__name__)
            self.send_error(502)

    def do_GET(self):
        url = self._target()
        if not url:
            self.send_error(400)
            return
        t0 = time.monotonic()
        rng = self.headers.get("Range", "")
        try:
            r = _session().get(url, headers=self._headers(url), timeout=120, stream=True,
                               allow_redirects=True)
            self.send_response(r.status_code)
            for k in ("Content-Type", "Content-Length", "Accept-Ranges", "Content-Range",
                      "ETag", "Last-Modified"):
                if k in r.headers:
                    self.send_header(k, r.headers[k])
            self.end_headers()
            n = 0
            for chunk in r.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break
                n += len(chunk)
            self.wfile.flush()
            self.server.record("GET", url, rng, r.status_code, n, time.monotonic() - t0,
                               int(r.headers.get("Content-Length", 0) or 0))
        except Exception as e:
            self.server.record("GET", url, rng, 599, 0, time.monotonic() - t0, 0,
                               error=type(e).__name__)
            try:
                self.send_error(502)
            except Exception:
                pass


class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class RangeProxy:
    def __init__(self):
        self.session = requests.Session()
        self.events = []
        self.lock = threading.Lock()
        outer = self

        class S(_Server):
            pass

        self.httpd = S(("127.0.0.1", 0), _Handler)
        self.httpd.session = self.session
        self.port = self.httpd.server_address[1]

        def record(method, url, rng, status, nbytes, elapsed, clen, error=None):
            ev = {"service": "cog_proxy", "method": method, "url": url, "range": rng,
                  "status": int(status), "bytes_sent": int(nbytes),
                  "content_length": int(clen), "elapsed_s": round(float(elapsed), 6),
                  "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            if error:
                ev["error"] = error
            with outer.lock:
                outer.events.append(ev)

        self.httpd.record = record
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.1},
                                       daemon=True)
        self.thread.start()

    def url(self, upstream):
        tok = base64.urlsafe_b64encode(upstream.encode("utf-8")).decode("ascii").rstrip("=")
        return f"http://127.0.0.1:{self.port}/fetch/{tok}.tif"

    def close(self):
        try:
            self.httpd.shutdown()
            self.httpd.server_close()
        except Exception:
            pass
