import os
import socket
import sys
import threading
from urllib.parse import urlsplit

proxy = urlsplit(os.environ["HTTPS_PROXY"])
host, port = sys.argv[1:]
with socket.create_connection((proxy.hostname, proxy.port), timeout=12) as tunnel:
    target = f"{host}:{port}"
    tunnel.sendall(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
    headers = bytearray()
    while not headers.endswith(b"\r\n\r\n"):
        chunk = tunnel.recv(1)
        if not chunk or len(headers) > 8192:
            raise OSError("Incomplete HTTP CONNECT response")
        headers.extend(chunk)
    if headers.splitlines()[0].split()[1] != b"200":
        raise OSError("Proxy rejected the SSH connection")
    tunnel.settimeout(None)
    def forward():
        try:
            while chunk := os.read(sys.stdin.fileno(), 65536):
                tunnel.sendall(chunk)
            tunnel.shutdown(socket.SHUT_WR)
        except OSError:
            pass
    threading.Thread(target=forward, daemon=True).start()
    while chunk := tunnel.recv(65536):
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
