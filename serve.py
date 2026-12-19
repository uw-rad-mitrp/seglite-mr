#!/usr/bin/env python3
"""Local static server for the browser app, with the response headers it wants.

    python3 serve.py            # http://127.0.0.1:8378/   (this computer only)
    python3 serve.py 9000
    python3 serve.py --lan      # https://<this computer's address>:8378/  for phones and tablets

Any static host works; these headers are what a deployment should also send:

* Cross-Origin-Opener-Policy / Cross-Origin-Embedder-Policy make the page
  cross-origin isolated, which is what lets WebAssembly use threads.  Without
  them the app still runs, single-threaded (several times slower on CPU).
* Content-Security-Policy restricts the page to its own origin: it cannot load
  code from, or send data to, anywhere else.  (index.html carries the same
  policy in a <meta> tag for hosts that cannot set headers.)

--lan listens on every network interface and serves HTTPS, because browsers
give a page threads, WebGPU and its checksum function only in a secure context,
which for anything but localhost means https://.  The certificate comes from a
small private certificate authority that is created on first use with the
`openssl` command and kept in web/.certs/ (never served).  A device trusts the
server once that authority's certificate (served at /local-ca.crt) is installed
on it; see "Running on a phone or tablet" in DEVELOPMENT.md.  Use --cert and --key
to serve a certificate of your own instead (mkcert, Tailscale, a real one).
"""
import argparse
import shutil
import socket
import ssl
import subprocess
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CSP = ("default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; "
       "style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; manifest-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
HEADERS = {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
    "Cache-Control": "no-cache",
}
ROOT = Path(__file__).resolve().parent
CERTS = ROOT / ".certs"


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm",
                      ".onnx": "application/octet-stream", ".json": "application/json"}

    def end_headers(self):
        for k, v in HEADERS.items():
            self.send_header(k, v)
        super().end_headers()

    def send_head(self):
        path = self.path.split("?", 1)[0].split("#", 1)[0]
        if path == "/local-ca.crt" and (CERTS / "ca.crt").is_file():
            data = (CERTS / "ca.crt").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-x509-ca-cert")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data) if self.command == "GET" else None
            return None
        # nothing whose name starts with a dot is served (.certs holds private keys)
        if any(part.startswith(".") for part in path.split("/") if part):
            self.send_error(404)
            return None
        return super().send_head()

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    """With `tls` set: HTTPS, and a plain http:// request to the same port is redirected to https://.

    A phone's browser assumes http:// when an address is typed without a scheme.  Without the redirect that
    request meets a TLS server and the browser only reports that the connection was lost.
    """
    tls = None
    daemon_threads = True

    def finish_request(self, request, client_address):          # runs in the connection's own thread
        if self.tls is None:
            return super().finish_request(request, client_address)
        try:
            request.settimeout(20)
            first = request.recv(1, socket.MSG_PEEK)
            if not first:
                return
            if first != b"\x16":                                # not a TLS handshake: plain HTTP
                data = b""
                while b"\r\n\r\n" not in data and len(data) < 16384:
                    chunk = request.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                lines = data.decode("latin-1").split("\r\n")
                parts = lines[0].split(" ")
                path = parts[1] if len(parts) > 1 and parts[1].startswith("/") else "/"
                host = next((ln.split(":", 1)[1].strip() for ln in lines[1:] if ln.lower().startswith("host:")), "")
                if not host:
                    host = f"{request.getsockname()[0]}:{self.server_address[1]}"
                body = f"This server speaks HTTPS. Open https://{host}{path}\n".encode()
                request.sendall(b"HTTP/1.1 301 Moved Permanently\r\nLocation: https://" + host.encode("latin-1")
                                + path.encode("latin-1") + b"\r\nContent-Type: text/plain\r\nContent-Length: "
                                + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n" + body)
                return
            request.settimeout(None)
            conn = self.tls.wrap_socket(request, server_side=True)
        except (OSError, ssl.SSLError):
            return                                               # a probe, or a client that rejects the certificate
        try:
            self.RequestHandlerClass(conn, client_address, self)
        finally:
            try:
                conn.unwrap()                                    # say goodbye properly; some clients insist
            except (OSError, ssl.SSLError, ValueError):
                pass


def lan_addresses():
    """Addresses a device on the local network could use for this computer."""
    found = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))          # no packet is sent; this only picks the outgoing interface
            found.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            if info[4][0] not in found and not info[4][0].startswith("127."):
                found.append(info[4][0])
    except OSError:
        pass
    return found


def openssl(*args):
    r = subprocess.run(["openssl", *args], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"openssl {args[0]} failed:\n{r.stderr.strip()}")


def local_certificate(addresses):
    """Create (once) a private CA and a server certificate for these addresses; return (cert, key)."""
    if not shutil.which("openssl"):
        sys.exit("--lan needs the `openssl` command to create a certificate. Install it, or pass --cert and --key.")
    CERTS.mkdir(exist_ok=True)
    CERTS.chmod(0o700)
    host = socket.gethostname()
    names = ["localhost", host] + ([] if host.endswith(".local") else [host + ".local"])
    san = ",".join([f"DNS:{n}" for n in names] + [f"IP:{a}" for a in ["127.0.0.1", *addresses]])
    ca_key, ca_crt = CERTS / "ca.key", CERTS / "ca.crt"
    key, crt, tag = CERTS / "server.key", CERTS / "server.crt", CERTS / "server.san"
    if not (ca_key.exists() and ca_crt.exists()):
        cnf = CERTS / "ca.cnf"
        cnf.write_text("[req]\ndistinguished_name=dn\nx509_extensions=ext\nprompt=no\n"
                       f"[dn]\nCN=SegLite-MR local CA ({host})\n"
                       "[ext]\nbasicConstraints=critical,CA:TRUE,pathlen:0\nkeyUsage=critical,keyCertSign,cRLSign\n"
                       "subjectKeyIdentifier=hash\n")
        openssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256", "-days", "820",
                "-keyout", str(ca_key), "-out", str(ca_crt), "-config", str(cnf))
        tag.unlink(missing_ok=True)
        print(f"Created a private certificate authority in {CERTS}")
    if not (key.exists() and crt.exists() and tag.exists() and tag.read_text() == san):
        cnf, csr = CERTS / "server.cnf", CERTS / "server.csr"
        cnf.write_text(f"subjectAltName={san}\nbasicConstraints=CA:FALSE\n"
                       "keyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\n")
        openssl("req", "-new", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(csr),
                "-subj", f"/CN={host}")
        openssl("x509", "-req", "-in", str(csr), "-CA", str(ca_crt), "-CAkey", str(ca_key), "-CAcreateserial",
                "-out", str(crt), "-days", "390", "-sha256", "-extfile", str(cnf))
        tag.write_text(san)
    for f in (ca_key, key):
        f.chmod(0o600)
    return crt, key


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Serve the browser app.")
    ap.add_argument("port", nargs="?", type=int, default=8378)
    ap.add_argument("--lan", action="store_true", help="listen on all interfaces and serve HTTPS (for phones and tablets)")
    ap.add_argument("--cert", help="certificate file (PEM) to serve HTTPS with, instead of the local one")
    ap.add_argument("--key", help="private key file (PEM) for --cert")
    args = ap.parse_args()
    if bool(args.cert) != bool(args.key):
        ap.error("--cert and --key go together")

    bind = "0.0.0.0" if args.lan else "127.0.0.1"
    srv = Server((bind, args.port), partial(Handler, directory=str(ROOT)))
    secure = args.lan or bool(args.cert)
    addresses = lan_addresses() if args.lan else []
    if secure:
        crt, key = (args.cert, args.key) if args.cert else local_certificate(addresses)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(crt, key)
        srv.tls = ctx                 # each connection is wrapped in its own thread (see Server)
    scheme = "https" if secure else "http"
    print(f"Serving {ROOT} at {scheme}://127.0.0.1:{args.port}/  (Ctrl-C to stop)")
    if args.lan:
        for a in addresses:
            print(f"  on the local network: {scheme}://{a}:{args.port}/")
        if not addresses:
            print("  no local network address was found")
        if not args.cert:
            print(f"  to trust it on a device, install {scheme}://<address>:{args.port}/local-ca.crt there (see DEVELOPMENT.md)")
        print("  everything in this folder is readable by anyone on the network while this runs")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
