"""Offline fixtures: a local S3 server (moto) behind a proxy that records User-Agent headers,
a local Ray instance, and two buckets with separate fake keys."""

from __future__ import annotations

import http.client
import http.server
import os
import threading
from pathlib import Path

import pytest

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "capture"


class RecordingProxy:
    """Forwards HTTP requests to moto and records each request's User-Agent."""

    def __init__(self, upstream_port: int):
        agents: list[str] = []
        self.agents = agents

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _forward(self):
                agents.append(self.headers.get("User-Agent", ""))
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else None
                if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                    body = _read_chunked(self.rfile)
                headers = {k: v for k, v in self.headers.items()
                           if k.lower() not in ("transfer-encoding", "content-length")}
                if body is not None:
                    headers["Content-Length"] = str(len(body))
                conn = http.client.HTTPConnection("127.0.0.1", upstream_port, timeout=60)
                conn.request(self.command, self.path, body=body, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                self.send_response(resp.status)
                length = resp.getheader("Content-Length") if self.command == "HEAD" else str(len(data))
                for k, v in resp.getheaders():
                    if k.lower() not in ("transfer-encoding", "content-length", "connection"):
                        self.send_header(k, v)
                self.send_header("Content-Length", length or "0")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)
                conn.close()

            do_GET = do_PUT = do_POST = do_DELETE = do_HEAD = _forward

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"


def _read_chunked(rfile) -> bytes:
    out = b""
    while True:
        size = int(rfile.readline().strip().split(b";")[0], 16)
        if size == 0:
            rfile.readline()
            return out
        out += rfile.read(size)
        rfile.readline()


@pytest.fixture(scope="session")
def s3():
    from moto.server import ThreadedMotoServer

    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    port = server.get_host_and_port()[1]
    proxy = RecordingProxy(port)
    from ray_video_labels import storage

    storage.ENDPOINT_OVERRIDE = proxy.url
    yield proxy
    storage.ENDPOINT_OVERRIDE = None
    proxy.server.shutdown()
    server.stop()


@pytest.fixture(scope="session")
def buckets(s3):
    from ray_video_labels.config import Credentials
    from ray_video_labels.storage import Bucket

    src = Bucket(Credentials("test-source-id", "test-source-key", "source-bucket", "xx-test-001"))
    dst = Bucket(Credentials("test-delivery-id", "test-delivery-key", "recipient-bucket", "xx-test-001"),
                 role="delivery")
    for b in (src, dst):
        b.client.create_bucket(Bucket=b.name,
                               CreateBucketConfiguration={"LocationConstraint": "xx-test-001"})
    return src, dst


@pytest.fixture(scope="session")
def fail_marker(tmp_path_factory) -> Path:
    """Create this file to make FakeLabeler crash on the first red clip."""
    return tmp_path_factory.mktemp("marker") / "fail"


@pytest.fixture(scope="session")
def ray_local(s3, fail_marker):
    """Each labeling call starts and stops its own local Ray, as the CLI does. Workers inherit
    this environment, and the test doubles are pickled by value so workers need not import them."""
    from ray import cloudpickle

    import tests.fakes as fakes

    cloudpickle.register_pickle_by_value(fakes)
    os.environ["FAKE_LABELER_FAIL_ON"] = str(fail_marker)
    yield
    os.environ.pop("FAKE_LABELER_FAIL_ON", None)


_counter = iter(range(1, 10_000))


@pytest.fixture
def prefix():
    return f"tests/case-{next(_counter)}/"


@pytest.fixture
def isolated_delivery(monkeypatch):
    """moto enforces no key scopes, so delivery tests stand in a delivery key that cannot reach the source."""
    from ray_video_labels import release

    monkeypatch.setattr(release, "check_isolation",
                        lambda *a, **k: {"list_source": "denied", "read_source": "denied", "isolated": True})
