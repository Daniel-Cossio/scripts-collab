"""Pruebas unitarias para drive_api_fast.py (work-stealing, multi-shard y limpieza)."""

from __future__ import annotations

import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import drive_api_fast


class _MockDriveHandler(BaseHTTPRequestHandler):
    files_data: dict[str, bytes] = {}
    slow_first_range: bool = False
    fail_file_id: str | None = None
    _slow_lock = threading.Lock()
    _slow_triggered = False

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        m = re.match(r"^/drive/v3/files/([^/?]+)", self.path)
        if not m:
            self.send_response(404)
            self.end_headers()
            return
        file_id = m.group(1)
        if file_id == self.fail_file_id:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"not found")
            return
        if file_id not in self.files_data:
            self.send_response(404)
            self.end_headers()
            return

        payload = self.files_data[file_id]
        range_hdr = self.headers.get("Range")
        if range_hdr:
            rm = re.match(r"bytes=(\d+)-(\d+)", range_hdr)
            if not rm:
                self.send_response(416)
                self.end_headers()
                return
            start, end = int(rm.group(1)), int(rm.group(2))
            if self.slow_first_range:
                with self._slow_lock:
                    trigger = not _MockDriveHandler._slow_triggered
                    if trigger:
                        _MockDriveHandler._slow_triggered = True
                if trigger:
                    time.sleep(0.15)
            chunk = payload[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
        else:
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)


def _make_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server_port: int) -> drive_api_fast.DriveAPIClient:
    conf = tmp_path / "rclone.conf"
    conf.write_text(
        "[gdrive]\n"
        "type = drive\n"
        "client_id = test-id\n"
        "client_secret = test-secret\n"
        'token = {"access_token":"tok","token_type":"Bearer","refresh_token":"","expiry":"2099-01-01T00:00:00Z"}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        drive_api_fast,
        "DRIVE_FILES_URL",
        f"http://127.0.0.1:{server_port}/drive/v3/files",
    )
    return drive_api_fast.DriveAPIClient(conf_path=conf)


def test_work_stealing_single_file_integrity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = os.urandom(5 * 1024 * 1024 + 12345)
    _MockDriveHandler.files_data = {"f1": data}
    _MockDriveHandler.slow_first_range = True
    _MockDriveHandler._slow_triggered = False
    _MockDriveHandler.fail_file_id = None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockDriveHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        client = _make_client(tmp_path, monkeypatch, server.server_port)
        dest = tmp_path / "model.gguf"
        out = client.download_file_parallel(
            {"id": "f1", "name": "model.gguf", "size": str(len(data))},
            dest,
            max_workers=4,
            chunk_size=1024 * 1024,
            progress_interval=0.5,
        )
        assert out == dest
        assert dest.read_bytes() == data
        assert not dest.with_name("model.gguf.part").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_unified_multi_shard_and_cache_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s1 = os.urandom(2 * 1024 * 1024 + 777)
    s2 = os.urandom(3 * 1024 * 1024 + 333)
    _MockDriveHandler.files_data = {"s1": s1, "s2": s2}
    _MockDriveHandler.slow_first_range = False
    _MockDriveHandler.fail_file_id = None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockDriveHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        client = _make_client(tmp_path, monkeypatch, server.server_port)
        dest1 = tmp_path / "shard1.gguf"
        dest2 = tmp_path / "shard2.gguf"
        dest1.write_bytes(s1)  # Cache hit para shard 1

        results = client.download_files_parallel(
            [
                ({"id": "s1", "name": "shard1.gguf", "size": str(len(s1))}, dest1),
                ({"id": "s2", "name": "shard2.gguf", "size": str(len(s2))}, dest2),
            ],
            max_workers=4,
            chunk_size=1024 * 1024,
        )
        assert results == [dest1, dest2]
        assert dest1.read_bytes() == s1
        assert dest2.read_bytes() == s2
        assert not dest2.with_name("shard2.gguf.part").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_error_cleans_up_part_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s1 = os.urandom(2 * 1024 * 1024)
    _MockDriveHandler.files_data = {"s1": s1}
    _MockDriveHandler.fail_file_id = "bad_file"

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockDriveHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        client = _make_client(tmp_path, monkeypatch, server.server_port)
        dest1 = tmp_path / "ok.gguf"
        dest2 = tmp_path / "bad.gguf"
        with pytest.raises(RuntimeError):
            client.download_files_parallel(
                [
                    ({"id": "s1", "name": "ok.gguf", "size": str(len(s1))}, dest1),
                    ({"id": "bad_file", "name": "bad.gguf", "size": str(2 * 1024 * 1024)}, dest2),
                ],
                max_workers=4,
                chunk_size=1024 * 1024,
            )
        assert not dest1.with_name("ok.gguf.part").exists()
        assert not dest2.with_name("bad.gguf.part").exists()
        assert not dest2.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_missing_rclone_conf_returns_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(drive_api_fast, "find_rclone_conf", lambda conf_path=None: None)
    assert drive_api_fast.download_model_files("repo/model", "model.gguf", local_base_dir=tmp_path) is None
