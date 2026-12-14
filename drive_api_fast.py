#!/usr/bin/env python3
"""
Cliente nativo de Google Drive API v3 de alto rendimiento para Google Colab (sin binario rclone).

Características:
- Lee credenciales OAuth2 (`client_id`, `client_secret`, `token`) desde `rclone.conf` con configparser.
- Refresca `access_token` automáticamente vía https://oauth2.googleapis.com/token (thread-safe).
- Descarga paralela con streams HTTP `Range` dinámicos (cola *work-stealing* por chunks de 64 MiB, 16 streams por defecto) hacia NVMe local.
- Subida resumable por chunks de 64–128 MiB con reintentos y recuperación por offset (`308 Resume Incomplete`).
- Cero credenciales hardcodeadas (Zero-Leak) y cero dependencia del binario `rclone` dentro de Colab.
"""

from __future__ import annotations

import configparser
import hashlib
import json
import math
import os
import queue
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import requests
    from requests.adapters import HTTPAdapter
except ImportError as exc:  # pragma: no cover
    raise ImportError("Se requiere el paquete 'requests' para drive_api_fast.py") from exc


TOKEN_URL = "https://oauth2.googleapis.com/token"
DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"
FOLDER_MIME = "application/vnd.google-apps.folder"
UPLOAD_CHUNK_ALIGN = 256 * 1024  # Requisito de Drive API resumable upload (256 KiB)
DEFAULT_UPLOAD_CHUNK_SIZE = 64 * 1024 * 1024
MAX_DOWNLOAD_STREAMS = 64
DEFAULT_DOWNLOAD_STREAMS = max(
    1, min(MAX_DOWNLOAD_STREAMS, int(os.environ.get("DRIVE_DOWNLOAD_STREAMS", "16")))
)
DEFAULT_DOWNLOAD_CHUNK_SIZE = (
    max(8, int(os.environ.get("DRIVE_DOWNLOAD_CHUNK_MIB", "64"))) * 1024 * 1024
)
DOWNLOAD_READ_CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB por lectura HTTP -> menor contención de lock/syscall


def find_rclone_conf(conf_path: Optional[str | Path] = None) -> Optional[Path]:
    """Busca `rclone.conf` en las rutas estándar de Colab y entorno local."""
    candidates: List[Path] = []
    if conf_path:
        candidates.append(Path(conf_path))
    candidates.extend([
        Path("/content/rclone.conf"),
        Path("/root/.config/rclone/rclone.conf"),
        Path.home() / ".config/rclone/rclone.conf",
    ])
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def parse_rclone_conf(conf_path: str | Path, remote_name: str = "gdrive") -> Dict[str, str]:
    """Parsea `client_id`, `client_secret`, `access_token` y `refresh_token` desde `rclone.conf`."""
    path = Path(conf_path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe archivo de configuración Drive: {path}")

    parser = configparser.ConfigParser(interpolation=None)
    parser.read(path, encoding="utf-8")

    section_name: Optional[str] = None
    if parser.has_section(remote_name):
        section_name = remote_name
    else:
        for sec in parser.sections():
            if parser.get(sec, "type", fallback="").strip().lower() == "drive":
                section_name = sec
                break

    if not section_name:
        raise ValueError(f"No se encontró sección '{remote_name}' ni tipo 'drive' en {path}")

    sec = parser[section_name]
    client_id = sec.get("client_id", "").strip()
    client_secret = sec.get("client_secret", "").strip()
    token_raw = sec.get("token", "").strip()

    if not token_raw:
        raise ValueError(f"La sección [{section_name}] en {path} no contiene 'token'")

    try:
        token_data = json.loads(token_raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"El campo 'token' en [{section_name}] no es JSON válido") from exc

    refresh_token = str(token_data.get("refresh_token", "")).strip()
    access_token = str(token_data.get("access_token", "")).strip()
    if not refresh_token and not access_token:
        raise ValueError(f"El token en [{section_name}] no contiene 'refresh_token' ni 'access_token'")

    return {
        "remote": section_name,
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": refresh_token,
        "access_token": access_token,
    }


def _escape_drive_query(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _align_chunk_size(chunk_size: int) -> int:
    if chunk_size <= UPLOAD_CHUNK_ALIGN:
        return UPLOAD_CHUNK_ALIGN
    return (chunk_size // UPLOAD_CHUNK_ALIGN) * UPLOAD_CHUNK_ALIGN


def _compute_md5(file_path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with open(file_path, "rb") as fh:
        while True:
            buf = fh.read(block_size)
            if not buf:
                break
            digest.update(buf)
    return digest.hexdigest()


class DriveAPIClient:
    """Cliente ligero y concurrente para Google Drive API v3."""

    def __init__(
        self,
        conf_path: Optional[str | Path] = None,
        remote_name: str = "gdrive",
        timeout: Tuple[int, int] = (15, 90),
    ) -> None:
        resolved = find_rclone_conf(conf_path)
        if not resolved:
            raise FileNotFoundError(
                "No se encontró rclone.conf en /content/rclone.conf ni ~/.config/rclone/rclone.conf"
            )
        creds = parse_rclone_conf(resolved, remote_name=remote_name)
        self.conf_path = resolved
        self._client_id = creds["client_id"]
        self._client_secret = creds["client_secret"]
        self._refresh_token = creds["refresh_token"]
        self._access_token = creds["access_token"]
        self._token_expiry_ts = 0.0  # Fuerza refresh limpio si hay refresh_token
        self._token_lock = threading.Lock()
        self._folder_lock = threading.Lock()
        self._folder_cache: Dict[Tuple[str, str], str] = {}
        self._thread_local = threading.local()
        self.timeout = timeout

        if self._refresh_token and self._client_id and self._client_secret:
            self.refresh_access_token()
        elif not self._access_token:
            raise RuntimeError("Faltan credenciales OAuth2 (client_id/client_secret/refresh_token) en rclone.conf")

    def _get_session(self) -> requests.Session:
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=MAX_DOWNLOAD_STREAMS, pool_maxsize=MAX_DOWNLOAD_STREAMS)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._thread_local.session = sess
        return sess

    def refresh_access_token(self) -> str:
        """Refresca el access_token OAuth2 de forma thread-safe."""
        with self._token_lock:
            if not (self._refresh_token and self._client_id and self._client_secret):
                if self._access_token:
                    return self._access_token
                raise RuntimeError("No hay refresh_token/client_id/client_secret para refrescar OAuth2")

            sess = self._get_session()
            last_err: Optional[Exception] = None
            for attempt in range(4):
                try:
                    resp = sess.post(
                        TOKEN_URL,
                        data={
                            "client_id": self._client_id,
                            "client_secret": self._client_secret,
                            "refresh_token": self._refresh_token,
                            "grant_type": "refresh_token",
                        },
                        timeout=self.timeout,
                    )
                    if resp.status_code == 200:
                        payload = resp.json()
                        token = str(payload.get("access_token", "")).strip()
                        if not token:
                            raise RuntimeError("Respuesta OAuth2 sin access_token")
                        expires_in = int(payload.get("expires_in", 3600))
                        self._access_token = token
                        self._token_expiry_ts = time.time() + max(60, expires_in)
                        return token
                    if resp.status_code in (429, 500, 502, 503, 504):
                        time.sleep(min(8.0, 1.5 ** attempt))
                        continue
                    raise RuntimeError(f"Error OAuth2 HTTP {resp.status_code}: {resp.text[:200]}")
                except requests.RequestException as exc:
                    last_err = exc
                    time.sleep(min(8.0, 1.5 ** attempt))
            raise RuntimeError(f"Fallo al refrescar token OAuth2: {last_err}")

    def _get_token(self, force_refresh: bool = False) -> str:
        if force_refresh or not self._access_token or time.time() >= self._token_expiry_ts - 60:
            if self._refresh_token and self._client_id and self._client_secret:
                return self.refresh_access_token()
        return self._access_token

    def _request(self, method: str, url: str, **kwargs) -> requests.Response:
        sess = self._get_session()
        kwargs.setdefault("timeout", self.timeout)
        base_headers = dict(kwargs.pop("headers", {}) or {})
        refreshed_on_401 = False
        last_exc: Optional[Exception] = None

        for attempt in range(5):
            headers = dict(base_headers)
            headers["Authorization"] = f"Bearer {self._get_token()}"
            try:
                resp = sess.request(method, url, headers=headers, **kwargs)
                if resp.status_code == 401 and not refreshed_on_401:
                    refreshed_on_401 = True
                    self._get_token(force_refresh=True)
                    continue
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(min(15.0, 2.0 ** attempt))
                    continue
                return resp
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < 4:
                    time.sleep(min(15.0, 2.0 ** attempt))
                    continue
                raise
        raise RuntimeError(f"Error HTTP en {method} {url}: {last_exc}")

    def list_children(
        self,
        parent_id: str,
        name: Optional[str] = None,
        mime_type: Optional[str] = None,
    ) -> List[dict]:
        """Lista hijos no eliminados de una carpeta en Drive."""
        clauses = [f"'{_escape_drive_query(parent_id)}' in parents", "trashed = false"]
        if name is not None:
            clauses.append(f"name = '{_escape_drive_query(name)}'")
        if mime_type is not None:
            clauses.append(f"mimeType = '{_escape_drive_query(mime_type)}'")
        query = " and ".join(clauses)

        items: List[dict] = []
        page_token: Optional[str] = None
        while True:
            params = {
                "q": query,
                "fields": "nextPageToken, files(id, name, mimeType, size, md5Checksum, modifiedTime)",
                "pageSize": 1000,
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            }
            if page_token:
                params["pageToken"] = page_token
            resp = self._request("GET", DRIVE_FILES_URL, params=params)
            if resp.status_code != 200:
                raise RuntimeError(f"Drive list error HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            items.extend(data.get("files", []))
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return items

    def find_path(self, remote_path: str, root_id: str = "root") -> Optional[dict]:
        """Resuelve una ruta `a/b/c` en Drive y devuelve el metadata del nodo final o None."""
        parts = [p for p in remote_path.strip("/").split("/") if p]
        if not parts:
            return {"id": root_id, "name": root_id, "mimeType": FOLDER_MIME}

        cur_id = root_id
        for idx, part in enumerate(parts):
            if idx < len(parts) - 1:
                nxt_id = self._find_folder_id(cur_id, part)
                if not nxt_id:
                    return None
                cur_id = nxt_id
            else:
                matches = self.list_children(cur_id, name=part)
                if not matches:
                    return None
                return matches[0]
        return None

    def _find_folder_id(self, parent_id: str, name: str) -> Optional[str]:
        with self._folder_lock:
            cached = self._folder_cache.get((parent_id, name))
        if cached:
            return cached
        matches = self.list_children(parent_id, name=name, mime_type=FOLDER_MIME)
        if not matches:
            return None
        folder_id = matches[0]["id"]
        with self._folder_lock:
            self._folder_cache[(parent_id, name)] = folder_id
        return folder_id

    def resolve_folder_path(self, remote_dir: str, root_id: str = "root") -> Optional[str]:
        """Resuelve una ruta de carpetas sin crearla; retorna None si algún segmento no existe."""
        cur_id = root_id
        for part in [p for p in remote_dir.strip("/").split("/") if p]:
            nxt = self._find_folder_id(cur_id, part)
            if not nxt:
                return None
            cur_id = nxt
        return cur_id

    def ensure_folder_path(self, remote_dir: str, root_id: str = "root") -> str:
        """Asegura que toda la jerarquía de carpetas exista en Drive y retorna el ID final."""
        cur_id = root_id
        for part in [p for p in remote_dir.strip("/").split("/") if p]:
            existing = self._find_folder_id(cur_id, part)
            if existing:
                cur_id = existing
                continue
            resp = self._request(
                "POST",
                f"{DRIVE_FILES_URL}?supportsAllDrives=true",
                json={"name": part, "mimeType": FOLDER_MIME, "parents": [cur_id]},
            )
            if resp.status_code not in (200, 201):
                raise RuntimeError(f"Error creando carpeta '{part}' en Drive: HTTP {resp.status_code} {resp.text[:200]}")
            folder_id = resp.json()["id"]
            with self._folder_lock:
                self._folder_cache[(cur_id, part)] = folder_id
            cur_id = folder_id
        return cur_id

    def read_text_file(self, file_id: str) -> str:
        resp = self._request("GET", f"{DRIVE_FILES_URL}/{file_id}?alt=media&supportsAllDrives=true")
        if resp.status_code != 200:
            raise RuntimeError(f"Error leyendo archivo {file_id}: HTTP {resp.status_code}")
        return resp.text

    def get_file_metadata(self, file_id: str) -> dict:
        resp = self._request(
            "GET",
            f"{DRIVE_FILES_URL}/{file_id}",
            params={"fields": "id,name,mimeType,size,md5Checksum", "supportsAllDrives": "true"},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Error consultando metadata {file_id}: HTTP {resp.status_code}")
        return resp.json()

    def resolve_model_files(
        self,
        repo_id: str,
        archivo_modelo: Optional[str],
        cache_root: str = "ColabModelsCache/huggingface/hub",
    ) -> List[dict]:
        """
        Resuelve uno o varios archivos GGUF (incluyendo shards `-00001-of-0000N.gguf` y subdirectorios)
        dentro de `ColabModelsCache/huggingface/hub/models--org--repo/snapshots/...` en Google Drive.
        """
        if not archivo_modelo:
            return []

        repo_base = repo_id.split(":")[0]
        repo_folder = f"models--{repo_base.replace('/', '--')}"
        repo_dir_id = self.resolve_folder_path(f"{cache_root}/{repo_folder}")
        if not repo_dir_id:
            return []

        snapshots_id = self._find_folder_id(repo_dir_id, "snapshots")
        if not snapshots_id:
            return []

        snap_folders = self.list_children(snapshots_id, mime_type=FOLDER_MIME)
        if not snap_folders:
            return []

        # Priorizar snapshot apuntado por refs/main si existe
        preferred_snap: Optional[str] = None
        refs_id = self._find_folder_id(repo_dir_id, "refs")
        if refs_id:
            main_files = self.list_children(refs_id, name="main")
            if main_files:
                try:
                    preferred_snap = self.read_text_file(main_files[0]["id"]).strip()
                except Exception:
                    preferred_snap = None

        snap_folders_sorted = sorted(snap_folders, key=lambda d: d["name"], reverse=True)
        if preferred_snap:
            snap_folders_sorted.sort(key=lambda d: d["name"] == preferred_snap, reverse=True)

        rel_model_path = Path(archivo_modelo)
        sub_parts = rel_model_path.parts[:-1]
        target_filename = rel_model_path.parts[-1]

        m_split = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", target_filename)
        if m_split:
            total_shards = int(m_split.group(2))
            expected_names = [
                re.sub(r"-\d{5}-of-\d{5}\.gguf$", f"-{idx:05d}-of-{total_shards:05d}.gguf", target_filename)
                for idx in range(1, total_shards + 1)
            ]
        else:
            expected_names = [target_filename]

        for snap in snap_folders_sorted:
            cur_dir_id = snap["id"]
            ok_dir = True
            for sub in sub_parts:
                nxt_id = self._find_folder_id(cur_dir_id, sub)
                if not nxt_id:
                    ok_dir = False
                    break
                cur_dir_id = nxt_id
            if not ok_dir:
                continue

            children = self.list_children(cur_dir_id)
            by_name = {c["name"]: c for c in children if c.get("mimeType") != FOLDER_MIME}
            resolved_items: List[dict] = []
            all_valid = True
            for fname in expected_names:
                meta = by_name.get(fname)
                if not meta or int(meta.get("size") or 0) <= 1024 * 1024:
                    all_valid = False
                    break
                item = dict(meta)
                item["rel_path"] = (Path(*sub_parts) / fname).as_posix() if sub_parts else fname
                resolved_items.append(item)

            if all_valid and resolved_items:
                return resolved_items

        return []

    def list_model_files(
        self,
        repo_id: Optional[str] = None,
        cache_root: str = "ColabModelsCache/huggingface/hub",
    ) -> List[dict]:
        """Lista archivos GGUF en caché Drive (útil para verificación tras pre-warm)."""
        base_path = f"{cache_root}/models--{repo_id.split(':')[0].replace('/', '--')}" if repo_id else cache_root
        start_id = self.resolve_folder_path(base_path)
        if not start_id:
            return []

        found: List[dict] = []

        def _walk(folder_id: str, prefix: str) -> None:
            for entry in self.list_children(folder_id):
                rel = f"{prefix}/{entry['name']}" if prefix else entry["name"]
                if entry.get("mimeType") == FOLDER_MIME:
                    _walk(entry["id"], rel)
                else:
                    row = dict(entry)
                    row["rel_path"] = rel
                    found.append(row)

        _walk(start_id, "")
        return found

    def _download_range_to_fd(
        self,
        file_id: str,
        fd: int,
        start: int,
        end: int,
        stop_event: threading.Event,
        on_bytes: Optional[callable] = None,
    ) -> int:
        """Descarga un rango HTTP `bytes=start-end` hacia `fd` con reintentos ante truncamiento/429/5xx."""
        cur = start
        last_err: Optional[Exception] = None
        for attempt in range(6):
            if stop_event.is_set():
                return cur - start
            if cur > end:
                return cur - start
            sess = self._get_session()
            headers = {
                "Authorization": f"Bearer {self._get_token()}",
                "Range": f"bytes={cur}-{end}",
            }
            try:
                with sess.get(
                    f"{DRIVE_FILES_URL}/{file_id}?alt=media&supportsAllDrives=true",
                    headers=headers,
                    stream=True,
                    timeout=self.timeout,
                ) as resp:
                    if resp.status_code == 401:
                        self._get_token(force_refresh=True)
                        continue
                    if resp.status_code in (429, 500, 502, 503, 504):
                        time.sleep(min(15.0, 2.0 ** attempt))
                        continue
                    if resp.status_code not in (200, 206):
                        raise RuntimeError(
                            f"Drive download HTTP {resp.status_code} para rango {cur}-{end}: {resp.text[:200]}"
                        )
                    if resp.status_code == 200 and cur > 0:
                        raise RuntimeError("Drive API ignoró cabecera Range y devolvió HTTP 200")

                    for chunk in resp.iter_content(chunk_size=DOWNLOAD_READ_CHUNK_SIZE):
                        if stop_event.is_set():
                            return cur - start
                        if not chunk:
                            continue
                        remaining = (end - cur) + 1
                        if len(chunk) > remaining:
                            chunk = chunk[:remaining]
                        os.pwrite(fd, chunk, cur)
                        n = len(chunk)
                        cur += n
                        if on_bytes is not None:
                            on_bytes(n)
                        if cur > end:
                            break

                if cur > end:
                    return end - start + 1
                raise IOError(f"Stream truncado en byte {cur} (esperado {end + 1})")
            except (requests.RequestException, IOError, RuntimeError) as exc:
                last_err = exc
                if attempt < 5 and not stop_event.is_set():
                    time.sleep(min(15.0, 1.5 * (attempt + 1)))
                    continue
                raise RuntimeError(f"Fallo definitivo en stream {start}-{end}: {last_err}") from exc
        raise RuntimeError(f"Fallo en stream {start}-{end}: {last_err}")

    def download_files_parallel(
        self,
        items: List[Tuple[dict, str | Path]],
        max_workers: int = DEFAULT_DOWNLOAD_STREAMS,
        chunk_size: int = DEFAULT_DOWNLOAD_CHUNK_SIZE,
        progress_interval: float = 5.0,
    ) -> List[Path]:
        """
        Descarga múltiples archivos de Drive concurrentemente usando una cola dinámica
        (*work-stealing*) de chunks HTTP `Range` compartida entre todos los archivos.
        Elimina el *tail-latency* de streams lentos y los valles entre shards.
        """
        if not items:
            return []

        effective_chunk_size = max(1024 * 1024, int(chunk_size))
        results: List[Optional[Path]] = [None] * len(items)
        active_files: Dict[int, dict] = {}
        chunk_queue: "queue.Queue[Tuple[int, int, int]]" = queue.Queue()
        total_bytes_to_download = 0

        for idx, (file_meta, dest_path) in enumerate(items):
            file_id = file_meta["id"]
            total_size = int(file_meta.get("size") or 0)
            if total_size <= 0:
                meta = self.get_file_metadata(file_id)
                total_size = int(meta.get("size") or 0)

            dest = Path(dest_path)
            dest.parent.mkdir(parents=True, exist_ok=True)

            if dest.is_file() and total_size > 0 and dest.stat().st_size == total_size:
                print(
                    f"   📦 Hit NVMe local: {dest.name} ({total_size / (1024 ** 3):.2f} GiB) — sin descarga.",
                    flush=True,
                )
                results[idx] = dest
                continue

            part_path = dest.with_name(f"{dest.name}.part")
            if total_size == 0:
                t_zero = time.time()
                resp = self._request("GET", f"{DRIVE_FILES_URL}/{file_id}?alt=media&supportsAllDrives=true")
                if resp.status_code != 200:
                    raise RuntimeError(f"Drive download HTTP {resp.status_code}")
                fd = os.open(part_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
                try:
                    if resp.content:
                        os.pwrite(fd, resp.content, 0)
                    os.fsync(fd)
                finally:
                    os.close(fd)
                os.replace(part_path, dest)
                mib = dest.stat().st_size / (1024 ** 2)
                print(
                    f"   ✅ {dest.name} descargado en {time.time() - t_zero:.1f}s ({mib:.1f} MiB)",
                    flush=True,
                )
                results[idx] = dest
                continue

            fd = os.open(part_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
            try:
                os.ftruncate(fd, total_size)
            except OSError:
                pass

            num_chunks = math.ceil(total_size / effective_chunk_size)
            for c_idx in range(num_chunks):
                r_start = c_idx * effective_chunk_size
                r_end = min(total_size - 1, r_start + effective_chunk_size - 1)
                chunk_queue.put((idx, r_start, r_end))

            active_files[idx] = {
                "file_id": file_id,
                "dest": dest,
                "part_path": part_path,
                "fd": fd,
                "total_size": total_size,
                "remaining_chunks": num_chunks,
                "start_ts": None,
                "closed": False,
            }
            total_bytes_to_download += total_size

        if not active_files:
            return [r for r in results if r is not None]

        num_streams = max(1, min(int(max_workers), MAX_DOWNLOAD_STREAMS, chunk_queue.qsize()))
        t_start = time.time()
        print(
            f"   ⬇️ Descargando {len(active_files)} archivo(s) ({total_bytes_to_download / (1024 ** 3):.2f} GiB) "
            f"con {num_streams} streams work-stealing (chunks {effective_chunk_size // (1024 ** 2)} MiB)...",
            flush=True,
        )

        progress_lock = threading.Lock()
        file_lock = threading.Lock()
        stop_event = threading.Event()
        bytes_done = 0

        def _on_bytes(n: int) -> None:
            nonlocal bytes_done
            with progress_lock:
                bytes_done += n

        def _finalize_file(file_idx: int) -> None:
            info = active_files[file_idx]
            fd = info["fd"]
            part_path = info["part_path"]
            dest = info["dest"]
            total_size = info["total_size"]
            os.fsync(fd)
            os.close(fd)
            info["closed"] = True

            actual = part_path.stat().st_size
            if total_size > 0 and actual != total_size:
                part_path.unlink(missing_ok=True)
                raise IOError(f"Tamaño descargado inconsistente para {dest.name}: {actual} != {total_size}")

            os.replace(part_path, dest)
            results[file_idx] = dest
            elapsed_file = max(0.001, time.time() - (info["start_ts"] or t_start))
            mib = dest.stat().st_size / (1024 ** 2)
            print(
                f"   ✅ {dest.name} descargado en {elapsed_file:.1f}s ({mib:.1f} MiB @ {mib / elapsed_file:.1f} MiB/s)",
                flush=True,
            )

        def _worker() -> None:
            while not stop_event.is_set():
                try:
                    file_idx, r_start, r_end = chunk_queue.get_nowait()
                except queue.Empty:
                    return
                info = active_files[file_idx]
                with file_lock:
                    if info["start_ts"] is None:
                        info["start_ts"] = time.time()
                try:
                    self._download_range_to_fd(
                        file_id=info["file_id"],
                        fd=info["fd"],
                        start=r_start,
                        end=r_end,
                        stop_event=stop_event,
                        on_bytes=_on_bytes,
                    )
                    if stop_event.is_set():
                        return
                    finalize_now = False
                    with file_lock:
                        info["remaining_chunks"] -= 1
                        if info["remaining_chunks"] == 0:
                            finalize_now = True
                    if finalize_now:
                        _finalize_file(file_idx)
                except Exception:
                    stop_event.set()
                    raise
                finally:
                    chunk_queue.task_done()

        try:
            with ThreadPoolExecutor(max_workers=num_streams) as pool:
                futures = [pool.submit(_worker) for _ in range(num_streams)]
                pending = set(futures)
                last_report = time.time()
                while pending:
                    done_now = set()
                    for fut in list(pending):
                        if fut.done():
                            fut.result()
                            done_now.add(fut)
                    pending -= done_now
                    now = time.time()
                    if pending and (now - last_report >= progress_interval):
                        last_report = now
                        with progress_lock:
                            cur_bytes = bytes_done
                        elapsed = max(0.001, now - t_start)
                        pct = (cur_bytes / total_bytes_to_download) * 100.0 if total_bytes_to_download else 0.0
                        mib_s = (cur_bytes / (1024 ** 2)) / elapsed
                        print(
                            f"   [Drive API @ {int(elapsed)}s] {cur_bytes / (1024 ** 3):.2f} / "
                            f"{total_bytes_to_download / (1024 ** 3):.2f} GiB ({pct:.1f}%) | {mib_s:.1f} MiB/s",
                            flush=True,
                        )
                    if pending:
                        time.sleep(0.25)
        except Exception:
            stop_event.set()
            for info in active_files.values():
                if not info["closed"]:
                    try:
                        os.close(info["fd"])
                    except OSError:
                        pass
                    info["closed"] = True
                info["part_path"].unlink(missing_ok=True)
            raise

        return [r for r in results if r is not None]

    def download_file_parallel(
        self,
        file_meta: dict,
        dest_path: str | Path,
        max_workers: int = DEFAULT_DOWNLOAD_STREAMS,
        progress_interval: float = 5.0,
        chunk_size: int = DEFAULT_DOWNLOAD_CHUNK_SIZE,
    ) -> Path:
        """
        Descarga un archivo de Drive hacia `dest_path` usando streams HTTP `Range`
        concurrentes (cola *work-stealing*) y `os.pwrite()` directo sin archivos temporales concatenados.
        """
        downloaded = self.download_files_parallel(
            items=[(file_meta, dest_path)],
            max_workers=max_workers,
            chunk_size=chunk_size,
            progress_interval=progress_interval,
        )
        return downloaded[0]

    def upload_file_resumable(
        self,
        local_path: str | Path,
        remote_path: str,
        chunk_size: int = DEFAULT_UPLOAD_CHUNK_SIZE,
        verify_md5: bool = True,
        progress_interval: float = 5.0,
    ) -> dict:
        """
        Sube un archivo a Google Drive vía sesión resumable en chunks de 64–128 MiB.
        Resuelve symlinks automáticamente y omite la subida si ya existe un archivo idéntico en Drive.
        """
        src = Path(local_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"No existe archivo local a subir: {src}")

        total_size = src.stat().st_size
        aligned_chunk = _align_chunk_size(chunk_size)

        parts = [p for p in remote_path.strip("/").split("/") if p]
        if not parts:
            raise ValueError(f"Ruta remota inválida: {remote_path}")
        remote_name = parts[-1]
        remote_dir = "/".join(parts[:-1])
        parent_id = self.ensure_folder_path(remote_dir) if remote_dir else "root"

        existing_matches = self.list_children(parent_id, name=remote_name)
        existing = next((m for m in existing_matches if m.get("mimeType") != FOLDER_MIME), None)

        if existing and int(existing.get("size") or -1) == total_size:
            if not verify_md5 or not existing.get("md5Checksum"):
                print(f"   ⏭️ {remote_name} ya existe en Drive con tamaño exacto ({total_size} bytes).", flush=True)
                return existing
            print(f"   🔍 Verificando MD5 de {remote_name} antes de subir...", flush=True)
            local_md5 = _compute_md5(src)
            if local_md5 == existing.get("md5Checksum"):
                print(f"   ✅ {remote_name} verificado en Drive (MD5 idéntico, sin re-subida).", flush=True)
                return existing

        init_headers = {
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": "application/octet-stream",
            "X-Upload-Content-Length": str(total_size),
        }
        if existing:
            init_url = f"{DRIVE_UPLOAD_URL}/{existing['id']}?uploadType=resumable&supportsAllDrives=true&fields=id,name,mimeType,size,md5Checksum"
            init_method = "PATCH"
            init_body = {"name": remote_name}
        else:
            init_url = f"{DRIVE_UPLOAD_URL}?uploadType=resumable&supportsAllDrives=true&fields=id,name,mimeType,size,md5Checksum"
            init_method = "POST"
            init_body = {"name": remote_name, "parents": [parent_id]}

        init_resp = self._request(init_method, init_url, json=init_body, headers=init_headers)
        if init_resp.status_code not in (200, 201):
            raise RuntimeError(
                f"No se pudo iniciar upload resumable para {remote_path}: HTTP {init_resp.status_code} {init_resp.text[:300]}"
            )
        upload_uri = init_resp.headers.get("Location")
        if not upload_uri:
            raise RuntimeError(f"Drive no devolvió cabecera Location para upload resumable de {remote_path}")

        sess = self._get_session()
        if total_size == 0:
            resp = sess.put(upload_uri, data=b"", headers={"Content-Length": "0"}, timeout=(15, 60))
            if resp.status_code not in (200, 201):
                raise RuntimeError(f"Error subiendo archivo vacío {remote_name}: HTTP {resp.status_code}")
            return resp.json()

        t_start = time.time()
        last_log = 0.0
        offset = 0
        final_meta: Optional[dict] = None

        print(
            f"   ⬆️ Subiendo {remote_name} ({total_size / (1024 ** 2):.1f} MiB) vía Drive API resumable "
            f"(chunks {aligned_chunk // (1024 ** 2)} MiB)...",
            flush=True,
        )

        with open(src, "rb") as fh:
            while offset < total_size:
                end = min(offset + aligned_chunk, total_size) - 1
                chunk_len = end - offset + 1
                fh.seek(offset)
                payload = fh.read(chunk_len)

                uploaded_chunk = False
                last_err: Optional[Exception] = None
                for attempt in range(6):
                    try:
                        resp = sess.put(
                            upload_uri,
                            data=payload,
                            headers={
                                "Content-Length": str(chunk_len),
                                "Content-Range": f"bytes {offset}-{end}/{total_size}",
                            },
                            timeout=(15, 240),
                        )
                        if resp.status_code in (200, 201):
                            final_meta = resp.json()
                            offset = total_size
                            uploaded_chunk = True
                            break
                        if resp.status_code == 308:
                            range_hdr = resp.headers.get("Range", "")
                            if "-" in range_hdr:
                                offset = int(range_hdr.split("-", 1)[1]) + 1
                            else:
                                offset = end + 1
                            uploaded_chunk = True
                            break
                        if resp.status_code in (429, 500, 502, 503, 504):
                            time.sleep(min(20.0, 2.0 ** attempt))
                            # Consultar progreso real comprometido en Drive antes de reintentar
                            probe = sess.put(
                                upload_uri,
                                headers={"Content-Length": "0", "Content-Range": f"bytes */{total_size}"},
                                timeout=(15, 60),
                            )
                            if probe.status_code in (200, 201):
                                final_meta = probe.json()
                                offset = total_size
                                uploaded_chunk = True
                                break
                            if probe.status_code == 308:
                                range_hdr = probe.headers.get("Range", "")
                                if "-" in range_hdr:
                                    offset = int(range_hdr.split("-", 1)[1]) + 1
                                uploaded_chunk = True
                                break
                            continue
                        raise RuntimeError(
                            f"Drive resumable PUT HTTP {resp.status_code}: {resp.text[:300]}"
                        )
                    except requests.RequestException as exc:
                        last_err = exc
                        if attempt < 5:
                            time.sleep(min(20.0, 2.0 ** attempt))
                            try:
                                probe = sess.put(
                                    upload_uri,
                                    headers={"Content-Length": "0", "Content-Range": f"bytes */{total_size}"},
                                    timeout=(15, 60),
                                )
                                if probe.status_code in (200, 201):
                                    final_meta = probe.json()
                                    offset = total_size
                                    uploaded_chunk = True
                                    break
                                if probe.status_code == 308 and "-" in probe.headers.get("Range", ""):
                                    offset = int(probe.headers["Range"].split("-", 1)[1]) + 1
                                    uploaded_chunk = True
                                    break
                            except requests.RequestException:
                                pass
                            continue
                        raise RuntimeError(f"Error de red subiendo chunk {offset}-{end}: {last_err}") from exc

                if not uploaded_chunk:
                    raise RuntimeError(f"No se pudo completar chunk {offset}-{end}: {last_err}")

                now = time.time()
                if total_size >= 64 * 1024 * 1024 and (now - last_log >= progress_interval or offset >= total_size):
                    last_log = now
                    elapsed = max(0.001, now - t_start)
                    pct = (offset / total_size) * 100.0
                    mib_s = (offset / (1024 ** 2)) / elapsed
                    print(
                        f"   [Drive Upload @ {int(elapsed)}s] {offset / (1024 ** 3):.2f} / "
                        f"{total_size / (1024 ** 3):.2f} GiB ({pct:.1f}%) | {mib_s:.1f} MiB/s",
                        flush=True,
                    )

        if not final_meta:
            raise RuntimeError(f"Subida finalizada sin metadata de confirmación para {remote_name}")
        if final_meta.get("size") is None and final_meta.get("id"):
            final_meta = self.get_file_metadata(final_meta["id"])
        uploaded_size = int(final_meta.get("size") or -1)
        if uploaded_size != total_size:
            raise IOError(f"Verificación de bytes fallida en Drive: {uploaded_size} != {total_size}")

        elapsed_total = max(0.001, time.time() - t_start)
        mib_total = total_size / (1024 ** 2)
        print(
            f"   ✅ Subida verificada: {remote_name} ({mib_total:.1f} MiB en {elapsed_total:.1f}s @ "
            f"{mib_total / elapsed_total:.1f} MiB/s)",
            flush=True,
        )
        return final_meta


def download_model_files(
    repo_id: str,
    archivo_modelo: Optional[str],
    local_base_dir: str | Path = "/content/local_models",
    conf_path: Optional[str | Path] = None,
    max_workers: int = DEFAULT_DOWNLOAD_STREAMS,
    chunk_size: int = DEFAULT_DOWNLOAD_CHUNK_SIZE,
) -> Optional[str]:
    """
    Punto de entrada seguro para Tier 1/2/3/4:
    Resuelve `archivo_modelo` (y todos sus shards si aplica) en Drive y los descarga mediante
    una cola unificada *work-stealing* de chunks HTTP `Range` hacia `/content/local_models/...`.
    Retorna la ruta local al GGUF principal o `None` si falta `rclone.conf`, el modelo no está en caché
    o falla la API (permitiendo fallback limpio a Hugging Face).
    """
    if not archivo_modelo:
        return None
    resolved_conf = find_rclone_conf(conf_path)
    if not resolved_conf:
        print("ℹ️ No se encontró rclone.conf; omitiendo Drive API y usando fallback Hugging Face.", flush=True)
        return None

    try:
        client = DriveAPIClient(conf_path=resolved_conf)
        files = client.resolve_model_files(repo_id=repo_id, archivo_modelo=archivo_modelo)
        if not files:
            print(f"ℹ️ Modelo {repo_id} ({archivo_modelo}) no encontrado en caché Drive; fallback a Hugging Face.", flush=True)
            return None

        repo_base = repo_id.split(":")[0]
        model_root = Path(local_base_dir) / repo_base.replace("/", "--")
        model_root.mkdir(parents=True, exist_ok=True)

        t_all = time.time()
        print(
            f"📥 Descargando {len(files)} archivo(s) desde Drive API v3 "
            f"({min(max_workers, MAX_DOWNLOAD_STREAMS)} streams work-stealing) hacia {model_root}...",
            flush=True,
        )
        download_items = [(item, model_root / item["rel_path"]) for item in files]
        client.download_files_parallel(
            download_items,
            max_workers=max_workers,
            chunk_size=chunk_size,
        )

        primary_path = model_root / Path(archivo_modelo)
        if primary_path.is_file():
            print(f"   ✅ Staging NVMe desde Drive API completado en {time.time() - t_all:.1f}s", flush=True)
            return str(primary_path)
    except Exception as exc:
        print(f"⚠️ Falló descarga vía Drive API ({exc}); usando fallback Hugging Face.", flush=True)
    return None


def upload_file_resumable(
    local_path: str | Path,
    remote_path: str,
    chunk_size: int = DEFAULT_UPLOAD_CHUNK_SIZE,
    conf_path: Optional[str | Path] = None,
    verify_md5: bool = True,
) -> dict:
    """Wrapper funcional para subir un archivo a Drive vía API v3 resumable."""
    client = DriveAPIClient(conf_path=conf_path)
    return client.upload_file_resumable(
        local_path=local_path,
        remote_path=remote_path,
        chunk_size=chunk_size,
        verify_md5=verify_md5,
    )
