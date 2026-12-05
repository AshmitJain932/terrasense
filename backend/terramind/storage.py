"""Object storage abstraction. Raster bytes live here; the database stores URIs and SHA-256 hashes.

Only a local-filesystem backend is implemented (works for single-node and on-premise / air-gapped deployments).
URIs have the form ``local://<relative/key>``; keys are generated server-side, never taken from user input.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import uuid

from .config import get_settings


class StorageError(Exception):
    pass


class LocalStorage:
    scheme = "local://"

    def __init__(self, root: pathlib.Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def new_key(self, org_id: uuid.UUID | str, kind: str, suffix: str) -> str:
        if not kind.isidentifier() or not suffix.startswith(".") or not suffix[1:].isalnum():
            raise StorageError("invalid key components")
        return f"{org_id}/{kind}/{uuid.uuid4().hex}{suffix}"

    def path_for(self, uri: str) -> pathlib.Path:
        if not uri.startswith(self.scheme):
            raise StorageError(f"unsupported storage uri {uri!r}")
        p = (self.root / uri[len(self.scheme) :]).resolve()
        if self.root not in p.parents:
            raise StorageError("path traversal attempt in storage uri")
        return p

    def put_file(self, src: pathlib.Path, key: str, move: bool = False) -> tuple[str, str, int]:
        dst = self.path_for(self.scheme + key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        (shutil.move if move else shutil.copyfile)(str(src), str(dst))
        os.chmod(dst, 0o640)
        return self.scheme + key, sha256_path(dst), dst.stat().st_size

    def put_bytes(self, data: bytes, key: str) -> tuple[str, str, int]:
        dst = self.path_for(self.scheme + key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        os.chmod(dst, 0o640)
        return self.scheme + key, hashlib.sha256(data).hexdigest(), len(data)

    def delete(self, uri: str) -> None:
        p = self.path_for(uri)
        if p.exists():
            p.unlink()


def sha256_path(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_storage: LocalStorage | None = None


def get_storage() -> LocalStorage:
    global _storage
    root = get_settings().storage_dir
    if _storage is None or _storage.root != root.resolve():
        _storage = LocalStorage(root)
    return _storage
