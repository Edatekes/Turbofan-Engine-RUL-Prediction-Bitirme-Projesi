"""Portable file identities and safe recovery of interrupted local runs."""

import json
import os
import socket
from pathlib import Path, PureWindowsPath


def portable_path(key):
    path = PureWindowsPath(key)
    if path.anchor or not path.parts or ".." in path.parts:
        raise ValueError(f"Invalid relative path: {key}")
    return path.as_posix()


def portable_hashes(entries):
    """Read both legacy Windows records and slash-separated file keys."""
    normalized = {}
    for key, digest in entries.items():
        name = portable_path(key)
        if name in normalized:
            raise ValueError(f"Duplicate path: {name}")
        normalized[name] = digest
    return normalized


def process_running(pid):
    """Return False only when the local process is known to have exited."""
    if type(pid) is not int or not 0 < pid < 2**32:
        raise ValueError("Invalid lock owner PID")
    if os.name != "nt":
        import psutil

        return psutil.pid_exists(pid)

    # SYNCHRONIZE grants wait access only. No signal or termination rights.
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # ERROR_INVALID_PARAMETER for a nonexistent PID
            return False
        raise ctypes.WinError(error)
    try:
        status = kernel.WaitForSingleObject(handle, 0)
        if status == 0:  # WAIT_OBJECT_0
            return False
        if status == 258:  # WAIT_TIMEOUT
            return True
        raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(handle)


def unlock_run(out, confirmed):
    """Release only a verified stale lock, never remove the run or its files."""
    if not confirmed:
        raise SystemExit(
            "Önce eski çalışmayı durdurun ve --confirm-old-runtime-stopped kullanın."
        )
    lock = Path(out) / ".run_lock"
    owner = lock / "owner.json"
    if lock.is_symlink() or lock.is_junction():
        raise SystemExit("Bağlantı olan kilit dizinine dokunulmadı.")
    if not lock.exists():
        return
    try:
        if owner.is_symlink() or not owner.is_file():
            raise ValueError("Kilit sahibi doğrulanamadı")
        record = owner.read_bytes()
        info = json.loads(record)
        if (
            not isinstance(info, dict)
            or not info.get("token")
            or info.get("host") != socket.gethostname()
        ):
            raise ValueError("Kilit başka bilgisayara ait veya eksik")
        if process_running(info.get("pid")):
            raise ValueError("Kilit sahibi hâlâ çalışıyor")
        # Serialize concurrent unlock attempts. A new run cannot create its
        # directory until this one is empty and removed.
        guard = lock / ".recovery"
        guard.mkdir()
        try:
            if set(lock.iterdir()) != {owner, guard} or owner.read_bytes() != record:
                raise ValueError("Kilit kaydı değişti veya dizinde ek dosya var")
            owner.unlink()
        finally:
            guard.rmdir()
        lock.rmdir()
    except (OSError, ValueError, OverflowError) as exc:
        raise SystemExit(f"Kilit güvenle kaldırılamadı: {exc}") from exc
