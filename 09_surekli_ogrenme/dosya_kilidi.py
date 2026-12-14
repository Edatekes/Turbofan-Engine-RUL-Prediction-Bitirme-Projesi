"""Non-blocking process lock shared by evaluation and normalization workers."""
import os
from contextlib import contextmanager

if os.name == "nt":
    import msvcrt
else:
    import fcntl


@contextmanager
def process_lock(path):
    # Keep the file in place so concurrent callers always lock the same file.
    # Closing the handle releases the OS lock, including on process exit.
    with path.open("a+b") as handle:
        if os.name == "nt":
            handle.seek(0)
            # Windows permits locking a byte range beyond the end of a file.
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise OSError(f"Could not acquire process lock: {path}") from exc
        else:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
