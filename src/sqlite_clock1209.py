"""Pin SQLite's time source for one CPU evaluator process via its documented VFS API.

Only the SQLite virtual file system's two date callbacks differ from the default.
No SQL is rewritten. This does not change the host clock or Python's timing.
https://sqlite.org/c3ref/vfs.html
"""
import _sqlite3
import contextlib
import ctypes as c
import datetime as dt
import sqlite3

EPOCH = "2026-12-23 23:11:59"
MS = int(dt.datetime.fromisoformat(EPOCH+"+00:00").timestamp())*1000 + 210866760000000
Clock = c.CFUNCTYPE(c.c_int, c.c_void_p, c.POINTER(c.c_double))
Millis = c.CFUNCTYPE(c.c_int, c.c_void_p, c.POINTER(c.c_int64))


@Clock
def day(_, result):
    result[0] = MS / 86400000
    return sqlite3.SQLITE_OK


@Millis
def millis(_, result):
    result[0] = MS
    return sqlite3.SQLITE_OK


class VFS(c.Structure):
    _fields_ = [(k, c.c_int) for k in ("iVersion", "szOsFile", "mxPathname")] + [
        (k, c.c_void_p) for k in ("pNext", "zName", "pAppData", "xOpen", "xDelete", "xAccess",
             "xFullPathname", "xDlOpen", "xDlError", "xDlSym", "xDlClose", "xRandomness", "xSleep",
             "xCurrentTime", "xGetLastError", "xCurrentTimeInt64", "xSetSystemCall",
             "xGetSystemCall", "xNextSystemCall")]


def api():
    lib = c.CDLL(_sqlite3.__file__)
    lib.sqlite3_libversion.restype = c.c_char_p
    assert lib.sqlite3_libversion().decode() == sqlite3.sqlite_version == "3.52.0"
    lib.sqlite3_vfs_find.argtypes = [c.c_char_p]
    lib.sqlite3_vfs_find.restype = c.POINTER(VFS)
    lib.sqlite3_vfs_register.argtypes = [c.POINTER(VFS), c.c_int]
    lib.sqlite3_vfs_register.restype = c.c_int
    lib.sqlite3_vfs_unregister.argtypes = [c.POINTER(VFS)]
    lib.sqlite3_vfs_unregister.restype = c.c_int
    return lib


def check():
    with contextlib.closing(sqlite3.connect(":memory:")) as db:
        now, tick, stamp, day0 = db.execute(
            "SELECT datetime('now'), unixepoch('now'), CURRENT_TIMESTAMP, julianday()").fetchone()
        assert now == stamp == EPOCH and tick*1000 == MS-210866760000000
        assert round(day0*86400000) == MS


@contextlib.contextmanager
def frozen():
    lib = api()
    base = lib.sqlite3_vfs_find(None)
    assert base and base.contents.iVersion == 3 and c.string_at(base.contents.zName) == b"unix"
    name = c.create_string_buffer(b"ice-benchmark-1209")
    assert not lib.sqlite3_vfs_find(name.value)
    # Copy the registered Unix VFS descriptor. Leave the original untouched.
    snap = VFS.from_buffer_copy(base.contents)
    snap.pNext = None
    snap.zName = c.addressof(name)
    snap.xCurrentTime = c.cast(day, c.c_void_p).value
    snap.xCurrentTimeInt64 = c.cast(millis, c.c_void_p).value
    assert lib.sqlite3_vfs_register(c.byref(snap), 1) == sqlite3.SQLITE_OK
    try:
        assert c.addressof(lib.sqlite3_vfs_find(None).contents) == c.addressof(snap)
        check()
        yield
        check()
    finally:
        assert lib.sqlite3_vfs_unregister(c.byref(snap)) == sqlite3.SQLITE_OK
        assert c.addressof(lib.sqlite3_vfs_find(None).contents) == c.addressof(base.contents)


if __name__ == "__main__":
    for _ in range(2):
        with frozen():
            print("SQLite timestamp", EPOCH)
        with contextlib.closing(sqlite3.connect(":memory:")) as conn:
            real = conn.execute("SELECT unixepoch('now')").fetchone()[0]
            assert abs(real-dt.datetime.now(dt.timezone.utc).timestamp()) < 3
    print("Process-local clock registration and restoration passed.")
