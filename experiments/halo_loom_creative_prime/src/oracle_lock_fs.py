"""Hardened gVisor-safe filesystem access guards for HALO Oracle-Lock and verifiers.

Zero external dependencies (Python 3 stdlib only), zero bare asserts, zero floats.
Closes the virtualized-VFS ``O_DIRECTORY | O_NOFOLLOW`` directory-symlink traversal
bypass by pairing ``os.lstat(..., dir_fd=...)`` pre-validation with ``O_NOFOLLOW``
``openat`` and ``os.fstat(fd)`` ``(st_dev, st_ino, S_ISDIR/S_ISREG, not S_ISLNK)``
post-validation plus ``os.path.realpath`` root-containment verification.
"""
from __future__ import annotations

import errno
import os
from pathlib import Path
import secrets
import stat
import threading
from typing import Any

DEFAULT_MAX_FILE_BYTES = 8 * 1024 * 1024
_READ_CHUNK_BYTES = 65536
_CONCRETE_PATH_TYPE = type(Path())
_TEMP_NAME_LOCK = threading.Lock()


class OracleLockFSError(ValueError):
    """Fail-closed filesystem guard violation with a machine-readable error code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _require(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise OracleLockFSError(code, message)


def _require_strict_int(val: Any, name: str, *, min_value: int | None = None) -> int:
    _require(type(val) is int, "INVALID_INT", f"{name} must be exact int")
    if min_value is not None:
        _require(val >= min_value, "INT_TOO_SMALL", f"{name} must be >= {min_value}")
    return val


def _validate_utf8_text(raw_s: str, label: str) -> None:
    _require("\x00" not in raw_s, "INVALID_PATH_NUL", f"NUL byte forbidden in {label}")
    try:
        raw_s.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise OracleLockFSError("INVALID_UNICODE_PATH", f"lone surrogate in {label}: {exc}") from exc


def validate_path_input(
    path: Any,
    *,
    label: str = "path",
    allow_trailing_slash: bool = False,
) -> tuple[Path, bool, tuple[str, ...]]:
    """Validate concrete str/Path, reject NUL/surrogates/empty/'..'/trailing slash, and split segments."""
    if type(path) is str:
        _require(len(path) > 0, "EMPTY_PATH", f"{label} must be non-empty")
        if not allow_trailing_slash and len(path) > 1 and path.endswith(os.sep):
            raise OracleLockFSError(
                "TRAILING_SLASH_FORBIDDEN",
                f"trailing path separator forbidden in {label}: {path!r}",
            )
        p = Path(path)
    elif type(path) is _CONCRETE_PATH_TYPE:
        p = path
    else:
        raise OracleLockFSError("INVALID_PATH_TYPE", f"{label} must be str or concrete Path")
    raw_s = os.fspath(p)
    _validate_utf8_text(raw_s, label)
    parts = p.parts
    for seg in parts:
        _require(seg != "..", "DOTDOT_FORBIDDEN", f"'..' traversal forbidden in {label}")
    is_abs = p.is_absolute()
    segs = parts[1:] if is_abs else parts
    clean_segs = tuple(s for s in segs if s not in ("", "."))
    return p, is_abs, clean_segs


def _open_anchor_dir_fd(anchor: str) -> tuple[int, os.stat_result]:
    """Open '/' or '.' with lstat+fstat identity verification."""
    try:
        st_l = os.lstat(anchor)
    except OSError as exc:
        raise OracleLockFSError("DIR_OPEN_ERROR", f"cannot lstat anchor {anchor!r}: {exc}") from exc
    _require(not stat.S_ISLNK(st_l.st_mode), "SYMLINK_ANCESTOR_FORBIDDEN", f"symlink anchor {anchor!r}")
    _require(stat.S_ISDIR(st_l.st_mode), "NOT_A_DIRECTORY", f"anchor is not a directory: {anchor!r}")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
    try:
        fd = os.open(anchor, flags)
    except OSError as exc:
        raise OracleLockFSError("DIR_OPEN_ERROR", f"cannot open anchor {anchor!r}: {exc}") from exc
    try:
        st_f = os.fstat(fd)
        if (
            stat.S_ISLNK(st_f.st_mode)
            or (not stat.S_ISDIR(st_f.st_mode))
            or st_f.st_dev != st_l.st_dev
            or st_f.st_ino != st_l.st_ino
        ):
            raise OracleLockFSError("ANCESTOR_IDENTITY_MISMATCH", f"anchor identity mismatch on {anchor!r}")
        return fd, st_f
    except BaseException:
        os.close(fd)
        raise


def _step_dir_fd(cur_fd: int, seg: str) -> int:
    """Advance one directory segment with lstat pre-check, O_NOFOLLOW open, and fstat parity."""
    try:
        st_l = os.lstat(seg, dir_fd=cur_fd)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            raise OracleLockFSError("DIR_NOT_FOUND", f"ancestor directory not found: {seg!r}") from exc
        raise OracleLockFSError("DIR_OPEN_ERROR", f"cannot lstat ancestor {seg!r}: {exc}") from exc

    if stat.S_ISLNK(st_l.st_mode):
        raise OracleLockFSError("SYMLINK_ANCESTOR_FORBIDDEN", f"symlink ancestor forbidden: {seg!r}")
    if not stat.S_ISDIR(st_l.st_mode):
        raise OracleLockFSError("NOT_A_DIRECTORY", f"non-directory ancestor: {seg!r}")

    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        nxt_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise OracleLockFSError("SYMLINK_ANCESTOR_FORBIDDEN", f"symlink ancestor rejected by kernel: {seg!r}") from exc
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            raise OracleLockFSError("DIR_NOT_FOUND", f"ancestor directory not found: {seg!r}") from exc
        raise OracleLockFSError("DIR_OPEN_ERROR", f"cannot open ancestor {seg!r}: {exc}") from exc

    try:
        st_f = os.fstat(nxt_fd)
        if stat.S_ISLNK(st_f.st_mode) or (not stat.S_ISDIR(st_f.st_mode)):
            raise OracleLockFSError("NOT_A_DIRECTORY", f"opened ancestor is not a directory: {seg!r}")
        if st_f.st_dev != st_l.st_dev or st_f.st_ino != st_l.st_ino:
            raise OracleLockFSError(
                "SYMLINK_ANCESTOR_FORBIDDEN",
                f"gVisor/TOCTOU directory identity mismatch on {seg!r}",
            )
        return nxt_fd
    except BaseException:
        os.close(nxt_fd)
        raise


def _walk_abs_segments_strict(segs: tuple[str, ...]) -> None:
    cur_fd, _ = _open_anchor_dir_fd("/")
    try:
        for seg in segs:
            nxt_fd = _step_dir_fd(cur_fd, seg)
            os.close(cur_fd)
            cur_fd = nxt_fd
    finally:
        os.close(cur_fd)


def _check_pwd_no_symlinks() -> None:
    """Fail-closed check rejecting symlinked CWD and symlinked/invalid/missing $PWD."""
    try:
        cwd = os.getcwd()
    except OSError as exc:
        raise OracleLockFSError("DIR_OPEN_ERROR", f"cannot determine current working directory: {exc}") from exc
    _validate_utf8_text(cwd, "CWD")
    _, cwd_abs, cwd_segs = validate_path_input(cwd, label="CWD", allow_trailing_slash=True)
    _require(cwd_abs, "INVALID_PWD", f"CWD must be absolute: {cwd!r}")
    _walk_abs_segments_strict(cwd_segs)

    pwd = os.environ.get("PWD")
    if pwd is not None:
        _require(len(pwd) > 0 and os.path.isabs(pwd), "INVALID_PWD", f"PWD must be absolute path: {pwd!r}")
        _validate_utf8_text(pwd, "PWD")
        _, _, pwd_segs = validate_path_input(pwd, label="PWD", allow_trailing_slash=True)
        _walk_abs_segments_strict(pwd_segs)


def verify_realpath_containment(
    target: Any,
    root: Any,
    *,
    allow_trailing_slash: bool = False,
) -> tuple[Path, Path]:
    """Verify via os.path.realpath that target cannot escape root."""
    t_path, t_abs, _ = validate_path_input(target, label="target", allow_trailing_slash=allow_trailing_slash)
    r_path, _, _ = validate_path_input(root, label="root", allow_trailing_slash=True)
    real_root = Path(os.path.realpath(os.fspath(r_path)))
    candidate = t_path if t_abs else (r_path / t_path)
    real_target = Path(os.path.realpath(os.fspath(candidate)))
    if not (real_target == real_root or real_target.is_relative_to(real_root)):
        raise OracleLockFSError(
            "PATH_OUTSIDE_ROOT",
            f"realpath {str(real_target)!r} escapes root {str(real_root)!r}",
        )
    if t_abs:
        norm_root = Path(os.path.normpath(os.path.abspath(os.fspath(r_path))))
        norm_target = Path(os.path.normpath(os.path.abspath(os.fspath(t_path))))
        if not (norm_target == norm_root or norm_target.is_relative_to(norm_root)):
            raise OracleLockFSError(
                "PATH_OUTSIDE_ROOT",
                f"path {str(norm_target)!r} is outside root {str(norm_root)!r}",
            )
    return real_root, real_target


def _walk_dir_segments(
    segs: tuple[str, ...],
    *,
    is_abs: bool,
    create_missing: bool = False,
) -> int:
    if not is_abs:
        _check_pwd_no_symlinks()
    cur_fd, _ = _open_anchor_dir_fd("/" if is_abs else ".")
    try:
        for seg in segs:
            if create_missing:
                try:
                    os.mkdir(seg, 0o700, dir_fd=cur_fd)
                except FileExistsError:
                    pass
                except OSError as exc:
                    raise OracleLockFSError("DIR_CREATE_ERROR", f"cannot create directory {seg!r}: {exc}") from exc
            nxt_fd = _step_dir_fd(cur_fd, seg)
            os.close(cur_fd)
            cur_fd = nxt_fd
        return cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def _resolve_root_and_segments(
    path: Any,
    root: Any | None,
    *,
    label: str = "path",
    allow_trailing_slash: bool = False,
) -> tuple[bool, tuple[str, ...], Path, tuple[str, ...]]:
    p, is_abs, segs = validate_path_input(path, label=label, allow_trailing_slash=allow_trailing_slash)
    if root is None:
        return is_abs, segs, p, segs

    verify_realpath_containment(p, root, allow_trailing_slash=allow_trailing_slash)
    r_path, r_abs, r_segs = validate_path_input(root, label="root", allow_trailing_slash=True)
    if is_abs:
        norm_r = Path(os.path.normpath(os.path.abspath(os.fspath(r_path))))
        norm_p = Path(os.path.normpath(os.path.abspath(os.fspath(p))))
        rel = norm_p.relative_to(norm_r)
        rel_segs = tuple(s for s in rel.parts if s not in ("", "."))
        return r_abs, r_segs + rel_segs, r_path / rel, rel_segs
    return r_abs, r_segs + segs, r_path / p, segs


def open_dir_chain_hardened(
    dir_path: Any,
    *,
    root: Any | None = None,
    create_missing: bool = False,
) -> int:
    """Open a directory descriptor after fail-closed segment lstat+O_NOFOLLOW+fstat checks."""
    is_abs, segs, p_check, _ = _resolve_root_and_segments(
        dir_path, root, label="dir_path", allow_trailing_slash=True
    )
    dfd = _walk_dir_segments(segs, is_abs=is_abs, create_missing=create_missing)
    try:
        abs_norm = os.path.normpath(os.path.abspath(os.fspath(p_check)))
        real_dir = os.path.realpath(abs_norm)
        _require(real_dir == abs_norm, "SYMLINK_ANCESTOR_FORBIDDEN", f"realpath mismatch on directory {abs_norm!r}")
        return dfd
    except BaseException:
        os.close(dfd)
        raise


def open_parent_dir_hardened(
    path: Any,
    *,
    root: Any | None = None,
    create_parents: bool = False,
) -> tuple[int, str]:
    """Open the verified parent directory descriptor and return (dir_fd, leaf_name)."""
    is_abs, segs, p_check, rel_segs = _resolve_root_and_segments(path, root, label="path")
    _require(len(rel_segs) >= 1, "NOT_REGULAR_FILE", "path must name a leaf entry inside root")
    ancestors, leaf = segs[:-1], segs[-1]
    dfd = _walk_dir_segments(ancestors, is_abs=is_abs, create_missing=create_parents)
    try:
        if root is not None:
            verify_realpath_containment(path, root)
        else:
            parent_norm = os.path.normpath(os.path.abspath(os.fspath(p_check.parent)))
            _require(
                os.path.realpath(parent_norm) == parent_norm,
                "SYMLINK_ANCESTOR_FORBIDDEN",
                f"realpath mismatch on parent directory {parent_norm!r}",
            )
        return dfd, leaf
    except BaseException:
        os.close(dfd)
        raise


def verify_no_symlink_ancestors(path: Any, *, root: Any | None = None) -> None:
    """Verify existing ancestor segments and optional leaf contain zero symlinks."""
    is_abs, segs, _, _ = _resolve_root_and_segments(path, root, label="path")
    if not segs:
        return
    if not is_abs:
        _check_pwd_no_symlinks()
    ancestors, leaf = segs[:-1], segs[-1]
    cur_fd, _ = _open_anchor_dir_fd("/" if is_abs else ".")
    try:
        for seg in ancestors:
            try:
                nxt_fd = _step_dir_fd(cur_fd, seg)
            except OracleLockFSError as exc:
                if exc.code == "DIR_NOT_FOUND":
                    return
                raise
            os.close(cur_fd)
            cur_fd = nxt_fd
        try:
            st_leaf = os.lstat(leaf, dir_fd=cur_fd)
        except OSError:
            return
        if stat.S_ISLNK(st_leaf.st_mode):
            raise OracleLockFSError("SYMLINK_FORBIDDEN", f"symlink leaf forbidden: {leaf!r}")
    finally:
        os.close(cur_fd)


def open_regular_file_hardened(
    path: Any,
    *,
    root: Any | None = None,
    reject_hardlinks: bool = False,
) -> tuple[int, os.stat_result]:
    """Open an existing regular file with lstat pre-check, O_NOFOLLOW|O_NONBLOCK, and fstat parity."""
    dfd, leaf = open_parent_dir_hardened(path, root=root, create_parents=False)
    fd = -1
    try:
        try:
            st_l = os.lstat(leaf, dir_fd=dfd)
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ENOTDIR):
                raise OracleLockFSError("FILE_NOT_FOUND", f"file not found: {leaf!r}") from exc
            raise OracleLockFSError("FILE_READ_ERROR", f"cannot lstat file {leaf!r}: {exc}") from exc

        if stat.S_ISLNK(st_l.st_mode):
            raise OracleLockFSError("SYMLINK_FORBIDDEN", f"symlink leaf forbidden: {leaf!r}")
        if not stat.S_ISREG(st_l.st_mode):
            raise OracleLockFSError("NOT_REGULAR_FILE", f"not a regular file: {leaf!r}")
        if reject_hardlinks and st_l.st_nlink != 1:
            raise OracleLockFSError("HARDLINK_FORBIDDEN", f"hardlink forbidden on {leaf!r} (nlink={st_l.st_nlink})")

        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        try:
            fd = os.open(leaf, flags, dir_fd=dfd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise OracleLockFSError("SYMLINK_FORBIDDEN", f"symlink leaf rejected by kernel: {leaf!r}") from exc
            if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.EISDIR):
                raise OracleLockFSError("FILE_NOT_FOUND", f"regular file not found: {leaf!r}") from exc
            raise OracleLockFSError("FILE_READ_ERROR", f"cannot open file {leaf!r}: {exc}") from exc

        try:
            st_f = os.fstat(fd)
        except OSError as exc:
            raise OracleLockFSError("FILE_READ_ERROR", f"cannot fstat file {leaf!r}: {exc}") from exc
        if stat.S_ISLNK(st_f.st_mode) or (not stat.S_ISREG(st_f.st_mode)):
            raise OracleLockFSError("NOT_REGULAR_FILE", f"opened target is not a regular file: {leaf!r}")
        if st_f.st_dev != st_l.st_dev or st_f.st_ino != st_l.st_ino:
            raise OracleLockFSError("SYMLINK_FORBIDDEN", f"leaf inode/dev mismatch on {leaf!r}")
        if reject_hardlinks and st_f.st_nlink != 1:
            raise OracleLockFSError("HARDLINK_FORBIDDEN", f"hardlink forbidden on {leaf!r} (nlink={st_f.st_nlink})")
        ret_fd = fd
        fd = -1
        return ret_fd, st_f
    finally:
        if fd >= 0:
            os.close(fd)
        os.close(dfd)


def read_regular_bytes_hardened(
    path: Any,
    *,
    max_bytes: int = DEFAULT_MAX_FILE_BYTES,
    root: Any | None = None,
    reject_hardlinks: bool = False,
) -> bytes:
    """Stream regular file bytes with pre/during/post fstat identity verification."""
    limit = _require_strict_int(max_bytes, "max_bytes", min_value=1)
    fd, st_open = open_regular_file_hardened(path, root=root, reject_hardlinks=reject_hardlinks)
    try:
        chunks: list[bytes] = []
        total = 0
        while True:
            try:
                chunk = os.read(fd, _READ_CHUNK_BYTES)
            except OSError as exc:
                raise OracleLockFSError("FILE_READ_ERROR", f"read failed: {exc}") from exc
            if not chunk:
                break
            total += len(chunk)
            _require(total <= limit, "FILE_TOO_LARGE", f"file exceeds {limit} byte limit")
            chunks.append(chunk)
        try:
            st_post = os.fstat(fd)
        except OSError as exc:
            raise OracleLockFSError("FILE_READ_ERROR", f"post-read fstat failed: {exc}") from exc
        if (
            stat.S_ISLNK(st_post.st_mode)
            or (not stat.S_ISREG(st_post.st_mode))
            or st_post.st_dev != st_open.st_dev
            or st_post.st_ino != st_open.st_ino
        ):
            raise OracleLockFSError("FILE_IDENTITY_DRIFT", "file identity altered during read")
        return b"".join(chunks)
    finally:
        os.close(fd)


def read_regular_utf8_hardened(
    path: Any,
    *,
    max_bytes: int = DEFAULT_MAX_FILE_BYTES,
    root: Any | None = None,
    reject_hardlinks: bool = False,
    reject_crlf: bool = True,
) -> str:
    """Read a hardened regular file as strict UTF-8 (optionally rejecting CR/CRLF)."""
    raw = read_regular_bytes_hardened(
        path,
        max_bytes=max_bytes,
        root=root,
        reject_hardlinks=reject_hardlinks,
    )
    if reject_crlf:
        _require(b"\r" not in raw, "CRLF_FORBIDDEN", "CR/CRLF bytes forbidden")
    try:
        return raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise OracleLockFSError("INVALID_UTF8", f"invalid UTF-8 bytes: {exc}") from exc


def atomic_write_bytes_hardened(
    path: Any,
    data: bytes,
    *,
    root: Any | None = None,
    mode: int = 0o644,
    create_parents: bool = False,
    reject_hardlinks: bool = False,
) -> None:
    """Atomically write bytes via verified dir_fd, CSPRNG O_EXCL|O_NOFOLLOW temp, fsync, and os.replace."""
    _require(type(data) is bytes, "INVALID_PAYLOAD_BYTES", "data must be strict bytes")
    _require_strict_int(mode, "mode", min_value=0)
    dfd, leaf = open_parent_dir_hardened(path, root=root, create_parents=create_parents)
    tmp_name: str | None = None
    fd = -1
    try:
        try:
            st_ex = os.lstat(leaf, dir_fd=dfd)
        except FileNotFoundError:
            st_ex = None
        except OSError as exc:
            raise OracleLockFSError("FILE_WRITE_ERROR", f"cannot lstat target {leaf!r}: {exc}") from exc

        if st_ex is not None:
            if stat.S_ISLNK(st_ex.st_mode):
                raise OracleLockFSError("SYMLINK_FORBIDDEN", f"symlink target forbidden: {leaf!r}")
            if not stat.S_ISREG(st_ex.st_mode):
                raise OracleLockFSError("NOT_REGULAR_FILE", f"target is not a regular file: {leaf!r}")
            if reject_hardlinks and st_ex.st_nlink != 1:
                raise OracleLockFSError("HARDLINK_FORBIDDEN", f"hardlinked target forbidden: {leaf!r}")

        pid = os.getpid()
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
        for _ in range(32):
            with _TEMP_NAME_LOCK:
                cand = f".{leaf}.{pid}.{secrets.token_hex(8)}.tmp"
            try:
                fd = os.open(cand, flags, mode, dir_fd=dfd)
                tmp_name = cand
                break
            except FileExistsError:
                continue
            except OSError as exc:
                raise OracleLockFSError("FILE_WRITE_ERROR", f"cannot create temp file: {exc}") from exc
        else:
            raise OracleLockFSError("TEMP_SLOT_EXHAUSTED", "exhausted temporary filename slots")

        try:
            st_tmp = os.fstat(fd)
        except OSError as exc:
            raise OracleLockFSError("FILE_WRITE_ERROR", f"cannot fstat temp file: {exc}") from exc
        if stat.S_ISLNK(st_tmp.st_mode) or (not stat.S_ISREG(st_tmp.st_mode)) or st_tmp.st_nlink != 1:
            raise OracleLockFSError("TEMP_IDENTITY_ERROR", "temporary file is not an unlinked regular file")

        view = memoryview(data)
        written = 0
        try:
            while written < len(view):
                n = os.write(fd, view[written:])
                _require(n > 0, "SHORT_WRITE", f"zero-byte write to {leaf!r}")
                written += n
            os.fsync(fd)
            os.close(fd)
            fd = -1
            os.replace(tmp_name, leaf, src_dir_fd=dfd, dst_dir_fd=dfd)
            tmp_name = None
            os.fsync(dfd)
        except OSError as exc:
            raise OracleLockFSError("FILE_WRITE_ERROR", f"atomic write failed for {leaf!r}: {exc}") from exc
    finally:
        if fd >= 0:
            os.close(fd)
        if tmp_name is not None:
            try:
                os.unlink(tmp_name, dir_fd=dfd)
            except OSError:
                pass
        os.close(dfd)


def atomic_write_utf8_hardened(
    path: Any,
    text: str,
    *,
    root: Any | None = None,
    mode: int = 0o644,
    create_parents: bool = False,
    reject_hardlinks: bool = False,
    reject_crlf: bool = True,
) -> None:
    """Atomically write LF-only UTF-8 text via hardened directory and file descriptors."""
    _require(type(text) is str, "INVALID_TEXT_TYPE", "text must be strict str")
    if reject_crlf:
        _require("\r" not in text, "CRLF_FORBIDDEN", "CR/CRLF forbidden in output")
    try:
        data = text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise OracleLockFSError("INVALID_UNICODE_TEXT", f"invalid Unicode text: {exc}") from exc
    atomic_write_bytes_hardened(
        path,
        data,
        root=root,
        mode=mode,
        create_parents=create_parents,
        reject_hardlinks=reject_hardlinks,
    )
