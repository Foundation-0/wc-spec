#!/usr/bin/env python3
"""Deterministic unit & mutation-hardened test suite for `src/oracle_lock_fs.py`.

Targets 100% mutation kill rate across all path validation, gVisor O_DIRECTORY|O_NOFOLLOW
directory-walk, lstat/fstat inode-identity, hardlink/symlink/FIFO/trailing-slash/PWD,
and OSError handling paths. Zero bare `assert`s, zero external deps, `3x -I -B` parity.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest import mock

STUDY_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = STUDY_ROOT / "src"
if (Path.cwd() / "oracle_lock_fs.py").is_file():
    sys.path.insert(0, str(Path.cwd()))
if (Path.cwd() / "src" / "oracle_lock_fs.py").is_file():
    sys.path.insert(0, str(Path.cwd() / "src"))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

import oracle_lock_fs as olfs


class _FakeStat:
    def __init__(self, mode: int, dev: int = 1, ino: int = 100, nlink: int = 1) -> None:
        self.st_mode = mode
        self.st_dev = dev
        self.st_ino = ino
        self.st_nlink = nlink


class TestOracleLockFS(unittest.TestCase):
    def test_primitives_and_validate_path_input(self) -> None:
        # _require & _require_strict_int (exact boundary min_value == val vs val < min_value)
        olfs._require(True, "OK", "ok")
        with self.assertRaises(olfs.OracleLockFSError) as cm_r:
            olfs._require(False, "FAIL_CODE", "fail")
        self.assertEqual(cm_r.exception.code, "FAIL_CODE")

        self.assertEqual(olfs._require_strict_int(1, "x", min_value=1), 1)
        with self.assertRaises(olfs.OracleLockFSError) as cm_i1:
            olfs._require_strict_int(True, "x")
        self.assertEqual(cm_i1.exception.code, "INVALID_INT")
        with self.assertRaises(olfs.OracleLockFSError) as cm_i2:
            olfs._require_strict_int(0, "x", min_value=1)
        self.assertEqual(cm_i2.exception.code, "INT_TOO_SMALL")

        # validate_path_input: empty str, trailing slash, non-str/non-Path, NUL, lone surrogate, dotdot, Path
        with self.assertRaises(olfs.OracleLockFSError) as cm_e:
            olfs.validate_path_input("")
        self.assertEqual(cm_e.exception.code, "EMPTY_PATH")
        with self.assertRaises(olfs.OracleLockFSError) as cm_ts:
            olfs.validate_path_input("file/")
        self.assertEqual(cm_ts.exception.code, "TRAILING_SLASH_FORBIDDEN")
        p_ok, _, segs_ok = olfs.validate_path_input("dir/", allow_trailing_slash=True)
        self.assertEqual(segs_ok, ("dir",))
        self.assertEqual(p_ok, Path("dir"))
        p_path, _, _ = olfs.validate_path_input(Path("a/b"))
        self.assertEqual(p_path, Path("a/b"))
        with self.assertRaises(olfs.OracleLockFSError) as cm_t:
            olfs.validate_path_input(123)
        self.assertEqual(cm_t.exception.code, "INVALID_PATH_TYPE")
        with self.assertRaises(olfs.OracleLockFSError) as cm_nul:
            olfs.validate_path_input("a\x00b")
        self.assertEqual(cm_nul.exception.code, "INVALID_PATH_NUL")
        with self.assertRaises(olfs.OracleLockFSError) as cm_sur:
            olfs.validate_path_input("a\ud800b")
        self.assertEqual(cm_sur.exception.code, "INVALID_UNICODE_PATH")
        with self.assertRaises(olfs.OracleLockFSError) as cm_dd:
            olfs.validate_path_input("a/../b")
        self.assertEqual(cm_dd.exception.code, "DOTDOT_FORBIDDEN")

    def test_anchor_and_step_dir_fd_guards(self) -> None:
        # _open_anchor_dir_fd: lstat OSError, symlink anchor, non-dir anchor, open OSError, fstat mismatch + close
        with mock.patch("oracle_lock_fs.os.lstat", side_effect=OSError(errno.EACCES, "denied")):
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                olfs._open_anchor_dir_fd("/")
            self.assertEqual(cm.exception.code, "DIR_OPEN_ERROR")
        with mock.patch("oracle_lock_fs.os.lstat", return_value=_FakeStat(stat.S_IFLNK | 0o777)):
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                olfs._open_anchor_dir_fd("/")
            self.assertEqual(cm.exception.code, "SYMLINK_ANCESTOR_FORBIDDEN")
        with mock.patch("oracle_lock_fs.os.lstat", return_value=_FakeStat(stat.S_IFREG | 0o644)):
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                olfs._open_anchor_dir_fd("/")
            self.assertEqual(cm.exception.code, "NOT_A_DIRECTORY")
        with mock.patch("oracle_lock_fs.os.lstat", return_value=_FakeStat(stat.S_IFDIR | 0o755)), mock.patch(
            "oracle_lock_fs.os.open", side_effect=OSError(errno.EACCES, "denied")
        ):
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                olfs._open_anchor_dir_fd("/")
            self.assertEqual(cm.exception.code, "DIR_OPEN_ERROR")
        with mock.patch("oracle_lock_fs.os.lstat", return_value=_FakeStat(stat.S_IFDIR | 0o755, ino=1)), mock.patch(
            "oracle_lock_fs.os.open", return_value=77
        ), mock.patch(
            "oracle_lock_fs.os.fstat", return_value=_FakeStat(stat.S_IFDIR | 0o755, ino=2)
        ), mock.patch("oracle_lock_fs.os.close") as m_close:
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                olfs._open_anchor_dir_fd("/")
            self.assertEqual(cm.exception.code, "ANCESTOR_IDENTITY_MISMATCH")
            m_close.assert_called_once_with(77)

        # _step_dir_fd: lstat ENOENT / EACCES, symlink, non-dir, open ELOOP / ENOENT / EACCES, fstat non-dir / mismatch + close
        with mock.patch("oracle_lock_fs.os.lstat", side_effect=OSError(errno.ENOENT, "missing")):
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                olfs._step_dir_fd(3, "sub")
            self.assertEqual(cm.exception.code, "DIR_NOT_FOUND")
        with mock.patch("oracle_lock_fs.os.lstat", side_effect=OSError(errno.EACCES, "denied")):
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                olfs._step_dir_fd(3, "sub")
            self.assertEqual(cm.exception.code, "DIR_OPEN_ERROR")
        with mock.patch("oracle_lock_fs.os.lstat", return_value=_FakeStat(stat.S_IFLNK | 0o777)):
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                olfs._step_dir_fd(3, "sub")
            self.assertEqual(cm.exception.code, "SYMLINK_ANCESTOR_FORBIDDEN")
        with mock.patch("oracle_lock_fs.os.lstat", return_value=_FakeStat(stat.S_IFREG | 0o644)):
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                olfs._step_dir_fd(3, "sub")
            self.assertEqual(cm.exception.code, "NOT_A_DIRECTORY")
        for err_no, exp_code in (
            (errno.ELOOP, "SYMLINK_ANCESTOR_FORBIDDEN"),
            (errno.ENOENT, "DIR_NOT_FOUND"),
            (errno.EACCES, "DIR_OPEN_ERROR"),
        ):
            with mock.patch("oracle_lock_fs.os.lstat", return_value=_FakeStat(stat.S_IFDIR | 0o755)), mock.patch(
                "oracle_lock_fs.os.open", side_effect=OSError(err_no, "err")
            ):
                with self.assertRaises(olfs.OracleLockFSError) as cm:
                    olfs._step_dir_fd(3, "sub")
                self.assertEqual(cm.exception.code, exp_code)
        with mock.patch("oracle_lock_fs.os.lstat", return_value=_FakeStat(stat.S_IFDIR | 0o755, ino=1)), mock.patch(
            "oracle_lock_fs.os.open", return_value=88
        ), mock.patch(
            "oracle_lock_fs.os.fstat", return_value=_FakeStat(stat.S_IFREG | 0o644, ino=1)
        ), mock.patch("oracle_lock_fs.os.close") as m_close:
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                olfs._step_dir_fd(3, "sub")
            self.assertEqual(cm.exception.code, "NOT_A_DIRECTORY")
            m_close.assert_called_once_with(88)
        with mock.patch("oracle_lock_fs.os.lstat", return_value=_FakeStat(stat.S_IFDIR | 0o755, ino=1)), mock.patch(
            "oracle_lock_fs.os.open", return_value=89
        ), mock.patch(
            "oracle_lock_fs.os.fstat", return_value=_FakeStat(stat.S_IFDIR | 0o755, ino=99)
        ), mock.patch("oracle_lock_fs.os.close") as m_close:
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                olfs._step_dir_fd(3, "sub")
            self.assertEqual(cm.exception.code, "SYMLINK_ANCESTOR_FORBIDDEN")
            m_close.assert_called_once_with(89)

    def test_pwd_containment_and_dir_chains(self) -> None:
        # _check_pwd_no_symlinks fail-closed checks
        with mock.patch("oracle_lock_fs.os.getcwd", side_effect=OSError(errno.ENOENT, "gone")):
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                olfs._check_pwd_no_symlinks()
            self.assertEqual(cm.exception.code, "DIR_OPEN_ERROR")
        with mock.patch("oracle_lock_fs.os.getcwd", return_value="relative/cwd"):
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                olfs._check_pwd_no_symlinks()
            self.assertEqual(cm.exception.code, "INVALID_PWD")
        with mock.patch.dict(os.environ, {"PWD": "rel/path"}):
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                olfs._check_pwd_no_symlinks()
            self.assertEqual(cm.exception.code, "INVALID_PWD")
        with mock.patch.dict(os.environ, {"PWD": "/nonexistent_pwd_path_xyz_999"}):
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                olfs._check_pwd_no_symlinks()
            self.assertEqual(cm.exception.code, "DIR_NOT_FOUND")

        with tempfile.TemporaryDirectory(prefix="olfs_dir_") as td:
            root = Path(td) / "root"
            outside = Path(td) / "outside"
            root.mkdir()
            outside.mkdir()
            # Absolute path outside root + relative symlink escaping root (hits realpath L193 without normpath L201)
            with self.assertRaises(olfs.OracleLockFSError) as cm_out:
                olfs.verify_realpath_containment(outside / "f.txt", root)
            self.assertEqual(cm_out.exception.code, "PATH_OUTSIDE_ROOT")
            sym_escape = root / "sym_escape"
            os.symlink(outside, sym_escape)
            with self.assertRaises(olfs.OracleLockFSError) as cm_rel_esc:
                olfs.verify_realpath_containment("sym_escape/f.txt", root)
            self.assertEqual(cm_rel_esc.exception.code, "PATH_OUTSIDE_ROOT")
            # Symlink outside root pointing back inside root triggers normpath check (L201)
            link_outside = Path(td) / "link_in"
            os.symlink(root, link_outside)
            with self.assertRaises(olfs.OracleLockFSError) as cm_norm:
                olfs.verify_realpath_containment(link_outside / "f.txt", root)
            self.assertEqual(cm_norm.exception.code, "PATH_OUTSIDE_ROOT")

            # _walk_dir_segments create_missing=True + mkdir OSError + cleanup close on step error
            sub_dir = root / "nested" / "sub"
            dfd = olfs.open_dir_chain_hardened(sub_dir, root=root, create_missing=True)
            os.close(dfd)
            self.assertTrue(sub_dir.is_dir())

            with mock.patch("oracle_lock_fs.os.mkdir", side_effect=OSError(errno.EACCES, "denied")):
                with self.assertRaises(olfs.OracleLockFSError) as cm_mk:
                    olfs._walk_dir_segments(("a",), is_abs=False, create_missing=True)
                self.assertEqual(cm_mk.exception.code, "DIR_CREATE_ERROR")

            with mock.patch("oracle_lock_fs._open_anchor_dir_fd", return_value=(55, None)), mock.patch(
                "oracle_lock_fs._step_dir_fd", side_effect=olfs.OracleLockFSError("DIR_NOT_FOUND", "x")
            ), mock.patch("oracle_lock_fs.os.close") as m_close:
                with self.assertRaises(olfs.OracleLockFSError):
                    olfs._walk_dir_segments(("missing",), is_abs=True)
                m_close.assert_called_once_with(55)

            # open_dir_chain_hardened realpath mismatch + close
            with mock.patch("oracle_lock_fs.os.path.realpath", return_value="/other/dir"), mock.patch(
                "oracle_lock_fs._walk_dir_segments", return_value=66
            ), mock.patch("oracle_lock_fs.os.close") as m_close:
                with self.assertRaises(olfs.OracleLockFSError) as cm_rp:
                    olfs.open_dir_chain_hardened(sub_dir)
                self.assertEqual(cm_rp.exception.code, "SYMLINK_ANCESTOR_FORBIDDEN")
                m_close.assert_called_once_with(66)

            # open_parent_dir_hardened: empty rel_segs (target == root) -> NOT_REGULAR_FILE
            with self.assertRaises(olfs.OracleLockFSError) as cm_leaf:
                olfs.open_parent_dir_hardened(root, root=root)
            self.assertEqual(cm_leaf.exception.code, "NOT_REGULAR_FILE")

            # open_parent_dir_hardened without root: parent realpath mismatch + close
            with mock.patch("oracle_lock_fs._walk_dir_segments", return_value=67), mock.patch(
                "oracle_lock_fs.os.path.realpath", return_value="/other/parent"
            ), mock.patch("oracle_lock_fs.os.close") as m_close:
                with self.assertRaises(olfs.OracleLockFSError) as cm_prp:
                    olfs.open_parent_dir_hardened(sub_dir / "file.txt")
                self.assertEqual(cm_prp.exception.code, "SYMLINK_ANCESTOR_FORBIDDEN")
                m_close.assert_called_once_with(67)

            # verify_no_symlink_ancestors: missing dir returns cleanly, symlink dir raises, symlink leaf raises
            olfs.verify_no_symlink_ancestors(root / "no_such_dir" / "file.txt", root=root)
            sym_d = root / "sym_d"
            os.symlink(outside, sym_d)
            with self.assertRaises(olfs.OracleLockFSError) as cm_sd:
                olfs.verify_no_symlink_ancestors(sym_d / "x.txt")
            self.assertEqual(cm_sd.exception.code, "SYMLINK_ANCESTOR_FORBIDDEN")
            sym_f = root / "sym_f"
            os.symlink(root / "nested", sym_f)
            with self.assertRaises(olfs.OracleLockFSError) as cm_sf:
                olfs.verify_no_symlink_ancestors(sym_f, root=root)
            self.assertEqual(cm_sf.exception.code, "SYMLINK_FORBIDDEN")

    def test_open_read_and_atomic_write_guards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="olfs_rw_") as td:
            root = Path(td) / "root"
            root.mkdir()
            f_ok = root / "a.txt"
            olfs.atomic_write_utf8_hardened(f_ok, "abc", root=root)
            # Exact max_bytes boundary == 3 passes; max_bytes == 2 fails FILE_TOO_LARGE
            self.assertEqual(olfs.read_regular_bytes_hardened(f_ok, max_bytes=3, root=root), b"abc")
            with self.assertRaises(olfs.OracleLockFSError) as cm_big:
                olfs.read_regular_bytes_hardened(f_ok, max_bytes=2, root=root)
            self.assertEqual(cm_big.exception.code, "FILE_TOO_LARGE")

            # Missing file, dir-as-file, symlink leaf, hardlink leaf
            with self.assertRaises(olfs.OracleLockFSError) as cm_nf:
                olfs.open_regular_file_hardened(root / "missing.txt", root=root)
            self.assertEqual(cm_nf.exception.code, "FILE_NOT_FOUND")
            sub = root / "sub"
            sub.mkdir()
            dfd_sub, leaf_sub = olfs.open_parent_dir_hardened(sub, root=root)
            with mock.patch("oracle_lock_fs.open_parent_dir_hardened", return_value=(dfd_sub, leaf_sub)), mock.patch(
                "oracle_lock_fs.os.open", side_effect=AssertionError("os.open must not run on non-regular leaf")
            ):
                with self.assertRaises(olfs.OracleLockFSError) as cm_nr:
                    olfs.open_regular_file_hardened(sub, root=root)
                self.assertEqual(cm_nr.exception.code, "NOT_REGULAR_FILE")
            sym_in = root / "sym_in"
            os.symlink(f_ok, sym_in)
            with self.assertRaises(olfs.OracleLockFSError) as cm_sl:
                olfs.open_regular_file_hardened(sym_in, root=root)
            self.assertEqual(cm_sl.exception.code, "SYMLINK_FORBIDDEN")
            hl = root / "hl.txt"
            os.link(f_ok, hl)
            dfd_hl0, leaf_hl0 = olfs.open_parent_dir_hardened(hl, root=root)
            with mock.patch("oracle_lock_fs.open_parent_dir_hardened", return_value=(dfd_hl0, leaf_hl0)), mock.patch(
                "oracle_lock_fs.os.open", side_effect=AssertionError("os.open must not run on hardlink leaf")
            ):
                with self.assertRaises(olfs.OracleLockFSError) as cm_hl:
                    olfs.open_regular_file_hardened(hl, root=root, reject_hardlinks=True)
                self.assertEqual(cm_hl.exception.code, "HARDLINK_FORBIDDEN")

            # Mocked OSError / TOCTOU branches in open_regular_file_hardened (isolate leaf calls after parent walk)
            orig_lstat = os.lstat
            orig_open = os.open
            orig_fstat = os.fstat

            def _leaf_lstat_err(p: object, *, dir_fd: int | None = None) -> os.stat_result:
                if dir_fd is not None and p == f_ok.name:
                    raise OSError(errno.EACCES, "denied")
                return orig_lstat(p, dir_fd=dir_fd)  # type: ignore[arg-type]

            with mock.patch("oracle_lock_fs.os.lstat", side_effect=_leaf_lstat_err):
                with self.assertRaises(olfs.OracleLockFSError) as cm:
                    olfs.open_regular_file_hardened(f_ok, root=root)
                self.assertEqual(cm.exception.code, "FILE_READ_ERROR")

            for err_no, exp_code in (
                (errno.ELOOP, "SYMLINK_FORBIDDEN"),
                (errno.ENOENT, "FILE_NOT_FOUND"),
                (errno.EACCES, "FILE_READ_ERROR"),
            ):
                def _leaf_open_err(p: object, flags: int, mode: int = 0o777, *, dir_fd: int | None = None, _e: int = err_no) -> int:
                    if dir_fd is not None and p == f_ok.name:
                        raise OSError(_e, "err")
                    return orig_open(p, flags, mode, dir_fd=dir_fd)  # type: ignore[arg-type]

                with mock.patch("oracle_lock_fs.os.open", side_effect=_leaf_open_err):
                    with self.assertRaises(olfs.OracleLockFSError) as cm:
                        olfs.open_regular_file_hardened(f_ok, root=root)
                    self.assertEqual(cm.exception.code, exp_code)

            def _leaf_fstat_wrap(fn_ret: object) -> None:
                dfd_real, leaf_real = olfs.open_parent_dir_hardened(f_ok, root=root)
                with mock.patch("oracle_lock_fs.open_parent_dir_hardened", return_value=(dfd_real, leaf_real)):
                    if isinstance(fn_ret, BaseException):
                        with mock.patch("oracle_lock_fs.os.fstat", side_effect=fn_ret):
                            olfs.open_regular_file_hardened(f_ok, root=root)
                    else:
                        with mock.patch("oracle_lock_fs.os.fstat", return_value=fn_ret):
                            olfs.open_regular_file_hardened(f_ok, root=root)

            with self.assertRaises(olfs.OracleLockFSError) as cm:
                _leaf_fstat_wrap(OSError(errno.EIO, "io"))
            self.assertEqual(cm.exception.code, "FILE_READ_ERROR")
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                _leaf_fstat_wrap(_FakeStat(stat.S_IFDIR | 0o755))
            self.assertEqual(cm.exception.code, "NOT_REGULAR_FILE")
            with self.assertRaises(olfs.OracleLockFSError) as cm:
                _leaf_fstat_wrap(_FakeStat(stat.S_IFREG | 0o644, ino=-1))
            self.assertEqual(cm.exception.code, "SYMLINK_FORBIDDEN")

            real_st = os.lstat(f_ok)
            dfd_hl, leaf_hl = olfs.open_parent_dir_hardened(f_ok, root=root)
            with mock.patch("oracle_lock_fs.open_parent_dir_hardened", return_value=(dfd_hl, leaf_hl)), mock.patch(
                "oracle_lock_fs.os.lstat",
                return_value=_FakeStat(real_st.st_mode, dev=real_st.st_dev, ino=real_st.st_ino, nlink=1),
            ), mock.patch(
                "oracle_lock_fs.os.fstat",
                return_value=_FakeStat(real_st.st_mode, dev=real_st.st_dev, ino=real_st.st_ino, nlink=2),
            ):
                with self.assertRaises(olfs.OracleLockFSError) as cm:
                    olfs.open_regular_file_hardened(f_ok, root=root, reject_hardlinks=True)
                self.assertEqual(cm.exception.code, "HARDLINK_FORBIDDEN")

            # read_regular_bytes_hardened: os.read OSError, post-read fstat OSError & drift
            with mock.patch("oracle_lock_fs.os.read", side_effect=OSError(errno.EIO, "io")):
                with self.assertRaises(olfs.OracleLockFSError) as cm:
                    olfs.read_regular_bytes_hardened(f_ok, root=root)
                self.assertEqual(cm.exception.code, "FILE_READ_ERROR")

            fd_r1, st_r1 = olfs.open_regular_file_hardened(f_ok, root=root)
            with mock.patch("oracle_lock_fs.open_regular_file_hardened", return_value=(fd_r1, st_r1)), mock.patch(
                "oracle_lock_fs.os.fstat", side_effect=OSError(errno.EIO, "post_err")
            ):
                with self.assertRaises(olfs.OracleLockFSError) as cm:
                    olfs.read_regular_bytes_hardened(f_ok, root=root)
                self.assertEqual(cm.exception.code, "FILE_READ_ERROR")

            fd_r2, st_r2 = olfs.open_regular_file_hardened(f_ok, root=root)
            with mock.patch("oracle_lock_fs.open_regular_file_hardened", return_value=(fd_r2, st_r2)), mock.patch(
                "oracle_lock_fs.os.fstat", return_value=_FakeStat(stat.S_IFREG | 0o644, dev=999, ino=999)
            ):
                with self.assertRaises(olfs.OracleLockFSError) as cm:
                    olfs.read_regular_bytes_hardened(f_ok, root=root)
                self.assertEqual(cm.exception.code, "FILE_IDENTITY_DRIFT")

            # read_regular_utf8_hardened: CRLF and invalid UTF-8
            f_cr = root / "cr.txt"
            olfs.atomic_write_bytes_hardened(f_cr, b"a\r\nb", root=root)
            with self.assertRaises(olfs.OracleLockFSError) as cm_cr:
                olfs.read_regular_utf8_hardened(f_cr, root=root)
            self.assertEqual(cm_cr.exception.code, "CRLF_FORBIDDEN")
            f_bin = root / "bad.bin"
            olfs.atomic_write_bytes_hardened(f_bin, b"\xff\xfe", root=root)
            with self.assertRaises(olfs.OracleLockFSError) as cm_u:
                olfs.read_regular_utf8_hardened(f_bin, root=root)
            self.assertEqual(cm_u.exception.code, "INVALID_UTF8")

            # atomic_write_bytes_hardened & atomic_write_utf8_hardened guards
            with self.assertRaises(olfs.OracleLockFSError) as cm_pb:
                olfs.atomic_write_bytes_hardened(f_ok, "str", root=root)  # type: ignore[arg-type]
            self.assertEqual(cm_pb.exception.code, "INVALID_PAYLOAD_BYTES")
            with self.assertRaises(olfs.OracleLockFSError) as cm_ts:
                olfs.atomic_write_bytes_hardened(sym_in, b"x", root=root)
            self.assertEqual(cm_ts.exception.code, "SYMLINK_FORBIDDEN")
            with self.assertRaises(olfs.OracleLockFSError) as cm_td:
                olfs.atomic_write_bytes_hardened(sub, b"x", root=root)
            self.assertEqual(cm_td.exception.code, "NOT_REGULAR_FILE")
            with self.assertRaises(olfs.OracleLockFSError) as cm_thl:
                olfs.atomic_write_bytes_hardened(hl, b"x", root=root, reject_hardlinks=True)
            self.assertEqual(cm_thl.exception.code, "HARDLINK_FORBIDDEN")

            for patch_target, patch_kw, exp_code in (
                ("oracle_lock_fs.os.lstat", {"side_effect": OSError(errno.EACCES, "denied")}, "FILE_WRITE_ERROR"),
                ("oracle_lock_fs.os.open", {"side_effect": OSError(errno.EACCES, "denied")}, "FILE_WRITE_ERROR"),
                ("oracle_lock_fs.os.fstat", {"side_effect": OSError(errno.EIO, "io")}, "FILE_WRITE_ERROR"),
                ("oracle_lock_fs.os.fstat", {"return_value": _FakeStat(stat.S_IFREG | 0o644, nlink=2)}, "TEMP_IDENTITY_ERROR"),
                ("oracle_lock_fs.os.write", {"return_value": 0}, "SHORT_WRITE"),
                ("oracle_lock_fs.os.replace", {"side_effect": OSError(errno.EXDEV, "xdev")}, "FILE_WRITE_ERROR"),
            ):
                dfd_w, leaf_w = olfs.open_parent_dir_hardened(root / "w.bin", root=root)
                with mock.patch("oracle_lock_fs.open_parent_dir_hardened", return_value=(dfd_w, leaf_w)), mock.patch(
                    patch_target, **patch_kw
                ):
                    with self.assertRaises(olfs.OracleLockFSError) as cm:
                        olfs.atomic_write_bytes_hardened(root / "w.bin", b"x", root=root)
                    self.assertEqual(cm.exception.code, exp_code)

            # atomic_write_utf8_hardened: non-str, CRLF, lone surrogate
            with self.assertRaises(olfs.OracleLockFSError) as cm_wt:
                olfs.atomic_write_utf8_hardened(root / "w.txt", b"x", root=root)  # type: ignore[arg-type]
            self.assertEqual(cm_wt.exception.code, "INVALID_TEXT_TYPE")
            with self.assertRaises(olfs.OracleLockFSError) as cm_wc:
                olfs.atomic_write_utf8_hardened(root / "w.txt", "a\r\nb", root=root)
            self.assertEqual(cm_wc.exception.code, "CRLF_FORBIDDEN")
            with self.assertRaises(olfs.OracleLockFSError) as cm_ws:
                olfs.atomic_write_utf8_hardened(root / "w.txt", "\ud800", root=root)
            self.assertEqual(cm_ws.exception.code, "INVALID_UNICODE_TEXT")


def run_deterministic_summary() -> dict[str, object]:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestOracleLockFS)
    result = unittest.TestResult()
    suite.run(result)
    payload = {
        "schema": "oracle_lock_fs_test_summary.v1",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "ok": result.wasSuccessful(),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    payload["summary_sha256"] = digest
    return payload


if __name__ == "__main__":
    if "--json" in sys.argv:
        summary = run_deterministic_summary()
        print(json.dumps(summary, sort_keys=True, indent=2))
        sys.exit(0 if summary["ok"] else 1)
    unittest.main(verbosity=1)
