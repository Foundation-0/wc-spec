#!/usr/bin/env python3
"""Meta Model API (api.meta.ai/v1) thread-safe client for sam-3.1 & Muse VLMs
plus deterministic pure-NumPy PNG/font/geometry Canvas renderer.

Security & hygiene invariants:
- Reads $HOME/Documents/aletheia/setup/chabi/meta.txt strictly in-memory via O_NOFOLLOW + utf-8-sig.
- NEVER prints, logs, returns, or writes API keys, auth headers, prefixes, or key lengths.
- Enforces hard USD budget circuit-breaker ($35.00 default) fail-closed before and after every call.
- Logs HTTP 429/5xx transient retries separately from model outputs; ZERO output resampling.
- Replays deterministically from SHA-256-bound sharded JSON receipts (<1.5 MiB/file) offline.
- Zero bare assert statements; zero external font/Pillow dependencies.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import secrets
import stat
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
VENDOR_DIR = STUDY_DIR / "vendor"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from meta_sam_parser import CompletedOutcome, decode_mask_to_raster, image_segmentation_format  # noqa: E402

META_RESPONSES_URL = "https://api.meta.ai/v1/responses"
HARD_CAP_USD = 35.0

# Documented Meta Model API list pricing (USD)
PRICING_USD: dict[str, dict[str, float]] = {
    "sam-3.1": {"per_image": 0.0025},
    "muse-ember-1.0": {"input_per_m": 0.10, "output_per_m": 0.50},
    "muse-spark-1.3": {"input_per_m": 1.25, "output_per_m": 4.25},
    "muse-wonder-1.0": {"input_per_m": 4.00, "output_per_m": 20.00},
    "muse-image-1.0": {"per_image": 0.01},
}

ESTIMATED_MAX_CALL_USD: dict[str, float] = {
    "sam-3.1": 0.0025,
    "muse-ember-1.0": 0.0020,
    "muse-spark-1.3": 0.0120,
    "muse-wonder-1.0": 0.0500,
    "muse-image-1.0": 0.0100,
}

# Non-sensitive response headers captured for live provenance audit (strictly excludes auth/cookie/token)
SAFE_RESPONSE_HEADERS: tuple[str, ...] = (
    "x-request-id",
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-route",
    "date",
)


class BudgetCapExceededError(RuntimeError):
    """Raised fail-closed when a live API request would exceed the hard USD cap."""


class OfflineCacheMissError(RuntimeError):
    """Raised fail-closed when offline replay cannot find a SHA-256-matching cached receipt."""


class SafeIOError(RuntimeError):
    """Raised fail-closed on unsafe paths, symlinks, non-regular files, or malformed JSON."""


def require(cond: bool, code: str, message: str) -> None:
    if type(cond) is not bool or not cond:
        raise ValueError(f"{code}: {message}")


def require_exact_int(value: Any, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"ERR_TYPE_{name}: expected exact int, got {type(value).__name__}")
    return value


def require_finite_float(value: Any, name: str) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise TypeError(f"ERR_TYPE_{name}: expected number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"ERR_NONFINITE_{name}: non-finite numeric value")
    return fval


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise SafeIOError(f"ERR_DUP_JSON_KEY: duplicate JSON key {k!r}")
        out[k] = v
    return out


def _parse_float_finite(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise SafeIOError(f"ERR_JSON_FLOAT_OVERFLOW: non-finite float {token!r}")
    if val == 0.0 and any(ch in "123456789" for ch in token.split("e", 1)[0].split("E", 1)[0]):
        raise SafeIOError(f"ERR_JSON_FLOAT_UNDERFLOW: subnormal/underflow float {token!r}")
    return val


def _reject_json_const(token: str) -> Any:
    raise SafeIOError(f"ERR_JSON_CONST: disallowed JSON constant {token!r}")


def parse_json_strict_text(text: str) -> Any:
    if "\r" in text:
        raise SafeIOError("ERR_CRLF: JSON text contains CR byte")
    return json.loads(
        text,
        object_pairs_hook=_no_duplicate_keys_hook,
        parse_float=_parse_float_finite,
        parse_constant=_reject_json_const,
    )


def _open_dir_nofollow(dir_path: Path) -> int:
    """Open directory strictly walking every ancestor component via O_DIRECTORY | O_NOFOLLOW."""
    if dir_path.is_absolute():
        parts = dir_path.parts[1:]
        cur_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    else:
        parts = dir_path.parts
        cur_fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        st_root = os.fstat(cur_fd)
        if not stat.S_ISDIR(st_root.st_mode):
            raise SafeIOError(f"ERR_NOT_DIR: root of {dir_path.name} is not a directory")
        for part in parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise SafeIOError("ERR_PARENT_TRAVERSAL: '..' segment disallowed in safe I/O")
            nxt_fd = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=cur_fd,
            )
            os.close(cur_fd)
            cur_fd = nxt_fd
            st_dir = os.fstat(cur_fd)
            if not stat.S_ISDIR(st_dir.st_mode):
                raise SafeIOError(f"ERR_NOT_DIR: component {part!r} is not a directory")
        return cur_fd
    except OSError as exc:
        os.close(cur_fd)
        raise SafeIOError(f"ERR_DIR_WALK_FAILED: cannot safely traverse {dir_path.name}: {exc.strerror}") from exc
    except Exception:
        os.close(cur_fd)
        raise


def _ensure_dirs_nofollow(dir_path: Path) -> int:
    """Create missing parent directories without following symlinks and return pinned dir_fd."""
    if dir_path.is_absolute():
        parts = dir_path.parts[1:]
        cur_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    else:
        parts = dir_path.parts
        cur_fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for part in parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise SafeIOError("ERR_PARENT_TRAVERSAL: '..' segment disallowed in safe I/O")
            try:
                os.mkdir(part, 0o755, dir_fd=cur_fd)
            except FileExistsError:
                pass
            nxt_fd = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=cur_fd,
            )
            os.close(cur_fd)
            cur_fd = nxt_fd
            st_dir = os.fstat(cur_fd)
            if not stat.S_ISDIR(st_dir.st_mode):
                raise SafeIOError(f"ERR_NOT_DIR: component {part!r} is not a directory")
        return cur_fd
    except OSError as exc:
        os.close(cur_fd)
        raise SafeIOError(f"ERR_DIR_CREATE_FAILED: cannot safely create {dir_path.name}: {exc.strerror}") from exc
    except Exception:
        os.close(cur_fd)
        raise


def read_regular_file_bytes(path: Path, max_bytes: int = 64 * 1024 * 1024) -> bytes:
    leaf = path.name
    if not leaf or leaf in (".", ".."):
        raise SafeIOError(f"ERR_INVALID_LEAF: invalid file name {leaf!r}")
    dir_fd = _open_dir_nofollow(path.parent)
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        try:
            fd = os.open(leaf, flags, dir_fd=dir_fd)
        except OSError as exc:
            raise SafeIOError(f"ERR_OPEN_FAILED: cannot open {leaf}: {exc.strerror}") from exc
    finally:
        os.close(dir_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SafeIOError(f"ERR_NOT_REGULAR: {leaf} is not a regular file")
        if st.st_size > max_bytes:
            raise SafeIOError(f"ERR_TOO_LARGE: {leaf} exceeds {max_bytes} bytes")
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                raise SafeIOError(f"ERR_TOO_LARGE: {leaf} grew past {max_bytes} bytes")
            chunks.append(buf)
        st_post = os.fstat(fd)
        if not stat.S_ISREG(st_post.st_mode) or st_post.st_ino != st.st_ino or st_post.st_dev != st.st_dev:
            raise SafeIOError(f"ERR_NOT_REGULAR_POST: {leaf} changed identity")
        return b"".join(chunks)
    finally:
        os.close(fd)


def write_lf_file_atomic(path: Path, data: bytes) -> None:
    leaf = path.name
    if not leaf or leaf in (".", ".."):
        raise SafeIOError(f"ERR_INVALID_LEAF: invalid file name {leaf!r}")
    dir_fd = _ensure_dirs_nofollow(path.parent)
    tmp_name = f".{leaf}.tmp.{os.getpid()}.{secrets.token_hex(12)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW
    fd = -1
    created_tmp = False
    try:
        try:
            fd = os.open(tmp_name, flags, 0o644, dir_fd=dir_fd)
            created_tmp = True
        except OSError as exc:
            raise SafeIOError(f"ERR_TMP_CREATE_FAILED: cannot create temp file for {leaf}: {exc.strerror}") from exc
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SafeIOError(f"ERR_TMP_NOT_REGULAR: temp file for {leaf} is not regular")
        view = memoryview(data)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise SafeIOError("ERR_SHORT_WRITE: zero bytes written")
            written += n
        os.close(fd)
        fd = -1
        os.replace(tmp_name, leaf, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        created_tmp = False
    except Exception:
        if fd >= 0:
            os.close(fd)
        if created_tmp:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        raise
    finally:
        os.close(dir_fd)


def load_json_strict(path: Path) -> Any:
    raw = read_regular_file_bytes(path)
    if b"\r" in raw:
        raise SafeIOError(f"ERR_CRLF: {path.name} contains CR bytes")
    return parse_json_strict_text(raw.decode("utf-8"))


def save_json_pretty_lf(path: Path, obj: Any) -> None:
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    write_lf_file_atomic(path, text.encode("utf-8"))


def load_meta_api_key_in_memory() -> str:
    cred_path = Path.home() / "Documents" / "aletheia" / "setup" / "chabi" / "meta.txt"
    raw = read_regular_file_bytes(cred_path, max_bytes=4096)
    text = raw.decode("utf-8-sig").strip()
    for line in text.splitlines():
        candidate = line.strip()
        if not candidate or candidate.startswith("#"):
            continue
        if "=" in candidate and not candidate.startswith("LLM|"):
            candidate = candidate.split("=", 1)[1].strip().strip('"').strip("'")
        if candidate:
            return candidate
    raise SafeIOError("ERR_EMPTY_CREDENTIAL: credential file contained no usable token")


def compute_usage_cost_usd(model: str, usage: dict[str, Any]) -> float:
    if model not in PRICING_USD:
        raise ValueError(f"ERR_UNKNOWN_MODEL_PRICE: unsupported model {model!r}")
    rates = PRICING_USD[model]
    if "per_image" in rates:
        n_imgs = usage.get("images_processed", 1)
        require_exact_int(n_imgs, "images_processed")
        if n_imgs < 0:
            raise ValueError("ERR_NEG_IMAGES: images_processed < 0")
        return round(float(n_imgs) * rates["per_image"], 8)
    in_tok = usage.get("input_tokens", 0)
    out_tok = usage.get("output_tokens", 0)
    require_exact_int(in_tok, "input_tokens")
    require_exact_int(out_tok, "output_tokens")
    if in_tok < 0 or out_tok < 0:
        raise ValueError("ERR_NEG_TOKENS: negative token count")
    cost = (float(in_tok) / 1_000_000.0) * rates["input_per_m"] + (
        float(out_tok) / 1_000_000.0
    ) * rates["output_per_m"]
    return round(cost, 8)


@dataclass(frozen=True)
class DecodedMaskRegion:
    object_id: str
    left: int
    top: int
    right: int
    bottom: int
    mask_width: int
    mask_height: int
    pixel_area: int
    box_area: int
    raster_flat: bytes  # row-major 0/1 bytes of length mask_height * mask_width

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "left": self.left,
            "top": self.top,
            "right": self.right,
            "bottom": self.bottom,
            "mask_width": self.mask_width,
            "mask_height": self.mask_height,
            "pixel_area": self.pixel_area,
            "box_area": self.box_area,
            "raster_sha256": sha256_bytes(self.raster_flat),
        }

    def full_frame_mask(self, frame_w: int, frame_h: int) -> np.ndarray:
        canvas = np.zeros((frame_h, frame_w), dtype=np.uint8)
        if self.mask_width <= 0 or self.mask_height <= 0:
            return canvas
        local = np.frombuffer(self.raster_flat, dtype=np.uint8).reshape(
            (self.mask_height, self.mask_width)
        )
        x0 = max(0, self.left)
        y0 = max(0, self.top)
        x1 = min(frame_w, self.left + self.mask_width)
        y1 = min(frame_h, self.top + self.mask_height)
        if x1 > x0 and y1 > y0:
            sx0 = x0 - self.left
            sy0 = y0 - self.top
            sx1 = sx0 + (x1 - x0)
            sy1 = sy0 + (y1 - y0)
            canvas[y0:y1, x0:x1] = (local[sy0:sy1, sx0:sx1] > 0).astype(np.uint8)
        return canvas


def decode_sam31_output(raw_output_text: str) -> list[DecodedMaskRegion]:
    """Decode raw sam-3.1 token stream into pixel-exact binary masks using meta_sam_parser."""
    if not raw_output_text or not raw_output_text.strip():
        return []
    parser = image_segmentation_format().create_parser()
    list(parser.push(raw_output_text))
    finished = parser.finish(CompletedOutcome())
    boxes_by_id: dict[str, tuple[int, int, int, int]] = {}
    regions: list[DecodedMaskRegion] = []
    for rec in finished.result.records:
        if rec.kind == "box":
            boxes_by_id[str(rec.object_id)] = (
                int(round(rec.left)),
                int(round(rec.top)),
                int(round(rec.right)),
                int(round(rec.bottom)),
            )
        elif rec.kind == "mask":
            oid = str(rec.object_id)
            if rec.bounds is not None:
                left = int(round(rec.bounds.left))
                top = int(round(rec.bounds.top))
                right = int(round(rec.bounds.right))
                bottom = int(round(rec.bounds.bottom))
            elif oid in boxes_by_id:
                left, top, right, bottom = boxes_by_id[oid]
            else:
                left, top, right, bottom = 0, 0, rec.mask.width, rec.mask.height
            raster_list = decode_mask_to_raster(rec.mask)
            raster_bytes = bytes(1 if v > 0 else 0 for v in raster_list)
            pixel_area = sum(raster_bytes)
            box_area = max(0, right - left) * max(0, bottom - top)
            regions.append(
                DecodedMaskRegion(
                    object_id=oid,
                    left=left,
                    top=top,
                    right=right,
                    bottom=bottom,
                    mask_width=rec.mask.width,
                    mask_height=rec.mask.height,
                    pixel_area=pixel_area,
                    box_area=box_area,
                    raster_flat=raster_bytes,
                )
            )
    return regions


def pack_decoded_regions(regions: list[DecodedMaskRegion]) -> list[dict[str, Any]]:
    packed: list[dict[str, Any]] = []
    for r in regions:
        d = r.to_summary_dict()
        d["raster_zlib_b64"] = base64.b64encode(zlib.compress(r.raster_flat, level=6)).decode("ascii")
        packed.append(d)
    return packed


def decode_sam31_entry(entry: dict[str, Any], *, force_raw_codec: bool = False) -> list[DecodedMaskRegion]:
    raw_text = str(entry.get("raw_output_text", ""))
    packed = entry.get("regions_packed")
    if (not force_raw_codec) and isinstance(packed, list):
        raw_sha = entry.get("raw_output_text_sha256")
        if raw_sha is not None and raw_sha != sha256_bytes(raw_text.encode("utf-8")):
            raise SafeIOError("ERR_PACKED_RAW_SHA_MISMATCH: raw_output_text digest mismatch")
        out: list[DecodedMaskRegion] = []
        for item in packed:
            raster = zlib.decompress(base64.b64decode(str(item["raster_zlib_b64"])))
            if sha256_bytes(raster) != str(item["raster_sha256"]):
                raise SafeIOError("ERR_PACKED_RASTER_SHA_MISMATCH: raster digest mismatch")
            mw = int(item["mask_width"])
            mh = int(item["mask_height"])
            if len(raster) != mw * mh:
                raise SafeIOError("ERR_PACKED_RASTER_LEN: raster length mismatch")
            out.append(
                DecodedMaskRegion(
                    object_id=str(item["object_id"]),
                    left=int(item["left"]),
                    top=int(item["top"]),
                    right=int(item["right"]),
                    bottom=int(item["bottom"]),
                    mask_width=mw,
                    mask_height=mh,
                    pixel_area=int(item["pixel_area"]),
                    box_area=int(item["box_area"]),
                    raster_flat=raster,
                )
            )
        return out
    return decode_sam31_output(raw_text)


def extract_response_output_text(response_json: dict[str, Any]) -> tuple[str, str]:
    texts: list[str] = []
    reasonings: list[str] = []
    for item in response_json.get("output", []):
        itype = item.get("type")
        if itype == "message":
            for part in item.get("content", []):
                if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                    texts.append(part["text"])
        elif itype == "reasoning":
            for part in item.get("summary", []):
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    reasonings.append(part["text"])
                elif isinstance(part, str):
                    reasonings.append(part)
    return "\n".join(texts).strip(), "\n".join(reasonings).strip()


def load_receipt_entries_sharded(receipt_path: Path) -> dict[str, Any]:
    stem = receipt_path.stem
    shards = sorted(
        receipt_path.parent.glob(f"{stem}_part*.json"),
        key=lambda p: int(p.stem.split("_part")[-1]),
    )
    if shards:
        merged: dict[str, Any] = {}
        for sp in shards:
            part = load_json_strict(sp)
            if not isinstance(part, dict) or not isinstance(part.get("entries"), dict):
                raise SafeIOError(f"ERR_RECEIPT_SHARD: invalid shard {sp.name}")
            for k, v in part["entries"].items():
                if k in merged:
                    raise SafeIOError(f"ERR_RECEIPT_DUP_KEY: duplicate shard key {k!r}")
                merged[k] = v
        return merged
    if receipt_path.exists():
        data = load_json_strict(receipt_path)
        if not isinstance(data, dict) or not isinstance(data.get("entries"), dict):
            raise SafeIOError(f"ERR_RECEIPT_SCHEMA: invalid receipt cache {receipt_path.name}")
        return dict(data["entries"])
    return {}


class MetaReceiptStore:
    """Thread-safe live + offline SHA-256-verified receipt cache with fail-closed USD circuit-breaker."""

    SHARD_MAX_BYTES = 1_350_000

    def __init__(
        self,
        receipt_path: Path,
        *,
        live: bool = False,
        max_budget_usd: float = HARD_CAP_USD,
        prior_spent_usd: float = 0.0,
        flush_every: int = 20,
    ) -> None:
        self.receipt_path = receipt_path
        self.live = bool(live)
        self.max_budget_usd = require_finite_float(max_budget_usd, "max_budget_usd")
        require(0.0 < self.max_budget_usd <= HARD_CAP_USD, "ERR_BUDGET_CAP_RANGE", "cap must be in (0, 35.0]")
        self.spent_usd = require_finite_float(prior_spent_usd, "prior_spent_usd")
        require(self.spent_usd >= 0.0, "ERR_PRIOR_SPEND_NEG", "prior_spent_usd < 0")
        self.flush_every = max(1, require_exact_int(flush_every, "flush_every"))
        self._lock = threading.Lock()
        self._api_key: str | None = None
        self._pending_writes = 0
        self._reserved_usd = 0.0
        loaded_entries = load_receipt_entries_sharded(receipt_path)
        loaded_cost = round(
            sum(require_finite_float(v["cost_usd"], "cost_usd") for v in loaded_entries.values()), 8
        )
        self.spent_usd = round(self.spent_usd + loaded_cost, 8)
        self._data: dict[str, Any] = {
            "schema": "meta_api_receipts.v2",
            "endpoint": META_RESPONSES_URL,
            "entries": loaded_entries,
        }

    def total_cached_cost_usd(self) -> float:
        with self._lock:
            total = 0.0
            for entry in self._data["entries"].values():
                total += require_finite_float(entry["cost_usd"], "cost_usd")
            return round(total, 8)

    def entries(self) -> dict[str, Any]:
        return self._data["entries"]

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        entries_copy = self._data["entries"]
        total_cost = round(sum(require_finite_float(v["cost_usd"], "cost_usd") for v in entries_copy.values()), 8)
        self._data["total_cost_usd"] = total_cost
        self._data["entry_count"] = len(entries_copy)
        self._pending_writes = 0
        compact_all = canonical_json_bytes(self._data)
        stem = self.receipt_path.stem
        old_shards = sorted(self.receipt_path.parent.glob(f"{stem}_part*.json"))
        if len(compact_all) <= self.SHARD_MAX_BYTES:
            for sp in old_shards:
                sp.unlink()
            write_lf_file_atomic(self.receipt_path, compact_all)
            return
        if self.receipt_path.exists():
            self.receipt_path.unlink()
        keys = sorted(entries_copy.keys())
        shards: list[dict[str, Any]] = []
        cur: dict[str, Any] = {}
        cur_bytes = 200
        for k in keys:
            v = entries_copy[k]
            item_bytes = len(canonical_json_bytes({k: v}))
            if cur and (cur_bytes + item_bytes > self.SHARD_MAX_BYTES):
                shards.append(cur)
                cur = {}
                cur_bytes = 200
            cur[k] = v
            cur_bytes += item_bytes
        if cur:
            shards.append(cur)
        new_paths: set[Path] = set()
        for idx, part_entries in enumerate(shards, start=1):
            part_cost = round(sum(float(v["cost_usd"]) for v in part_entries.values()), 8)
            shard_obj = {
                "schema": "meta_api_receipts.v2",
                "endpoint": META_RESPONSES_URL,
                "shard_index": idx,
                "shard_count": len(shards),
                "entry_count": len(part_entries),
                "shard_cost_usd": part_cost,
                "entries": part_entries,
            }
            out_path = self.receipt_path.parent / f"{stem}_part{idx}.json"
            new_paths.add(out_path)
            write_lf_file_atomic(out_path, canonical_json_bytes(shard_obj))
        for sp in old_shards:
            if sp not in new_paths and sp.exists():
                sp.unlink()

    def _get_key_locked(self) -> str:
        if self._api_key is None:
            self._api_key = load_meta_api_key_in_memory()
        return self._api_key

    def _post_responses(
        self, payload: dict[str, Any]
    ) -> tuple[dict[str, Any], float, dict[str, str], int]:
        model = str(payload["model"])
        est = ESTIMATED_MAX_CALL_USD.get(model, 0.05)
        with self._lock:
            if self.spent_usd + self._reserved_usd + est > self.max_budget_usd:
                raise BudgetCapExceededError(
                    f"ERR_BUDGET_CAP: spent={self.spent_usd:.6f} + reserved={self._reserved_usd:.6f} "
                    f"+ est={est:.6f} > cap={self.max_budget_usd:.6f}"
                )
            self._reserved_usd = round(self._reserved_usd + est, 8)
            key = self._get_key_locked()
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        req = urllib.request.Request(
            META_RESPONSES_URL,
            data=body,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        last_err: Exception | None = None
        http_retries = 0
        try:
            for attempt in range(8):
                try:
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        raw = resp.read().decode("utf-8")
                        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                        resp_headers = {
                            hk: str(resp.headers.get(hk, ""))
                            for hk in SAFE_RESPONSE_HEADERS
                            if resp.headers.get(hk) is not None
                        }
                        parsed = json.loads(raw)
                        return parsed, latency_ms, resp_headers, http_retries
                except urllib.error.HTTPError as exc:
                    err_txt = exc.read().decode("utf-8", errors="replace")[:240]
                    if exc.code in (429, 500, 502, 503, 504) and attempt < 7:
                        http_retries += 1
                        ra_hdr = exc.headers.get("Retry-After") if exc.headers else None
                        wait_s = min(25.0, 2.0 * (1.6**attempt))
                        if ra_hdr:
                            try:
                                wait_s = max(wait_s, min(30.0, float(ra_hdr)))
                            except ValueError:
                                pass
                        time.sleep(wait_s)
                        last_err = RuntimeError(f"HTTP {exc.code}: {err_txt}")
                        continue
                    raise RuntimeError(f"ERR_META_HTTP_{exc.code}: {err_txt}") from None
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    if attempt < 7:
                        http_retries += 1
                        time.sleep(min(20.0, 1.5 * (1.6**attempt)))
                        last_err = RuntimeError(f"NetError: {type(exc).__name__}")
                        continue
                    raise RuntimeError(f"ERR_META_URL: {type(exc).__name__}") from None
            raise RuntimeError(f"ERR_META_RETRY_EXHAUSTED: {last_err}")
        finally:
            with self._lock:
                self._reserved_usd = max(0.0, round(self._reserved_usd - est, 8))

    def _record_entry(self, cache_key: str, entry: dict[str, Any], cost_usd: float) -> dict[str, Any]:
        with self._lock:
            self.spent_usd = round(self.spent_usd + cost_usd, 8)
            self._data["entries"][cache_key] = entry
            self._pending_writes += 1
            if self.spent_usd > self.max_budget_usd:
                self._flush_locked()
                raise BudgetCapExceededError(
                    f"ERR_BUDGET_CAP_POST: spent={self.spent_usd:.6f} > cap={self.max_budget_usd:.6f}"
                )
            if self._pending_writes >= self.flush_every:
                self._flush_locked()
            return entry

    def segment_sam31(
        self,
        cache_key: str,
        image_png_bytes: bytes,
        concept_prompt: str,
    ) -> dict[str, Any]:
        img_sha = sha256_bytes(image_png_bytes)
        with self._lock:
            existing = self._data["entries"].get(cache_key)
        if existing is not None:
            if (
                existing.get("model") == "sam-3.1"
                and existing.get("image_sha256") == img_sha
                and existing.get("prompt") == concept_prompt
            ):
                return existing
            if not self.live:
                raise OfflineCacheMissError(
                    f"ERR_CACHE_HASH_MISMATCH: cached entry {cache_key!r} does not match image/prompt"
                )
        if not self.live:
            raise OfflineCacheMissError(
                f"ERR_OFFLINE_CACHE_MISS: missing live sam-3.1 receipt for {cache_key!r}"
            )
        data_url = "data:image/png;base64," + base64.b64encode(image_png_bytes).decode("ascii")
        payload = {
            "model": "sam-3.1",
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": concept_prompt},
                        {"type": "input_image", "image_url": data_url},
                    ],
                }
            ],
        }
        parsed, latency_ms, resp_headers, http_retries = self._post_responses(payload)
        raw_text, _ = extract_response_output_text(parsed)
        usage = parsed.get("usage")
        if not isinstance(usage, dict):
            raise RuntimeError("ERR_MISSING_USAGE: live sam-3.1 response omitted usage object")
        cost_usd = compute_usage_cost_usd("sam-3.1", usage)
        regions = decode_sam31_output(raw_text)
        entry = {
            "cache_key": cache_key,
            "model": "sam-3.1",
            "prompt": concept_prompt,
            "image_sha256": img_sha,
            "response_id": str(parsed.get("id", "")),
            "status": str(parsed.get("status", "")),
            "latency_ms": latency_ms,
            "http_retries": http_retries,
            "response_headers": resp_headers,
            "usage": usage,
            "cost_usd": cost_usd,
            "raw_output_text": raw_text,
            "raw_output_text_sha256": sha256_bytes(raw_text.encode("utf-8")),
            "region_count": len(regions),
            "regions_summary": [r.to_summary_dict() for r in regions],
            "regions_packed": pack_decoded_regions(regions),
        }
        return self._record_entry(cache_key, entry, cost_usd)

    def query_vlm(
        self,
        cache_key: str,
        model: str,
        image_png_bytes: bytes,
        prompt_text: str,
        *,
        reasoning_effort: str = "minimal",
        max_output_tokens: int = 384,
    ) -> dict[str, Any]:
        img_sha = sha256_bytes(image_png_bytes)
        prompt_sha = sha256_bytes(prompt_text.encode("utf-8"))
        with self._lock:
            existing = self._data["entries"].get(cache_key)
        if existing is not None:
            if (
                existing.get("model") == model
                and existing.get("image_sha256") == img_sha
                and existing.get("prompt_sha256") == prompt_sha
            ):
                return existing
            if not self.live:
                raise OfflineCacheMissError(
                    f"ERR_CACHE_HASH_MISMATCH: cached VLM entry {cache_key!r} mismatch"
                )
        if not self.live:
            raise OfflineCacheMissError(
                f"ERR_OFFLINE_CACHE_MISS: missing live VLM receipt for {cache_key!r}"
            )
        data_url = "data:image/png;base64," + base64.b64encode(image_png_bytes).decode("ascii")
        payload = {
            "model": model,
            "reasoning": {"effort": reasoning_effort},
            "max_output_tokens": max_output_tokens,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt_text},
                        {"type": "input_image", "image_url": data_url},
                    ],
                }
            ],
        }
        parsed, latency_ms, resp_headers, http_retries = self._post_responses(payload)
        text_out, reasoning_out = extract_response_output_text(parsed)
        usage = parsed.get("usage")
        if not isinstance(usage, dict):
            raise RuntimeError(f"ERR_MISSING_USAGE: live {model} response omitted usage object")
        cost_usd = compute_usage_cost_usd(model, usage)
        entry = {
            "cache_key": cache_key,
            "model": model,
            "prompt_sha256": prompt_sha,
            "image_sha256": img_sha,
            "response_id": str(parsed.get("id", "")),
            "status": str(parsed.get("status", "")),
            "reasoning_effort": reasoning_effort,
            "latency_ms": latency_ms,
            "http_retries": http_retries,
            "response_headers": resp_headers,
            "usage": usage,
            "cost_usd": cost_usd,
            "output_text": text_out,
            "reasoning_summary": reasoning_out,
        }
        return self._record_entry(cache_key, entry, cost_usd)


# ---------------------------------------------------------------------------
# Pure-Python + NumPy Deterministic PNG Codec & Crisp 5x7 Bitmap Font Renderer
# ---------------------------------------------------------------------------

FONT_5X7: dict[str, tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    '"': ("01010", "01010", "00000", "00000", "00000", "00000", "00000"),
    "#": ("01010", "11111", "01010", "01010", "11111", "01010", "00000"),
    "$": ("00100", "01111", "10100", "01110", "00101", "11110", "00100"),
    "%": ("11001", "11010", "00100", "01000", "10110", "00110", "00000"),
    "&": ("01100", "10010", "10100", "01000", "10101", "10010", "01101"),
    "'": ("00100", "00100", "00000", "00000", "00000", "00000", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "*": ("00000", "00100", "10101", "01110", "10101", "00100", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    ",": ("00000", "00000", "00000", "00000", "00100", "00100", "01000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "/": ("00001", "00010", "00100", "00100", "01000", "10000", "00000"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    ";": ("00000", "00100", "00100", "00000", "00100", "00100", "01000"),
    "<": ("00010", "00100", "01000", "10000", "01000", "00100", "00010"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    ">": ("01000", "00100", "00010", "00001", "00010", "00100", "01000"),
    "?": ("01110", "10001", "00001", "00010", "00100", "00000", "00100"),
    "@": ("01110", "10001", "10111", "10101", "10110", "10000", "01110"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "00010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "[": ("01110", "01000", "01000", "01000", "01000", "01000", "01110"),
    "]": ("01110", "00010", "00010", "00010", "00010", "00010", "01110"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "{": ("00110", "00100", "00100", "01000", "00100", "00100", "00110"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    "}": ("01100", "00100", "00100", "00010", "00100", "00100", "01100"),
}

_GLYPH_MASKS: dict[str, np.ndarray] = {
    ch: np.array([[1 if c == "1" else 0 for c in row] for row in rows], dtype=np.uint8)
    for ch, rows in FONT_5X7.items()
}


def encode_png_rgb(rgb: np.ndarray) -> bytes:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("ERR_PNG_SHAPE: expected HxWx3 uint8 array")
    h, w, _ = rgb.shape

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    filter_col = np.zeros((h, 1), dtype=np.uint8)
    scanlines = np.concatenate([filter_col, rgb.reshape(h, w * 3)], axis=1)
    compressed = zlib.compress(scanlines.tobytes(), level=6)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")


def decode_png_rgb(png_bytes: bytes) -> np.ndarray:
    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("ERR_PNG_MAGIC: invalid PNG header")
    pos = 8
    w = h = 0
    idat_parts: list[bytes] = []
    while pos < len(png_bytes):
        length, tag = struct.unpack(">I4s", png_bytes[pos : pos + 8])
        pos += 8
        data = png_bytes[pos : pos + length]
        crc_got = struct.unpack(">I", png_bytes[pos + length : pos + length + 4])[0]
        if (zlib.crc32(tag + data) & 0xFFFFFFFF) != crc_got:
            raise ValueError("ERR_PNG_CRC: corrupted PNG chunk CRC")
        pos += length + 4
        if tag == b"IHDR":
            w, h, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", data)
            if bit_depth != 8 or color_type != 2:
                raise ValueError("ERR_PNG_FORMAT: expected 8-bit RGB PNG")
        elif tag == b"IDAT":
            idat_parts.append(data)
        elif tag == b"IEND":
            break
    raw = zlib.decompress(b"".join(idat_parts))
    arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, 1 + w * 3))
    return arr[:, 1:].reshape((h, w, 3)).copy()


class Canvas:
    """Deterministic RGB drawing surface for GUIs and exact geometric/topological diagrams."""

    def __init__(self, width: int, height: int, bg: tuple[int, int, int] = (242, 245, 250)) -> None:
        self.width = require_exact_int(width, "width")
        self.height = require_exact_int(height, "height")
        self.rgb = np.empty((height, width, 3), dtype=np.uint8)
        self.rgb[:, :, 0] = bg[0]
        self.rgb[:, :, 1] = bg[1]
        self.rgb[:, :, 2] = bg[2]

    def fill_rect(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        color: tuple[int, int, int],
        alpha: float = 1.0,
    ) -> None:
        xa = max(0, x0)
        ya = max(0, y0)
        xb = min(self.width, x1)
        yb = min(self.height, y1)
        if xb <= xa or yb <= ya:
            return
        if alpha >= 0.999:
            self.rgb[ya:yb, xa:xb, 0] = color[0]
            self.rgb[ya:yb, xa:xb, 1] = color[1]
            self.rgb[ya:yb, xa:xb, 2] = color[2]
        else:
            a = max(0.0, min(1.0, float(alpha)))
            dst = self.rgb[ya:yb, xa:xb].astype(np.float32)
            src = np.array(color, dtype=np.float32).reshape((1, 1, 3))
            blended = np.clip(dst * (1.0 - a) + src * a, 0.0, 255.0).astype(np.uint8)
            self.rgb[ya:yb, xa:xb] = blended

    def stroke_rect(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        color: tuple[int, int, int],
        thickness: int = 2,
    ) -> None:
        t = max(1, thickness)
        self.fill_rect(x0, y0, x1, y0 + t, color)
        self.fill_rect(x0, y1 - t, x1, y1, color)
        self.fill_rect(x0, y0, x0 + t, y1, color)
        self.fill_rect(x1 - t, y0, x1, y1, color)

    def draw_shadow_box(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        fill: tuple[int, int, int],
        border: tuple[int, int, int],
        header_color: tuple[int, int, int] | None = None,
        header_h: int = 28,
        border_px: int = 2,
        shadow: bool = True,
    ) -> None:
        if shadow:
            self.fill_rect(x0 + 6, y0 + 6, x1 + 6, y1 + 6, (15, 23, 42), alpha=0.25)
        self.fill_rect(x0, y0, x1, y1, fill)
        if header_color is not None and (y1 - y0) > header_h:
            self.fill_rect(x0, y0, x1, y0 + header_h, header_color)
        self.stroke_rect(x0, y0, x1, y1, border, thickness=border_px)

    def draw_text(
        self,
        x: int,
        y: int,
        text: str,
        color: tuple[int, int, int],
        scale: int = 2,
        alpha: float = 1.0,
        max_width: int | None = None,
    ) -> None:
        cx = x
        cy = y
        step_x = 6 * scale
        step_y = 9 * scale
        for ch in text.upper():
            if ch == "\n":
                cx = x
                cy += step_y
                continue
            if max_width is not None and (cx - x) + 5 * scale > max_width:
                cx = x
                cy += step_y
            glyph = _GLYPH_MASKS.get(ch, _GLYPH_MASKS[" "])
            if scale > 1:
                g = np.repeat(np.repeat(glyph, scale, axis=0), scale, axis=1)
            else:
                g = glyph
            gh, gw = g.shape
            xa = max(0, cx)
            ya = max(0, cy)
            xb = min(self.width, cx + gw)
            yb = min(self.height, cy + gh)
            if xb > xa and yb > ya:
                sub = g[ya - cy : yb - cy, xa - cx : xb - cx] > 0
                if alpha >= 0.999:
                    patch = self.rgb[ya:yb, xa:xb]
                    patch[sub] = color
                else:
                    a = max(0.0, min(1.0, float(alpha)))
                    patch = self.rgb[ya:yb, xa:xb].astype(np.float32)
                    src = np.array(color, dtype=np.float32)
                    patch[sub] = patch[sub] * (1.0 - a) + src * a
                    self.rgb[ya:yb, xa:xb] = np.clip(patch, 0.0, 255.0).astype(np.uint8)
            cx += step_x

    def fill_polygon(self, vertices: list[tuple[float, float]], color: tuple[int, int, int]) -> None:
        if len(vertices) < 3:
            return
        xs = np.array([v[0] for v in vertices], dtype=np.float64)
        ys = np.array([v[1] for v in vertices], dtype=np.float64)
        min_x = max(0, int(math.floor(float(xs.min()))))
        max_x = min(self.width - 1, int(math.ceil(float(xs.max()))))
        min_y = max(0, int(math.floor(float(ys.min()))))
        max_y = min(self.height - 1, int(math.ceil(float(ys.max()))))
        if max_x < min_x or max_y < min_y:
            return
        gx, gy = np.meshgrid(
            np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5,
            np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5,
        )
        inside = np.zeros(gx.shape, dtype=bool)
        n = len(vertices)
        j = n - 1
        for i in range(n):
            xi, yi = vertices[i]
            xj, yj = vertices[j]
            cond = ((yi > gy) != (yj > gy)) & (
                gx < (xj - xi) * (gy - yi) / ((yj - yi) + 1e-18) + xi
            )
            inside ^= cond
            j = i
        sub = self.rgb[min_y : max_y + 1, min_x : max_x + 1]
        sub[inside] = color

    def fill_circle(
        self, cx: float, cy: float, radius: float, color: tuple[int, int, int]
    ) -> None:
        if radius <= 0.0:
            return
        min_x = max(0, int(math.floor(cx - radius - 1.0)))
        max_x = min(self.width - 1, int(math.ceil(cx + radius + 1.0)))
        min_y = max(0, int(math.floor(cy - radius - 1.0)))
        max_y = min(self.height - 1, int(math.ceil(cy + radius + 1.0)))
        if max_x < min_x or max_y < min_y:
            return
        gx, gy = np.meshgrid(
            np.arange(min_x, max_x + 1, dtype=np.float64),
            np.arange(min_y, max_y + 1, dtype=np.float64),
        )
        mask = ((gx - cx) ** 2 + (gy - cy) ** 2) <= (radius * radius)
        self.rgb[min_y : max_y + 1, min_x : max_x + 1][mask] = color

    def stroke_circle(
        self,
        cx: float,
        cy: float,
        radius: float,
        color: tuple[int, int, int],
        thickness: float = 3.0,
    ) -> None:
        if radius <= 0.0:
            return
        half = max(0.5, thickness * 0.5)
        r_out = radius + half
        r_in = max(0.0, radius - half)
        min_x = max(0, int(math.floor(cx - r_out - 1.0)))
        max_x = min(self.width - 1, int(math.ceil(cx + r_out + 1.0)))
        min_y = max(0, int(math.floor(cy - r_out - 1.0)))
        max_y = min(self.height - 1, int(math.ceil(cy + r_out + 1.0)))
        if max_x < min_x or max_y < min_y:
            return
        gx, gy = np.meshgrid(
            np.arange(min_x, max_x + 1, dtype=np.float64),
            np.arange(min_y, max_y + 1, dtype=np.float64),
        )
        d2 = (gx - cx) ** 2 + (gy - cy) ** 2
        mask = (d2 <= r_out * r_out) & (d2 >= r_in * r_in)
        self.rgb[min_y : max_y + 1, min_x : max_x + 1][mask] = color

    def draw_segment(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: tuple[int, int, int],
        radius: float = 4.0,
    ) -> None:
        pad = radius + 1.5
        min_x = max(0, int(math.floor(min(x0, x1) - pad)))
        max_x = min(self.width - 1, int(math.ceil(max(x0, x1) + pad)))
        min_y = max(0, int(math.floor(min(y0, y1) - pad)))
        max_y = min(self.height - 1, int(math.ceil(max(y0, y1) + pad)))
        if max_x < min_x or max_y < min_y:
            return
        gx, gy = np.meshgrid(
            np.arange(min_x, max_x + 1, dtype=np.float64),
            np.arange(min_y, max_y + 1, dtype=np.float64),
        )
        vx = x1 - x0
        vy = y1 - y0
        seg_len2 = vx * vx + vy * vy
        if seg_len2 <= 1e-12:
            d2 = (gx - x0) ** 2 + (gy - y0) ** 2
        else:
            t = np.clip(((gx - x0) * vx + (gy - y0) * vy) / seg_len2, 0.0, 1.0)
            px = x0 + t * vx
            py = y0 + t * vy
            d2 = (gx - px) ** 2 + (gy - py) ** 2
        mask = d2 <= (radius * radius)
        self.rgb[min_y : max_y + 1, min_x : max_x + 1][mask] = color

    def to_png_bytes(self) -> bytes:
        return encode_png_rgb(self.rgb)
