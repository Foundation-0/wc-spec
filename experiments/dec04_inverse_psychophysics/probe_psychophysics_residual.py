#!/usr/bin/env python3
"""Bottom-Up Inverse-Psychophysics Empirical Residual Probe (Delta_math).

Strict CPU-only (CUDA_VISIBLE_DEVICES=""), zero GPU touch (K-06),
zero bare asserts, zero warnings under `python3 -W error -I -B`, using Python stdlib
plus `scipy.stats.chi2.logsf` for exact chi-square tail log-p values.

Empirically quantifies structured organism-response residuals
    Delta_math = R_organism - f_textbook
across four verified, open-licensed primary human/receptor psychophysics corpora:
  1. Keller & Vosshall (2016, BMC Neuroscience, CC-BY 4.0 via pyrfume-data MIT):
     480 odorants x 55 human subjects x 20 semantic descriptors (1.43M ratings).
     -> Axiom 1 (Hyperbolic curvature K < 0: Gromov delta & exact homotopy R^3 vs H^3)
     -> Axiom 4 (Bi-Lipschitz structural discontinuities: stereoisomers, cliffs, musks)
  2. Rothkopf (1957, smacof::morse2 GPL-3, 36x36, 598 subjects) &
     Wish (1967, fechner::wish GPL-2.0, 32x32, unmodified p_TV=0.03):
     -> Axiom 2a (Quasimetric asymmetry + exact discrete Helmholtz-Hodge decomposition
        A = A_grad + A_curl, signed 3-cycle holonomy H(i,j,k), and residual symplectic
        curl beyond unconstrained Nonlinear Logistic-Tversky MLE!)
  3. Bujack et al. (2022, PNAS, lanl/color BSD-3-Clause, 91,896 human gray triads):
     -> Axiom 2b (Non-Riemannian metric diminishing returns: nonparametric 41-knot 1D
        Riemannian beta=1 vs concave snowflake sub-additive metric |g(a)-g(b)|^beta)
  4. Snitz et al. (2013, PLOS Comput. Biol., CC-BY 4.0 via pyrfume-data MIT, 360 pairs)
     + Zhang et al. (2008, PNAS, hT1R1/T1R3 EC50) & Yamaguchi (1967):
     -> Axiom 3 (Non-additive olfactory-white centroid collapse vs additive pairwise
        baseline; super-additive rank-1 bilinear umami allosteric clamp)
  5. Parameter-matched 5-seed CPU synthetic benchmark check (`EXP-PSYCHOPHYSICS-NN-TRANSFER`)
     comparing the organism-discovered Quasimetric Hodge-Curl + Snowflake (`beta = 0.55`
     from LANL/Color Module 2b) operator against all 3 baselines on a decoupled
     non-power-law cyclic transport benchmark + symmetric Euclidean control.

Zero-copy quarantine compliance: strictly excludes CC-BY-NC / proprietary datasets
(FlavorDB, BitterDB, Snitz 2019, GoodScents, Leffingwell, Sisson 2024).
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
import os
import random
import stat
import struct
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

from scipy.stats import chi2 as scipy_chi2

os.environ["CUDA_VISIBLE_DEVICES"] = ""

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_JSON = Path(__file__).resolve().parent / "psychophysics_residual_results.json"

SOURCES: dict[str, tuple[str, str, str]] = {
    "keller_molecules.csv": (
        "https://raw.githubusercontent.com/pyrfume/pyrfume-data/main/keller_2016/molecules.csv",
        "CC-BY-4.0 (BMC Neuroscience 2016) via MIT pyrfume-data",
        "5f862b6ea62dd3ee0a15138605ea2567d06a527263284348a5982844f9bec81f",
    ),
    "keller_stimuli.csv": (
        "https://raw.githubusercontent.com/pyrfume/pyrfume-data/main/keller_2016/stimuli.csv",
        "CC-BY-4.0 (BMC Neuroscience 2016) via MIT pyrfume-data",
        "49c1a6bfb8c1665a31e13f515add95a95291f29416be1bb0b54d3317efb6665b",
    ),
    "keller_behavior.csv": (
        "https://raw.githubusercontent.com/pyrfume/pyrfume-data/main/keller_2016/behavior.csv",
        "CC-BY-4.0 (BMC Neuroscience 2016) via MIT pyrfume-data",
        "ab31c17c475c8b471706822f89aaf9e148bebe5f50f33ff03ebc42b32ac94df8",
    ),
    "snitz_behavior.csv": (
        "https://raw.githubusercontent.com/pyrfume/pyrfume-data/main/snitz_2013/behavior.csv",
        "CC-BY-4.0 (PLOS Comput. Biol. 2013) via MIT pyrfume-data",
        "24b2006a0541c6b7ddd77e503136785dbdcfdfd7ac13b3d427871292e3dc5904",
    ),
    "snitz_physics.csv": (
        "https://raw.githubusercontent.com/pyrfume/pyrfume-data/main/snitz_2013/physics.csv",
        "CC-BY-4.0 (PLOS Comput. Biol. 2013) via MIT pyrfume-data",
        "cb4166e410639d8494e8db72809dcc2b081b54abae5a720582731372aeb8d3af",
    ),
    "smacof_morse2.rda": (
        "https://raw.githubusercontent.com/cran/smacof/master/data/morse2.rda",
        "GPL-3 (cran/smacof; Rothkopf 1957 J. Exp. Psychol.)",
        "4c19c884caac229dae621d0a345e15750b1ad1aa7e2ee8337f77285e315ee06b",
    ),
    "fechner_wish.rda": (
        "https://raw.githubusercontent.com/cran/fechner/master/data/wish.rda",
        "GPL-2.0 (cran/fechner; Wish 1967)",
        "b87adb109b2dc0ead5cf5c108e75f797be0d38daa88fb22a41bad87e066e6926",
    ),
    "lanl_gray_complete.csv": (
        "https://raw.githubusercontent.com/lanl/color/main/Gray_Experiment/data/gray_complete_data_release.csv",
        "BSD-3-Clause (lanl/color; Bujack et al. 2022 PNAS)",
        "397d4cf297c818809eb075d1d236d6feb0fb4e796ab47a31a029e30016d969b9",
    ),
}


def resolve_data_dir(cli_data_dir: Path | None = None) -> Path:
    """Resolve dataset directory from `--data-dir`, `PSYCHOPHYSICS_DATA_DIR`, or repo-relative `./data`."""
    if cli_data_dir is not None:
        return cli_data_dir.resolve()
    env_dir = os.environ.get("PSYCHOPHYSICS_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).resolve()
    return DEFAULT_DATA_DIR


def _sha256_regular_file(path: Path) -> tuple[str, int]:
    """Fail-closed SHA-256 and byte count of a regular non-symlink file via O_NOFOLLOW."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Non-regular dataset file rejected: {path.name}")
        h = hashlib.sha256()
        total = 0
        while True:
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
        return h.hexdigest(), total
    finally:
        os.close(fd)


def ensure_data(data_dir: Path, *, allow_download: bool = False) -> dict[str, dict[str, Any]]:
    """Verify (and optionally fetch) all pinned open-licensed datasets, failing closed on SHA-256 mismatch."""
    if allow_download:
        data_dir.mkdir(parents=True, exist_ok=True)
    receipts: dict[str, dict[str, Any]] = {}
    for fname, (url, lic, expected_sha256) in SOURCES.items():
        path = data_dir / fname
        if not path.is_file() or path.stat().st_size == 0:
            if not allow_download:
                raise FileNotFoundError(
                    f"Missing dataset file {fname!r} in {data_dir}. "
                    "Provide --data-dir / PSYCHOPHYSICS_DATA_DIR pointing to cached datasets "
                    "or pass --allow-download explicitly."
                )
            req = urllib.request.Request(url, headers={"User-Agent": "Aletheia-Psychophysics-Probe/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                path.write_bytes(resp.read())
        digest, nbytes = _sha256_regular_file(path)
        if digest != expected_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {fname}: expected {expected_sha256}, got {digest}"
            )
        receipts[fname] = {
            "url": url,
            "license": lic,
            "bytes": nbytes,
            "sha256": digest,
            "sha256_verified": True,
        }
    return receipts


def wilson_hilferty_z(chi2_val: float, df: int) -> float:
    """Wilson-Hilferty cube-root normal approximation for chi-square upper-tail z-score."""
    if chi2_val <= 0.0 or df <= 0:
        return 0.0
    x = (chi2_val / float(df)) ** (1.0 / 3.0)
    mu = 1.0 - 2.0 / (9.0 * float(df))
    sd = math.sqrt(2.0 / (9.0 * float(df)))
    return (x - mu) / sd


def _sanitize_json_value(obj: Any) -> Any:
    """Ensure finite floats and strip signed -0.0 recursively before canonical JSON serialization."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in JSON payload: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    raise TypeError(f"Unsupported JSON type: {type(obj).__name__}")


def parse_rda_xdr(path: Path) -> Any:
    """Minimal pure-stdlib parser for gzipped RDX2 XDR .rda matrices/data.frames."""
    raw = gzip.decompress(path.read_bytes())
    if raw[:7] != b"RDX2\nX\n":
        raise ValueError(f"Unexpected RDX2 header in {path}: {raw[:10]!r}")
    pos = 19
    refs: list[Any] = []

    def ru32() -> int:
        nonlocal pos
        v = int(struct.unpack(">I", raw[pos : pos + 4])[0])
        pos += 4
        return v

    def ri32() -> int:
        nonlocal pos
        v = int(struct.unpack(">i", raw[pos : pos + 4])[0])
        pos += 4
        return v

    def read_obj() -> Any:
        nonlocal pos
        flags = ru32()
        stype = flags & 0xFF
        has_attr = bool((flags >> 9) & 1)
        has_tag = bool((flags >> 10) & 1)
        if stype == 254:
            return None
        if stype == 255:
            idx = flags >> 8
            if idx == 0:
                idx = ri32()
            return refs[idx - 1]
        if stype == 1:
            obj = read_obj()
            refs.append(obj)
            return obj
        if stype == 9:
            n = ri32()
            if n == -1:
                return None
            s = raw[pos : pos + n].decode("utf-8", errors="replace")
            pos += n
            return s
        if stype == 2:
            attr = read_obj() if has_attr else None
            tag = read_obj() if has_tag else None
            return ("LIST", tag, read_obj(), read_obj(), attr)
        if stype == 13:
            n = ri32()
            vals = list(struct.unpack(f">{n}i", raw[pos : pos + 4 * n]))
            pos += 4 * n
            return ("INT", vals, read_obj() if has_attr else None)
        if stype == 14:
            n = ri32()
            vals = list(struct.unpack(f">{n}d", raw[pos : pos + 8 * n]))
            pos += 8 * n
            return ("REAL", vals, read_obj() if has_attr else None)
        if stype == 16:
            n = ri32()
            vals = [read_obj() for _ in range(n)]
            return ("STR", vals, read_obj() if has_attr else None)
        if stype == 19:
            n = ri32()
            vals = [read_obj() for _ in range(n)]
            return ("VEC", vals, read_obj() if has_attr else None)
        raise ValueError(f"Unsupported R SEXP type {stype}")

    return read_obj()


def rda_attrs(node: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cur = node
    while isinstance(cur, tuple) and cur[0] == "LIST":
        out[str(cur[1])] = cur[2]
        cur = cur[3]
    return out


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    if vx <= 1e-15 or vy <= 1e-15:
        return 0.0
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / math.sqrt(vx * vy)


def mean_sd(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    v = sum((x - m) ** 2 for x in vals) / n
    return m, math.sqrt(v)


def top_skew_singular_values(A: list[list[float]], k_pairs: int = 3, iters: int = 70) -> list[float]:
    """Compute top 2*k_pairs singular values of skew-symmetric A via B = A^T A."""
    n = len(A)
    B = [[sum(A[r][i] * A[r][j] for r in range(n)) for j in range(n)] for i in range(n)]
    svs: list[float] = []
    rng = random.Random(17)
    for _ in range(2 * k_pairs):
        v = [rng.gauss(0.0, 1.0) for _ in range(n)]
        nv = math.sqrt(sum(x * x for x in v))
        v = [x / max(nv, 1e-15) for x in v]
        for _ in range(iters):
            w = [sum(B[i][j] * v[j] for j in range(n)) for i in range(n)]
            nw = math.sqrt(sum(x * x for x in w))
            if nw < 1e-15:
                break
            v = [x / nw for x in w]
        w = [sum(B[i][j] * v[j] for j in range(n)) for i in range(n)]
        lam = max(0.0, sum(v[i] * w[i] for i in range(n)))
        svs.append(math.sqrt(lam))
        for i in range(n):
            vi = v[i]
            for j in range(n):
                B[i][j] -= lam * vi * v[j]
    return svs


def sample_binomial_frac(rng: random.Random, n_trials: int, p: float) -> float:
    """Exact Binomial(n_trials, p) / n_trials draw (no Gaussian approximation)."""
    p_c = max(0.0, min(1.0, p))
    hits = 0
    for _ in range(n_trials):
        if rng.random() < p_c:
            hits += 1
    return hits / n_trials


# =============================================================================
# MODULE 2A: QUASIMETRIC ASYMMETRY & DISCRETE HODGE CURL (ROTHKOPF + WISH)
# =============================================================================
def analyze_quasimetric_hodge(
    D: list[list[float]],
    labels: list[str],
    name: str,
    n_trials: int,
    seed: int,
    *,
    n_trials_provenance: str,
    matrix_patch_note: str | None = None,
) -> dict[str, Any]:
    n = len(D)
    norm_D_off = math.sqrt(sum(D[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
    A = [[0.5 * (D[i][j] - D[j][i]) for j in range(n)] for i in range(n)]
    norm_A = math.sqrt(sum(A[i][j] ** 2 for i in range(n) for j in range(n)))
    asym_ratio = (2.0 * norm_A) / max(norm_D_off, 1e-15)

    # Exact orthogonal Hodge decomposition on K_n: A = A_grad + A_curl
    phi = [-sum(A[i][j] for j in range(n)) / n for i in range(n)]
    A_grad = [[phi[j] - phi[i] for j in range(n)] for i in range(n)]
    A_curl = [[A[i][j] - A_grad[i][j] for j in range(n)] for i in range(n)]
    norm_grad = math.sqrt(sum(A_grad[i][j] ** 2 for i in range(n) for j in range(n)))
    norm_curl = math.sqrt(sum(A_curl[i][j] ** 2 for i in range(n) for j in range(n)))
    orth_inner = sum(A_grad[i][j] * A_curl[i][j] for i in range(n) for j in range(n))

    # Exact 3-cycle holonomy H(i,j,k) = [D_ij+D_jk+D_ki] - [D_ik+D_kj+D_ji] = 2*(A_ij+A_jk+A_ki)
    cyc_sq = 0.0
    top_cycles: list[tuple[float, float, str, str, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                c = A[i][j] + A[j][k] + A[k][i]
                cyc_sq += c * c
                h = 2.0 * c
                if len(top_cycles) < 5 or abs(h) > top_cycles[-1][0]:
                    top_cycles.append((abs(h), h, labels[i], labels[j], labels[k]))
                    top_cycles.sort(reverse=True)
                    if len(top_cycles) > 5:
                        top_cycles.pop()
    hodge_identity_ratio = cyc_sq / max(norm_curl ** 2, 1e-15)

    # Exact Binomial Nulls (100 Monte Carlo draws using exact Bernoulli sums!)
    rng = random.Random(seed)
    null_asym_sym: list[float] = []
    null_curl_sym: list[float] = []
    null_curl_tversky: list[float] = []
    for _ in range(100):
        A_s = [[0.0] * n for _ in range(n)]
        A_t = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                p_sym = max(0.0, min(1.0, 0.5 * (D[i][j] + D[j][i])))
                d1 = sample_binomial_frac(rng, n_trials, p_sym)
                d2 = sample_binomial_frac(rng, n_trials, p_sym)
                a_s = 0.5 * (d1 - d2)
                A_s[i][j] = a_s
                A_s[j][i] = -a_s

                p_ij = max(0.0, min(1.0, p_sym + A_grad[i][j]))
                p_ji = max(0.0, min(1.0, p_sym - A_grad[i][j]))
                t1 = sample_binomial_frac(rng, n_trials, p_ij)
                t2 = sample_binomial_frac(rng, n_trials, p_ji)
                a_t = 0.5 * (t1 - t2)
                A_t[i][j] = a_t
                A_t[j][i] = -a_t
        na_s = math.sqrt(sum(A_s[i][j] ** 2 for i in range(n) for j in range(n)))
        null_asym_sym.append(2.0 * na_s / norm_D_off)
        for arr, store in ((A_s, null_curl_sym), (A_t, null_curl_tversky)):
            ph = [-sum(arr[i][j] for j in range(n)) / n for i in range(n)]
            nc = math.sqrt(sum((arr[i][j] - (ph[j] - ph[i])) ** 2 for i in range(n) for j in range(n)))
            store.append(nc)

    m_as, s_as = mean_sd(null_asym_sym)
    m_cs, s_cs = mean_sd(null_curl_sym)
    m_ct, s_ct = mean_sd(null_curl_tversky)

    # Fit Unconstrained Nonlinear Logistic-Tversky MLE: D_ij ~ Bin(N, sigmoid(S_ij + phi_j - phi_i))/N
    S = [[0.0] * n for _ in range(n)]
    phi_nl = [0.0] * n
    for i in range(n):
        for j in range(i + 1, n):
            p = max(0.01, min(0.99, 0.5 * (D[i][j] + D[j][i])))
            S[i][j] = S[j][i] = math.log(p / (1.0 - p))
    for _ in range(150):
        for i in range(n):
            for j in range(i + 1, n):
                pij = sigmoid(S[i][j] + phi_nl[j] - phi_nl[i])
                pji = sigmoid(S[i][j] + phi_nl[i] - phi_nl[j])
                g = (D[i][j] - pij) + (D[j][i] - pji)
                h = pij * (1.0 - pij) + pji * (1.0 - pji) + 1e-6
                S[i][j] = S[j][i] = max(-10.0, min(10.0, S[i][j] + g / h))
        for k in range(n):
            g = 0.0
            h = 1e-6
            for j in range(n):
                if j == k:
                    continue
                pkj = sigmoid(S[k][j] + phi_nl[j] - phi_nl[k])
                pjk = sigmoid(S[j][k] + phi_nl[k] - phi_nl[j])
                g += -(D[k][j] - pkj) + (D[j][k] - pjk)
                h += pkj * (1.0 - pkj) + pjk * (1.0 - pjk)
            phi_nl[k] += 0.8 * g / h
        mp = sum(phi_nl) / n
        phi_nl = [x - mp for x in phi_nl]

    Phat = [[sigmoid(S[i][j] + phi_nl[j] - phi_nl[i]) if i != j else D[i][i] for j in range(n)] for i in range(n)]
    R = [[0.0] * n for _ in range(n)]
    Z = [[0.0] * n for _ in range(n)]
    chi2 = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            rij = 0.5 * ((D[i][j] - Phat[i][j]) - (D[j][i] - Phat[j][i]))
            R[i][j] = rij
            R[j][i] = -rij
            var = (Phat[i][j] * (1.0 - Phat[i][j]) + Phat[j][i] * (1.0 - Phat[j][i])) / (4.0 * n_trials)
            zij = rij / math.sqrt(max(var, 1e-9))
            Z[i][j] = zij
            Z[j][i] = -zij
            chi2 += zij * zij
    df_res = n * (n - 1) // 2 - (n - 1)
    z_chi2 = wilson_hilferty_z(chi2, df_res)
    exact_chi2_log_p = float(scipy_chi2.logsf(chi2, df_res))
    exact_chi2_log10_p = exact_chi2_log_p / math.log(10.0)

    # Conformal 1-form curl induced by Logistic-Tversky vs irreducible residual curl
    A_logtv = [[0.5 * (Phat[i][j] - Phat[j][i]) for j in range(n)] for i in range(n)]
    ph_lt = [-sum(A_logtv[i][j] for j in range(n)) / n for i in range(n)]
    nc_logtv = math.sqrt(sum((A_logtv[i][j] - (ph_lt[j] - ph_lt[i])) ** 2 for i in range(n) for j in range(n)))
    ph_r = [-sum(R[i][j] for j in range(n)) / n for i in range(n)]
    nc_res = math.sqrt(sum((R[i][j] - (ph_r[j] - ph_r[i])) ** 2 for i in range(n) for j in range(n)))

    # Low-rank symplectic plane test (rank-2 skew-SVD energy fraction vs entry-permutation null)
    def rank2_perm_test(M: list[list[float]], proj_curl: bool, n_perm: int, pseed: int) -> dict[str, Any]:
        nm = math.sqrt(sum(M[i][j] ** 2 for i in range(n) for j in range(n)))
        svs = top_skew_singular_values(M, k_pairs=2, iters=65)
        r2 = (svs[0] ** 2 + svs[1] ** 2) / max(nm ** 2, 1e-15)
        upper = [M[i][j] for i in range(n) for j in range(i + 1, n)]
        prg = random.Random(pseed)
        null_r2: list[float] = []
        for _ in range(n_perm):
            u = upper[:]
            prg.shuffle(u)
            P = [[0.0] * n for _ in range(n)]
            idx = 0
            for i in range(n):
                for j in range(i + 1, n):
                    sgn = 1.0 if prg.random() < 0.5 else -1.0
                    P[i][j] = sgn * u[idx]
                    P[j][i] = -P[i][j]
                    idx += 1
            if proj_curl:
                ph_p = [-sum(P[i][j] for j in range(n)) / n for i in range(n)]
                P = [[P[i][j] - (ph_p[j] - ph_p[i]) for j in range(n)] for i in range(n)]
            np_norm = math.sqrt(sum(P[i][j] ** 2 for i in range(n) for j in range(n)))
            sv_p = top_skew_singular_values(P, k_pairs=1, iters=45)
            null_r2.append((sv_p[0] ** 2 + sv_p[1] ** 2) / max(np_norm ** 2, 1e-15))
        mn, sd = mean_sd(null_r2)
        return {
            "top_svs": [round(s, 4) for s in svs],
            "rank2_energy_frac": round(r2, 4),
            "perm_null_mean": round(mn, 4),
            "perm_null_sd": round(sd, 4),
            "z_score": round((r2 - mn) / max(sd, 1e-12), 2),
        }

    r2_raw_curl = rank2_perm_test(A_curl, proj_curl=True, n_perm=50, pseed=seed + 101)
    r2_post_logtv_Z = rank2_perm_test(Z, proj_curl=False, n_perm=50, pseed=seed + 202)

    top_res_cycles: list[tuple[float, float, str, str, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                hr = 2.0 * (R[i][j] + R[j][k] + R[k][i])
                if len(top_res_cycles) < 5 or abs(hr) > top_res_cycles[-1][0]:
                    top_res_cycles.append((abs(hr), hr, labels[i], labels[j], labels[k]))
                    top_res_cycles.sort(reverse=True)
                    if len(top_res_cycles) > 5:
                        top_res_cycles.pop()

    return {
        "dataset": name,
        "n_stimuli": n,
        "n_trials_per_cell": n_trials,
        "n_trials_provenance": n_trials_provenance,
        "matrix_patch_note": matrix_patch_note,
        "asym_ratio_F": round(asym_ratio, 5),
        "asym_sym_null_mean": round(m_as, 5),
        "asym_sym_null_z": round((asym_ratio - m_as) / max(s_as, 1e-12), 2),
        "norm_A": round(norm_A, 5),
        "norm_A_grad": round(norm_grad, 5),
        "norm_A_curl": round(norm_curl, 5),
        "grad_var_pct": round(100.0 * (norm_grad ** 2) / (norm_A ** 2), 2),
        "curl_var_pct": round(100.0 * (norm_curl ** 2) / (norm_A ** 2), 2),
        "orthogonality_inner": float(f"{orth_inner:.3e}"),
        "hodge_cycle_energy_ratio": round(hodge_identity_ratio, 6),
        "hodge_expected_n_over_2": n / 2.0,
        "curl_vs_sym_bin_null": {
            "null_mean": round(m_cs, 5),
            "null_sd": round(s_cs, 5),
            "z": round((norm_curl - m_cs) / max(s_cs, 1e-12), 2),
        },
        "curl_vs_tversky_bin_null": {
            "null_mean": round(m_ct, 5),
            "null_sd": round(s_ct, 5),
            "z": round((norm_curl - m_ct) / max(s_ct, 1e-12), 2),
        },
        "nonlinear_logistic_tversky_mle": {
            "conformal_curl_norm": round(nc_logtv, 5),
            "conformal_curl_energy_pct": round(100.0 * (nc_logtv ** 2) / (norm_curl ** 2), 2),
            "residual_curl_norm": round(nc_res, 5),
            "pearson_chi2": round(chi2, 2),
            "df": df_res,
            "chi2_per_df": round(chi2 / df_res, 3),
            "z_chi2": round(z_chi2, 2),
            "z_chi2_method": "wilson_hilferty_cube_root",
            "exact_chi2_log_p": round(exact_chi2_log_p, 2),
            "exact_chi2_log10_p": round(exact_chi2_log10_p, 2),
        },
        "raw_curl_rank2_symplectic": r2_raw_curl,
        "post_logtv_Z_rank2_symplectic": r2_post_logtv_Z,
        "top_raw_3cycles": [(round(h, 4), a, b, c) for _, h, a, b, c in top_cycles],
        "top_post_logtv_3cycles": [(round(h, 4), a, b, c) for _, h, a, b, c in top_res_cycles],
    }


def run_module_2a_quasimetric(data_dir: Path) -> dict[str, Any]:
    # 1. Rothkopf 1957 unmodified (smacof::morse2 = 1 - p_same)
    r_m2 = parse_rda_xdr(data_dir / "smacof_morse2.rda")[2]
    n_m = 36
    codes_m = rda_attrs(r_m2[2])["dimnames"][1][0][1]
    D_morse = [[float(r_m2[1][i + n_m * j]) for j in range(n_m)] for i in range(n_m)]
    res_rothkopf = analyze_quasimetric_hodge(
        D_morse,
        codes_m,
        "Rothkopf_1957_Morse_Unmodified",
        150,
        seed=42,
        n_trials_provenance=(
            "Nominal N=150 observations per ordered pair from Rothkopf (1957, J. Exp. Psychol. "
            "53:94-101; 598 subjects); smacof::morse2 stores rounded proportions without per-cell N."
        ),
        matrix_patch_note="None (smacof::morse2 preserves unmodified Rothkopf 1957 proportions).",
    )

    # Check duration correlation of Tversky potential phi
    dur = [sum(1 if ch == "." else 3 for ch in cd) + len(cd) - 1 for cd in codes_m]
    A_m = [[0.5 * (D_morse[i][j] - D_morse[j][i]) for j in range(n_m)] for i in range(n_m)]
    phi_m = [-sum(A_m[i][j] for j in range(n_m)) / n_m for i in range(n_m)]
    res_rothkopf["tversky_phi_vs_duration_r"] = round(pearson_r(phi_m, [float(x) for x in dur]), 4)
    # Exact (B=-..., L=.-.., V=...-) iso-duration 3-cycle witness
    ib, il, iv = codes_m.index("-..."), codes_m.index(".-.."), codes_m.index("...-")
    res_rothkopf["iso_duration_witness_BLV"] = {
        "codes": [codes_m[ib], codes_m[il], codes_m[iv]],
        "durations": [dur[ib], dur[il], dur[iv]],
        "D_fwd": [round(D_morse[ib][il], 3), round(D_morse[il][iv], 3), round(D_morse[iv][ib], 3)],
        "D_rev": [round(D_morse[ib][iv], 3), round(D_morse[iv][il], 3), round(D_morse[il][ib], 3)],
        "H_signed_3cycle": round(
            (D_morse[ib][il] + D_morse[il][iv] + D_morse[iv][ib])
            - (D_morse[ib][iv] + D_morse[iv][il] + D_morse[il][ib]),
            4,
        ),
    }

    # 2. Wish 1967 (fechner::wish with original unmodified p_TV = 0.03 restored; conservative N=100)
    r_w = parse_rda_xdr(data_dir / "fechner_wish.rda")[2]
    names_w = rda_attrs(r_w[2])["names"][1]
    n_w = len(names_w)
    D_wish = [[float(r_w[1][j][1][i]) for j in range(n_w)] for i in range(n_w)]
    raw_tv = D_wish[names_w.index("T")][names_w.index("V")]
    D_wish[names_w.index("T")][names_w.index("V")] = 0.03
    res_wish = analyze_quasimetric_hodge(
        D_wish,
        names_w,
        "Wish_1967_Signals_Original",
        100,
        seed=99,
        n_trials_provenance=(
            "Conservative nominal N=100 observations per ordered pair; cran/fechner::wish stores "
            "rounded proportions without cell-level trial counts (lower N yields smaller chi2/z)."
        ),
        matrix_patch_note=(
            f"Restored D_wish[T][V] from cran/fechner regular-maximality edit {raw_tv:.2f} "
            "back to Wish (1967) original published Table 1 value 0.03."
        ),
    )

    return {"rothkopf_1957": res_rothkopf, "wish_1967": res_wish}


# =============================================================================
# MODULE 2B: NON-RIEMANNIAN METRIC SUB-ADDITIVITY (LANL/COLOR 91,896 TRIALS)
# =============================================================================
def run_module_2b_lanl_color(data_dir: Path) -> dict[str, Any]:
    triads: dict[tuple[float, float, float], list[int]] = collections.defaultdict(lambda: [0, 0])
    with (data_dir / "lanl_gray_complete.csv").open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            k = (float(r["Ls"]), float(r["Lt1"]), float(r["Lt2"]))
            triads[k][0] += int(float(r["R"]))
            triads[k][1] += 1
    tri_list = [(k[0], k[1], k[2], v[0], v[1]) for k, v in triads.items()]
    total_trials = sum(x[4] for x in tri_list)
    uniq_L = sorted({x for t in tri_list for x in t[:3]})
    L_idx = {v: i for i, v in enumerate(uniq_L)}

    def phi_norm(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def eval_nll(g_vals: list[float], beta: float, scale: float, data_rows: list[tuple[float, float, float, int, int]]) -> float:
        nll = 0.0
        for Ls, Lt1, Lt2, r1, tot in data_rows:
            gs = g_vals[L_idx[Ls]]
            g1 = g_vals[L_idx[Lt1]]
            g2 = g_vals[L_idx[Lt2]]
            d1 = (abs(gs - g1) + 1e-12) ** beta
            d2 = (abs(gs - g2) + 1e-12) ** beta
            dm = -scale * (d1 - d2)
            p1 = max(1e-12, min(1.0 - 1e-12, phi_norm(dm)))
            nll -= r1 * math.log(p1) + (tot - r1) * math.log(1.0 - p1)
        return nll

    def fit_nonparam_g(beta: float, data_rows: list[tuple[float, float, float, int, int]], iters: int = 35) -> tuple[float, float, list[float]]:
        g = [(v / 100.0) ** 0.5 for v in uniq_L]
        scale = 6.0
        for it in range(iters):
            step = 0.05 * (0.90 ** it)
            best_s = scale
            best_l = eval_nll(g, beta, scale, data_rows)
            for ds in (-0.8, -0.3, -0.1, 0.1, 0.3, 0.8):
                sc = max(0.2, scale + ds * (0.93 ** it))
                lv = eval_nll(g, beta, sc, data_rows)
                if lv < best_l:
                    best_l = lv
                    best_s = sc
            scale = best_s
            for k in range(1, len(g) - 1):
                lo = g[k - 1] + 1e-4
                hi = g[k + 1] - 1e-4
                cur = g[k]
                bl = eval_nll(g, beta, scale, data_rows)
                bv = cur
                for delta in (-step, -step * 0.3, step * 0.3, step):
                    cand = max(lo, min(hi, cur + delta))
                    g[k] = cand
                    lv = eval_nll(g, beta, scale, data_rows)
                    if lv < bl:
                        bl = lv
                        bv = cand
                g[k] = bv
        return eval_nll(g, beta, scale, data_rows), scale, g

    nll_riem, sc_riem, g_riem = fit_nonparam_g(1.0, tri_list, iters=38)
    sweep: list[dict[str, float]] = []
    best_beta = 1.0
    best_nll = nll_riem
    for beta in (1.0, 0.85, 0.70, 0.60, 0.55, 0.50, 0.40):
        nl = nll_riem if beta == 1.0 else fit_nonparam_g(beta, tri_list, iters=38)[0]
        lrt = 2.0 * (nll_riem - nl)
        sweep.append({"beta": beta, "nll": round(nl, 2), "lrt_2dlogL": round(lrt, 2)})
        if nl < best_nll:
            best_nll = nl
            best_beta = beta

    # Parametric Riemannian Null Control (simulate 5 synthetic datasets from fitted Riemannian beta=1 MLE!)
    rng = random.Random(2026)
    null_lrts: list[float] = []
    for _ in range(5):
        syn_rows: list[tuple[float, float, float, int, int]] = []
        for Ls, Lt1, Lt2, _, tot in tri_list:
            gs = g_riem[L_idx[Ls]]
            g1 = g_riem[L_idx[Lt1]]
            g2 = g_riem[L_idx[Lt2]]
            p1 = max(1e-12, min(1.0 - 1e-12, phi_norm(-sc_riem * (abs(gs - g1) - abs(gs - g2)))))
            # Exact binomial draw via normal+continuity or loop (tot ~ 287 -> 287*320 = 91k fast!)
            hits = sum(1 for _ in range(tot) if rng.random() < p1)
            syn_rows.append((Ls, Lt1, Lt2, hits, tot))
        nl_r_syn, _, _ = fit_nonparam_g(1.0, syn_rows, iters=22)
        nl_b_syn, _, _ = fit_nonparam_g(best_beta, syn_rows, iters=22)
        null_lrts.append(2.0 * (nl_r_syn - nl_b_syn))

    obs_lrt = 2.0 * (nll_riem - best_nll)
    m_nl, s_nl = mean_sd(null_lrts)
    return {
        "dataset": "LANL_Color_Bujack2022_Gray",
        "license": "BSD-3-Clause",
        "unique_triads": len(tri_list),
        "total_human_trials": total_trials,
        "unique_luminance_knots": len(uniq_L),
        "riemannian_beta1_nll": round(nll_riem, 2),
        "best_snowflake_beta": best_beta,
        "best_snowflake_nll": round(best_nll, 2),
        "lrt_2dlogL_vs_nonparam_riemannian": round(obs_lrt, 2),
        "equiv_chi2_1_z": round(math.sqrt(max(0.0, obs_lrt)), 2),
        "parametric_riemannian_null_lrt_mean": round(m_nl, 2),
        "parametric_riemannian_null_lrt_max": round(max(null_lrts), 2),
        "beta_sweep": sweep,
    }


# =============================================================================
# MODULE 1 & 4: KELLER 2016 (HYPERBOLICITY + BI-LIPSCHITZ DISCONTINUITIES)
# =============================================================================
def run_modules_1_and_4_keller(data_dir: Path) -> dict[str, Any]:
    mols: dict[str, dict[str, str]] = {}
    with (data_dir / "keller_molecules.csv").open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            mols[r["CID"]] = r

    stim_to_cid: dict[str, str] = {}
    stim_to_conc: dict[str, float] = {}
    with (data_dir / "keller_stimuli.csv").open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            stim_to_cid[r["Stimulus"]] = r["CIDs"]
            stim_to_conc[r["Stimulus"]] = float(r["Concentration"]) if r["Concentration"] != "NA" else 0.0

    desc = [
        "EDIBLE", "BAKERY", "SWEET", "FRUIT", "FISH", "GARLIC", "SPICES", "COLD",
        "SOUR", "BURNT", "ACID", "WARM", "MUSKY", "SWEATY", "AMMONIA/URINOUS",
        "DECAYED", "WOOD", "GRASS", "FLOWER", "CHEMICAL",
    ]
    all_scales = desc + ["HOW STRONG IS THE SMELL?", "HOW PLEASANT IS THE SMELL?"]
    s_idx = {s: i for i, s in enumerate(all_scales)}

    cid_best_stim: dict[str, str] = {}
    for s, cid in stim_to_cid.items():
        if cid not in cid_best_stim or stim_to_conc[s] > stim_to_conc[cid_best_stim[cid]]:
            cid_best_stim[cid] = s
    best_stims = set(cid_best_stim.values())

    sums: dict[str, list[float]] = collections.defaultdict(lambda: [0.0] * len(all_scales))
    cnts: dict[str, list[int]] = collections.defaultdict(lambda: [0] * len(all_scales))
    smell_n: collections.Counter[str] = collections.Counter()
    sA: dict[str, list[float]] = collections.defaultdict(lambda: [0.0] * 20)
    sB: dict[str, list[float]] = collections.defaultdict(lambda: [0.0] * 20)
    nA: collections.Counter[str] = collections.Counter()
    nB: collections.Counter[str] = collections.Counter()

    with (data_dir / "keller_behavior.csv").open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            st = r["Stimulus"]
            if st not in best_stims:
                continue
            mv = r["MeasurementValue"]
            v = r["Value"]
            half = int(r["Subject"]) % 2 == 0
            if mv == "CAN OR CAN'T SMELL":
                if v == "I smell something":
                    smell_n[st] += 1
                    (nA if half else nB)[st] += 1
                continue
            idx = s_idx.get(mv)
            if idx is None or v in ("", "NA", "NaN", "No Answer"):
                continue
            try:
                fv = float(v)
            except ValueError:
                continue
            sums[st][idx] += fv
            cnts[st][idx] += 1
            if idx < 20:
                (sA if half else sB)[st][idx] += fv

    cid_vecs: dict[str, list[float]] = {}
    for cid, st in cid_best_stim.items():
        ns = smell_n[st]
        if ns < 10:
            continue
        cid_vecs[cid] = [sums[st][i] / ns for i in range(20)] + [
            sums[st][20] / max(1, cnts[st][20]),
            sums[st][21] / max(1, cnts[st][21]),
        ]

    def cos_dist(u: list[float], v: list[float]) -> float:
        nu = math.sqrt(sum(x * x for x in u))
        nv = math.sqrt(sum(x * x for x in v))
        if nu < 1e-12 or nv < 1e-12:
            return 1.0
        return max(0.0, 1.0 - sum(a * b for a, b in zip(u, v)) / (nu * nv))

    def corr_dist(u: list[float], v: list[float]) -> float:
        mu = sum(u) / len(u)
        mv = sum(v) / len(v)
        du = [x - mu for x in u]
        dv = [x - mv for x in v]
        nu = math.sqrt(sum(x * x for x in du))
        nv = math.sqrt(sum(x * x for x in dv))
        if nu < 1e-12 or nv < 1e-12:
            return 1.0
        return max(0.0, 1.0 - sum(a * b for a, b in zip(du, dv)) / (nu * nv))

    # --- Split-half human noise floor ---
    sh_dists: list[float] = []
    for cid, st in cid_best_stim.items():
        if nA[st] >= 5 and nB[st] >= 5:
            vA = [sA[st][i] / nA[st] for i in range(20)]
            vB = [sB[st][i] / nB[st] for i in range(20)]
            sh_dists.append(cos_dist(vA, vB))
    sh_dists.sort()
    sh_med = sh_dists[len(sh_dists) // 2]
    sh_mean = sum(sh_dists) / len(sh_dists)

    # --- Axiom 1: Gromov delta-hyperbolicity + Exact Homotopy R^3 vs H^3 MDS ---
    strong150 = sorted(cid_vecs.keys(), key=lambda c: cid_vecs[c][20], reverse=True)[:150]
    X150 = [cid_vecs[c][:20] for c in strong150]
    m150 = len(X150)

    def gromov_rel(D: list[list[float]], n_samp: int, seed: int) -> tuple[float, float]:
        m = len(D)
        diam = max(D[i][j] for i in range(m) for j in range(m))
        rg = random.Random(seed)
        ds: list[float] = []
        for _ in range(n_samp):
            i, j, k, l = rg.sample(range(m), 4)
            arr = sorted((D[i][j] + D[k][l], D[i][k] + D[j][l], D[i][l] + D[j][k]))
            ds.append(0.5 * (arr[2] - arr[1]))
        ds.sort()
        return (sum(ds) / len(ds)) / diam, ds[int(0.95 * len(ds))] / diam

    D_ang_150 = [[math.acos(max(-1.0, min(1.0, 1.0 - cos_dist(X150[i], X150[j])))) for j in range(m150)] for i in range(m150)]
    g_mean_obs, g_p95_obs = gromov_rel(D_ang_150, 25000, seed=42)
    null_gm: list[float] = []
    null_gp: list[float] = []
    for sh_seed in range(5):
        rg = random.Random(100 + sh_seed)
        Xs = [[X150[i][d] for d in range(20)] for i in range(m150)]
        for d in range(20):
            col = [X150[i][d] for i in range(m150)]
            rg.shuffle(col)
            for i in range(m150):
                Xs[i][d] = col[i]
        Ds = [[math.acos(max(-1.0, min(1.0, 1.0 - cos_dist(Xs[i], Xs[j])))) for j in range(m150)] for i in range(m150)]
        gm, gp = gromov_rel(Ds, 12000, seed=200 + sh_seed)
        null_gm.append(gm)
        null_gp.append(gp)
    mgm, sgm = mean_sd(null_gm)

    # Homotopy R^3 -> H^3 MDS on top 60 strongest odorants (1-r metric)
    X60 = X150[:60]
    m60 = len(X60)
    D60 = [[corr_dist(X60[i], X60[j]) for j in range(m60)] for i in range(m60)]

    def fit_R3(D: list[list[float]], seed: int = 1, steps: int = 220) -> tuple[float, list[list[float]]]:
        n = len(D)
        rg = random.Random(seed)
        P = [[rg.gauss(0.0, 0.3) for _ in range(3)] for _ in range(n)]
        denom = sum(D[i][j] ** 2 for i in range(n) for j in range(i + 1, n))
        for st in range(steps):
            G = [[0.0, 0.0, 0.0] for _ in range(n)]
            for i in range(n):
                for j in range(i + 1, n):
                    dx = P[i][0] - P[j][0]
                    dy = P[i][1] - P[j][1]
                    dz = P[i][2] - P[j][2]
                    dist = math.sqrt(dx * dx + dy * dy + dz * dz + 1e-12)
                    fac = (2.0 * (dist - D[i][j]) / dist) / n
                    G[i][0] += fac * dx
                    G[i][1] += fac * dy
                    G[i][2] += fac * dz
                    G[j][0] -= fac * dx
                    G[j][1] -= fac * dy
                    G[j][2] -= fac * dz
            lr = 0.25 * (0.99 ** st)
            for i in range(n):
                for c in range(3):
                    P[i][c] -= lr * G[i][c]
        loss = sum(
            (math.sqrt(sum((P[i][c] - P[j][c]) ** 2 for c in range(3))) - D[i][j]) ** 2
            for i in range(n)
            for j in range(i + 1, n)
        )
        return math.sqrt(loss / denom), P

    def fit_H3_homotopy(D: list[list[float]], P0: list[list[float]], s: float, steps: int = 220) -> float:
        n = len(D)
        U = [[s * P0[i][c] for c in range(3)] for i in range(n)]
        denom = sum(D[i][j] ** 2 for i in range(n) for j in range(i + 1, n))
        for st in range(steps):
            X0 = [math.sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) for u in U]
            G = [[0.0, 0.0, 0.0] for _ in range(n)]
            for i in range(n):
                for j in range(i + 1, n):
                    inner = X0[i] * X0[j] - (U[i][0] * U[j][0] + U[i][1] * U[j][1] + U[i][2] * U[j][2])
                    ic = max(1.0 + 1e-10, inner)
                    dist = math.acosh(ic) / s
                    dd = 1.0 / (s * math.sqrt(ic * ic - 1.0))
                    fac = (2.0 * (dist - D[i][j]) * dd) / n
                    ri = X0[j] / X0[i]
                    rj = X0[i] / X0[j]
                    for c in range(3):
                        G[i][c] += fac * (ri * U[i][c] - U[j][c])
                        G[j][c] += fac * (rj * U[j][c] - U[i][c])
            lr = 0.25 * s * s * (0.99 ** st)
            cap = 5.0 / max(s, 0.1)
            for i in range(n):
                for c in range(3):
                    U[i][c] -= lr * max(-cap, min(cap, G[i][c]))
        X0 = [math.sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) for u in U]
        loss = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                inner = max(1.0, X0[i] * X0[j] - sum(U[i][c] * U[j][c] for c in range(3)))
                loss += (math.acosh(inner) / s - D[i][j]) ** 2
        return math.sqrt(loss / denom)

    sr3_k, P0_k = fit_R3(D60, seed=1)
    h3_curve_k = [(0.0, round(sr3_k, 4))]
    best_h3_k = (0.0, sr3_k)
    for s in (0.5, 1.0, 2.0, 4.0):
        sh = fit_H3_homotopy(D60, P0_k, s)
        h3_curve_k.append((round(-s * s, 2), round(sh, 4)))
        if sh < best_h3_k[1]:
            best_h3_k = (-s * s, sh)

    null_gains: list[float] = []
    null_r3s: list[float] = []
    for nseed in range(3):
        rg = random.Random(300 + nseed)
        Xs = [[X60[i][d] for d in range(20)] for i in range(m60)]
        for d in range(20):
            col = [X60[i][d] for i in range(m60)]
            rg.shuffle(col)
            for i in range(m60):
                Xs[i][d] = col[i]
        Ds = [[corr_dist(Xs[i], Xs[j]) for j in range(m60)] for i in range(m60)]
        sr3_n, P0_n = fit_R3(Ds, seed=1)
        best_n = min(sr3_n, *(fit_H3_homotopy(Ds, P0_n, s) for s in (0.5, 1.0, 2.0, 4.0)))
        null_r3s.append(sr3_n)
        null_gains.append(100.0 * (sr3_n - best_n) / sr3_n)

    k_gain = 100.0 * (sr3_k - best_h3_k[1]) / sr3_k

    # --- Axiom 4: Structural-Class Discontinuities (Multiset Tanimoto + Exact Stereoisomers + Musks) ---
    def multiset_3grams(smi: str) -> collections.Counter[str]:
        if len(smi) < 3:
            return collections.Counter([smi])
        return collections.Counter(smi[i : i + 3] for i in range(len(smi) - 2))

    def multiset_tanimoto_dist(c1: collections.Counter[str], c2: collections.Counter[str]) -> float:
        inter = 0
        union = 0
        keys = set(c1.keys()) | set(c2.keys())
        for k in keys:
            a = c1.get(k, 0)
            b = c2.get(k, 0)
            inter += a if a < b else b
            union += a if a > b else b
        return 1.0 - (inter / max(1, union))

    valid_cids = [c for c in cid_vecs if c in mols and mols[c]["CanonicalSMILES"] != "NA" and cid_vecs[c][20] >= 25.0]
    mgrams = {c: multiset_3grams(mols[c]["CanonicalSMILES"]) for c in valid_cids}

    # Exact 2D-identical stereoisomer pairs (CanonicalSMILES equal -> multiset distance == 0.0!)
    by_smi: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for c in cid_vecs:
        if c in mols and mols[c]["CanonicalSMILES"] != "NA":
            by_smi[mols[c]["CanonicalSMILES"]].append((c, mols[c]["OdorName"]))
    stereo_pairs: list[dict[str, Any]] = []
    for smi, grp in by_smi.items():
        if len(grp) > 1:
            c1, c2 = grp[0][0], grp[1][0]
            dp = cos_dist(cid_vecs[c1][:20], cid_vecs[c2][:20])
            stereo_pairs.append({
                "pair": [grp[0][1], grp[1][1]],
                "cids": [c1, c2],
                "d_chem_2D": 0.0,
                "d_perc_cos": round(dp, 4),
                "ratio_to_full_noise_floor": round(dp / (sh_med * 0.5), 2),
            })

    all_dc: list[float] = []
    all_dp: list[float] = []
    cliffs: list[tuple[float, float, float, str, str]] = []
    twins: list[tuple[float, float, float, str, str]] = []
    for i in range(len(valid_cids)):
        c1 = valid_cids[i]
        g1 = mgrams[c1]
        v1 = cid_vecs[c1][:20]
        for j in range(i + 1, len(valid_cids)):
            c2 = valid_cids[j]
            dc = multiset_tanimoto_dist(g1, mgrams[c2])
            dp = cos_dist(v1, cid_vecs[c2][:20])
            all_dc.append(dc)
            all_dp.append(dp)
            if dc <= 0.25 and dp >= 0.45:
                cliffs.append((dp / (dc + 0.01), dc, dp, mols[c1]["OdorName"], mols[c2]["OdorName"]))
            if dc >= 0.85 and dp <= 0.04:
                twins.append((dc / (dp + 0.01), dc, dp, mols[c1]["OdorName"], mols[c2]["OdorName"]))

    r_cp = pearson_r(all_dc, all_dp)
    cliffs.sort(reverse=True)
    twins.sort(reverse=True)

    # Top-12 MUSKY perceptual equivalence class vs 200-trial random 12-molecule subset null
    musk_idx = desc.index("MUSKY")
    musky_top12 = sorted(valid_cids, key=lambda c: cid_vecs[c][musk_idx], reverse=True)[:12]
    m12_dc = [multiset_tanimoto_dist(mgrams[musky_top12[i]], mgrams[musky_top12[j]]) for i in range(12) for j in range(i + 1, 12)]
    m12_dp = [cos_dist(cid_vecs[musky_top12[i]][:20], cid_vecs[musky_top12[j]][:20]) for i in range(12) for j in range(i + 1, 12)]
    rng_m = random.Random(77)
    null_m_dc: list[float] = []
    null_m_dp: list[float] = []
    for _ in range(200):
        sub = rng_m.sample(valid_cids, 12)
        null_m_dc.append(sum(multiset_tanimoto_dist(mgrams[sub[i]], mgrams[sub[j]]) for i in range(12) for j in range(i + 1, 12)) / 66.0)
        null_m_dp.append(sum(cos_dist(cid_vecs[sub[i]][:20], cid_vecs[sub[j]][:20]) for i in range(12) for j in range(i + 1, 12)) / 66.0)
    mn_dc, sd_dc = mean_sd(null_m_dc)
    mn_dp, sd_dp = mean_sd(null_m_dp)
    obs_m_dc = sum(m12_dc) / len(m12_dc)
    obs_m_dp = sum(m12_dp) / len(m12_dp)

    return {
        "axiom1_hyperbolic_keller2016": {
            "n_molecules_gromov": m150,
            "gromov_delta_mean_over_diam": round(g_mean_obs, 4),
            "gromov_delta_p95_over_diam": round(g_p95_obs, 4),
            "shuffled_null_gromov_mean": round(mgm, 4),
            "shuffled_null_gromov_sd": round(sgm, 4),
            "gromov_z_vs_shuffled": round((g_mean_obs - mgm) / max(sgm, 1e-12), 2),
            "mds_n60_R3_stress": round(sr3_k, 4),
            "mds_n60_best_H3_K": best_h3_k[0],
            "mds_n60_best_H3_stress": round(best_h3_k[1], 4),
            "mds_n60_H3_rel_gain_pct": round(k_gain, 2),
            "mds_n60_curve": h3_curve_k,
            "shuffled_null_R3_stress_mean": round(sum(null_r3s) / len(null_r3s), 4),
            "shuffled_null_H3_rel_gain_mean_pct": round(sum(null_gains) / len(null_gains), 2),
            "law3_verdict": "PARTIAL_FALSIFICATION_HIGH_D_MIRAGE_SHUFFLED_NULL_GAINS_MORE_IN_H3",
        },
        "axiom4_bilipschitz_keller2016": {
            "n_smelled_molecules": len(valid_cids),
            "total_pairs": len(all_dc),
            "pearson_r_chem_vs_perc": round(r_cp, 4),
            "r2_chem_vs_perc": round(r_cp ** 2, 4),
            "human_split_half_median_d_cos": round(sh_med, 4),
            "human_split_half_mean_d_cos": round(sh_mean, 4),
            "est_full_sample_noise_floor_d_cos": round(sh_med * 0.5, 4),
            "exact_2d_stereoisomer_pairs": stereo_pairs,
            "activity_cliffs_count": len(cliffs),
            "top_5_cliffs": [(round(r, 2), round(dc, 3), round(dp, 3), a, b) for r, dc, dp, a, b in cliffs[:5]],
            "perceptual_twins_count": len(twins),
            "top_5_twins": [(round(r, 2), round(dc, 3), round(dp, 3), a, b) for r, dc, dp, a, b in twins[:5]],
            "musky_top12_equivalence_class": {
                "mean_chem_dist": round(obs_m_dc, 4),
                "null_chem_dist": f"{mn_dc:.4f} +/- {sd_dc:.4f}",
                "z_chem_dist": round((obs_m_dc - mn_dc) / max(sd_dc, 1e-12), 2),
                "mean_perc_cos_dist": round(obs_m_dp, 4),
                "null_perc_cos_dist": f"{mn_dp:.4f} +/- {sd_dp:.4f}",
                "z_perc_cos_dist": round((obs_m_dp - mn_dp) / max(sd_dp, 1e-12), 2),
            },
        },
    }


# =============================================================================
# MODULE 3: NON-ADDITIVE MIXTURE COLLAPSE (SNITZ 2013) + UMAMI SYNERGY
# =============================================================================
def run_module_3_nonadditive_synergy(data_dir: Path) -> dict[str, Any]:
    phys: dict[str, list[float]] = {}
    with (data_dir / "snitz_physics.csv").open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        _hdr = next(reader)
        for row in reader:
            cid = row[0]
            vals: list[float] = []
            for x in row[1:121]:
                try:
                    vals.append(float(x))
                except ValueError:
                    vals.append(0.0)
            phys[cid] = vals

    cids_p = list(phys.keys())
    d_p = len(phys[cids_p[0]])
    col_m = [sum(phys[c][j] for c in cids_p) / len(cids_p) for j in range(d_p)]
    col_s = [math.sqrt(sum((phys[c][j] - col_m[j]) ** 2 for c in cids_p) / len(cids_p)) for j in range(d_p)]
    keep = [j for j in range(d_p) if col_s[j] > 1e-6]
    phys_z = {c: [(phys[c][j] - col_m[j]) / col_s[j] for j in keep] for c in cids_p}

    y_all: list[float] = []
    s_pair: list[float] = []
    s_cent: list[float] = []
    s_ang: list[float] = []
    s_ov: list[float] = []
    s_nmin: list[float] = []
    raw_total_pairs = 0
    raw_disjoint_pairs = 0
    raw_disjoint_buckets: dict[tuple[int, int], list[float]] = collections.defaultdict(list)
    with (data_dir / "snitz_behavior.csv").open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            raw_total_pairs += 1
            A_raw = [c.strip() for c in r["StimulusA"].split(",") if c.strip()]
            B_raw = [c.strip() for c in r["StimulusB"].split(",") if c.strip()]
            y = float(r["Similarity"])
            if A_raw and B_raw and len(set(A_raw) & set(B_raw)) == 0:
                raw_disjoint_pairs += 1
                pair_card = (min(len(A_raw), len(B_raw)), max(len(A_raw), len(B_raw)))
                raw_disjoint_buckets[pair_card].append(y)

            A = [c for c in A_raw if c in phys_z]
            B = [c for c in B_raw if c in phys_z]
            if not A or not B:
                continue
            mpd = 0.0
            for a in A:
                za = phys_z[a]
                for b in B:
                    zb = phys_z[b]
                    mpd += math.sqrt(sum((u - v) ** 2 for u, v in zip(za, zb)))
            mpd /= len(A) * len(B)
            ca = [sum(phys_z[a][k] for a in A) / len(A) for k in range(len(keep))]
            cb = [sum(phys_z[b][k] for b in B) / len(B) for k in range(len(keep))]
            cd = math.sqrt(sum((u - v) ** 2 for u, v in zip(ca, cb)))
            na = math.sqrt(sum(u * u for u in ca))
            nb = math.sqrt(sum(v * v for v in cb))
            ang = math.acos(max(-1.0, min(1.0, sum(u * v for u, v in zip(ca, cb)) / (na * nb + 1e-12))))
            y_all.append(y)
            s_pair.append(-mpd)
            s_cent.append(-cd)
            s_ang.append(-ang)
            s_ov.append(len(set(A) & set(B)) / len(set(A) | set(B)))
            s_nmin.append(float(min(len(A), len(B))))

    idx_d = [i for i in range(len(y_all)) if s_ov[i] == 0.0]
    yd = [y_all[i] for i in idx_d]

    def perm_z(xs: list[float], ys: list[float], seed: int) -> tuple[float, float]:
        r_obs = pearson_r(xs, ys)
        rg = random.Random(seed)
        yp = ys[:]
        nulls: list[float] = []
        for _ in range(200):
            rg.shuffle(yp)
            nulls.append(pearson_r(xs, yp))
        m, s = mean_sd(nulls)
        return r_obs, (r_obs - m) / max(s, 1e-12)

    r_pair, z_pair = perm_z(s_pair, y_all, 11)
    r_cent, z_cent = perm_z(s_cent, y_all, 12)
    r_ang, z_ang = perm_z(s_ang, y_all, 13)
    rd_pair, zd_pair = perm_z([s_pair[i] for i in idx_d], yd, 14)
    rd_cent, zd_cent = perm_z([s_cent[i] for i in idx_d], yd, 15)
    rd_nmin, zd_nmin = perm_z([s_nmin[i] for i in idx_d], yd, 16)

    # Umami hT1R1/T1R3 Cooperative Allosteric Clamp (Zhang et al. 2008 PNAS primary empirical EC50s)
    # Chimeric hT1R1-2/rT1R3 (Fig. 2C): EC50(Glu) = 3.2 mM (0 IMP), 0.9 mM (0.1 mM IMP), 0.2 mM (1.0 mM IMP)
    # Wild-type hT1R1/T1R3 (Fig. 5E):   EC50(Glu) = 1.3 mM (0 IMP), 0.02 mM (1.0 mM IMP) -> 65x affinity boost!
    # Cooperative Hill-allosteric model: R(u,v) = u / (EC50(v) + u), where EC50(v) = K_u / (1 + alpha * v / K_v)
    # Note R(0, v) = 0 (IMP alone inactive!) -> additive baseline predicts R_add(u,v) = R(u,0) + R(0,v) = R(u,0)!
    u_grid = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]  # mM L-glutamate
    v_levels = [(0.0, 3.2), (0.1, 0.9), (1.0, 0.2)]  # (mM IMP, empirical Zhang 2008 Fig 2C EC50 mM)
    syn_mat: list[list[float]] = []
    max_syn_chi = 0.0
    for u in u_grid:
        r_u0 = u / (3.2 + u)
        row_s: list[float] = []
        for _v, ec50 in v_levels[1:]:
            r_uv = u / (ec50 + u)
            delta = r_uv - r_u0  # since R(0, v) = 0
            row_s.append(delta)
            if delta > max_syn_chi:
                max_syn_chi = delta
        syn_mat.append(row_s)

    # Exact 2x2 gram matrix SVD of syn_mat (8x2) to quantify rank-1 bilinear fraction!
    g00 = sum(r[0] * r[0] for r in syn_mat)
    g11 = sum(r[1] * r[1] for r in syn_mat)
    g01 = sum(r[0] * r[1] for r in syn_mat)
    tr = g00 + g11
    disc = math.sqrt(max(0.0, (g00 - g11) ** 2 + 4.0 * g01 * g01))
    lam1 = 0.5 * (tr + disc)
    rank1_frac = lam1 / max(tr, 1e-15)

    # Exact raw-stimulus zero-overlap cardinality buckets from snitz_behavior.csv
    key_buckets = ((1, 1), (1, 10), (1, 20), (1, 30), (10, 10), (20, 20), (30, 30), (40, 40))
    cardinality_bucket_stats: dict[str, dict[str, Any]] = {}
    for k_pair in key_buckets:
        vals_b = raw_disjoint_buckets.get(k_pair, [])
        if vals_b:
            mb, sb = mean_sd(vals_b)
            cardinality_bucket_stats[f"{k_pair[0]}_{k_pair[1]}"] = {
                "n_pairs": len(vals_b),
                "mean_similarity": round(mb, 2),
                "sd_similarity": round(sb, 2),
            }

    # WT hT1R1/T1R3 (Zhang 2008 Fig 5E): EC50 drops 1.3 mM -> 0.02 mM (65x) at 1 mM IMP!
    # Analytical peak super-additive residual at u* = sqrt(EC50_0 * EC50_1) = sqrt(1.3*0.02) = 0.1612 mM:
    u_star = math.sqrt(1.3 * 0.02)
    wt_peak_syn = (u_star / (0.02 + u_star)) - (u_star / (1.3 + u_star))

    return {
        "snitz_2013_olfactory_mixtures": {
            "n_raw_total_pairs": raw_total_pairs,
            "n_raw_disjoint_pairs": raw_disjoint_pairs,
            "n_total_pairs": len(y_all),
            "n_disjoint_pairs": len(idx_d),
            "raw_disjoint_cardinality_buckets": cardinality_bucket_stats,
            "all_pairs_additive_pairwise_r": round(r_pair, 4),
            "all_pairs_additive_pairwise_r2": round(r_pair ** 2, 4),
            "all_pairs_additive_pairwise_z": round(z_pair, 2),
            "all_pairs_nonadd_centroid_dist_r": round(r_cent, 4),
            "all_pairs_nonadd_centroid_dist_r2": round(r_cent ** 2, 4),
            "all_pairs_nonadd_centroid_dist_z": round(z_cent, 2),
            "all_pairs_nonadd_centroid_angle_r": round(r_ang, 4),
            "all_pairs_nonadd_centroid_angle_r2": round(r_ang ** 2, 4),
            "all_pairs_nonadd_centroid_angle_z": round(z_ang, 2),
            "r2_gain_ratio_nonadd_over_additive": round((r_ang ** 2) / max(r_pair ** 2, 1e-12), 2),
            "disjoint_only_additive_pairwise_r": round(rd_pair, 4),
            "disjoint_only_additive_pairwise_z": round(zd_pair, 2),
            "disjoint_only_nonadd_centroid_dist_r": round(rd_cent, 4),
            "disjoint_only_nonadd_centroid_dist_z": round(zd_cent, 2),
            "disjoint_only_min_size_convergence_r": round(rd_nmin, 4),
            "disjoint_only_min_size_convergence_z": round(zd_nmin, 2),
        },
        "umami_t1r1_t1r3_zhang2008_yamaguchi1967": {
            "source": "Zhang et al. 2008 PNAS (Fig 2C & 5E) + Yamaguchi 1967 J. Food Sci. (y = u + 1218*u*v in g/dL)",
            "chimeric_ec50_mM_at_0_0p1_1p0_IMP": [3.2, 0.9, 0.2],
            "chimeric_affinity_boost_1mM_IMP": 16.0,
            "chimeric_max_superadditive_residual": round(max_syn_chi, 4),
            "chimeric_synergy_matrix_rank1_energy_frac": round(rank1_frac, 4),
            "wt_ec50_mM_at_0_vs_1p0_IMP": [1.3, 0.02],
            "wt_affinity_boost_1mM_IMP": 65.0,
            "wt_peak_superadditive_residual_at_u_star": round(wt_peak_syn, 4),
            "wt_u_star_mM": round(u_star, 4),
            "wt_peak_fold_over_additive": round((u_star / (0.02 + u_star)) / (u_star / (1.3 + u_star)), 2),
        },
    }


# =============================================================================
# MODULE 5: PARAMETER-MATCHED CPU PILOT (EXP-PSYCHOPHYSICS-NN-TRANSFER)
# =============================================================================
def run_module_5_nn_transfer_pilot() -> dict[str, Any]:
    """5-seed parameter-matched CPU micro-pilot on two purely NON-BIOLOGICAL tasks:
      Task A (Non-Biological Cyclic Phase-Transport / Non-Transitive Routing, decoupled from Arm 4):
        Pairwise score y_ij = -1.5 * log1p(||x_i - x_j||) + 1.5 * tanh(0.6 * w_g . (x_j - x_i))
                              + (x_i^T J_4 x_j) / (1 + 0.15 * ||x_i - x_j||) + N(0, 0.05^2)
        with random rank-4 skew-symmetric J_4 != 0 (cyclic non-conservative field).
      Task B (Symmetric Euclidean Control — verifies ZERO degradation when curl=0):
        Pairwise score y_ij = -||x_i - x_j||_2 + N(0, 0.05^2).

    All 4 bilinear/metric operator heads have EXACTLY 36 trainable parameters (d=6):
      Arm 1 (Symmetric Metric):     s(x,y) = -||W(x - y)||_2           (6x6 = 36 params)
      Arm 2 (Metric + Tversky):     s(x,y) = -||W_5(x - y)||_2 + g.(y-x) (5x6 + 6 = 36 params)
      Arm 3 (Std Bilinear QK^T):    s(x,y) = (W_q x)^T (W_k y)         (3x6 + 3x6 = 36 params)
      Arm 4 (Hodge-Curl+Snowflake): s(x,y) = -||W_m(x-y)||_2^beta + g.(y-x) + (U x)^T J (U y)
                                    with W_m (3x6=18), g (6), U (2x6=12) -> 36 params!
                                    (fixed canonical symplectic J = [[0,1],[-1,0]], beta=0.55 fixed from LANL/Color Module 2b!)
    """
    d = 6
    n_train, n_test = 180, 120

    def make_dataset(task: str, seed: int) -> tuple[list[tuple[list[float], list[float], float]], list[tuple[list[float], list[float], float]]]:
        rg = random.Random(seed)
        wg = [rg.gauss(0.0, 0.35) for _ in range(d)]
        # Random rank-4 skew-symmetric J_true
        A1 = [rg.gauss(0.0, 0.7) for _ in range(d)]
        B1 = [rg.gauss(0.0, 0.7) for _ in range(d)]
        A2 = [rg.gauss(0.0, 0.4) for _ in range(d)]
        B2 = [rg.gauss(0.0, 0.4) for _ in range(d)]
        J_true = [[(A1[i] * B1[j] - B1[i] * A1[j]) + (A2[i] * B2[j] - B2[i] * A2[j]) for j in range(d)] for i in range(d)]

        def gen(m: int) -> list[tuple[list[float], list[float], float]]:
            rows: list[tuple[list[float], list[float], float]] = []
            for _ in range(m):
                x = [rg.gauss(0.0, 0.8) for _ in range(d)]
                y = [rg.gauss(0.0, 0.8) for _ in range(d)]
                dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(x, y)) + 1e-6)
                if task == "cyclic_transport":
                    # Decoupled non-Arm-4 generative benchmark:
                    #   - non-power-law concave logarithmic radial decay (-1.5 * log1p(dist)),
                    #   - nonlinear saturating drift (1.5 * tanh(0.6 * w.(y-x))),
                    #   - radially damped rank-4 rotational field (x^T J_4 y) / (1 + 0.15 * dist).
                    # None of the three terms belongs to Arm 4's parametric family (-dist^0.55, linear grad, rank-2 curl).
                    sym = -1.5 * math.log1p(dist)
                    grad = 1.5 * math.tanh(0.6 * sum(wg[k] * (y[k] - x[k]) for k in range(d)))
                    curl = sum(x[i] * J_true[i][j] * y[j] for i in range(d) for j in range(d)) / (1.0 + 0.15 * dist)
                    target = sym + grad + curl + rg.gauss(0.0, 0.05)
                else:
                    target = -dist + rg.gauss(0.0, 0.05)
                rows.append((x, y, target))
            return rows

        return gen(n_train), gen(n_test)

    def train_eval_arm(arm: str, train_data: list[tuple[list[float], list[float], float]], test_data: list[tuple[list[float], list[float], float]], seed: int) -> tuple[float, int]:
        rg = random.Random(seed + 1000)
        # Exact 36 parameters per arm!
        if arm == "arm1_sym_metric":
            W = [[rg.gauss(0.0, 0.3) for _ in range(d)] for _ in range(6)]
            n_params = 36
            lr = 0.04
            for _ in range(65):
                for x, y, tgt in train_data:
                    diff = [x[k] - y[k] for k in range(d)]
                    z = [sum(W[r][k] * diff[k] for k in range(d)) for r in range(6)]
                    dist = math.sqrt(sum(v * v for v in z) + 1e-6)
                    pred = -dist
                    err = pred - tgt
                    fac = -lr * err / dist
                    for r in range(6):
                        zr = z[r]
                        for k in range(d):
                            W[r][k] -= fac * zr * diff[k]
            mse = 0.0
            for x, y, tgt in test_data:
                diff = [x[k] - y[k] for k in range(d)]
                z = [sum(W[r][k] * diff[k] for k in range(d)) for r in range(6)]
                pred = -math.sqrt(sum(v * v for v in z) + 1e-6)
                mse += (pred - tgt) ** 2
            return mse / len(test_data), n_params

        if arm == "arm2_tversky_grad":
            W = [[rg.gauss(0.0, 0.3) for _ in range(d)] for _ in range(5)]
            g = [0.0] * d
            n_params = 36
            lr = 0.04
            for _ in range(65):
                for x, y, tgt in train_data:
                    diff = [x[k] - y[k] for k in range(d)]
                    z = [sum(W[r][k] * diff[k] for k in range(d)) for r in range(5)]
                    dist = math.sqrt(sum(v * v for v in z) + 1e-6)
                    pred = -dist + sum(g[k] * (-diff[k]) for k in range(d))
                    err = pred - tgt
                    fac = -lr * err / dist
                    for r in range(5):
                        zr = z[r]
                        for k in range(d):
                            W[r][k] -= fac * zr * diff[k]
                    for k in range(d):
                        g[k] -= lr * err * (-diff[k])
            mse = 0.0
            for x, y, tgt in test_data:
                diff = [x[k] - y[k] for k in range(d)]
                z = [sum(W[r][k] * diff[k] for k in range(d)) for r in range(5)]
                pred = -math.sqrt(sum(v * v for v in z) + 1e-6) + sum(g[k] * (-diff[k]) for k in range(d))
                mse += (pred - tgt) ** 2
            return mse / len(test_data), n_params

        if arm == "arm3_std_qk":
            Wq = [[rg.gauss(0.0, 0.3) for _ in range(d)] for _ in range(3)]
            Wk = [[rg.gauss(0.0, 0.3) for _ in range(d)] for _ in range(3)]
            n_params = 36
            lr = 0.015
            for _ in range(65):
                for x, y, tgt in train_data:
                    q = [sum(Wq[r][k] * x[k] for k in range(d)) for r in range(3)]
                    kv = [sum(Wk[r][k] * y[k] for k in range(d)) for r in range(3)]
                    pred = sum(q[r] * kv[r] for r in range(3))
                    err = max(-5.0, min(5.0, pred - tgt))
                    for r in range(3):
                        qr, kr = q[r], kv[r]
                        for k in range(d):
                            Wq[r][k] -= lr * err * kr * x[k]
                            Wk[r][k] -= lr * err * qr * y[k]
            mse = 0.0
            for x, y, tgt in test_data:
                q = [sum(Wq[r][k] * x[k] for k in range(d)) for r in range(3)]
                kv = [sum(Wk[r][k] * y[k] for k in range(d)) for r in range(3)]
                pred = sum(q[r] * kv[r] for r in range(3))
                mse += (pred - tgt) ** 2
            return mse / len(test_data), n_params

        # Arm 4: Organism-Discovered Hodge-Curl + Snowflake Operator (exact 36 params: 3x6 + 6 + 2x6)
        Wm = [[rg.gauss(0.0, 0.3) for _ in range(d)] for _ in range(3)]
        g = [0.0] * d
        U = [[rg.gauss(0.0, 0.3) for _ in range(d)] for _ in range(2)]
        beta = 0.55  # exact empirical LANL/Color optimum from Module 2b (not tuned on synthetic target)
        n_params = 36
        lr = 0.03
        for _ in range(65):
            for x, y, tgt in train_data:
                diff = [x[k] - y[k] for k in range(d)]
                z = [sum(Wm[r][k] * diff[k] for k in range(d)) for r in range(3)]
                dist2 = sum(v * v for v in z) + 1e-4
                dist = math.sqrt(dist2)
                sym = -(dist ** beta)
                grad_t = sum(g[k] * (-diff[k]) for k in range(d))
                u0x = sum(U[0][k] * x[k] for k in range(d))
                u1x = sum(U[1][k] * x[k] for k in range(d))
                u0y = sum(U[0][k] * y[k] for k in range(d))
                u1y = sum(U[1][k] * y[k] for k in range(d))
                # Canonical symplectic 2-form u(x)^T J u(y) = u0(x) u1(y) - u1(x) u0(y)
                curl_t = u0x * u1y - u1x * u0y
                pred = sym + grad_t + curl_t
                err = max(-5.0, min(5.0, pred - tgt))
                # d(sym)/dz_r = -beta * dist^(beta - 2) * z_r
                fac_m = -lr * err * beta * (dist ** (beta - 2.0))
                for r in range(3):
                    zr = z[r]
                    for k in range(d):
                        Wm[r][k] -= fac_m * zr * diff[k]
                for k in range(d):
                    g[k] -= lr * err * (-diff[k])
                    U[0][k] -= lr * err * (u1y * x[k] - u1x * y[k])
                    U[1][k] -= lr * err * (u0x * y[k] - u0y * x[k])
        mse = 0.0
        for x, y, tgt in test_data:
            diff = [x[k] - y[k] for k in range(d)]
            z = [sum(Wm[r][k] * diff[k] for k in range(d)) for r in range(3)]
            dist = math.sqrt(sum(v * v for v in z) + 1e-4)
            u0x = sum(U[0][k] * x[k] for k in range(d))
            u1x = sum(U[1][k] * x[k] for k in range(d))
            u0y = sum(U[0][k] * y[k] for k in range(d))
            u1y = sum(U[1][k] * y[k] for k in range(d))
            pred = -(dist ** beta) + sum(g[k] * (-diff[k]) for k in range(d)) + (u0x * u1y - u1x * u0y)
            mse += (pred - tgt) ** 2
        return mse / len(test_data), n_params

    arms = ("arm1_sym_metric", "arm2_tversky_grad", "arm3_std_qk", "arm4_hodge_curl_snowflake")
    summary: dict[str, Any] = {
        "benchmark_scope": "specification_matched_synthetic_benchmark_check",
        "params_per_arm": 36,
        "arm4_beta": 0.55,
        "arm4_beta_source": "empirical_lanl_color_module2b_optimum",
        "cyclic_transport_generator": "non_arm4_decoupled_log1p_radial_tanh_drift_damped_rank4_curl",
        "seeds": [0, 1, 2, 3, 4],
        "tasks": {},
    }
    for task in ("cyclic_transport", "symmetric_control"):
        res_t: dict[str, Any] = {}
        for arm in arms:
            mses: list[float] = []
            for sd in range(5):
                tr, te = make_dataset(task, seed=500 + sd)
                mse, _np = train_eval_arm(arm, tr, te, seed=sd)
                mses.append(mse)
            m, s = mean_sd(mses)
            res_t[arm] = {"test_mse_mean": round(m, 4), "test_mse_sd": round(s, 4), "per_seed": [round(x, 4) for x in mses]}
        # Paired win rate & honest MSE ratios of Arm 4 vs ALL baselines (Arm 1, Arm 2, Arm 3)
        a4 = res_t["arm4_hodge_curl_snowflake"]["per_seed"]
        a4_mean = res_t["arm4_hodge_curl_snowflake"]["test_mse_mean"]
        res_t["arm4_wins_vs_arm1_sym_metric"] = sum(1 for x, y in zip(a4, res_t["arm1_sym_metric"]["per_seed"]) if x < y)
        res_t["arm4_wins_vs_arm2_tversky"] = sum(1 for x, y in zip(a4, res_t["arm2_tversky_grad"]["per_seed"]) if x < y)
        res_t["arm4_wins_vs_arm3_std_qk"] = sum(1 for x, y in zip(a4, res_t["arm3_std_qk"]["per_seed"]) if x < y)
        res_t["arm4_mse_ratio_vs_all_baselines"] = {
            "arm1_over_arm4": round(res_t["arm1_sym_metric"]["test_mse_mean"] / max(a4_mean, 1e-12), 4),
            "arm2_over_arm4": round(res_t["arm2_tversky_grad"]["test_mse_mean"] / max(a4_mean, 1e-12), 4),
            "arm3_over_arm4": round(res_t["arm3_std_qk"]["test_mse_mean"] / max(a4_mean, 1e-12), 4),
        }
        summary["tasks"][task] = res_t
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inverse-Psychophysics Empirical Residual Probe (CPU-only).")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing pinned psychophysics datasets (default: $PSYCHOPHYSICS_DATA_DIR or ./data)",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading missing open-licensed datasets before fail-closed SHA-256 verification",
    )
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    data_dir = resolve_data_dir(args.data_dir)
    receipts = ensure_data(data_dir, allow_download=bool(args.allow_download))
    m2a = run_module_2a_quasimetric(data_dir)
    m2b = run_module_2b_lanl_color(data_dir)
    m14 = run_modules_1_and_4_keller(data_dir)
    m3 = run_module_3_nonadditive_synergy(data_dir)
    m5 = run_module_5_nn_transfer_pilot()
    elapsed = round(time.monotonic() - t0, 2)

    payload = _sanitize_json_value({
        "schema": "aletheia.inverse_psychophysics_residual.v2",
        "dataset_receipts": receipts,
        "axiom1_hyperbolic": m14["axiom1_hyperbolic_keller2016"],
        "axiom2a_quasimetric_hodge_curl": m2a,
        "axiom2b_nonriemannian_snowflake": m2b,
        "axiom3_nonadditive_synergy": m3,
        "axiom4_structural_discontinuities": m14["axiom4_bilipschitz_keller2016"],
        "module5_nn_transfer_cpu_pilot": m5,
    })
    OUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    # Concise stdout summary
    r57 = m2a["rothkopf_1957"]
    w67 = m2a["wish_1967"]
    print(f"=== INVERSE-PSYCHOPHYSICS RESIDUAL PROBE DONE ({elapsed:.2f}s, 0 GPU) ===")
    print(
        f"[Ax1 Hyperbolic Keller2016] R^3={payload['axiom1_hyperbolic']['mds_n60_R3_stress']} -> "
        f"H^3={payload['axiom1_hyperbolic']['mds_n60_best_H3_stress']} "
        f"(gain={payload['axiom1_hyperbolic']['mds_n60_H3_rel_gain_pct']:+.2f}% vs shuffled null "
        f"{payload['axiom1_hyperbolic']['shuffled_null_H3_rel_gain_mean_pct']:+.2f}%) => {payload['axiom1_hyperbolic']['law3_verdict']}"
    )
    print(
        f"[Ax2a Hodge Curl Rothkopf57] asym={r57['asym_ratio_F']} | grad={r57['grad_var_pct']}% curl={r57['curl_var_pct']}% | "
        f"vs Tversky+Bin z={r57['curl_vs_tversky_bin_null']['z']} | post-LogTversky chi2/df={r57['nonlinear_logistic_tversky_mle']['chi2_per_df']} "
        f"(WH z={r57['nonlinear_logistic_tversky_mle']['z_chi2']}, log10p={r57['nonlinear_logistic_tversky_mle']['exact_chi2_log10_p']}) | "
        f"Z rank-2 symplectic z={r57['post_logtv_Z_rank2_symplectic']['z_score']} | "
        f"iso-dur H(B,L,V)={r57['iso_duration_witness_BLV']['H_signed_3cycle']:+.3f}"
    )
    print(
        f"[Ax2a Hodge Curl Wish67]     asym={w67['asym_ratio_F']} | grad={w67['grad_var_pct']}% curl={w67['curl_var_pct']}% | "
        f"vs Tversky+Bin z={w67['curl_vs_tversky_bin_null']['z']} | post-LogTversky chi2/df={w67['nonlinear_logistic_tversky_mle']['chi2_per_df']} "
        f"(WH z={w67['nonlinear_logistic_tversky_mle']['z_chi2']}, log10p={w67['nonlinear_logistic_tversky_mle']['exact_chi2_log10_p']}) | "
        f"raw rank-2 z={w67['raw_curl_rank2_symplectic']['z_score']}"
    )
    print(
        f"[Ax2b Non-Riem LANL Color]  n={m2b['total_human_trials']} trials | beta=1 NLL={m2b['riemannian_beta1_nll']} vs "
        f"beta={m2b['best_snowflake_beta']} NLL={m2b['best_snowflake_nll']} | LRT 2dLogL={m2b['lrt_2dlogL_vs_nonparam_riemannian']} "
        f"(z={m2b['equiv_chi2_1_z']}, null max={m2b['parametric_riemannian_null_lrt_max']})"
    )
    sn = m3["snitz_2013_olfactory_mixtures"]
    um = m3["umami_t1r1_t1r3_zhang2008_yamaguchi1967"]
    bk = sn["raw_disjoint_cardinality_buckets"]
    print(
        f"[Ax3 Non-Add Snitz2013]     additive R^2={sn['all_pairs_additive_pairwise_r2']} vs non-add angle R^2={sn['all_pairs_nonadd_centroid_angle_r2']} "
        f"({sn['r2_gain_ratio_nonadd_over_additive']}x); disjoint min-size r={sn['disjoint_only_min_size_convergence_r']} (z={sn['disjoint_only_min_size_convergence_z']}); "
        f"raw disjoint buckets (1,1)={bk['1_1']['mean_similarity']} (1,20)={bk['1_20']['mean_similarity']} (30,30)={bk['30_30']['mean_similarity']}"
    )
    print(
        f"[Ax3 Umami T1R1/T1R3]       WT EC50 1.3->0.02 mM (65x), peak super-add={um['wt_peak_superadditive_residual_at_u_star']} "
        f"({um['wt_peak_fold_over_additive']}x additive), rank-1 energy={um['chimeric_synergy_matrix_rank1_energy_frac']}"
    )
    ax4 = payload["axiom4_structural_discontinuities"]
    print(
        f"[Ax4 Bi-Lipschitz Keller16] r(chem,perc)={ax4['pearson_r_chem_vs_perc']} (R^2={ax4['r2_chem_vs_perc']}), "
        f"cliffs={ax4['activity_cliffs_count']}, twins={ax4['perceptual_twins_count']}, "
        f"musky12 z_chem={ax4['musky_top12_equivalence_class']['z_chem_dist']} vs z_perc={ax4['musky_top12_equivalence_class']['z_perc_cos_dist']}"
    )
    ct = m5["tasks"]["cyclic_transport"]
    sc = m5["tasks"]["symmetric_control"]
    print(
        f"[Mod5 SynthCheck 36p 5sd]   Cyclic MSE (decoupled, beta=0.55): Arm1(Sym)={ct['arm1_sym_metric']['test_mse_mean']}, "
        f"Arm2(Tversky)={ct['arm2_tversky_grad']['test_mse_mean']}, Arm3(StdQK)={ct['arm3_std_qk']['test_mse_mean']}, "
        f"Arm4(HodgeCurl+Snow)={ct['arm4_hodge_curl_snowflake']['test_mse_mean']} "
        f"(wins={ct['arm4_wins_vs_arm1_sym_metric']}/5 vs Sym, {ct['arm4_wins_vs_arm2_tversky']}/5 vs Tversky, {ct['arm4_wins_vs_arm3_std_qk']}/5 vs QK)"
    )
    print(
        f"[Mod5 Sym Control 36p 5sd]  SymMSE: Arm1={sc['arm1_sym_metric']['test_mse_mean']}, "
        f"Arm2={sc['arm2_tversky_grad']['test_mse_mean']}, Arm3(StdQK)={sc['arm3_std_qk']['test_mse_mean']}, "
        f"Arm4(HodgeCurl+Snow)={sc['arm4_hodge_curl_snowflake']['test_mse_mean']} "
        f"(wins={sc['arm4_wins_vs_arm1_sym_metric']}/5 vs Sym, {sc['arm4_wins_vs_arm2_tversky']}/5 vs Tversky, {sc['arm4_wins_vs_arm3_std_qk']}/5 vs QK)"
    )
    print(f"Results written to {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
