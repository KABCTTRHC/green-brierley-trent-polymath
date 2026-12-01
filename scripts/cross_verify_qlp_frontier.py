#!/usr/bin/env python3
"""
scripts/cross_verify_qlp_frontier.py

Independent high-precision (60-digit mpmath + exact integer / Fraction) cross-verifier
for JSONL artifacts emitted by `qlp_frontier` (schema: `qlp_frontier.v1`).

Dependencies:
  pip install mpmath

Verification layers (zero shared solver shortcuts):
 1. Canonical FIPS 180-4 SHA-256 tamper verification over all logged fields.
 2. Exact integer parsing of both `binary_rows` and `quaternary_pair` with full
    Gray-bijection cross-check and chirality (non-reversibility) audit.
 3. Direct O(ell^2) exact Gaussian-integer periodic autocorrelation across all
    lags 1..ell-1 (explicitly verifying Hermitian symmetry) + exact energy &
    imaginary-lag norm audit.
 4. Exact coset-projected cyclic compression residual across all proper divisors.
 5. 60-digit `mpmath` direct complex DFT (Re^2 + Im^2) quantifying exact absolute
    and relative Q30 spectral drift, discrete Parseval residual (< 1e-45), and
    naive real-only vs full complex spectral aliasing gap.
 6. Exact integer constructive lift on every `PASS_CERTIFIED` record to both
    the (2*ell + 2) Quaternary Hadamard matrix Q and (4*ell + 4) Real +-1
    Hadamard matrix H, checking Q*Q^* == (2*ell+2)*I and H*H^T == (4*ell+4)*I,
    plus optional `.txt` Hadamard/QLP witness export (`--witness-dir`) and
    machine-readable `.json` audit summary export (`--report-json`).
 7. Built-in `--selftest` exercising positive certification, SHA-256 tamper,
    Q30 spectral drift, cooling undershoot, false-positive status forgery, and
    the ell = 4 imaginary-lag alias trap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import mpmath as mp
except ImportError as exc:
    sys.stderr.write(
        "ERROR: missing dependency `mpmath`. Install with: pip install mpmath\n"
    )
    raise SystemExit(2) from exc

EXPECTED_SCHEMA = "qlp_frontier.v1"
Q30_SCALE = 1 << 30
SPEC_TOL_Q30 = 1 << 14
PARSEVAL_CEIL = mp.mpf("1e-45")
CERT_SPEC_CEIL = mp.mpf("1e-45")

mp.mp.dps = 65

QUAT_MAP: Dict[str, Tuple[int, int]] = {
    "1": (1, 0),
    "-": (-1, 0),
    "i": (0, 1),
    "j": (0, -1),
}


def compute_canonical_sha256(rec: dict) -> str:
    r2_csv = ",".join(str(x) for x in rec["r2_half_lags"])
    i2_csv = ",".join(str(x) for x in rec["i2_half_lags"])
    is_chiral_str = "true" if rec["is_chiral_non_reversible"] else "false"
    payload = (
        f"{rec['schema']}|{rec['record_id']}|{rec['ell']}|{rec['hadamard_order']}|"
        f"{rec['seed']}|{rec['mode']}|{rec['replicas']}|{rec['sweeps']}|{rec['reheats']}|"
        f"{rec['t_start_q16']}|{rec['t_end_q16']}|{rec['final_t_q16']}|"
        f"{rec['moves_done']}|{rec['replica_swaps_accepted']}|{rec['replica_swaps_attempted']}|"
        f"{rec['near_miss_threshold']}|{rec['status']}|{rec['energy']}|"
        f"{r2_csv}|{i2_csv}|{rec['non_reversible_im_norm_sq']}|{is_chiral_str}|"
        f"{rec['dc_norm_sq']}|{rec['nyquist_norm_sq']}|{rec['compression_residual_sum']}|"
        f"{rec['max_single_psd_q30']}|{rec['max_complex_spec_dev_q30']}|"
        f"{rec['real_only_spec_dev_q30']}|{rec['binary_rows']}|{rec['quaternary_pair']}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_binary_rows(raw: str, ell: int) -> List[List[int]]:
    parts = raw.split(";")
    if len(parts) != 4:
        raise ValueError(f"expected 4 binary rows, got {len(parts)}")
    rows: List[List[int]] = []
    for r_idx, part in enumerate(parts):
        if len(part) != ell:
            raise ValueError(f"binary row {r_idx} len {len(part)} != {ell}")
        row: List[int] = []
        for pos, ch in enumerate(part):
            if ch == "+":
                row.append(1)
            elif ch == "-":
                row.append(-1)
            else:
                raise ValueError(f"illegal binary char {ch!r} at row {r_idx}[{pos}]")
        rows.append(row)
    return rows


def parse_quaternary_pair(
    raw: str, ell: int
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    parts = raw.split(";")
    if len(parts) != 2:
        raise ValueError(f"expected 2 quaternary sequences, got {len(parts)}")
    seqs: List[List[Tuple[int, int]]] = []
    for s_idx, part in enumerate(parts):
        if len(part) != ell:
            raise ValueError(f"quaternary seq {s_idx} len {len(part)} != {ell}")
        seq: List[Tuple[int, int]] = []
        for pos, ch in enumerate(part):
            if ch not in QUAT_MAP:
                raise ValueError(f"illegal quaternary char {ch!r} at seq {s_idx}[{pos}]")
            seq.append(QUAT_MAP[ch])
        seqs.append(seq)
    return seqs[0], seqs[1]


def is_reversible_seq(seq: List[Tuple[int, int]]) -> bool:
    ell = len(seq)
    for c in range(ell):
        if all(seq[j] == seq[(c - j) % ell] for j in range(ell)):
            return True
    return False


def gauss_mul_conj(x: Tuple[int, int], y: Tuple[int, int]) -> Tuple[int, int]:
    return (x[0] * y[0] + x[1] * y[1], x[1] * y[0] - x[0] * y[1])


def gauss_mul(x: Tuple[int, int], y: Tuple[int, int]) -> Tuple[int, int]:
    return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])


def build_and_verify_hadamard_lift_exact(
    a_in: List[Tuple[int, int]], b_in: List[Tuple[int, int]]
) -> Tuple[List[str], Optional[List[List[int]]]]:
    errs: List[str] = []
    ell = len(a_in)
    a = list(a_in)
    b = list(b_in)

    sa = (sum(x[0] for x in a), sum(x[1] for x in a))
    sb = (sum(x[0] for x in b), sum(x[1] for x in b))
    na = sa[0] * sa[0] + sa[1] * sa[1]
    nb = sb[0] * sb[0] + sb[1] * sb[1]
    if na + nb != 2:
        return [f"cannot lift: |sum A|^2 + |sum B|^2 = {na + nb} != 2"], None
    if na == 2 and nb == 0:
        a, b = b, a
        sb = (sum(x[0] for x in b), sum(x[1] for x in b))

    norm_map = {
        (1, 1): (1, 0),
        (-1, 1): (0, -1),
        (-1, -1): (-1, 0),
        (1, -1): (0, 1),
    }
    if sb not in norm_map:
        return [f"unexpected sum(B)={sb} for lift normalization"], None
    u_rot = norm_map[sb]
    b = [gauss_mul(u_rot, x) for x in b]

    q_ord = 2 * ell + 2
    q_mat: List[List[Tuple[int, int]]] = [[(0, 0)] * q_ord for _ in range(q_ord)]
    for u in range(ell):
        for v in range(ell):
            q_mat[u][v] = a[(v - u) % ell]
            q_mat[u][ell + v] = b[(v - u) % ell]
            cb_vu = b[(u - v) % ell]
            ca_vu = a[(u - v) % ell]
            q_mat[ell + u][v] = (-cb_vu[0], cb_vu[1])
            q_mat[ell + u][ell + v] = (ca_vu[0], -ca_vu[1])
        q_mat[u][2 * ell] = (1, 0)
        q_mat[u][2 * ell + 1] = (1, 0)
        q_mat[ell + u][2 * ell] = (1, 0)
        q_mat[ell + u][2 * ell + 1] = (-1, 0)
        q_mat[2 * ell][u] = (1, 0)
        q_mat[2 * ell][ell + u] = (1, 0)
        q_mat[2 * ell + 1][u] = (0, -1)
        q_mat[2 * ell + 1][ell + u] = (0, 1)
    q_mat[2 * ell][2 * ell] = (0, 1)
    q_mat[2 * ell][2 * ell + 1] = (-1, 0)
    q_mat[2 * ell + 1][2 * ell] = (0, -1)
    q_mat[2 * ell + 1][2 * ell + 1] = (-1, 0)

    for r1 in range(q_ord):
        for r2 in range(r1, q_ord):
            re_dot = 0
            im_dot = 0
            for c in range(q_ord):
                pr, pi = gauss_mul_conj(q_mat[r1][c], q_mat[r2][c])
                re_dot += pr
                im_dot += pi
            want = q_ord if r1 == r2 else 0
            if re_dot != want or im_dot != 0:
                errs.append(
                    f"Quaternary Hadamard({q_ord}) fail at ({r1},{r2}): ({re_dot},{im_dot}) != ({want},0)"
                )
                return errs, None

    h_ord = 4 * ell + 4
    h_mat: List[List[int]] = [[0] * h_ord for _ in range(h_ord)]
    for r in range(q_ord):
        for c in range(q_ord):
            qr, qi = q_mat[r][c]
            x_rc = qr - qi
            y_rc = qr + qi
            if x_rc not in (-1, 1) or y_rc not in (-1, 1):
                errs.append(f"non-binary entry ({x_rc},{y_rc}) in H at ({r},{c})")
                return errs, None
            h_mat[r][c] = x_rc
            h_mat[r][q_ord + c] = y_rc
            h_mat[q_ord + r][c] = -y_rc
            h_mat[q_ord + r][q_ord + c] = x_rc

    for i in range(h_ord):
        row_i = h_mat[i]
        for j in range(i, h_ord):
            row_j = h_mat[j]
            dot = sum(a_k * b_k for a_k, b_k in zip(row_i, row_j))
            want = h_ord if i == j else 0
            if dot != want:
                errs.append(f"Real Hadamard({h_ord}) fail at ({i},{j}): {dot} != {want}")
                return errs, None

    return errs, h_mat


def direct_coset_compression_residual(
    a_seq: List[Tuple[int, int]], b_seq: List[Tuple[int, int]]
) -> int:
    ell = len(a_seq)
    total_res = 0
    for d in range(2, ell):
        if ell % d != 0:
            continue
        m_len = ell // d
        comp_a = [[0, 0] for _ in range(m_len)]
        comp_b = [[0, 0] for _ in range(m_len)]
        for idx in range(ell):
            bucket = idx % m_len
            comp_a[bucket][0] += a_seq[idx][0]
            comp_a[bucket][1] += a_seq[idx][1]
            comp_b[bucket][0] += b_seq[idx][0]
            comp_b[bucket][1] += b_seq[idx][1]

        target_neg = 2 * d
        for s in range(1, m_len):
            re_s = 0
            im_s = 0
            for u in range(m_len):
                v = (u + s) % m_len
                re_s += comp_a[u][0] * comp_a[v][0] + comp_a[u][1] * comp_a[v][1]
                im_s += comp_a[u][1] * comp_a[v][0] - comp_a[u][0] * comp_a[v][1]
                re_s += comp_b[u][0] * comp_b[v][0] + comp_b[u][1] * comp_b[v][1]
                im_s += comp_b[u][1] * comp_b[v][0] - comp_b[u][0] * comp_b[v][1]
            total_res += (re_s + target_neg) ** 2 + im_s ** 2
    return total_res


def evaluate_mpmath_spectral(
    a_seq: List[Tuple[int, int]],
    b_seq: List[Tuple[int, int]],
    paf_sum: List[Tuple[int, int]],
) -> Tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
    ell = len(a_seq)
    half = ell // 2
    two_pi_over_l = (mp.mpf(2) * mp.pi) / mp.mpf(ell)
    target_val = mp.mpf(2 * ell + 2)

    max_single_psd = mp.mpf(0)
    max_complex_dev = mp.mpf(0)
    max_real_only_dev = mp.mpf(0)
    parseval_sum = mp.mpf(0)

    for m in range(ell):
        ar = mp.mpf(0)
        ai = mp.mpf(0)
        br = mp.mpf(0)
        bi = mp.mpf(0)
        for j in range(ell):
            theta = two_pi_over_l * mp.mpf((m * j) % ell)
            c = mp.cos(theta)
            s = mp.sin(theta)
            xr, xi = a_seq[j]
            yr, yi = b_seq[j]
            # (x_r + i x_i) * (cos - i sin) = (x_r cos + x_i sin) + i (x_i cos - x_r sin)
            ar += mp.mpf(xr) * c + mp.mpf(xi) * s
            ai += mp.mpf(xi) * c - mp.mpf(xr) * s
            br += mp.mpf(yr) * c + mp.mpf(yi) * s
            bi += mp.mpf(yi) * c - mp.mpf(yr) * s

        pa = ar * ar + ai * ai
        pb = br * br + bi * bi
        parseval_sum += pa + pb

        if m >= 1:
            if pa > max_single_psd:
                max_single_psd = pa
            if pb > max_single_psd:
                max_single_psd = pb
            c_dev = abs((pa + pb) - target_val)
            if c_dev > max_complex_dev:
                max_complex_dev = c_dev

            # Exact real-only cosine sum (ignoring imaginary cross-correlation lags)
            real_tot = mp.mpf(2 * ell)
            for k in range(1, half):
                theta_k = two_pi_over_l * mp.mpf((m * k) % ell)
                real_tot += mp.mpf(2 * paf_sum[k - 1][0]) * mp.cos(theta_k)
            sign_h = mp.mpf(1 if (m % 2 == 0) else -1)
            real_tot += mp.mpf(paf_sum[half - 1][0]) * sign_h
            r_dev = abs(real_tot - target_val)
            if r_dev > max_real_only_dev:
                max_real_only_dev = r_dev

    parseval_err = abs(parseval_sum - mp.mpf(2 * ell * ell))
    return max_single_psd, max_complex_dev, max_real_only_dev, parseval_err


def audit_record_high_precision(
    rec: dict, witness_dir: Optional[Path] = None
) -> Tuple[List[str], dict]:
    errs: List[str] = []
    metrics = {
        "abs_drift": mp.mpf("0"),
        "rel_drift": mp.mpf("0"),
        "parseval_err": mp.mpf("0"),
        "alias_gap": mp.mpf("0"),
        "witness_saved": None,
    }

    if rec.get("schema") != EXPECTED_SCHEMA:
        errs.append(f"schema mismatch: {rec.get('schema')!r} != {EXPECTED_SCHEMA!r}")

    ell = rec.get("ell")
    if not isinstance(ell, int) or ell < 2 or ell > 120 or (ell & 1) != 0:
        errs.append(f"invalid even length ell={ell!r}")
        return errs, metrics

    if rec.get("hadamard_order") != 4 * ell + 4:
        errs.append(f"hadamard_order mismatch: {rec.get('hadamard_order')} != {4 * ell + 4}")

    want_sha = compute_canonical_sha256(rec)
    if rec.get("record_sha256") != want_sha:
        errs.append(f"SHA-256 mismatch: {rec.get('record_sha256')} != {want_sha}")

    t_s = rec["t_start_q16"]
    t_e = rec["t_end_q16"]
    t_f = rec["final_t_q16"]
    if t_s <= 0 or t_e <= 0 or t_e > t_s or not (t_e <= t_f <= t_s):
        errs.append(f"cooling bound breach: final={t_f} outside [{t_e}, {t_s}]")
    if rec["replica_swaps_accepted"] > rec["replica_swaps_attempted"]:
        errs.append("replica_swaps_accepted > replica_swaps_attempted")
    for field in (
        "energy",
        "non_reversible_im_norm_sq",
        "compression_residual_sum",
        "max_single_psd_q30",
        "max_complex_spec_dev_q30",
        "real_only_spec_dev_q30",
    ):
        if rec[field] < 0:
            errs.append(f"negative field {field}={rec[field]} (wrap anomaly)")

    try:
        rows = parse_binary_rows(rec["binary_rows"], ell)
        a_seq, b_seq = parse_quaternary_pair(rec["quaternary_pair"], ell)
    except ValueError as exc:
        errs.append(str(exc))
        return errs, metrics

    for j in range(ell):
        wa = (Fraction(rows[0][j] + rows[1][j], 2), Fraction(rows[0][j] - rows[1][j], 2))
        wb = (Fraction(rows[2][j] + rows[3][j], 2), Fraction(rows[2][j] - rows[3][j], 2))
        if (Fraction(a_seq[j][0]), Fraction(a_seq[j][1])) != wa or (
            Fraction(b_seq[j][0]),
            Fraction(b_seq[j][1]),
        ) != wb:
            errs.append(f"Gray bijection mismatch at index {j}")
            break

    sa = (sum(x[0] for x in a_seq), sum(x[1] for x in a_seq))
    sb = (sum(x[0] for x in b_seq), sum(x[1] for x in b_seq))
    dc_exact = sa[0] * sa[0] + sa[1] * sa[1] + sb[0] * sb[0] + sb[1] * sb[1]

    na = (
        sum((1 if (j & 1) == 0 else -1) * a_seq[j][0] for j in range(ell)),
        sum((1 if (j & 1) == 0 else -1) * a_seq[j][1] for j in range(ell)),
    )
    nb = (
        sum((1 if (j & 1) == 0 else -1) * b_seq[j][0] for j in range(ell)),
        sum((1 if (j & 1) == 0 else -1) * b_seq[j][1] for j in range(ell)),
    )
    nyq_exact = na[0] * na[0] + na[1] * na[1] + nb[0] * nb[0] + nb[1] * nb[1]
    target_nyq = 2 * ell + 2

    if dc_exact != rec["dc_norm_sq"]:
        errs.append(f"dc_norm_sq mismatch: {rec['dc_norm_sq']} != {dc_exact}")
    if nyq_exact != rec["nyquist_norm_sq"]:
        errs.append(f"nyquist_norm_sq mismatch: {rec['nyquist_norm_sq']} != {nyq_exact}")
    if rec["mode"] not in ("parity_kawasaki", "replica_tempering", "coset10_pt", "coset14_pt", "free_spins"): errs.append(f"unknown mode {rec.get('mode')!r}")
    if rec["mode"] in ("parity_kawasaki", "replica_tempering", "coset10_pt", "coset14_pt"):
        if dc_exact != 2 or nyq_exact != target_nyq:
            errs.append(
                f"manifold conservation breach under {rec['mode']}: dc={dc_exact}, nyq={nyq_exact}"
            )

    want_chiral = not (is_reversible_seq(a_seq) and is_reversible_seq(b_seq))
    if rec["is_chiral_non_reversible"] != want_chiral:
        errs.append(
            f"is_chiral_non_reversible mismatch: {rec['is_chiral_non_reversible']} != {want_chiral}"
        )

    half = ell // 2
    paf_sum: List[Tuple[int, int]] = []
    exact_energy = 0
    exact_im_norm = 0
    for k in range(1, ell):
        re_k = 0
        im_k = 0
        for j in range(ell):
            u = (j + k) % ell
            ar, ai = gauss_mul_conj(a_seq[j], a_seq[u])
            br, bi = gauss_mul_conj(b_seq[j], b_seq[u])
            re_k += ar + br
            im_k += ai + bi
        paf_sum.append((re_k, im_k))
        exact_energy += (re_k + 2) ** 2 + im_k ** 2
        exact_im_norm += im_k ** 2

    # Explicitly verify Hermitian symmetry PAF(ell - k) == conj(PAF(k))
    for k in range(1, ell):
        rk, ik = paf_sum[k - 1]
        rs, isym = paf_sum[ell - k - 1]
        if rk != rs or ik != -isym:
            errs.append(f"Hermitian PAF symmetry violated at lag {k}")
            break

    if exact_energy != rec["energy"]:
        errs.append(f"energy mismatch: logged {rec['energy']} != exact {exact_energy}")
    if exact_im_norm != rec["non_reversible_im_norm_sq"]:
        errs.append(
            f"non_reversible_im_norm_sq mismatch: logged {rec['non_reversible_im_norm_sq']} != exact {exact_im_norm}"
        )

    want_r2 = [2 * paf_sum[k - 1][0] for k in range(1, half + 1)]
    want_i2 = [2 * paf_sum[k - 1][1] for k in range(1, half)]
    if rec["r2_half_lags"] != want_r2:
        errs.append(f"r2_half_lags mismatch: {rec['r2_half_lags']} != {want_r2}")
    if rec["i2_half_lags"] != want_i2:
        errs.append(f"i2_half_lags mismatch: {rec['i2_half_lags']} != {want_i2}")

    # Coset-projected cyclic compression residual
    comp_exact = direct_coset_compression_residual(a_seq, b_seq)
    if comp_exact != rec["compression_residual_sum"]:
        errs.append(
            f"compression_residual_sum mismatch: {rec['compression_residual_sum']} != {comp_exact}"
        )

    # 60-digit mpmath DFT vs Rust Q30 spectral values
    mp_single, mp_c_dev, mp_r_dev, parseval_err = evaluate_mpmath_spectral(
        a_seq, b_seq, paf_sum
    )
    rust_single = mp.mpf(rec["max_single_psd_q30"]) / mp.mpf(Q30_SCALE)
    rust_c_dev = mp.mpf(rec["max_complex_spec_dev_q30"]) / mp.mpf(Q30_SCALE)
    rust_r_dev = mp.mpf(rec["real_only_spec_dev_q30"]) / mp.mpf(Q30_SCALE)

    drift_single = abs(rust_single - mp_single)
    drift_c_dev = abs(rust_c_dev - mp_c_dev)
    drift_r_dev = abs(rust_r_dev - mp_r_dev)
    abs_drift = max(drift_single, drift_c_dev, drift_r_dev)
    denom = max(mp.mpf(target_nyq), mp_single, mp_c_dev, mp.mpf(1))
    rel_drift = abs_drift / denom
    alias_gap = abs(mp_c_dev - mp_r_dev)

    metrics["abs_drift"] = abs_drift
    metrics["rel_drift"] = rel_drift
    metrics["parseval_err"] = parseval_err
    metrics["alias_gap"] = alias_gap

    # Analytical Q30 drift ceiling: (8 * ell^2 + 32) / 2^30
    drift_ceil = mp.mpf(8 * ell * ell + 32) / mp.mpf(Q30_SCALE)
    if abs_drift > drift_ceil:
        errs.append(
            f"Q30 spectral drift {mp.nstr(abs_drift, 4)} exceeds analytical ceiling {mp.nstr(drift_ceil, 4)}"
        )
    if parseval_err > PARSEVAL_CEIL:
        errs.append(
            f"60-digit Parseval error {mp.nstr(parseval_err, 4)} exceeds {mp.nstr(PARSEVAL_CEIL, 4)}"
        )

    # Classification & constructive Hadamard lift check
    psd_limit_q30 = (target_nyq << 30) + SPEC_TOL_Q30
    expected_status = (
        "PASS_CERTIFIED"
        if (
            rec["energy"] == 0
            and dc_exact == 2
            and nyq_exact == target_nyq
            and comp_exact == 0
            and rec["max_complex_spec_dev_q30"] <= SPEC_TOL_Q30
            and rec["max_single_psd_q30"] <= psd_limit_q30
        )
        else (
            "BOUNDARY_NEAR_MISS"
            if rec["energy"] <= rec["near_miss_threshold"]
            else "HARD_FAILURE"
        )
    )
    if rec["status"] != expected_status:
        errs.append(
            f"status misclassification: logged {rec['status']!r} != expected {expected_status!r}"
        )

    if rec["status"] == "PASS_CERTIFIED":
        if all(x == a_seq[0] for x in a_seq) and all(y == b_seq[0] for y in b_seq):
            errs.append("degenerate all-constant sequence claimed PASS_CERTIFIED")
        if mp_c_dev > CERT_SPEC_CEIL:
            errs.append(
                f"60-digit certified spectral deviation {mp.nstr(mp_c_dev, 4)} exceeds {mp.nstr(CERT_SPEC_CEIL, 4)}"
            )
        lift_errs, h_mat = build_and_verify_hadamard_lift_exact(a_seq, b_seq)
        errs.extend(lift_errs)
        if not lift_errs and h_mat is not None and witness_dir is not None:
            witness_dir.mkdir(parents=True, exist_ok=True)
            h_ord = 4 * ell + 4
            w_path = witness_dir / f"{rec['record_id']}_hadamard_{h_ord}.txt"
            lines = [
                f"# Verified QLP(ell={ell}) -> Real Hadamard Matrix Order {h_ord}",
                f"# record_id={rec['record_id']} seed={rec['seed']} record_sha256={rec['record_sha256']}",
                f"# quaternary_pair={rec['quaternary_pair']}",
                f"# binary_rows={rec['binary_rows']}",
            ]
            for h_row in h_mat:
                lines.append("".join("+" if v > 0 else "-" for v in h_row))
            w_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
            metrics["witness_saved"] = str(w_path)

    return errs, metrics


def make_sample_record_l4() -> dict:
    rec = {
        "schema": EXPECTED_SCHEMA,
        "record_id": "selftest_qlp_l4",
        "ell": 4,
        "hadamard_order": 20,
        "seed": 1,
        "mode": "replica_tempering",
        "replicas": 4,
        "sweeps": 200,
        "reheats": 0,
        "t_start_q16": 16 << 16,
        "t_end_q16": 1 << 14,
        "final_t_q16": 1 << 14,
        "moves_done": 800,
        "replica_swaps_accepted": 10,
        "replica_swaps_attempted": 16,
        "duration_ns": 0,
        "near_miss_threshold": 24,
        "status": "PASS_CERTIFIED",
        "energy": 0,
        "r2_half_lags": [-4, -4],
        "i2_half_lags": [0],
        "non_reversible_im_norm_sq": 0,
        "is_chiral_non_reversible": False,
        "dc_norm_sq": 2,
        "nyquist_norm_sq": 10,
        "compression_residual_sum": 0,
        "max_single_psd_q30": 10 * Q30_SCALE,
        "max_complex_spec_dev_q30": 0,
        "real_only_spec_dev_q30": 0,
        "binary_rows": "++--;++--;+++-;+-+-",
        "quaternary_pair": "11--;1i1-",
        "record_sha256": "",
    }
    rec["record_sha256"] = compute_canonical_sha256(rec)
    return rec


def run_selftest() -> int:
    # 1. Positive PASS_CERTIFIED QLP(4) -> Hadamard(20)
    good = make_sample_record_l4()
    errs, m = audit_record_high_precision(good)
    if errs or m["parseval_err"] > PARSEVAL_CEIL:
        sys.stderr.write(f"SELFTEST FAIL on valid QLP(4): {errs}\n")
        return 1

    # 2. SHA-256 tamper detection
    bad_sha = dict(good)
    bad_sha["record_sha256"] = "0" * 64
    errs_sha, _ = audit_record_high_precision(bad_sha)
    if not errs_sha:
        sys.stderr.write("SELFTEST FAIL: missed SHA-256 tamper\n")
        return 1

    # 3. Q30 spectral drift / quantization corruption detection
    bad_q30 = dict(good)
    bad_q30["max_complex_spec_dev_q30"] = 200_000
    bad_q30["record_sha256"] = compute_canonical_sha256(bad_q30)
    errs_q30, _ = audit_record_high_precision(bad_q30)
    if not errs_q30:
        sys.stderr.write("SELFTEST FAIL: missed Q30 spectral drift corruption\n")
        return 1

    # 4. Cooling undershoot detection
    bad_cool = dict(good)
    bad_cool["final_t_q16"] = bad_cool["t_end_q16"] - 1
    bad_cool["record_sha256"] = compute_canonical_sha256(bad_cool)
    errs_cool, _ = audit_record_high_precision(bad_cool)
    if not errs_cool:
        sys.stderr.write("SELFTEST FAIL: missed cooling undershoot\n")
        return 1

    # 5. Imaginary-lag alias trap at ell = 4:
    #    real_only_spec_dev_q30 == 0, R_2 == [-4, -4], DC == 2, Nyq == 10, comp == 0,
    #    YET I_2 == [-4] -> E == 8 and ALIAS_GAP == 4.0!
    alias_trap = {
        "schema": EXPECTED_SCHEMA,
        "record_id": "selftest_alias_trap_l4",
        "ell": 4,
        "hadamard_order": 20,
        "seed": 9001,
        "mode": "parity_kawasaki",
        "replicas": 1,
        "sweeps": 1,
        "reheats": 0,
        "t_start_q16": 16 << 16,
        "t_end_q16": 1 << 14,
        "final_t_q16": 1 << 14,
        "moves_done": 1,
        "replica_swaps_accepted": 0,
        "replica_swaps_attempted": 0,
        "duration_ns": 0,
        "near_miss_threshold": 32,
        "status": "BOUNDARY_NEAR_MISS",
        "energy": 8,
        "r2_half_lags": [-4, -4],
        "i2_half_lags": [-4],
        "non_reversible_im_norm_sq": 8,
        "is_chiral_non_reversible": True,
        "dc_norm_sq": 2,
        "nyquist_norm_sq": 10,
        "compression_residual_sum": 0,
        "max_single_psd_q30": 10 * Q30_SCALE,
        "max_complex_spec_dev_q30": 4 * Q30_SCALE,
        "real_only_spec_dev_q30": 0,
        "binary_rows": "+-+-;++--;+++-;+--+",
        "quaternary_pair": "1ji-;1iij",
        "record_sha256": "",
    }
    alias_trap["record_sha256"] = compute_canonical_sha256(alias_trap)
    errs_trap, m_trap = audit_record_high_precision(alias_trap)
    if errs_trap or abs(m_trap["alias_gap"] - mp.mpf(4)) > mp.mpf("1e-30"):
        sys.stderr.write(f"SELFTEST FAIL on honest alias trap: errs={errs_trap}\n")
        return 1

    # 6. False-positive forgery of the alias trap claiming PASS_CERTIFIED
    forged = dict(alias_trap)
    forged["status"] = "PASS_CERTIFIED"
    forged["record_sha256"] = compute_canonical_sha256(forged)
    errs_forged, _ = audit_record_high_precision(forged)
    if len(errs_forged) < 2:
        sys.stderr.write("SELFTEST FAIL: missed forged PASS_CERTIFIED alias trap\n")
        return 1

    print(
        "SELFTEST PASS: exact Fraction/mpmath QLP(4)->Hadamard(20) lift, SHA-tamper, "
        "Q30-drift, cooling-undershoot, false-positive, and imaginary-lag alias trap all verified."
    )
    return 0


def fmt_sci(val: mp.mpf) -> str:
    if val == 0:
        return "0.000e+0"
    return mp.nstr(val, 4, min_fixed=0, max_fixed=0)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="High-precision (60-digit mpmath + Fraction) auditor for qlp_frontier JSONL artifacts."
    )
    parser.add_argument("artifact", nargs="?", help="Path to JSONL artifact file")
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run built-in positive and negative verification self-tests",
    )
    parser.add_argument(
        "--require-pass",
        action="store_true",
        help="Exit non-zero unless at least one PASS_CERTIFIED record is verified",
    )
    parser.add_argument(
        "--report-json",
        type=str,
        default=None,
        help="Optional path to save structured JSON cross-verification report",
    )
    parser.add_argument(
        "--witness-dir",
        type=str,
        default=None,
        help="Optional directory to export verified Real Hadamard (.txt) witnesses for PASS_CERTIFIED records",
    )
    args = parser.parse_args()

    if args.selftest:
        return run_selftest()

    if not args.artifact:
        parser.print_help(sys.stderr)
        return 2

    art_path = Path(args.artifact)
    if not art_path.exists():
        sys.stderr.write(f"ERROR: artifact not found: {art_path}\n")
        return 2

    witness_dir = Path(args.witness_dir) if args.witness_dir else None
    lines = [
        ln.strip()
        for ln in art_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if not lines:
        sys.stderr.write(f"ERROR: empty artifact file: {art_path}\n")
        return 1

    print("=" * 124)
    print(f"  HIGH-PRECISION (60-DIGIT) QLP CROSS-VERIFICATION AUDIT: {art_path}")
    print("=" * 124)
    print(
        f"{'RECORD_ID':<22} {'STATUS':<19} {'ELL':>4} {'ENERGY':>7} {'IM_SQ':>6} "
        f"{'ABS_DRIFT':>12} {'REL_DRIFT':>12} {'PARSEVAL_ERR':>13} {'ALIAS_GAP':>10} {'VERDICT':>8}"
    )
    print("-" * 124)

    total = 0
    pass_count = 0
    fail_count = 0
    certified_count = 0
    worst_abs = mp.mpf(0)
    worst_rel = mp.mpf(0)
    worst_parseval = mp.mpf(0)
    json_rows = []

    for lineno, raw in enumerate(lines, 1):
        total += 1
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError as exc:
            fail_count += 1
            sys.stderr.write(f"FAIL [line {lineno}]: malformed JSON: {exc}\n")
            continue

        errs, m = audit_record_high_precision(rec, witness_dir=witness_dir)
        verdict = "PASS" if not errs else "FAIL"
        if not errs:
            pass_count += 1
            if rec.get("status") == "PASS_CERTIFIED":
                certified_count += 1
        else:
            fail_count += 1

        if m["abs_drift"] > worst_abs:
            worst_abs = m["abs_drift"]
        if m["rel_drift"] > worst_rel:
            worst_rel = m["rel_drift"]
        if m["parseval_err"] > worst_parseval:
            worst_parseval = m["parseval_err"]

        rid = str(rec.get("record_id", f"line_{lineno}"))
        st = str(rec.get("status", "UNKNOWN"))
        ell_val = rec.get("ell", 0)
        e_val = rec.get("energy", -1)
        im_val = rec.get("non_reversible_im_norm_sq", -1)
        alias_str = mp.nstr(m["alias_gap"], 6, min_fixed=0, max_fixed=10)
        try:
            alias_float_fmt = f"{float(mp.nstr(m['alias_gap'], 12)):10.4f}"
        except ValueError:
            alias_float_fmt = f"{alias_str:>10}"

        print(
            f"{rid:<22} {st:<19} {ell_val:>4} {e_val:>7} {im_val:>6} "
            f"{fmt_sci(m['abs_drift']):>12} {fmt_sci(m['rel_drift']):>12} "
            f"{fmt_sci(m['parseval_err']):>13} {alias_float_fmt} {verdict:>8}"
        )
        if errs:
            for err in errs:
                sys.stderr.write(f"  BREACH [{rid}]: {err}\n")

        json_rows.append(
            {
                "record_id": rid,
                "ell": ell_val,
                "hadamard_order": rec.get("hadamard_order"),
                "status": st,
                "energy": e_val,
                "non_reversible_im_norm_sq": im_val,
                "is_chiral_non_reversible": rec.get("is_chiral_non_reversible"),
                "abs_drift": fmt_sci(m["abs_drift"]),
                "rel_drift": fmt_sci(m["rel_drift"]),
                "parseval_err": fmt_sci(m["parseval_err"]),
                "alias_gap": mp.nstr(m["alias_gap"], 10),
                "verdict": verdict,
                "witness_saved": m["witness_saved"],
                "errors": errs,
            }
        )

    print("=" * 124)
    print(
        f"  SUMMARY: {total} audited | {pass_count} PASS | {fail_count} FAIL | "
        f"certified={certified_count} | worst_abs_drift={fmt_sci(worst_abs)} | "
        f"worst_rel_drift={fmt_sci(worst_rel)}"
    )
    print("=" * 124)

    artifact_sha256 = hashlib.sha256(art_path.read_bytes()).hexdigest()
    overall_ok = (fail_count == 0) and (not args.require_pass or certified_count > 0)

    if args.report_json:
        rep_path = Path(args.report_json)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        summary_payload = {
            "auditor": "cross_verify_qlp_frontier.v1",
            "artifact_path": str(art_path),
            "artifact_file_sha256": artifact_sha256,
            "total_records": total,
            "passed_records": pass_count,
            "failed_records": fail_count,
            "certified_records": certified_count,
            "worst_abs_drift": fmt_sci(worst_abs),
            "worst_rel_drift": fmt_sci(worst_rel),
            "worst_parseval_err": fmt_sci(worst_parseval),
            "overall_verdict": "PASS" if overall_ok else "FAIL",
            "records": json_rows,
        }
        rep_path.write_text(
            json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"  JSON report saved: {rep_path}")

    if args.require_pass and certified_count == 0:
        sys.stderr.write(
            "AUDIT FAILED: --require-pass specified, but 0 PASS_CERTIFIED records found.\n"
        )
        return 1

    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
