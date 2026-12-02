#!/usr/bin/env python3
"""
Independent high-precision cross-verifier for `bs_turyn_frontier` JSONL artifacts.

Requirements:
    pip install mpmath

Usage:
    python3 scripts/cross_verify_bs_turyn_frontier.py bs_turyn_calibration.jsonl
    python3 scripts/cross_verify_bs_turyn_frontier.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

try:
    import mpmath as mp
except ImportError as exc:
    raise SystemExit(
        "Missing dependency 'mpmath'. Install with: pip install mpmath"
    ) from exc

mp.mp.dps = 60
getcontext().prec = 60

EXPECTED_SCHEMA = "bs_turyn_frontier.v1"
EXPECTED_SPEC_M = 256
Q30 = 1 << 30
SPEC_TOL_Q30 = 1 << 14
PARSEVAL_EPS = mp.mpf("1e-40")

# Cached 60-digit trig tables keyed by DFT size M
_TRIG_CACHE: dict[int, tuple[list[mp.mpf], list[mp.mpf]]] = {}


def get_trig_table(m_grid: int) -> tuple[list[mp.mpf], list[mp.mpf]]:
    if m_grid not in _TRIG_CACHE:
        two_pi_over_m = (mp.mpf(2) * mp.pi) / mp.mpf(m_grid)
        cos_t = [mp.cos(two_pi_over_m * k) for k in range(m_grid)]
        sin_t = [mp.sin(two_pi_over_m * k) for k in range(m_grid)]
        _TRIG_CACHE[m_grid] = (cos_t, sin_t)
    return _TRIG_CACHE[m_grid]


def compute_canonical_sha256(rec: dict) -> str:
    npaf_csv = ",".join(str(x) for x in rec["npaf_sums"])
    parts = [
        str(rec["schema"]),
        str(rec["record_id"]),
        str(rec["family"]),
        str(rec["n"]),
        str(rec["seed"]),
        str(rec["mode"]),
        str(rec["sweeps"]),
        str(rec["reheats"]),
        str(rec["t_start_q16"]),
        str(rec["t_end_q16"]),
        str(rec["final_t_q16"]),
        str(rec["moves_done"]),
        str(rec["near_miss_threshold"]),
        str(rec["status"]),
        str(rec["energy"]),
        npaf_csv,
        str(rec["dc_sum_sq"]),
        str(rec["nyquist_sum_sq"]),
        str(rec["boundary_parity_residual"]),
        str(rec["spec_m"]),
        str(rec["max_single_psd_q30"]),
        str(rec["max_spec_dev_q30"]),
        str(rec["aliased_max_dev_q30"]),
        str(rec["sequences"]),
    ]
    return hashlib.sha256("|".join(parts).encode("ascii")).hexdigest()


def parse_sequences(raw: str, expected_lens: list[int]) -> list[list[int]]:
    parts = raw.split(";")
    if len(parts) != 4:
        raise ValueError(f"Expected 4 sequences separated by ';', got {len(parts)}")
    seqs: list[list[int]] = []
    for k, part in enumerate(parts):
        if len(part) != expected_lens[k]:
            raise ValueError(
                f"Sequence {k} length {len(part)} != expected {expected_lens[k]}"
            )
        row: list[int] = []
        for idx, ch in enumerate(part):
            if ch == "+":
                row.append(1)
            elif ch == "-":
                row.append(-1)
            else:
                raise ValueError(f"Invalid symbol {ch!r} in seq {k} pos {idx}")
        seqs.append(row)
    return seqs


def exact_fraction_cardinal_bin(
    seqs: list[list[int]], weights: list[int], bin_idx: int
) -> Fraction:
    """Exact rational evaluation at cardinal bins m = 0 (DC), 64 (pi/2), 128 (Nyquist)."""
    tot = Fraction(0)
    for k in range(4):
        x = seqs[k]
        if bin_idx == 0:
            val = sum(x) ** 2
        elif bin_idx == 128:
            val = sum((1 if (i & 1) == 0 else -1) * v for i, v in enumerate(x)) ** 2
        elif bin_idx == 64:
            re = sum((1 if (i & 3) == 0 else -1) * x[i] for i in range(0, len(x), 2))
            im = sum((1 if (i & 3) == 1 else -1) * x[i] for i in range(1, len(x), 2))
            val = re * re + im * im
        else:
            raise ValueError(f"Unsupported cardinal bin {bin_idx}")
        tot += Fraction(weights[k] * val)
    return tot


def verify_constructive_lift_exact(
    family: str, n: int, seqs: list[list[int]]
) -> list[str]:
    errs: list[str] = []
    if family == "bs":
        a, b, c, d = seqs
        t1 = [(a[i] + b[i]) // 2 for i in range(n + 1)] + [0] * n
        t2 = [(a[i] - b[i]) // 2 for i in range(n + 1)] + [0] * n
        t3 = [0] * (n + 1) + [(c[i] + d[i]) // 2 for i in range(n)]
        t4 = [0] * (n + 1) + [(c[i] - d[i]) // 2 for i in range(n)]
        t_len = 2 * n + 1
    else:
        x, y, z, w = seqs
        t1 = z + [0] * (2 * n - 1)
        t2 = [0] * n + w + [0] * n
        t3 = [0] * (2 * n - 1) + [(x[i] + y[i]) // 2 for i in range(n)]
        t4 = [0] * (2 * n - 1) + [(x[i] - y[i]) // 2 for i in range(n)]
        t_len = 3 * n - 1

    t_seqs = [t1, t2, t3, t4]
    for i in range(t_len):
        if sum(abs(t[i]) for t in t_seqs) != 1:
            errs.append(f"T-sequence disjoint support violated at idx {i}")
            return errs
    for s in range(1, t_len):
        tot = sum(sum(t[i] * t[i + s] for i in range(t_len - s)) for t in t_seqs)
        if tot != 0:
            errs.append(f"T-sequence nonzero NPAF at lag {s}: {tot}")
            return errs

    gs0 = [t1[i] + t2[i] + t3[i] + t4[i] for i in range(t_len)]
    gs1 = [t1[i] - t2[i] + t3[i] - t4[i] for i in range(t_len)]
    gs2 = [t1[i] + t2[i] - t3[i] - t4[i] for i in range(t_len)]
    gs3 = [t1[i] - t2[i] - t3[i] + t4[i] for i in range(t_len)]
    for s in range(1, t_len):
        paf_sum = sum(
            sum(g[i] * g[(i + s) % t_len] for i in range(t_len))
            for g in (gs0, gs1, gs2, gs3)
        )
        if paf_sum != 0:
            errs.append(f"Derived Goethals-Seidel PAF nonzero at lag {s}: {paf_sum}")
            return errs
    return errs


def cross_verify_record(rec: dict) -> dict:
    errors: list[str] = []
    rec_id = str(rec.get("record_id", "<missing>"))

    # 1. Schema & SHA-256 tamper verification
    if rec.get("schema") != EXPECTED_SCHEMA:
        errors.append(f"Schema mismatch: {rec.get('schema')!r}")
    want_sha = compute_canonical_sha256(rec)
    if rec.get("record_sha256") != want_sha:
        errors.append(f"SHA-256 mismatch: got {rec.get('record_sha256')}, want {want_sha}")

    family = rec.get("family")
    n = int(rec.get("n", 0))
    if family == "bs":
        lens = [n + 1, n + 1, n, n]
        weights = [1, 1, 1, 1]
        target_k = 4 * n + 2
    elif family == "tt":
        lens = [n, n, n, n - 1]
        weights = [1, 1, 2, 2]
        target_k = 6 * n - 2
    else:
        return {
            "record_id": rec_id,
            "ok": False,
            "status": str(rec.get("status", "?")),
            "energy": -1,
            "max_abs_drift": Decimal("NaN"),
            "max_rel_drift": Decimal("NaN"),
            "parseval_err": Decimal("NaN"),
            "alias_gap": Decimal("NaN"),
            "errors": errors + [f"Unknown family {family!r}"],
        }

    # 2. Temperature & cooling guards
    ts = int(rec["t_start_q16"])
    te = int(rec["t_end_q16"])
    tf = int(rec["final_t_q16"])
    if ts <= 0 or te <= 0 or te > ts:
        errors.append(f"Invalid Q16.16 temperature bounds: start={ts}, end={te}")
    if tf < te or tf > ts:
        errors.append(f"Cooling undershoot/overshoot: final_t_q16={tf} not in [{te}, {ts}]")

    # 3. Sequence parsing & exact arbitrary-precision integer NPAF
    try:
        seqs = parse_sequences(rec["sequences"], lens)
    except ValueError as exc:
        return {
            "record_id": rec_id,
            "ok": False,
            "status": str(rec.get("status", "?")),
            "energy": -1,
            "max_abs_drift": Decimal("NaN"),
            "max_rel_drift": Decimal("NaN"),
            "parseval_err": Decimal("NaN"),
            "alias_gap": Decimal("NaN"),
            "errors": errors + [str(exc)],
        }

    max_len = max(lens)
    exact_t = [0] * (max_len - 1)
    for k in range(4):
        x = seqs[k]
        l_k = lens[k]
        w_k = weights[k]
        for s in range(1, l_k):
            exact_t[s - 1] += w_k * sum(x[i] * x[i + s] for i in range(l_k - s))
    exact_energy = sum(t * t for t in exact_t)
    if exact_energy != int(rec["energy"]):
        errors.append(f"Energy mismatch: logged {rec['energy']} vs exact {exact_energy}")
    if exact_t != list(rec["npaf_sums"]):
        errors.append("NPAF lag vector mismatch")

    # 4. Exact Fraction cardinal spectral bins (m=0 DC, m=64 pi/2, m=128 Nyquist)
    dc_frac = exact_fraction_cardinal_bin(seqs, weights, 0)
    mid_frac = exact_fraction_cardinal_bin(seqs, weights, 64)
    nyq_frac = exact_fraction_cardinal_bin(seqs, weights, 128)
    if int(dc_frac) != int(rec["dc_sum_sq"]):
        errors.append(f"DC mismatch: logged {rec['dc_sum_sq']} vs Fraction {int(dc_frac)}")
    if int(nyq_frac) != int(rec["nyquist_sum_sq"]):
        errors.append(
            f"Nyquist mismatch: logged {rec['nyquist_sum_sq']} vs Fraction {int(nyq_frac)}"
        )
    if rec["mode"] == "parity_kawasaki" and (
        int(dc_frac) != target_k or int(nyq_frac) != target_k
    ):
        errors.append(
            f"parity_kawasaki invariant breach: dc={int(dc_frac)}, nyq={int(nyq_frac)}, K={target_k}"
        )

    if family == "bs":
        b_exact = seqs[0][0] * seqs[0][n] + seqs[1][0] * seqs[1][n]
    else:
        b_exact = (
            seqs[0][0] * seqs[0][n - 1]
            + seqs[1][0] * seqs[1][n - 1]
            + 2 * seqs[2][0] * seqs[2][n - 1]
        )
    if b_exact != int(rec["boundary_parity_residual"]):
        errors.append(
            f"Boundary parity mismatch: logged {rec['boundary_parity_residual']} vs {b_exact}"
        )

    # 5. 60-digit mpmath zero-padded M-point DFT + Exact Parseval Identity
    m_grid = int(rec["spec_m"])
    if m_grid != EXPECTED_SPEC_M or m_grid < 2 * max_len:
        errors.append(f"Invalid spec_m={m_grid} (require {EXPECTED_SPEC_M} >= 2*L_max)")
        m_grid = EXPECTED_SPEC_M

    cos_t, sin_t = get_trig_table(m_grid)
    mp_max_single = mp.mpf(0)
    mp_max_dev = mp.mpf(0)
    mp_sum_power = mp.mpf(0)
    mp_sum_sq_dev = mp.mpf(0)
    mp_bin64_val = mp.mpf(0)

    for m in range(m_grid):
        s_tot = mp.mpf(0)
        for k in range(4):
            x = seqs[k]
            re = mp.fsum(x[j] * cos_t[(m * j) % m_grid] for j in range(lens[k]))
            im = mp.fsum(x[j] * sin_t[(m * j) % m_grid] for j in range(lens[k]))
            wpk = mp.mpf(weights[k]) * (re * re + im * im)
            if m <= m_grid // 2 and wpk > mp_max_single:
                mp_max_single = wpk
            s_tot += wpk
        if m == 64:
            mp_bin64_val = s_tot
        mp_sum_power += s_tot
        mp_sum_sq_dev += (s_tot - target_k) ** 2
        if m <= m_grid // 2:
            dev = abs(s_tot - target_k)
            if dev > mp_max_dev:
                mp_max_dev = dev

    parseval_e_err = abs(mp_sum_sq_dev / mp.mpf(2 * m_grid) - mp.mpf(exact_energy))
    parseval_k_err = abs(mp_sum_power / mp.mpf(m_grid) - mp.mpf(target_k))
    bin64_err = abs(mp_bin64_val - mp.mpf(int(mid_frac)))
    if parseval_e_err > PARSEVAL_EPS or parseval_k_err > PARSEVAL_EPS:
        errors.append(
            f"Parseval identity failed: dE={mp.nstr(parseval_e_err, 6)}, dK={mp.nstr(parseval_k_err, 6)}"
        )
    if bin64_err > PARSEVAL_EPS:
        errors.append(
            f"Cardinal pi/2 Fraction vs mpmath mismatch: {mp.nstr(bin64_err, 6)}"
        )

    # 6. 60-digit mpmath unpadded circular DFT (aliasing comparison)
    cos_a, sin_a = get_trig_table(max_len)
    mp_alias_max_dev = mp.mpf(0)
    for m in range(max_len // 2 + 1):
        s_tot = mp.mpf(0)
        for k in range(4):
            x = seqs[k]
            re = mp.fsum(x[j] * cos_a[(m * j) % max_len] for j in range(lens[k]))
            im = mp.fsum(x[j] * sin_a[(m * j) % max_len] for j in range(lens[k]))
            s_tot += mp.mpf(weights[k]) * (re * re + im * im)
        dev = abs(s_tot - target_k)
        if dev > mp_alias_max_dev:
            mp_alias_max_dev = dev

    # 7. Exact Decimal absolute & relative Q30 drift audit
    rust_single = Decimal(int(rec["max_single_psd_q30"])) / Decimal(Q30)
    rust_dev = Decimal(int(rec["max_spec_dev_q30"])) / Decimal(Q30)
    rust_alias = Decimal(int(rec["aliased_max_dev_q30"])) / Decimal(Q30)

    truth_single = Decimal(mp.nstr(mp_max_single, 50))
    truth_dev = Decimal(mp.nstr(mp_max_dev, 50))
    truth_alias = Decimal(mp.nstr(mp_alias_max_dev, 50))

    abs_drift_single = abs(rust_single - truth_single)
    abs_drift_dev = abs(rust_dev - truth_dev)
    abs_drift_alias = abs(rust_alias - truth_alias)
    max_abs_drift = max(abs_drift_single, abs_drift_dev, abs_drift_alias)

    rel_drift_single = abs_drift_single / max(Decimal(1), abs(truth_single))
    rel_drift_dev = abs_drift_dev / max(Decimal(1), abs(truth_dev))
    rel_drift_alias = abs_drift_alias / max(Decimal(1), abs(truth_alias))
    max_rel_drift = max(rel_drift_single, rel_drift_dev, rel_drift_alias)

    # Proven analytical ceiling for <= 0.5 Q30 ULP fixed cosine table (2x safety margin)
    max_lag_weight = sum(weights[k] * lens[k] * (lens[k] - 1) for k in range(4))
    drift_ceiling = Decimal(max_lag_weight * 2) / Decimal(1 << 31)
    if max_abs_drift > drift_ceiling:
        errors.append(
            f"Q30 quantization drift {max_abs_drift:.3e} exceeds proven ceiling {drift_ceiling:.3e}"
        )

    # 8. Status & false-positive / constructive lift audit
    expected_status = (
        "PASS_CERTIFIED"
        if (
            exact_energy == 0
            and int(dc_frac) == target_k
            and int(nyq_frac) == target_k
            and b_exact == 0
            and int(rec["max_spec_dev_q30"]) <= SPEC_TOL_Q30
        )
        else (
            "BOUNDARY_NEAR_MISS"
            if exact_energy <= int(rec["near_miss_threshold"])
            else "HARD_FAILURE"
        )
    )
    if rec["status"] != expected_status:
        errors.append(
            f"Status mismatch: logged {rec['status']!r} vs expected {expected_status!r}"
        )
    if rec["status"] == "PASS_CERTIFIED":
        if all(len(set(seq)) == 1 for seq in seqs):
            errors.append("FALSE POSITIVE: degenerate constant sequences")
        errors.extend(verify_constructive_lift_exact(family, n, seqs))

    alias_gap = abs(truth_dev - truth_alias)
    return {
        "record_id": rec_id,
        "ok": len(errors) == 0,
        "status": rec["status"],
        "energy": exact_energy,
        "max_abs_drift": max_abs_drift,
        "max_rel_drift": max_rel_drift,
        "parseval_err": Decimal(mp.nstr(max(parseval_e_err, parseval_k_err), 12)),
        "alias_gap": alias_gap,
        "errors": errors,
    }


def run_aliasing_trap_selftest() -> None:
    """Proves circular M=L DFT suffers false flatness on PAF=0 / NPAF!=0 quartets."""
    # Exact n=5 Goethals-Seidel quartet (row sums 3, 3, 1, 1 -> sum^2 = 20):
    # Circular PAF sums to 0 at every shift s=1..4, while NPAF sums are [+4, +2, -2, -4] (E = 40).
    q5 = [
        [1, 1, 1, 1, -1],
        [1, 1, 1, 1, -1],
        [1, 1, 1, -1, -1],
        [1, 1, -1, 1, -1],
    ]
    for s in range(1, 5):
        paf_s = sum(sum(x[i] * x[(i + s) % 5] for i in range(5)) for x in q5)
        assert paf_s == 0, f"Expected circular PAF=0 at lag {s}, got {paf_s}"

    npaf_sums = [
        sum(sum(x[i] * x[i + s] for i in range(5 - s)) for x in q5)
        for s in range(1, 5)
    ]
    assert npaf_sums == [4, 2, -2, -4], f"Unexpected NPAF sums: {npaf_sums}"
    npaf_e = sum(t * t for t in npaf_sums)
    assert npaf_e == 40

    # Aliased circular DFT at M = 5 appears perfectly flat (~0 deviation)
    cos5, sin5 = get_trig_table(5)
    dev_m5 = max(
        abs(
            sum(
                (mp.fsum(x[j] * cos5[(m * j) % 5] for j in range(5))) ** 2
                + (mp.fsum(x[j] * sin5[(m * j) % 5] for j in range(5))) ** 2
                for x in q5
            )
            - 20
        )
        for m in range(5)
    )
    assert dev_m5 < mp.mpf("1e-50"), f"Aliased M=5 check failed: {dev_m5}"

    # Zero-padded M = 256 DFT exposes true non-flatness (|S(pi/2)-20| = 12, Parseval E = 40)
    cos256, sin256 = get_trig_table(256)
    dev_m256 = mp.mpf(0)
    sq_sum_256 = mp.mpf(0)
    for m in range(256):
        sm = sum(
            (mp.fsum(x[j] * cos256[(m * j) % 256] for j in range(5))) ** 2
            + (mp.fsum(x[j] * sin256[(m * j) % 256] for j in range(5))) ** 2
            for x in q5
        )
        d = abs(sm - 20)
        if d > dev_m256:
            dev_m256 = d
        sq_sum_256 += (sm - 20) ** 2

    assert dev_m256 >= mp.mpf(12), f"Zero-padded M=256 failed to detect non-flatness: {dev_m256}"
    assert abs(sq_sum_256 / mp.mpf(512) - mp.mpf(40)) < mp.mpf("1e-45")


def run_selftest() -> int:
    run_aliasing_trap_selftest()

    # Valid BS(4,3) certificate synthesized using exact mpmath Q30 rounding
    bs43 = [[1, -1, -1, -1], [1, -1, -1, 1], [1, -1, 1], [1, 1, 1]]
    cos256, sin256 = get_trig_table(256)
    max_s = mp.mpf(0)
    for m in range(129):
        for x in bs43:
            re = mp.fsum(x[j] * cos256[(m * j) % 256] for j in range(len(x)))
            im = mp.fsum(x[j] * sin256[(m * j) % 256] for j in range(len(x)))
            max_s = max(max_s, re * re + im * im)

    good = {
        "schema": EXPECTED_SCHEMA,
        "record_id": "selftest_bs43",
        "family": "bs",
        "n": 3,
        "seed": 1,
        "mode": "parity_kawasaki",
        "sweeps": 1000,
        "reheats": 0,
        "t_start_q16": 10 << 16,
        "t_end_q16": 1 << 14,
        "final_t_q16": 1 << 14,
        "moves_done": 1000,
        "duration_ns": 100,
        "near_miss_threshold": 12,
        "status": "PASS_CERTIFIED",
        "energy": 0,
        "npaf_sums": [0, 0, 0],
        "dc_sum_sq": 14,
        "nyquist_sum_sq": 14,
        "boundary_parity_residual": 0,
        "spec_m": 256,
        "max_single_psd_q30": int(mp.nint(max_s * Q30)),
        "max_spec_dev_q30": 0,
        "aliased_max_dev_q30": 0,
        "sequences": "+---;+--+;+-+;+++",
    }
    good["record_sha256"] = compute_canonical_sha256(good)
    res_good = cross_verify_record(good)
    assert res_good["ok"], f"Positive selftest failed: {res_good['errors']}"

    # Negative 1: Tampered SHA-256
    bad_sha = dict(good)
    bad_sha["record_sha256"] = "0" * 64
    assert not cross_verify_record(bad_sha)["ok"]

    # Negative 2: Corrupted Q30 trig reading (catches TWO_PI_Q40-style drift)
    bad_q30 = dict(good)
    bad_q30["max_spec_dev_q30"] = 20_000
    bad_q30["record_sha256"] = compute_canonical_sha256(bad_q30)
    assert not cross_verify_record(bad_q30)["ok"]

    # Negative 3: False-positive PASS_CERTIFIED with perturbed spin
    bad_fp = dict(good)
    bad_fp["sequences"] = "+-+-;+--+;+-+;+++"
    bad_fp["record_sha256"] = compute_canonical_sha256(bad_fp)
    assert not cross_verify_record(bad_fp)["ok"]

    # Negative 4: Cooling undershoot
    bad_cool = dict(good)
    bad_cool["final_t_q16"] = bad_cool["t_end_q16"] - 1
    bad_cool["record_sha256"] = compute_canonical_sha256(bad_cool)
    assert not cross_verify_record(bad_cool)["ok"]

    print(
        "SELFTEST PASS: exact Fraction/mpmath positive, SHA-tamper, Q30-drift, "
        "false-positive, cooling-undershoot, and M=5 circular-aliasing trap all verified."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="60-digit independent cross-verifier for bs_turyn_frontier JSONL artifacts."
    )
    parser.add_argument("artifact", nargs="?", help="Path to JSONL artifact file")
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run built-in positive, negative tamper, Q30 drift, and aliasing trap self-tests",
    )
    args = parser.parse_args()

    if args.selftest:
        return run_selftest()
    if not args.artifact:
        parser.print_help()
        return 2

    path = Path(args.artifact)
    if not path.exists():
        print(f"ERROR: artifact not found: {path}", file=sys.stderr)
        return 2

    run_aliasing_trap_selftest()

    results: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                results.append(
                    {
                        "record_id": f"line_{lineno}",
                        "ok": False,
                        "status": "PARSE_ERR",
                        "energy": -1,
                        "max_abs_drift": Decimal("NaN"),
                        "max_rel_drift": Decimal("NaN"),
                        "parseval_err": Decimal("NaN"),
                        "alias_gap": Decimal("NaN"),
                        "errors": [f"JSON parse error: {exc}"],
                    }
                )
                continue
            results.append(cross_verify_record(rec))

    if not results:
        print(f"ERROR: no records found in {path}", file=sys.stderr)
        return 1

    print("=" * 116)
    print(f"  HIGH-PRECISION (60-DIGIT) CROSS-VERIFICATION AUDIT: {path}")
    print("=" * 116)
    header = (
        f"{'RECORD_ID':<22} {'STATUS':<18} {'ENERGY':>8} "
        f"{'ABS_DRIFT':>12} {'REL_DRIFT':>12} {'PARSEVAL_ERR':>13} {'ALIAS_GAP':>11} {'VERDICT':>8}"
    )
    print(header)
    print("-" * 116)

    failures = 0
    worst_abs = Decimal(0)
    worst_rel = Decimal(0)
    for r in results:
        verdict = "PASS" if r["ok"] else "FAIL"
        if not r["ok"]:
            failures += 1
        elif r["max_abs_drift"] > worst_abs:
            worst_abs = r["max_abs_drift"]
        if r["ok"] and r["max_rel_drift"] > worst_rel:
            worst_rel = r["max_rel_drift"]

        print(
            f"{r['record_id']:<22} {r['status']:<18} {r['energy']:>8} "
            f"{r['max_abs_drift']:>12.3e} {r['max_rel_drift']:>12.3e} "
            f"{r['parseval_err']:>13.3e} {r['alias_gap']:>11.4f} {verdict:>8}"
        )
        for err in r["errors"]:
            print(f"    [BREACH] {err}")

    print("=" * 116)
    print(
        f"  SUMMARY: {len(results)} audited | {len(results) - failures} PASS | "
        f"{failures} FAIL | worst_abs_drift={worst_abs:.3e} | worst_rel_drift={worst_rel:.3e}"
    )
    print("=" * 116)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
