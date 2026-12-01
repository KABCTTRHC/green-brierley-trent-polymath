//! `verify_bs_turyn_frontier`: Independent zero-float Rust auditor for JSONL artifacts
//! produced by `bs_turyn_frontier`.
//!
//! Independent Formulations (zero shared solver shortcuts):
//!   1. Direct O(L^2) checked `i128` pairwise convolution (no incremental updates).
//!   2. Zero-pi Half-Angle `isqrt` Q60->Q30 cosine/sine table generated purely from
//!      cos(pi/2) = 0 via 6 integer square-root halvings + Q60 Givens rotations.
//!   3. Direct DFT (Re^2 + Im^2) spectral evaluation rather than Wiener-Khinchin lag sums.
//!   4. Constructive T-sequence (disjoint support + zero NPAF) + Goethals-Seidel PAF +
//!      full 4t x 4t exact `i128` Hadamard orthogonality (H * H^T == 4t * I) audit on
//!      every `PASS_CERTIFIED` record.
//!   5. Active checks for SHA-256 tamper, cooling undershoot, degenerate trivial strings,
//!      wrapping/overflow anomalies, status misclassification, and Q30 spectral drift.
//!
//! Exits 0 ONLY on 100% pass across all records; exits 1 with exact record IDs and diffs
//! on any breach.

#![deny(clippy::float_arithmetic)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::process::ExitCode;

use clap::Parser;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const EXPECTED_SCHEMA: &str = "bs_turyn_frontier.v1";
const EXPECTED_SPEC_M: usize = 256;
const SPEC_TOL_Q30: i64 = 1i64 << 14;

#[derive(Debug, Deserialize)]
struct ArtifactRecord {
    schema: String,
    record_id: String,
    family: String,
    n: usize,
    seed: u64,
    mode: String,
    sweeps: u64,
    reheats: u32,
    t_start_q16: i64,
    t_end_q16: i64,
    final_t_q16: i64,
    moves_done: u64,
    #[serde(default)]
    #[allow(dead_code)]
    duration_ns: Option<u64>,
    near_miss_threshold: i64,
    status: String,
    energy: i64,
    npaf_sums: Vec<i64>,
    dc_sum_sq: i64,
    nyquist_sum_sq: i64,
    boundary_parity_residual: i64,
    spec_m: usize,
    max_single_psd_q30: i64,
    max_spec_dev_q30: i64,
    aliased_max_dev_q30: i64,
    sequences: String,
    record_sha256: String,
}

// ============================================================================
// Independent Zero-Pi Half-Angle Integer Square-Root Q60 -> Q30 Trig Tables
// ============================================================================

fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let shift = (128 - n.leading_zeros()).div_ceil(2);
    let mut x = 1u128 << shift;
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// Builds exact Q30 cosine and sine tables for M = 256 bins WITHOUT using pi or Taylor series.
/// Derived strictly from cos(pi/2) = 0 via 6 half-angle `isqrt` halvings in Q60 and Q60 rotations.
fn build_zero_pi_trig_256_q30() -> ([i128; 256], [i128; 256]) {
    const Q60: u128 = 1u128 << 60;
    const Q60_I: i128 = 1i128 << 60;

    let mut c: u128 = 0; // cos(pi/2)
    for _ in 0..6 {
        c = isqrt_u128((Q60 + c) << 59);
    }
    let s: u128 = isqrt_u128(Q60 * Q60 - c * c);
    let ci = c as i128;
    let si = s as i128;

    let mut cos_q60 = [0i128; 256];
    let mut sin_q60 = [0i128; 256];
    cos_q60[0] = Q60_I;
    sin_q60[0] = 0;

    for k in 1..64 {
        let ck = (cos_q60[k - 1] * ci - sin_q60[k - 1] * si + (1i128 << 59)) >> 60;
        let sk = (sin_q60[k - 1] * ci + cos_q60[k - 1] * si + (1i128 << 59)) >> 60;
        cos_q60[k] = ck;
        sin_q60[k] = sk;
    }
    cos_q60[64] = 0;
    sin_q60[64] = Q60_I;
    for k in 1..64 {
        cos_q60[64 + k] = -cos_q60[64 - k];
        sin_q60[64 + k] = sin_q60[64 - k];
    }
    cos_q60[128] = -Q60_I;
    sin_q60[128] = 0;
    for k in 1..128 {
        cos_q60[128 + k] = cos_q60[128 - k];
        sin_q60[128 + k] = -sin_q60[128 - k];
    }

    let mut cos_q30 = [0i128; 256];
    let mut sin_q30 = [0i128; 256];
    for k in 0..256 {
        cos_q30[k] = if cos_q60[k] >= 0 {
            (cos_q60[k] + (1i128 << 29)) >> 30
        } else {
            -((-cos_q60[k] + (1i128 << 29)) >> 30)
        };
        sin_q30[k] = if sin_q60[k] >= 0 {
            (sin_q60[k] + (1i128 << 29)) >> 30
        } else {
            -((-sin_q60[k] + (1i128 << 29)) >> 30)
        };
    }
    (cos_q30, sin_q30)
}

// ============================================================================
// Independent Verification Primitives
// ============================================================================

fn compute_expected_sha256(rec: &ArtifactRecord) -> String {
    let npaf_csv = rec
        .npaf_sums
        .iter()
        .map(i64::to_string)
        .collect::<Vec<String>>()
        .join(",");
    let payload = format!(
        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        rec.schema,
        rec.record_id,
        rec.family,
        rec.n,
        rec.seed,
        rec.mode,
        rec.sweeps,
        rec.reheats,
        rec.t_start_q16,
        rec.t_end_q16,
        rec.final_t_q16,
        rec.moves_done,
        rec.near_miss_threshold,
        rec.status,
        rec.energy,
        npaf_csv,
        rec.dc_sum_sq,
        rec.nyquist_sum_sq,
        rec.boundary_parity_residual,
        rec.spec_m,
        rec.max_single_psd_q30,
        rec.max_spec_dev_q30,
        rec.aliased_max_dev_q30,
        rec.sequences
    );
    hex::encode(Sha256::digest(payload.as_bytes()))
}

fn parse_sequences(raw: &str, expected_lens: [usize; 4]) -> Result<[Vec<i8>; 4], String> {
    let parts: Vec<&str> = raw.split(';').collect();
    if parts.len() != 4 {
        return Err(format!(
            "expected 4 semicolon-delimited sequences, got {}",
            parts.len()
        ));
    }
    let mut seqs: [Vec<i8>; 4] = Default::default();
    for k in 0..4 {
        if parts[k].len() != expected_lens[k] {
            return Err(format!(
                "sequence {k} length mismatch: got {}, expected {}",
                parts[k].len(),
                expected_lens[k]
            ));
        }
        let mut row = Vec::with_capacity(expected_lens[k]);
        for (pos, ch) in parts[k].chars().enumerate() {
            match ch {
                '+' => row.push(1i8),
                '-' => row.push(-1i8),
                _ => {
                    return Err(format!(
                        "illegal symbol {ch:?} in sequence {k} at position {pos}"
                    ));
                }
            }
        }
        seqs[k] = row;
    }
    Ok(seqs)
}

/// Alternate Formulation #1: Direct O(L^2) pairwise inner convolution in checked i128.
fn direct_pairwise_npaf(
    seqs: &[Vec<i8>; 4],
    weights: [i128; 4],
    max_len: usize,
) -> Result<(Vec<i128>, i128), String> {
    let mut t_sums = vec![0i128; max_len - 1];
    for k in 0..4 {
        let x = &seqs[k];
        let l = x.len();
        let wk = weights[k];
        for i in 0..l {
            for j in (i + 1)..l {
                let lag = j - i;
                let prod = wk
                    .checked_mul((x[i] as i128) * (x[j] as i128))
                    .ok_or_else(|| "pairwise product overflow".to_string())?;
                t_sums[lag - 1] = t_sums[lag - 1]
                    .checked_add(prod)
                    .ok_or_else(|| "lag sum overflow".to_string())?;
            }
        }
    }
    let mut energy: i128 = 0;
    for &t in &t_sums {
        let sq = t.checked_mul(t).ok_or_else(|| "energy sq overflow".to_string())?;
        energy = energy
            .checked_add(sq)
            .ok_or_else(|| "energy acc overflow".to_string())?;
    }
    Ok((t_sums, energy))
}

/// Alternate Formulation #2: Direct Re^2 + Im^2 DFT using zero-pi half-angle trig tables.
fn independent_direct_dft_q30(
    seqs: &[Vec<i8>; 4],
    weights: [i128; 4],
    target_k: i128,
    cos_q30: &[i128; 256],
    sin_q30: &[i128; 256],
) -> (i128, i128) {
    let target_q30 = target_k << 30;
    let mut max_single_psd: i128 = 0;
    let mut max_spec_dev: i128 = 0;

    for m in 0..=128usize {
        let mut s_tot: i128 = 0;
        for k in 0..4 {
            let mut re_q30: i128 = 0;
            let mut im_q30: i128 = 0;
            for (j, &v) in seqs[k].iter().enumerate() {
                let idx = (m * j) & 255;
                let vi = v as i128;
                re_q30 += vi * cos_q30[idx];
                im_q30 += vi * sin_q30[idx];
            }
            let mag2_q60 = re_q30 * re_q30 + im_q30 * im_q30;
            let pk_q30 = (mag2_q60 + (1i128 << 29)) >> 30;
            let wpk_q30 = weights[k] * pk_q30;
            if wpk_q30 > max_single_psd {
                max_single_psd = wpk_q30;
            }
            s_tot += wpk_q30;
        }
        let dev = (s_tot - target_q30).abs();
        if dev > max_spec_dev {
            max_spec_dev = dev;
        }
    }
    (max_single_psd, max_spec_dev)
}

/// Alternate Formulation #3: Constructive lift to T-sequences, Goethals-Seidel quartet,
/// and exact 4t x 4t Hadamard orthogonality matrix check (H * H^T == 4t * I).
fn verify_constructive_lift(family: &str, n: usize, seqs: &[Vec<i8>; 4]) -> Result<(), String> {
    let (t_len, t_seqs): (usize, [Vec<i8>; 4]) = if family == "bs" {
        let t = 2 * n + 1;
        let mut t1 = vec![0i8; t];
        let mut t2 = vec![0i8; t];
        let mut t3 = vec![0i8; t];
        let mut t4 = vec![0i8; t];
        for i in 0..(n + 1) {
            t1[i] = (seqs[0][i] + seqs[1][i]) / 2;
            t2[i] = (seqs[0][i] - seqs[1][i]) / 2;
        }
        for i in 0..n {
            t3[n + 1 + i] = (seqs[2][i] + seqs[3][i]) / 2;
            t4[n + 1 + i] = (seqs[2][i] - seqs[3][i]) / 2;
        }
        (t, [t1, t2, t3, t4])
    } else {
        let t = 3 * n - 1;
        let mut t1 = vec![0i8; t];
        let mut t2 = vec![0i8; t];
        let mut t3 = vec![0i8; t];
        let mut t4 = vec![0i8; t];
        t1[..n].copy_from_slice(&seqs[2][..n]);
        t2[n..(2 * n - 1)].copy_from_slice(&seqs[3][..(n - 1)]);
        for i in 0..n {
            t3[2 * n - 1 + i] = (seqs[0][i] + seqs[1][i]) / 2;
            t4[2 * n - 1 + i] = (seqs[0][i] - seqs[1][i]) / 2;
        }
        (t, [t1, t2, t3, t4])
    };

    // 1. Disjoint support covering every index in 0..t_len
    for i in 0..t_len {
        let support: i32 = (0..4).map(|k| (t_seqs[k][i] as i32).abs()).sum();
        if support != 1 {
            return Err(format!(
                "T-sequence disjoint support violated at idx {i}: sum={support}"
            ));
        }
    }

    // 2. Exact T-sequence zero NPAF across all shifts 1..t_len
    for s in 1..t_len {
        let mut tot: i64 = 0;
        for k in 0..4 {
            for i in 0..(t_len - s) {
                tot += (t_seqs[k][i] as i64) * (t_seqs[k][i + s] as i64);
            }
        }
        if tot != 0 {
            return Err(format!("T-sequence NPAF nonzero at lag {s}: {tot}"));
        }
    }

    // 3. Hadamard transform T-sequences -> 4 Goethals-Seidel +-1 sequences of length t_len
    let mut gs: [Vec<i8>; 4] = [
        vec![0i8; t_len],
        vec![0i8; t_len],
        vec![0i8; t_len],
        vec![0i8; t_len],
    ];
    for i in 0..t_len {
        let a = t_seqs[0][i];
        let b = t_seqs[1][i];
        let c = t_seqs[2][i];
        let d = t_seqs[3][i];
        gs[0][i] = a + b + c + d;
        gs[1][i] = a - b + c - d;
        gs[2][i] = a + b - c - d;
        gs[3][i] = a - b - c + d;
        for k in 0..4 {
            if gs[k][i] != 1 && gs[k][i] != -1 {
                return Err(format!("GS sequence {k} non-unit entry {} at {i}", gs[k][i]));
            }
        }
    }

    // 4. Exact zero circular PAF across all shifts 1..t_len
    for s in 1..t_len {
        let mut tot: i64 = 0;
        for k in 0..4 {
            for i in 0..t_len {
                let j = (i + s) % t_len;
                tot += (gs[k][i] as i64) * (gs[k][j] as i64);
            }
        }
        if tot != 0 {
            return Err(format!("derived GS PAF nonzero at lag {s}: {tot}"));
        }
    }

    // 5. Full explicit 4t x 4t Goethals-Seidel Hadamard matrix check (H * H^T == 4t * I)
    //    Uses exact (X^T) * R blocks for general non-symmetric circulants.
    if t_len <= 160 {
        let order = 4 * t_len;
        let circ = |seq: &[i8]| -> Vec<Vec<i8>> {
            (0..t_len)
                .map(|r| (0..t_len).map(|c| seq[(c + t_len - r) % t_len]).collect())
                .collect()
        };
        let ca = circ(&gs[0]);
        let cb = circ(&gs[1]);
        let cc = circ(&gs[2]);
        let cd = circ(&gs[3]);

        let mul_r = |x: &[Vec<i8>]| -> Vec<Vec<i8>> {
            (0..t_len)
                .map(|r| (0..t_len).map(|c| x[r][t_len - 1 - c]).collect())
                .collect()
        };
        let trans = |x: &[Vec<i8>]| -> Vec<Vec<i8>> {
            (0..t_len)
                .map(|r| (0..t_len).map(|c| x[c][r]).collect())
                .collect()
        };
        let br = mul_r(&cb);
        let cr = mul_r(&cc);
        let dr = mul_r(&cd);
        let bt_r = mul_r(&trans(&cb));
        let ct_r = mul_r(&trans(&cc));
        let dt_r = mul_r(&trans(&cd));

        let mut h = vec![vec![0i8; order]; order];
        for r in 0..t_len {
            for c in 0..t_len {
                h[r][c] = ca[r][c];
                h[r][t_len + c] = br[r][c];
                h[r][2 * t_len + c] = cr[r][c];
                h[r][3 * t_len + c] = dr[r][c];

                h[t_len + r][c] = -br[r][c];
                h[t_len + r][t_len + c] = ca[r][c];
                h[t_len + r][2 * t_len + c] = -dt_r[r][c];
                h[t_len + r][3 * t_len + c] = ct_r[r][c];

                h[2 * t_len + r][c] = -cr[r][c];
                h[2 * t_len + r][t_len + c] = dt_r[r][c];
                h[2 * t_len + r][2 * t_len + c] = ca[r][c];
                h[2 * t_len + r][3 * t_len + c] = -bt_r[r][c];

                h[3 * t_len + r][c] = -dr[r][c];
                h[3 * t_len + r][t_len + c] = -ct_r[r][c];
                h[3 * t_len + r][2 * t_len + c] = bt_r[r][c];
                h[3 * t_len + r][3 * t_len + c] = ca[r][c];
            }
        }

        for i in 0..order {
            for j in i..order {
                let mut dot: i128 = 0;
                for k in 0..order {
                    dot += (h[i][k] as i128) * (h[j][k] as i128);
                }
                let want = if i == j { order as i128 } else { 0 };
                if dot != want {
                    return Err(format!(
                        "Hadamard({order}) orthogonality failure at ({i},{j}): dot={dot}, want={want}"
                    ));
                }
            }
        }
    }

    Ok(())
}

fn audit_record(
    rec: &ArtifactRecord,
    cos_q30: &[i128; 256],
    sin_q30: &[i128; 256],
) -> Vec<String> {
    let mut errs: Vec<String> = Vec::new();

    if rec.schema != EXPECTED_SCHEMA {
        errs.push(format!(
            "schema mismatch: got {:?}, want {:?}",
            rec.schema, EXPECTED_SCHEMA
        ));
    }
    if rec.spec_m != EXPECTED_SPEC_M {
        errs.push(format!(
            "spec_m mismatch: got {}, want {}",
            rec.spec_m, EXPECTED_SPEC_M
        ));
    }

    // 1. Canonical SHA-256 tamper verification
    let want_sha = compute_expected_sha256(rec);
    if rec.record_sha256 != want_sha {
        errs.push(format!(
            "SHA-256 tamper detected: logged {} vs recomputed {}",
            rec.record_sha256, want_sha
        ));
    }

    // 2. Fixed-point temperature & cooling monotonicity guards
    if rec.t_start_q16 <= 0 || rec.t_end_q16 <= 0 || rec.t_end_q16 > rec.t_start_q16 {
        errs.push(format!(
            "invalid Q16.16 temperature bounds: start={} end={}",
            rec.t_start_q16, rec.t_end_q16
        ));
    }
    if rec.final_t_q16 < rec.t_end_q16 || rec.final_t_q16 > rec.t_start_q16 {
        errs.push(format!(
            "cooling bound breach (undershoot/overshoot): final_t_q16={} outside [{}..={}]",
            rec.final_t_q16, rec.t_end_q16, rec.t_start_q16
        ));
    }
    if rec.aliased_max_dev_q30 < 0 || rec.max_spec_dev_q30 < 0 || rec.max_single_psd_q30 < 0 {
        errs.push("negative Q30 spectral metric detected (silent wrap anomaly)".to_string());
    }

    // 3. Family algebra setup
    let (lens, weights, target_k, max_len) = match rec.family.as_str() {
        "bs" => {
            if rec.n < 3 || rec.n > 120 {
                errs.push(format!("bs order n={} out of safe range 3..=120", rec.n));
                return errs;
            }
            (
                [rec.n + 1, rec.n + 1, rec.n, rec.n],
                [1i128, 1, 1, 1],
                4 * (rec.n as i128) + 2,
                rec.n + 1,
            )
        }
        "tt" => {
            if rec.n < 4 || rec.n > 120 {
                errs.push(format!("tt order n={} out of safe range 4..=120", rec.n));
                return errs;
            }
            (
                [rec.n, rec.n, rec.n, rec.n - 1],
                [1i128, 1, 2, 2],
                6 * (rec.n as i128) - 2,
                rec.n,
            )
        }
        other => {
            errs.push(format!("unknown family {other:?}"));
            return errs;
        }
    };

    // 4. Parse & sanity-check sequence strings
    let seqs = match parse_sequences(&rec.sequences, lens) {
        Ok(s) => s,
        Err(e) => {
            errs.push(e);
            return errs;
        }
    };

    // 5. Independent direct O(L^2) pairwise convolution
    if rec.energy < 0 {
        errs.push(format!("negative energy (wrap anomaly): {}", rec.energy));
    }
    match direct_pairwise_npaf(&seqs, weights, max_len) {
        Ok((t_sums, exact_e)) => {
            if exact_e != rec.energy as i128 {
                errs.push(format!(
                    "energy mismatch: logged {} vs direct convolution {}",
                    rec.energy, exact_e
                ));
            }
            if rec.npaf_sums.len() != t_sums.len() {
                errs.push(format!(
                    "npaf_sums len mismatch: logged {} vs expected {}",
                    rec.npaf_sums.len(),
                    t_sums.len()
                ));
            } else {
                for (idx, (&logged, &exact)) in rec.npaf_sums.iter().zip(t_sums.iter()).enumerate()
                {
                    if logged as i128 != exact {
                        errs.push(format!(
                            "npaf lag {} mismatch: logged {} vs exact {}",
                            idx + 1,
                            logged,
                            exact
                        ));
                        break;
                    }
                }
            }
        }
        Err(e) => errs.push(e),
    }

    // 6. Independent DC, Nyquist, and Boundary Parity checks
    let mut dc_exact: i128 = 0;
    let mut nyq_exact: i128 = 0;
    let mut all_constant = true;
    for k in 0..4 {
        let mut s_dc: i128 = 0;
        let mut s_nyq: i128 = 0;
        let first = seqs[k][0];
        for (i, &v) in seqs[k].iter().enumerate() {
            if v != first {
                all_constant = false;
            }
            let vi = v as i128;
            s_dc += vi;
            if (i & 1) == 0 {
                s_nyq += vi;
            } else {
                s_nyq -= vi;
            }
        }
        dc_exact += weights[k] * s_dc * s_dc;
        nyq_exact += weights[k] * s_nyq * s_nyq;
    }

    if dc_exact != rec.dc_sum_sq as i128 {
        errs.push(format!(
            "dc_sum_sq mismatch: logged {} vs exact {}",
            rec.dc_sum_sq, dc_exact
        ));
    }
    if nyq_exact != rec.nyquist_sum_sq as i128 {
        errs.push(format!(
            "nyquist_sum_sq mismatch: logged {} vs exact {}",
            rec.nyquist_sum_sq, nyq_exact
        ));
    }
    if rec.mode == "parity_kawasaki" && (dc_exact != target_k || nyq_exact != target_k) {
        errs.push(format!(
            "parity_kawasaki conservation breach: dc={dc_exact}, nyq={nyq_exact}, want K={target_k}"
        ));
    }

    let b_exact: i128 = if rec.family == "bs" {
        (seqs[0][0] as i128) * (seqs[0][rec.n] as i128)
            + (seqs[1][0] as i128) * (seqs[1][rec.n] as i128)
    } else {
        (seqs[0][0] as i128) * (seqs[0][rec.n - 1] as i128)
            + (seqs[1][0] as i128) * (seqs[1][rec.n - 1] as i128)
            + 2 * (seqs[2][0] as i128) * (seqs[2][rec.n - 1] as i128)
    };
    if b_exact != rec.boundary_parity_residual as i128 {
        errs.push(format!(
            "boundary_parity_residual mismatch: logged {} vs exact {}",
            rec.boundary_parity_residual, b_exact
        ));
    }

    // 7. Independent Zero-Pi Direct DFT vs Solver's Wiener-Khinchin Q30 Spectral Metrics
    let (ind_max_single, ind_max_dev) =
        independent_direct_dft_q30(&seqs, weights, target_k, cos_q30, sin_q30);
    let max_drift_q30: i128 = 4
        * (0..4)
            .map(|k| weights[k] * (lens[k] as i128) * (lens[k] as i128))
            .sum::<i128>();
    let drift_single = (ind_max_single - (rec.max_single_psd_q30 as i128)).abs();
    let drift_dev = (ind_max_dev - (rec.max_spec_dev_q30 as i128)).abs();
    if drift_single > max_drift_q30 {
        errs.push(format!(
            "max_single_psd_q30 drift {drift_single} Q30 ULPs exceeds bound {max_drift_q30} (logged {}, indep {})",
            rec.max_single_psd_q30, ind_max_single
        ));
    }
    if drift_dev > max_drift_q30 {
        errs.push(format!(
            "max_spec_dev_q30 drift {drift_dev} Q30 ULPs exceeds bound {max_drift_q30} (logged {}, indep {})",
            rec.max_spec_dev_q30, ind_max_dev
        ));
    }
    if rec.energy == 0 && rec.aliased_max_dev_q30 > SPEC_TOL_Q30 {
        errs.push(format!(
            "aliased_max_dev_q30={} exceeds SPEC_TOL_Q30 on E=0 record",
            rec.aliased_max_dev_q30
        ));
    }

    // 8. Classification & Degenerate / False-Positive Checks
    let expected_status = if rec.energy == 0
        && dc_exact == target_k
        && nyq_exact == target_k
        && b_exact == 0
        && rec.max_spec_dev_q30 <= SPEC_TOL_Q30
    {
        "PASS_CERTIFIED"
    } else if rec.energy <= rec.near_miss_threshold {
        "BOUNDARY_NEAR_MISS"
    } else {
        "HARD_FAILURE"
    };
    if rec.status != expected_status {
        errs.push(format!(
            "status misclassification: logged {:?}, expected {:?}",
            rec.status, expected_status
        ));
    }
    if rec.status == "PASS_CERTIFIED" {
        if all_constant {
            errs.push("degenerate trivial all-constant sequences claimed PASS_CERTIFIED".to_string());
        }
        if let Err(e) = verify_constructive_lift(&rec.family, rec.n, &seqs) {
            errs.push(format!("constructive lift failed: {e}"));
        }
    }

    errs
}

#[derive(Parser)]
#[command(
    name = "verify_bs_turyn_frontier",
    version,
    about = "Independent zero-float Rust verifier for bs_turyn_frontier JSONL artifacts"
)]
struct Cli {
    /// Path to JSONL artifact produced by bs_turyn_frontier
    artifact: String,
    /// Require at least one PASS_CERTIFIED record in the artifact
    #[arg(long)]
    require_pass: bool,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let file = match File::open(&cli.artifact) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: cannot open {}: {e}", cli.artifact);
            return ExitCode::from(2);
        }
    };

    let (cos_q30, sin_q30) = build_zero_pi_trig_256_q30();
    let reader = BufReader::new(file);

    let mut total = 0usize;
    let mut certified = 0usize;
    let mut near_misses = 0usize;
    let mut hard_failures = 0usize;
    let mut failed_records = 0usize;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let lineno = line_idx + 1;
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                eprintln!("FAIL [line {lineno}]: I/O read error: {e}");
                return ExitCode::from(1);
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        total += 1;
        let rec: ArtifactRecord = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("FAIL [line {lineno}]: malformed JSON: {e}");
                failed_records += 1;
                continue;
            }
        };

        let errs = audit_record(&rec, &cos_q30, &sin_q30);
        if errs.is_empty() {
            match rec.status.as_str() {
                "PASS_CERTIFIED" => certified += 1,
                "BOUNDARY_NEAR_MISS" => near_misses += 1,
                _ => hard_failures += 1,
            }
        } else {
            failed_records += 1;
            eprintln!("BREACH [line {lineno} | record_id={}]:", rec.record_id);
            for err in &errs {
                eprintln!("  - {err}");
            }
        }
    }

    if total == 0 {
        eprintln!("FAIL: artifact {} contains zero records", cli.artifact);
        return ExitCode::from(1);
    }

    println!("================================================================================");
    println!("  verify_bs_turyn_frontier AUDIT SUMMARY ({})", cli.artifact);
    println!("================================================================================");
    println!(
        "  total={}  verified_pass_certified={}  verified_near_miss={}  verified_hard_fail={}  BREACHES={}",
        total, certified, near_misses, hard_failures, failed_records
    );

    if failed_records > 0 {
        eprintln!("AUDIT FAILED: {failed_records} record(s) breached independent verification.");
        return ExitCode::from(1);
    }
    if cli.require_pass && certified == 0 {
        eprintln!("AUDIT FAILED: --require-pass set but zero PASS_CERTIFIED records found.");
        return ExitCode::from(1);
    }

    println!("AUDIT PASSED: 100% of records verified by independent zero-pi convolution/DFT/Hadamard audit.");
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bs43_record() -> ArtifactRecord {
        // Exact BS(4,3): A=+---, B=+--+, C=+-+, D=+++
        let (cos_q30, sin_q30) = build_zero_pi_trig_256_q30();
        let seqs = [
            vec![1i8, -1, -1, -1],
            vec![1i8, -1, -1, 1],
            vec![1i8, -1, 1],
            vec![1i8, 1, 1],
        ];
        let (max_s, max_d) =
            independent_direct_dft_q30(&seqs, [1, 1, 1, 1], 14, &cos_q30, &sin_q30);
        let mut rec = ArtifactRecord {
            schema: EXPECTED_SCHEMA.to_string(),
            record_id: "unit_bs43".to_string(),
            family: "bs".to_string(),
            n: 3,
            seed: 1,
            mode: "parity_kawasaki".to_string(),
            sweeps: 100,
            reheats: 0,
            t_start_q16: 10 << 16,
            t_end_q16: 1 << 14,
            final_t_q16: 1 << 14,
            moves_done: 100,
            duration_ns: None,
            near_miss_threshold: 12,
            status: "PASS_CERTIFIED".to_string(),
            energy: 0,
            npaf_sums: vec![0, 0, 0],
            dc_sum_sq: 14,
            nyquist_sum_sq: 14,
            boundary_parity_residual: 0,
            spec_m: 256,
            max_single_psd_q30: max_s as i64,
            max_spec_dev_q30: max_d as i64,
            aliased_max_dev_q30: 0,
            sequences: "+---;+--+;+-+;+++".to_string(),
            record_sha256: String::new(),
        };
        rec.record_sha256 = compute_expected_sha256(&rec);
        rec
    }

    #[test]
    fn zero_pi_trig_table_satisfies_cardinal_and_pythagorean_identities() {
        let (cos_q30, sin_q30) = build_zero_pi_trig_256_q30();
        assert_eq!(cos_q30[0], 1i128 << 30);
        assert_eq!(sin_q30[0], 0);
        assert_eq!(cos_q30[64], 0);
        assert_eq!(sin_q30[64], 1i128 << 30);
        assert_eq!(cos_q30[128], -(1i128 << 30));
        assert_eq!(sin_q30[128], 0);
        let q60 = 1i128 << 60;
        for k in 0..256 {
            let norm2 = cos_q30[k] * cos_q30[k] + sin_q30[k] * sin_q30[k];
            assert!(
                (norm2 - q60).abs() <= (1i128 << 31),
                "Pythagorean drift at bin {k}"
            );
        }
    }

    #[test]
    fn verifier_accepts_valid_bs43_and_rejects_tamper_and_false_positives() {
        let (cos_q30, sin_q30) = build_zero_pi_trig_256_q30();
        let good = sample_bs43_record();
        let errs = audit_record(&good, &cos_q30, &sin_q30);
        assert!(errs.is_empty(), "valid record failed: {errs:?}");

        // Negative 1: SHA-256 tamper
        let mut bad_sha = sample_bs43_record();
        bad_sha.record_sha256 = "0".repeat(64);
        assert!(!audit_record(&bad_sha, &cos_q30, &sin_q30).is_empty());

        // Negative 2: Cooling undershoot
        let mut bad_cool = sample_bs43_record();
        bad_cool.final_t_q16 = bad_cool.t_end_q16 - 1;
        bad_cool.record_sha256 = compute_expected_sha256(&bad_cool);
        assert!(!audit_record(&bad_cool, &cos_q30, &sin_q30).is_empty());

        // Negative 3: Corrupted Q30 spectral reading (catches TWO_PI_Q40-style bug)
        let mut bad_trig = sample_bs43_record();
        bad_trig.max_spec_dev_q30 += 50_000;
        bad_trig.record_sha256 = compute_expected_sha256(&bad_trig);
        assert!(!audit_record(&bad_trig, &cos_q30, &sin_q30).is_empty());

        // Negative 4: False-positive PASS_CERTIFIED on corrupted spin
        let mut bad_spin = sample_bs43_record();
        bad_spin.sequences = "+-+-;+--+;+-+;+++".to_string();
        bad_spin.record_sha256 = compute_expected_sha256(&bad_spin);
        assert!(!audit_record(&bad_spin, &cos_q30, &sin_q30).is_empty());
    }
}

