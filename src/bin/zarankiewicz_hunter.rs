//! `zarankiewicz_hunter`: Zero-float u64-bitset hunter for open Zarankiewicz
//! extremal matrix numbers:
//!   - `z22`: K_{2,2}-free m x n binary matrices (OEIS A072567 & ZeroThesis `zarankiewicz-c4-free`)
//!     Active open targets: 32x32 (189 <= z <= 190), 43x43 (290 <= z <= 294), 25..30, 33..42.
//!   - `z23`: K_{2,3}-free m x n binary matrices (OEIS A006613).
//!   - `z33`: K_{3,3}-free m x n binary matrices (OEIS A001198)
//!     Frontier (updated 13 Dec 2026): 23x24 and 24x24 are settled, z = 230 and 240 (J. Davies,
//!     Dec 2026); 25x25 and beyond are open.
//!
//! Uses exact O(col_deg) bitwise updates for z22/z23 and L1-register O(d^2) bitwise updates for z33,
//! paired with our 11:10 dense-rewiring ratio, periodic greedy max-clash repair + refill,
//! reheated polishing, independent exact verification, and `.txt` witness export for `scripts/check.py`.
//!
//! Zero floating-point types or operations anywhere in the binary.

#![forbid(unsafe_code)]
#![deny(clippy::float_arithmetic)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand};
use rayon::prelude::*;
use serde_json::json;

// ============================================================================
// Pure-Integer Core (Zero Floats)
// ============================================================================

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const EXP_TABLE_SIZE: usize = 4096;
const EXP_TABLE_SCALE_SHIFT: u32 = 8; // Covers dE / T in [0, 16)

const fn build_exp_table() -> [u32; EXP_TABLE_SIZE] {
    const Q60: u128 = 1u128 << 60;
    let mut table = [0u32; EXP_TABLE_SIZE];
    let mut i: usize = 0;
    while i < EXP_TABLE_SIZE {
        let mut res: u128 = Q60;
        let mut term: u128 = Q60;
        let mut k: u128 = 1;
        while k < 22 {
            term = (term * (i as u128)) / (4096 * k);
            if k % 2 == 1 {
                res -= term;
            } else {
                res += term;
            }
            k += 1;
        }
        let mut val = res;
        let mut sq = 0;
        while sq < 4 {
            val = (val * val) >> 60;
            sq += 1;
        }
        table[i] = ((val * (u32::MAX as u128)) >> 60) as u32;
        i += 1;
    }
    table
}

static EXP_TABLE: [u32; EXP_TABLE_SIZE] = build_exp_table();

#[inline]
fn metropolis_accept(delta_e: i64, temp_q16: i64, rng: &mut u64) -> bool {
    if delta_e <= 0 {
        return true;
    }
    if temp_q16 <= 0 {
        return false;
    }
    let idx = ((delta_e as i128) << (16 + EXP_TABLE_SCALE_SHIFT)) / (temp_q16 as i128);
    if idx >= EXP_TABLE_SIZE as i128 {
        return false;
    }
    (splitmix64(rng) as u32) < EXP_TABLE[idx as usize]
}

fn pow_q32(mut base_q32: u128, mut exp: u64) -> u128 {
    let mut res: u128 = 1u128 << 32;
    while exp > 0 {
        if exp & 1 == 1 {
            res = (res * base_q32) >> 32;
        }
        base_q32 = (base_q32 * base_q32) >> 32;
        exp >>= 1;
    }
    res
}

fn compute_decay_q32(t_start_q16: i64, t_end_q16: i64, sweeps: u64) -> u128 {
    if sweeps <= 1 || t_end_q16 >= t_start_q16 || t_start_q16 <= 0 {
        return 1u128 << 32;
    }
    let target_q32 = (((t_end_q16 as u128) << 32) / (t_start_q16 as u128)).max(1);
    let mut lo: u128 = 0;
    let mut hi: u128 = 1u128 << 32;
    for _ in 0..33 {
        let mid = (lo + hi) >> 1;
        if pow_q32(mid, sweeps - 1) < target_q32 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn parse_q16(text: &str) -> Result<i64, String> {
    let s = text.trim();
    if s.is_empty() || s.starts_with('-') {
        return Err(format!("temperature must be positive, got {text:?}"));
    }
    let parts: Vec<&str> = s.split('.').collect();
    if parts.len() > 2 {
        return Err(format!("invalid decimal {text:?}"));
    }
    let whole: u64 = if parts[0].is_empty() {
        0
    } else {
        parts[0].parse().map_err(|_| format!("bad integer in {text:?}"))?
    };
    let frac_q16: u64 = if parts.len() == 2 && !parts[1].is_empty() {
        let cut = parts[1].len().min(9);
        let num: u64 = parts[1][..cut].parse().map_err(|_| format!("bad fraction in {text:?}"))?;
        let denom = 10u64.pow(cut as u32);
        (num * 65_536 + denom / 2) / denom
    } else {
        0
    };
    let val = whole.checked_mul(65_536).and_then(|w| w.checked_add(frac_q16));
    match val {
        Some(v) if v > 0 && v <= (i64::MAX as u64 >> 24) => Ok(v as i64),
        _ => Err(format!("temperature {text:?} out of range")),
    }
}

fn format_q16(v: i64) -> String {
    let whole = v >> 16;
    let milli = (((v & 0xFFFF) as u64) * 1000 + 32_768) >> 16;
    format!("{whole}.{milli:03}")
}

fn export_matrix_txt(path: &str, m: usize, n: usize, row_bits: &[u64]) -> Result<(), String> {
    let mut out = String::with_capacity(m * (n + 1));
    for r in 0..m {
        let rb = row_bits[r];
        for c in 0..n {
            out.push(if ((rb >> c) & 1) == 1 { '1' } else { '0' });
        }
        out.push('\n');
    }
    fs::write(path, out).map_err(|e| format!("failed writing {path}: {e}"))
}

// ============================================================================
// Published Reference Bounds (Updated Nov 2026)
// ============================================================================

fn ref_z22(m: usize, n: usize) -> &'static str {
    if m == n {
        match n {
            13 => "OEIS A072567 exact = 52 (PG(2,3))",
            21 => "OEIS A072567 exact = 105 (PG(2,4))",
            24 => "OEIS A072567 exact = 122 (last published OEIS term)",
            31 => "OEIS A072567 exact = 186 (PG(2,5))",
            32 => "OPEN (ZeroThesis): 189 <= z(32,32;2,2) <= 190 (hit 190 -> SOLVES z(32)!)",
            43 => "OPEN (ZeroThesis): 290 <= z(43,43;2,2) <= 294 (hit 291+ -> NEW RECORD!)",
            _ => "OEIS A072567 Zarankiewicz z(n,n;2,2)",
        }
    } else {
        "Rectangular Zarankiewicz z(m,n;2,2)"
    }
}

fn ref_z33(m: usize, n: usize) -> &'static str {
    match (m, n) {
        (16, 16) => "OEIS A001198 exact: z(16,16;3,3) = 128 (k_3(16) = 129)",
        (17, 17) => "Exact (Nov 2026): z(17,17;3,3) = 138",
        (18, 18) => "Exact (Nov 2026): z(18,18;3,3) = 150",
        (19, 19) => "Exact (Nov 2026): z(19,19;3,3) = 164",
        (20, 20) => "Exact (Nov 2026): z(20,20;3,3) = 180",
        (21, 21) => "Exact (Nov 2026): z(21,21;3,3) = 193",
        (22, 22) => "Exact (Nov 2026): z(22,22;3,3) = 210",
        (23, 23) => "Exact (Nov 2026): z(23,23;3,3) = 225",
        (23, 24) | (24, 23) => "Exact (Dec 2026): z(23,24;3,3) = 230 (J. Davies, github.com/jasondavies/zarankiewicz-numbers)",
        (24, 24) => "Exact (Dec 2026): z(24,24;3,3) = 240 (J. Davies, github.com/jasondavies/zarankiewicz-numbers)",
        (25, 25) => "OPEN (Nov 28, 2026): z(25,25;3,3) frontier",
        _ => "OEIS A001198 Zarankiewicz z(m,n;3,3)",
    }
}

// ============================================================================
// Engine A: z(m, n; 2, t) for t in {2, 3} — O(col_deg) Bitset Engine
// ============================================================================

#[derive(Clone)]
struct Z2tState {
    m: usize,
    n: usize,
    t: usize, // 2 for K_{2,2}, 3 for K_{2,3}
    row_bits: Vec<u64>,
    col_bits: Vec<u64>,
    comm: Vec<i16>, // m x m shared-column count between row r1 and row r2
    ones: i64,
    violations: i64, // sum_{r1 < r2} C(comm[r1][r2], t)
    pen_w: i64,
    one_w: i64,
    energy: i64, // pen_w * violations - one_w * ones
}

impl Z2tState {
    fn from_rows(m: usize, n: usize, t: usize, row_bits: Vec<u64>, pen_w: i64, one_w: i64) -> Self {
        let mut col_bits = vec![0u64; n];
        let mut ones = 0i64;
        for r in 0..m {
            let mut rb = row_bits[r];
            ones += rb.count_ones() as i64;
            while rb != 0 {
                let c = rb.trailing_zeros() as usize;
                rb &= rb - 1;
                col_bits[c] |= 1u64 << r;
            }
        }
        let mut comm = vec![0i16; m * m];
        let mut violations = 0i64;
        for r1 in 0..m {
            for r2 in (r1 + 1)..m {
                let cn = (row_bits[r1] & row_bits[r2]).count_ones() as i64;
                comm[r1 * m + r2] = cn as i16;
                comm[r2 * m + r1] = cn as i16;
                violations += if t == 2 {
                    cn * (cn - 1) / 2
                } else {
                    cn * (cn - 1) * (cn - 2) / 6
                };
            }
        }
        let energy = pen_w * violations - one_w * ones;
        Self { m, n, t, row_bits, col_bits, comm, ones, violations, pen_w, one_w, energy }
    }

    fn verify_exact(m: usize, t: usize, row_bits: &[u64]) -> (i64, i64) {
        let ones: i64 = row_bits.iter().map(|rb| rb.count_ones() as i64).sum();
        let mut v = 0i64;
        for r1 in 0..m {
            for r2 in (r1 + 1)..m {
                let cn = (row_bits[r1] & row_bits[r2]).count_ones() as i64;
                v += if t == 2 {
                    cn * (cn - 1) / 2
                } else {
                    cn * (cn - 1) * (cn - 2) / 6
                };
            }
        }
        (ones, v)
    }

    #[inline]
    fn delta_cell(&self, r: usize, c: usize) -> (i64, i64, i64) {
        let adding = ((self.row_bits[r] >> c) & 1) == 0;
        let delta = if adding { 1i64 } else { -1i64 };
        let mut mask = self.col_bits[c] & !(1u64 << r);
        let row_off = r * self.m;
        let mut d_viol = 0i64;

        if self.t == 2 {
            if adding {
                while mask != 0 {
                    let r2 = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    d_viol += self.comm[row_off + r2] as i64;
                }
            } else {
                while mask != 0 {
                    let r2 = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    d_viol -= (self.comm[row_off + r2] as i64) - 1;
                }
            }
        } else if adding {
            while mask != 0 {
                let r2 = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let p = self.comm[row_off + r2] as i64;
                d_viol += p * (p - 1) / 2;
            }
        } else {
            while mask != 0 {
                let r2 = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let p = (self.comm[row_off + r2] as i64) - 1;
                d_viol -= p * (p - 1) / 2;
            }
        }

        let de = self.pen_w * d_viol - self.one_w * delta;
        (de, d_viol, delta)
    }

    #[inline]
    fn apply_cell(&mut self, r: usize, c: usize, de: i64, d_viol: i64, delta: i64) {
        let d16 = delta as i16;
        let mask_init = self.col_bits[c] & !(1u64 << r);
        self.row_bits[r] ^= 1u64 << c;
        self.col_bits[c] ^= 1u64 << r;

        let m = self.m;
        let row_off = r * m;
        let mut mask = mask_init;
        while mask != 0 {
            let r2 = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            self.comm[row_off + r2] += d16;
            self.comm[r2 * m + r] += d16;
        }
        self.ones += delta;
        self.violations += d_viol;
        self.energy += de;
    }

    /// Greedy max-clash repair + greedy legal refill.
    fn repair_and_fill(&self, rng: &mut u64) -> (i64, Vec<u64>) {
        let mut tmp = self.clone();
        while tmp.violations > 0 {
            let mut best_r = 0usize;
            let mut best_c = 0usize;
            let mut best_drop = 0i64;
            for r in 0..tmp.m {
                let mut rb = tmp.row_bits[r];
                while rb != 0 {
                    let c = rb.trailing_zeros() as usize;
                    rb &= rb - 1;
                    let (_, dv, _) = tmp.delta_cell(r, c);
                    let drop = -dv;
                    if drop > best_drop || (drop == best_drop && (splitmix64(rng) & 1) == 0) {
                        best_drop = drop;
                        best_r = r;
                        best_c = c;
                    }
                }
            }
            if best_drop <= 0 {
                break;
            }
            let (de, dv, dl) = tmp.delta_cell(best_r, best_c);
            tmp.apply_cell(best_r, best_c, de, dv, dl);
        }
        // Greedy legal refill
        let mut zeros: Vec<(usize, usize)> = Vec::new();
        for r in 0..tmp.m {
            let rb = tmp.row_bits[r];
            for c in 0..tmp.n {
                if ((rb >> c) & 1) == 0 {
                    zeros.push((r, c));
                }
            }
        }
        for i in (1..zeros.len()).rev() {
            let j = (splitmix64(rng) % ((i + 1) as u64)) as usize;
            zeros.swap(i, j);
        }
        for (r, c) in zeros {
            let (de, dv, dl) = tmp.delta_cell(r, c);
            if dv == 0 {
                tmp.apply_cell(r, c, de, dv, dl);
            }
        }
        (tmp.ones, tmp.row_bits)
    }
}

struct ZRunSummary {
    seed: u64,
    best_ones: i64,
    best_rows: Vec<u64>,
    flips_done: u64,
    repairs: u64,
    duration_ns: u64,
}

fn run_z2t_once(
    m: usize,
    n: usize,
    t: usize,
    pen_w: i64,
    one_w: i64,
    sweeps: u64,
    reheats: u32,
    t_start_q16: i64,
    t_end_q16: i64,
    seed: u64,
) -> ZRunSummary {
    let t0 = Instant::now();
    let mut rng = seed ^ 0xA076_1D64_78BD_642F;
    let mut st = Z2tState::from_rows(m, n, t, vec![0u64; m], pen_w, one_w);
    let mut best_ones = 0i64;
    let mut best_rows = st.row_bits.clone();
    let cells = m * n;
    let mut flips_done = 0u64;
    let mut repairs = 0u64;

    for stage in 0..=(reheats) {
        let stage_sweeps = if stage == 0 { sweeps } else { (sweeps / 2).max(2_000) };
        let stage_ts = if stage == 0 {
            t_start_q16
        } else {
            st = Z2tState::from_rows(m, n, t, best_rows.clone(), pen_w, one_w);
            (t_start_q16 / 2).max(t_end_q16)
        };
        let decay = compute_decay_q32(stage_ts, t_end_q16, stage_sweeps);
        let mut temp_q32 = (stage_ts as u128) << 16;

        for sw in 0..stage_sweeps {
            let temp_q16 = ((temp_q32 >> 16).max(1)) as i64;
            for _ in 0..cells {
                let r_raw = splitmix64(&mut rng);
                let r = (r_raw % (m as u64)) as usize;
                let c = ((r_raw >> 16) % (n as u64)) as usize;
                flips_done += 1;
                let (de, dv, dl) = st.delta_cell(r, c);
                if metropolis_accept(de, temp_q16, &mut rng) {
                    st.apply_cell(r, c, de, dv, dl);
                    if st.violations == 0 && st.ones > best_ones {
                        best_ones = st.ones;
                        best_rows.clone_from(&st.row_bits);
                    }
                }
            }
            if (sw & 63) == 63 && st.violations > 0 && st.violations <= 12 && st.ones > best_ones {
                repairs += 1;
                let (ro, rrows) = st.repair_and_fill(&mut rng);
                if ro > best_ones {
                    best_ones = ro;
                    best_rows = rrows;
                }
            }
            temp_q32 = (temp_q32 * decay) >> 32;
        }
        if st.violations > 0 && st.ones > best_ones {
            repairs += 1;
            let (ro, rrows) = st.repair_and_fill(&mut rng);
            if ro > best_ones {
                best_ones = ro;
                best_rows = rrows;
            }
        }
    }

    let (vo, vv) = Z2tState::verify_exact(m, t, &best_rows);
    assert_eq!(vo, best_ones);
    assert_eq!(vv, 0);
    ZRunSummary {
        seed,
        best_ones,
        best_rows,
        flips_done,
        repairs,
        duration_ns: t0.elapsed().as_nanos() as u64,
    }
}

// ============================================================================
// Engine B: z(m, n; 3, 3) — Register-Hot O(d^2) Bitset Engine (OEIS A001198)
// ============================================================================

#[derive(Clone)]
struct Z33State {
    m: usize,
    n: usize,
    row_bits: Vec<u64>,
    col_bits: Vec<u64>,
    ones: i64,
    k33: i64,
    pen_w: i64,
    one_w: i64,
    energy: i64,
}

impl Z33State {
    fn from_rows(m: usize, n: usize, row_bits: Vec<u64>, pen_w: i64, one_w: i64) -> Self {
        let mut col_bits = vec![0u64; n];
        let mut ones = 0i64;
        for r in 0..m {
            let mut rb = row_bits[r];
            ones += rb.count_ones() as i64;
            while rb != 0 {
                let c = rb.trailing_zeros() as usize;
                rb &= rb - 1;
                col_bits[c] |= 1u64 << r;
            }
        }
        let (_, k33) = Self::verify_exact(m, &row_bits);
        let energy = pen_w * k33 - one_w * ones;
        Self { m, n, row_bits, col_bits, ones, k33, pen_w, one_w, energy }
    }

    fn verify_exact(m: usize, row_bits: &[u64]) -> (i64, i64) {
        let ones: i64 = row_bits.iter().map(|rb| rb.count_ones() as i64).sum();
        let mut tot = 0i64;
        for r1 in 0..m {
            for r2 in (r1 + 1)..m {
                let m12 = row_bits[r1] & row_bits[r2];
                if m12.count_ones() < 3 {
                    continue;
                }
                for r3 in (r2 + 1)..m {
                    let k = (m12 & row_bits[r3]).count_ones() as i64;
                    if k >= 3 {
                        tot += k * (k - 1) * (k - 2) / 6;
                    }
                }
            }
        }
        (ones, tot)
    }

    /// Exact count of K_{3,3} submatrices containing cell (r, c), computed in L1 registers.
    #[inline]
    fn count_k33_through(&self, r: usize, c: usize) -> i64 {
        let mut cmask = self.col_bits[c] & !(1u64 << r);
        let mut rows = [0usize; 64];
        let mut len = 0usize;
        while cmask != 0 {
            rows[len] = cmask.trailing_zeros() as usize;
            cmask &= cmask - 1;
            len += 1;
        }
        if len < 2 {
            return 0;
        }
        let rmask = self.row_bits[r] & !(1u64 << c);
        if rmask.count_ones() < 2 {
            return 0;
        }
        let mut cnt = 0i64;
        for i in 0..len {
            let m1 = rmask & self.row_bits[rows[i]];
            if m1.count_ones() < 2 {
                continue;
            }
            for j in (i + 1)..len {
                let k = (m1 & self.row_bits[rows[j]]).count_ones() as i64;
                if k >= 2 {
                    cnt += k * (k - 1) / 2;
                }
            }
        }
        cnt
    }

    #[inline]
    fn delta_cell(&self, r: usize, c: usize) -> (i64, i64, i64) {
        let adding = ((self.row_bits[r] >> c) & 1) == 0;
        let delta = if adding { 1i64 } else { -1i64 };
        let through = self.count_k33_through(r, c);
        let d_k33 = if adding { through } else { -through };
        let de = self.pen_w * d_k33 - self.one_w * delta;
        (de, d_k33, delta)
    }

    #[inline]
    fn apply_cell(&mut self, r: usize, c: usize, de: i64, d_k33: i64, delta: i64) {
        self.row_bits[r] ^= 1u64 << c;
        self.col_bits[c] ^= 1u64 << r;
        self.ones += delta;
        self.k33 += d_k33;
        self.energy += de;
    }

    fn repair_and_fill(&self, rng: &mut u64) -> (i64, Vec<u64>) {
        let mut tmp = self.clone();
        while tmp.k33 > 0 {
            let mut best_r = 0usize;
            let mut best_c = 0usize;
            let mut best_drop = 0i64;
            for r in 0..tmp.m {
                let mut rb = tmp.row_bits[r];
                while rb != 0 {
                    let c = rb.trailing_zeros() as usize;
                    rb &= rb - 1;
                    let drop = tmp.count_k33_through(r, c);
                    if drop > best_drop || (drop == best_drop && (splitmix64(rng) & 1) == 0) {
                        best_drop = drop;
                        best_r = r;
                        best_c = c;
                    }
                }
            }
            if best_drop <= 0 {
                break;
            }
            let (de, dk, dl) = tmp.delta_cell(best_r, best_c);
            tmp.apply_cell(best_r, best_c, de, dk, dl);
        }
        let mut zeros: Vec<(usize, usize)> = Vec::new();
        for r in 0..tmp.m {
            let rb = tmp.row_bits[r];
            for c in 0..tmp.n {
                if ((rb >> c) & 1) == 0 {
                    zeros.push((r, c));
                }
            }
        }
        for i in (1..zeros.len()).rev() {
            let j = (splitmix64(rng) % ((i + 1) as u64)) as usize;
            zeros.swap(i, j);
        }
        for (r, c) in zeros {
            let (de, dk, dl) = tmp.delta_cell(r, c);
            if dk == 0 {
                tmp.apply_cell(r, c, de, dk, dl);
            }
        }
        (tmp.ones, tmp.row_bits)
    }
}

fn run_z33_once(
    m: usize,
    n: usize,
    pen_w: i64,
    one_w: i64,
    sweeps: u64,
    reheats: u32,
    t_start_q16: i64,
    t_end_q16: i64,
    seed: u64,
) -> ZRunSummary {
    let t0 = Instant::now();
    let mut rng = seed ^ 0x517C_C1B7_2722_0A95;
    let mut st = Z33State::from_rows(m, n, vec![0u64; m], pen_w, one_w);
    let mut best_ones = 0i64;
    let mut best_rows = st.row_bits.clone();
    let cells = m * n;
    let mut flips_done = 0u64;
    let mut repairs = 0u64;

    for stage in 0..=(reheats) {
        let stage_sweeps = if stage == 0 { sweeps } else { (sweeps / 2).max(2_000) };
        let stage_ts = if stage == 0 {
            t_start_q16
        } else {
            st = Z33State::from_rows(m, n, best_rows.clone(), pen_w, one_w);
            (t_start_q16 / 2).max(t_end_q16)
        };
        let decay = compute_decay_q32(stage_ts, t_end_q16, stage_sweeps);
        let mut temp_q32 = (stage_ts as u128) << 16;

        for sw in 0..stage_sweeps {
            let temp_q16 = ((temp_q32 >> 16).max(1)) as i64;
            for _ in 0..cells {
                let r_raw = splitmix64(&mut rng);
                let r = (r_raw % (m as u64)) as usize;
                let c = ((r_raw >> 16) % (n as u64)) as usize;
                flips_done += 1;
                let (de, dk, dl) = st.delta_cell(r, c);
                if metropolis_accept(de, temp_q16, &mut rng) {
                    st.apply_cell(r, c, de, dk, dl);
                    if st.k33 == 0 && st.ones > best_ones {
                        best_ones = st.ones;
                        best_rows.clone_from(&st.row_bits);
                    }
                }
            }
            if (sw & 63) == 63 && st.k33 > 0 && st.k33 <= 12 && st.ones > best_ones {
                repairs += 1;
                let (ro, rrows) = st.repair_and_fill(&mut rng);
                if ro > best_ones {
                    best_ones = ro;
                    best_rows = rrows;
                }
            }
            temp_q32 = (temp_q32 * decay) >> 32;
        }
        if st.k33 > 0 && st.ones > best_ones {
            repairs += 1;
            let (ro, rrows) = st.repair_and_fill(&mut rng);
            if ro > best_ones {
                best_ones = ro;
                best_rows = rrows;
            }
        }
    }

    let (vo, vk) = Z33State::verify_exact(m, &best_rows);
    assert_eq!(vo, best_ones);
    assert_eq!(vk, 0);
    ZRunSummary {
        seed,
        best_ones,
        best_rows,
        flips_done,
        repairs,
        duration_ns: t0.elapsed().as_nanos() as u64,
    }
}

// ============================================================================
// CLI & Dispatcher
// ============================================================================

#[derive(Parser)]
#[command(
    name = "zarankiewicz_hunter",
    version,
    about = "Zero-float u64-bitset hunter for open Zarankiewicz numbers z(m,n;2,2), z(m,n;2,3), z(m,n;3,3)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Hunt K_{2,2}-free binary matrices z(m, n; 2, 2) (OEIS A072567 & ZeroThesis)
    Z22 {
        #[arg(long)]
        rows: usize,
        #[arg(long)]
        cols: Option<usize>,
        #[arg(long, default_value_t = 11)]
        pen_weight: i64,
        #[arg(long, default_value_t = 10)]
        one_weight: i64,
        #[arg(long, default_value_t = 64)]
        runs: u64,
        #[arg(long, default_value_t = 80_000)]
        sweeps: u64,
        #[arg(long, default_value_t = 4)]
        reheats: u32,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value = "12.0")]
        t_start: String,
        #[arg(long, default_value = "0.25")]
        t_end: String,
        #[arg(long)]
        out_prefix: Option<String>,
        #[arg(long)]
        log: Option<String>,
        #[arg(long)]
        verbose: bool,
    },
    /// Hunt K_{2,3}-free binary matrices z(m, n; 2, 3) (OEIS A006613)
    Z23 {
        #[arg(long)]
        rows: usize,
        #[arg(long)]
        cols: Option<usize>,
        #[arg(long, default_value_t = 11)]
        pen_weight: i64,
        #[arg(long, default_value_t = 10)]
        one_weight: i64,
        #[arg(long, default_value_t = 64)]
        runs: u64,
        #[arg(long, default_value_t = 60_000)]
        sweeps: u64,
        #[arg(long, default_value_t = 4)]
        reheats: u32,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value = "12.0")]
        t_start: String,
        #[arg(long, default_value = "0.25")]
        t_end: String,
        #[arg(long)]
        out_prefix: Option<String>,
        #[arg(long)]
        log: Option<String>,
        #[arg(long)]
        verbose: bool,
    },
    /// Hunt K_{3,3}-free binary matrices z(m, n; 3, 3) (OEIS A001198, Nov 2026 frontier: 23x24, 24x24, 25x25)
    Z33 {
        #[arg(long)]
        rows: usize,
        #[arg(long)]
        cols: Option<usize>,
        #[arg(long, default_value_t = 11)]
        pen_weight: i64,
        #[arg(long, default_value_t = 10)]
        one_weight: i64,
        #[arg(long, default_value_t = 64)]
        runs: u64,
        #[arg(long, default_value_t = 60_000)]
        sweeps: u64,
        #[arg(long, default_value_t = 4)]
        reheats: u32,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value = "12.0")]
        t_start: String,
        #[arg(long, default_value = "0.25")]
        t_end: String,
        #[arg(long)]
        out_prefix: Option<String>,
        #[arg(long)]
        log: Option<String>,
        #[arg(long)]
        verbose: bool,
    },
}

fn finish_report(
    mode: &str,
    ref_str: &str,
    m: usize,
    n: usize,
    pen_w: i64,
    one_w: i64,
    ts: i64,
    te: i64,
    runs: u64,
    wall_ms: u128,
    results: &[ZRunSummary],
    out_prefix: Option<String>,
    log_path: Option<String>,
    verbose: bool,
) -> ExitCode {
    let Some(best) = results.iter().max_by_key(|r| r.best_ones) else {
        return ExitCode::FAILURE;
    };
    let mut log_f = match log_path
        .as_ref()
        .map(|p| OpenOptions::new().create(true).append(true).open(p))
        .transpose()
    {
        Ok(f) => f,
        Err(e) => {
            eprintln!("refused: cannot open log: {e}");
            return ExitCode::from(1);
        }
    };
    let tot_flips: u128 = results.iter().map(|r| r.flips_done as u128).sum();
    let tot_ns: u128 = results.iter().map(|r| r.duration_ns as u128).sum();
    let tot_rep: u64 = results.iter().map(|r| r.repairs).sum();

    for r in results {
        if verbose {
            println!(
                "seed {:>6}  ones {:>4}  repairs {:>4}  {} ms",
                r.seed,
                r.best_ones,
                r.repairs,
                r.duration_ns / 1_000_000
            );
        }
        if let Some(f) = log_f.as_mut() {
            let line = json!({
                "schema": "zarankiewicz_hunter.run.v1",
                "mode": mode, "rows": m, "cols": n,
                "pen_weight": pen_w, "one_weight": one_w,
                "seed": r.seed, "best_ones": r.best_ones,
                "flips_done": r.flips_done, "repairs": r.repairs, "duration_ns": r.duration_ns
            });
            if let Err(e) = writeln!(f, "{line}") {
                eprintln!("log write failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    let rmin = best.best_rows.iter().map(|rb| rb.count_ones()).min().unwrap_or(0);
    let rmax = best.best_rows.iter().map(|rb| rb.count_ones()).max().unwrap_or(0);
    println!(
        "zarankiewicz_hunter {mode} {m}x{n} (ratio {pen_w}:{one_w}, T {}->{}): {runs} runs, wall {wall_ms} ms",
        format_q16(ts),
        format_q16(te)
    );
    println!("  reference        {ref_str}");
    println!("  best ones        {} (0 violations verified, seed {}, row deg {rmin}..{rmax})", best.best_ones, best.seed);
    println!("  flips/sec/thread {} (repairs triggered: {tot_rep})", (tot_flips * 1_000_000_000) / tot_ns.max(1));

    if let Some(prefix) = out_prefix {
        let path = format!("{prefix}_{mode}_{m}x{n}_ones{}.txt", best.best_ones);
        match export_matrix_txt(&path, m, n, &best.best_rows) {
            Ok(()) => println!("  witness saved    {path} (verify with: python3 scripts/check.py {mode} {path})"),
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    // The energy is pen_weight * violations - one_weight * ones in i64 with
    // overflow checks off in release; bounded weights keep it far from wrapping.
    let (pen_w, one_w) = match &cli.cmd {
        Command::Z22 { pen_weight, one_weight, .. }
        | Command::Z23 { pen_weight, one_weight, .. }
        | Command::Z33 { pen_weight, one_weight, .. } => (*pen_weight, *one_weight),
    };
    if !(1..=1_000_000).contains(&pen_w) || !(1..=1_000_000).contains(&one_w) {
        eprintln!("refused: --pen-weight and --one-weight must each be between 1 and 1000000");
        return ExitCode::from(2);
    }
    match cli.cmd {
        Command::Z22 { rows, cols, pen_weight, one_weight, runs, sweeps, reheats, seed, t_start, t_end, out_prefix, log, verbose } => {
            let m = rows;
            let n = cols.unwrap_or(rows);
            if m < 2 || n < 2 || m > 64 || n > 64 || runs == 0 {
                eprintln!("refused: rows/cols must be in 2..=64 and runs >= 1");
                return ExitCode::from(2);
            }
            let ts = match parse_q16(&t_start) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let te = match parse_q16(&t_end) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let seeds: Vec<u64> = (0..runs).map(|k| seed.wrapping_add(k)).collect();
            let t0 = Instant::now();
            let results: Vec<_> = seeds.par_iter().map(|&s| run_z2t_once(m, n, 2, pen_weight, one_weight, sweeps, reheats, ts, te, s)).collect();
            finish_report("z22", ref_z22(m, n), m, n, pen_weight, one_weight, ts, te, runs, t0.elapsed().as_millis(), &results, out_prefix, log, verbose)
        }
        Command::Z23 { rows, cols, pen_weight, one_weight, runs, sweeps, reheats, seed, t_start, t_end, out_prefix, log, verbose } => {
            let m = rows;
            let n = cols.unwrap_or(rows);
            if m < 2 || n < 3 || m > 64 || n > 64 || runs == 0 {
                eprintln!("refused: rows in 2..=64, cols in 3..=64, runs >= 1");
                return ExitCode::from(2);
            }
            let ts = match parse_q16(&t_start) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let te = match parse_q16(&t_end) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let seeds: Vec<u64> = (0..runs).map(|k| seed.wrapping_add(k)).collect();
            let t0 = Instant::now();
            let results: Vec<_> = seeds.par_iter().map(|&s| run_z2t_once(m, n, 3, pen_weight, one_weight, sweeps, reheats, ts, te, s)).collect();
            finish_report("z23", "OEIS A006613 Zarankiewicz z(m,n;2,3)", m, n, pen_weight, one_weight, ts, te, runs, t0.elapsed().as_millis(), &results, out_prefix, log, verbose)
        }
        Command::Z33 { rows, cols, pen_weight, one_weight, runs, sweeps, reheats, seed, t_start, t_end, out_prefix, log, verbose } => {
            let m = rows;
            let n = cols.unwrap_or(rows);
            if m < 3 || n < 3 || m > 64 || n > 64 || runs == 0 {
                eprintln!("refused: rows/cols must be in 3..=64 and runs >= 1");
                return ExitCode::from(2);
            }
            let ts = match parse_q16(&t_start) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let te = match parse_q16(&t_end) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let seeds: Vec<u64> = (0..runs).map(|k| seed.wrapping_add(k)).collect();
            let t0 = Instant::now();
            let results: Vec<_> = seeds.par_iter().map(|&s| run_z33_once(m, n, pen_weight, one_weight, sweeps, reheats, ts, te, s)).collect();
            finish_report("z33", ref_z33(m, n), m, n, pen_weight, one_weight, ts, te, runs, t0.elapsed().as_millis(), &results, out_prefix, log, verbose)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z22_and_z23_incremental_exact() {
        for t in [2usize, 3usize] {
            let mut st = Z2tState::from_rows(12, 14, t, vec![0u64; 12], 11, 10);
            let mut rng = 42u64 + t as u64;
            for _ in 0..400 {
                let r = (splitmix64(&mut rng) % 12) as usize;
                let c = (splitmix64(&mut rng) % 14) as usize;
                let (de, dv, dl) = st.delta_cell(r, c);
                st.apply_cell(r, c, de, dv, dl);
                let (vo, vv) = Z2tState::verify_exact(12, t, &st.row_bits);
                assert_eq!(st.ones, vo);
                assert_eq!(st.violations, vv);
                assert_eq!(st.energy, 11 * vv - 10 * vo);
            }
        }
    }

    #[test]
    fn z33_incremental_exact() {
        let mut st = Z33State::from_rows(12, 13, vec![0u64; 12], 11, 10);
        let mut rng = 1234u64;
        for _ in 0..400 {
            let r = (splitmix64(&mut rng) % 12) as usize;
            let c = (splitmix64(&mut rng) % 13) as usize;
            let (de, dk, dl) = st.delta_cell(r, c);
            st.apply_cell(r, c, de, dk, dl);
            let (vo, vk) = Z33State::verify_exact(12, &st.row_bits);
            assert_eq!(st.ones, vo);
            assert_eq!(st.k33, vk);
            assert_eq!(st.energy, 11 * vk - 10 * vo);
        }
    }

    #[test]
    fn z22_cracks_pg23_exact_52() {
        let ts = parse_q16("10.0").unwrap();
        let te = parse_q16("0.25").unwrap();
        let best = (1..=8u64)
            .map(|s| run_z2t_once(13, 13, 2, 11, 10, 8_000, 1, ts, te, s).best_ones)
            .max()
            .unwrap();
        assert_eq!(best, 52);
    }

    #[test]
    fn z33_repair_eliminates_all_k33() {
        let full = vec![(1u64 << 8) - 1; 8];
        let st = Z33State::from_rows(8, 8, full, 11, 10);
        assert!(st.k33 > 0);
        let mut rng = 77u64;
        let (ro, rrows) = st.repair_and_fill(&mut rng);
        let (vo, vk) = Z33State::verify_exact(8, &rrows);
        assert_eq!(vo, ro);
        assert_eq!(vk, 0);
    }
}
