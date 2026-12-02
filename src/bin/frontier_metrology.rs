//! `frontier_metrology`: Unified zero-float integer simulated-annealing
//! metrology suite for open mathematical & cryptographic benchmarks:
//!   1. `suite`    — One-command calibrated flash-test scorecard across all 5 engines.
//!   2. `hadamard` — Goethals-Seidel Hadamard with 4-square Diophantine row-sum locking,
//!      O(n) Kawasaki swaps, pure-integer Q30 PSD pruning/check,
//!      automatic reheated local polish, and exact i128 H*H^T verifier.
//!   3. `labs`     — Low Autocorrelation Binary Sequences (general O(L) + `--skew` O(L/2)).
//!   4. `c4free`   — Erdos / Zarankiewicz C4-free extremal graphs ex(n, C_4) (O(n) update).
//!   5. `svp`      — Post-quantum Lattice SVP in exact i128 (Gram O(1) delta + Darmstadt parser).
//!   6. `kissing`  — High-dimensional kissing numbers & discrete spherical codes (E8 + open d).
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
// Shared Pure-Integer Core (Zero Floats)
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

/// Compile-time pure-integer table: EXP_TABLE[i] = floor(exp(-i / 256) * u32::MAX).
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

/// Overflow-safe pure-integer Q16.16 Metropolis acceptance for i128 energies.
#[inline]
fn metropolis_accept_i128(delta_e: i128, temp_q16: i128, rng_state: &mut u64) -> bool {
    if delta_e <= 0 {
        return true;
    }
    if temp_q16 <= 0 {
        return false;
    }
    let shift = 16 + EXP_TABLE_SCALE_SHIFT;
    let table_idx = match delta_e.checked_shl(shift) {
        Some(num) => num / temp_q16,
        None => {
            if delta_e / temp_q16 >= 1 {
                return false;
            }
            let scaled_t = temp_q16 >> shift;
            if scaled_t <= 0 {
                return false;
            }
            delta_e / scaled_t
        }
    };
    if table_idx >= EXP_TABLE_SIZE as i128 {
        return false;
    }
    (splitmix64(rng_state) as u32) < EXP_TABLE[table_idx as usize]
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

fn compute_decay_q32(t_start_q16: i128, t_end_q16: i128, sweeps: u64) -> u128 {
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

fn parse_q16_i128(text: &str) -> Result<i128, String> {
    let s = text.trim();
    if s.is_empty() || s.starts_with('-') {
        return Err(format!("temperature must be positive, got {text:?}"));
    }
    let parts: Vec<&str> = s.split('.').collect();
    if parts.len() > 2 {
        return Err(format!("invalid decimal {text:?}"));
    }
    let whole: u128 = if parts[0].is_empty() {
        0
    } else {
        parts[0].parse().map_err(|_| format!("invalid integer part in {text:?}"))?
    };
    let frac_q16: u128 = if parts.len() == 2 && !parts[1].is_empty() {
        let cut = parts[1].len().min(9);
        let frac_num: u128 =
            parts[1][..cut].parse().map_err(|_| format!("invalid fraction in {text:?}"))?;
        let denom = 10u128.pow(cut as u32);
        (frac_num * 65_536 + denom / 2) / denom
    } else {
        0
    };
    let val = whole.checked_mul(65_536).and_then(|w| w.checked_add(frac_q16));
    match val {
        Some(v) if v > 0 && v <= (i128::MAX as u128 >> 32) => Ok(v as i128),
        _ => Err(format!("temperature {text:?} out of range")),
    }
}

fn format_q16_i128(v: i128) -> String {
    let whole = v >> 16;
    let milli = (((v & 0xFFFF) as u128) * 1000 + 32_768) >> 16;
    format!("{whole}.{milli:03}")
}

fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x0 = 1u128 << ((128 - n.leading_zeros()).div_ceil(2));
    loop {
        let x1 = (x0 + n / x0) >> 1;
        if x1 >= x0 {
            return x0;
        }
        x0 = x1;
    }
}

fn isqrt_usize(x: usize) -> usize {
    isqrt_u128(x as u128) as usize
}

/// Pure-integer Q30 cosine of `(2 * pi * num / den)` with error < 4e-6.
fn cos_turn_q30(num: usize, den: usize) -> i128 {
    const Q40: i128 = 1i128 << 40;
    const HALF_TURN: i128 = 1i128 << 39;
    const FULL_TURN: i128 = 1i128 << 40;
    // round(2 * pi * 2^40). The previous value, 6_908_450_504_456, was 15,199,741 too
    // large and put errors of up to 3,711 Q30 ULPs into this cosine.
    const TWO_PI_Q40: i128 = 6_908_435_304_715;

    let rem = (num % den) as i128;
    let frac = (rem << 40) / (den as i128);
    let quadrant = frac >> 38;
    let (sign, u) = match quadrant {
        0 => (1i128, frac),
        1 => (-1i128, HALF_TURN - frac),
        2 => (-1i128, frac - HALF_TURN),
        _ => (1i128, FULL_TURN - frac),
    };
    let theta = (u * TWO_PI_Q40) >> 40;
    let th2 = (theta * theta) >> 40;
    let mut res = Q40;
    let mut term = Q40;
    for k in 1..9i128 {
        term = ((term * th2) >> 40) / ((2 * k - 1) * (2 * k));
        if k % 2 == 1 {
            res -= term;
        } else {
            res += term;
        }
    }
    sign * (res >> 10)
}

fn format_pm_seq(s: &[i8]) -> String {
    s.iter().map(|&v| if v > 0 { '+' } else { '-' }).collect()
}

fn format_merit_4dp(len: usize, energy: i64) -> String {
    if energy <= 0 {
        return "inf".to_string();
    }
    let num = (len as u128) * (len as u128) * 10_000;
    let den = 2u128 * (energy as u128);
    let scaled = (num + den / 2) / den;
    format!("{}.{:04}", scaled / 10_000, scaled % 10_000)
}

fn open_log(path: &Option<String>) -> Result<Option<fs::File>, String> {
    path.as_ref()
        .map(|p| OpenOptions::new().create(true).append(true).open(p).map_err(|e| e.to_string()))
        .transpose()
}

fn append_log(log: &mut Option<fs::File>, payload: serde_json::Value) -> Result<(), String> {
    if let Some(f) = log.as_mut() {
        writeln!(f, "{payload}").map_err(|e| format!("log write failed: {e}"))?;
    }
    Ok(())
}

// ============================================================================
// CLI Definition
// ============================================================================

#[derive(Parser)]
#[command(
    name = "frontier_metrology",
    version,
    about = "Zero-float integer SA metrology suite (Suite / Hadamard / LABS / C4-free / SVP / Kissing)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run a calibrated ~15-second flash-test scorecard across all 5 engines
    Suite,
    /// Goethals-Seidel Hadamard with 4-square Diophantine locking, Kawasaki swaps, PSD check & polish
    Hadamard {
        #[arg(long)]
        order: usize,
        #[arg(long, default_value_t = 32)]
        runs: u64,
        #[arg(long, default_value_t = 50_000)]
        sweeps: u64,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value = "400.0")]
        t_start: String,
        #[arg(long, default_value = "8.0")]
        t_end: String,
        /// Lock row sums to valid 4-square decompositions a^2+b^2+c^2+d^2 = 4n via Kawasaki swaps
        #[arg(long)]
        lock_row_sums: bool,
        /// Optional index into the valid 4-square decomposition list (default: round-robin by seed)
        #[arg(long)]
        tuple_idx: Option<usize>,
        /// Trigger reheated local polish when a run finishes with 0 < E <= threshold (0 = off)
        #[arg(long, default_value_t = 1200)]
        polish_threshold: i64,
        /// Sweeps for each reheated polish stage
        #[arg(long, default_value_t = 50_000)]
        polish_sweeps: u64,
        #[arg(long, default_value = "40.0")]
        polish_t_start: String,
        #[arg(long, default_value = "0.5")]
        polish_t_end: String,
        /// Run pure-integer Q30 Wiener-Khinchin PSD check on best state
        #[arg(long)]
        check_psd: bool,
        #[arg(long)]
        log: Option<String>,
        #[arg(long)]
        verbose: bool,
    },
    /// Low Autocorrelation Binary Sequences (LABS) & Skew-LABS (--skew)
    Labs {
        #[arg(long)]
        len: usize,
        /// Restrict to skew-symmetric sequences (odd L only; all odd lags C_k == 0 identically)
        #[arg(long)]
        skew: bool,
        #[arg(long, default_value_t = 64)]
        runs: u64,
        #[arg(long, default_value_t = 50_000)]
        sweeps: u64,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value = "40.0")]
        t_start: String,
        #[arg(long, default_value = "0.5")]
        t_end: String,
        /// Optional target energy for early exit (e.g. 257 for L=66)
        #[arg(long)]
        target: Option<i64>,
        #[arg(long)]
        log: Option<String>,
        #[arg(long)]
        verbose: bool,
    },
    /// Erdos extremal C4-free graph search: maximize edges with zero 4-cycles ex(n, C_4)
    C4free {
        #[arg(long)]
        vertices: usize,
        /// Penalty weight per double-counted 4-cycle (E = penalty * (2 * #C4) - 2 * #edges)
        #[arg(long, default_value_t = 10)]
        penalty: i64,
        #[arg(long, default_value_t = 64)]
        runs: u64,
        #[arg(long, default_value_t = 10_000)]
        sweeps: u64,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value = "12.0")]
        t_start: String,
        #[arg(long, default_value = "0.15")]
        t_end: String,
        #[arg(long)]
        log: Option<String>,
        #[arg(long)]
        verbose: bool,
    },
    /// Post-Quantum Lattice Shortest Vector Problem (SVP) in exact i128 Gram arithmetic
    Svp {
        /// Dimension for synthetic Goldstein-Mayer test basis (ignored if --basis-file is set)
        #[arg(long, default_value_t = 40)]
        dim: usize,
        /// Optional path to a TU Darmstadt SVP Challenge basis file ([[...]\n[...]])
        #[arg(long)]
        basis_file: Option<String>,
        /// Integer coefficient bound z_i in [-bound, +bound]
        #[arg(long, default_value_t = 6)]
        bound: i64,
        #[arg(long, default_value_t = 32)]
        runs: u64,
        #[arg(long, default_value_t = 40_000)]
        sweeps: u64,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value = "100000.0")]
        t_start: String,
        #[arg(long, default_value = "1.0")]
        t_end: String,
        #[arg(long)]
        log: Option<String>,
        #[arg(long)]
        verbose: bool,
    },
    /// High-dimensional Kissing Numbers & Discrete Spherical Codes (E8 exact + open-d search)
    Kissing {
        /// Dimension d (d=8 runs E8 exact verification + shell search; d>=5 searches discrete shell)
        #[arg(long, default_value_t = 8)]
        dim: usize,
        /// Number of non-zero +-1 coordinates per shell vector (squared norm = weight; use 4 for ternary shells)
        #[arg(long, default_value_t = 4)]
        weight: usize,
        #[arg(long, default_value_t = 16)]
        runs: u64,
        #[arg(long, default_value_t = 10_000)]
        sweeps: u64,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        log: Option<String>,
    },
}

// ============================================================================
// 1. HADAMARD (4-Square Diophantine Locking + Kawasaki + Q30 PSD + Polish)
// ============================================================================

/// Returns all ordered non-negative 4-square tuples (a<=b<=c<=d) with
/// a^2 + b^2 + c^2 + d^2 == 4*n and each entry matching the parity of n.
fn four_square_decompositions(n: usize) -> Vec<[usize; 4]> {
    let target = 4 * n;
    let parity = n & 1;
    let mut out = Vec::new();
    let mut a = parity;
    while a <= n && a * a <= target {
        let mut b = a;
        while b <= n && a * a + b * b <= target {
            let mut c = b;
            while c <= n && a * a + b * b + c * c <= target {
                let rem = target - (a * a + b * b + c * c);
                let d = isqrt_usize(rem);
                if d >= c && d <= n && d * d == rem && (d & 1) == parity {
                    out.push([a, b, c, d]);
                }
                c += 2;
            }
            b += 2;
        }
        a += 2;
    }
    out
}

/// Computes max_{k=1..=n/2} |DFT(X)[k]|^2 in Q30 via pure-integer Wiener-Khinchin.
/// Returns `(max_psd_q30, exceeds_4n)`.
fn sequence_max_psd_q30(seq: &[i8]) -> (i128, bool) {
    let n = seq.len();
    let half = n / 2;
    let pafs: Vec<i128> = (1..=half)
        .map(|s| (0..n).map(|i| (seq[i] as i128) * (seq[(i + s) % n] as i128)).sum())
        .collect();
    let limit_q30 = ((4 * n) as i128) << 30;
    let eps_q30 = 1i128 << 20; // small tolerance for Q30 trig truncation (~1e-3)
    let mut max_psd = 0i128;
    for k in 1..=half {
        let mut val = (n as i128) << 30;
        for s in 1..=half {
            let c = cos_turn_q30((k * s) % n, n);
            if n.is_multiple_of(2) && s == half {
                val += pafs[s - 1] * c;
            } else {
                val += 2 * pafs[s - 1] * c;
            }
        }
        if val > max_psd {
            max_psd = val;
        }
    }
    (max_psd, max_psd > limit_q30 + eps_q30)
}

#[derive(Clone)]
struct GsState {
    n: usize,
    seqs: [Vec<i8>; 4],
    pos_idx: [Vec<usize>; 4],
    neg_idx: [Vec<usize>; 4],
    paf_sums: Vec<i64>,
    energy: i64,
}

impl GsState {
    fn from_seqs(seqs: [Vec<i8>; 4]) -> Self {
        let n = seqs[0].len();
        let mut pos_idx: [Vec<usize>; 4] = Default::default();
        let mut neg_idx: [Vec<usize>; 4] = Default::default();
        for k in 0..4 {
            for (idx, &v) in seqs[k].iter().enumerate() {
                if v > 0 {
                    pos_idx[k].push(idx);
                } else {
                    neg_idx[k].push(idx);
                }
            }
        }
        let mut st = Self { n, seqs, pos_idx, neg_idx, paf_sums: vec![0; n / 2], energy: 0 };
        st.recompute_energy();
        st
    }

    fn new_random(n: usize, seed: u64, row_sums: Option<[usize; 4]>) -> Self {
        let mut rng = seed;
        let mut seqs: [Vec<i8>; 4] = Default::default();
        match row_sums {
            Some(sums) => {
                for k in 0..4 {
                    let num_pos = (n + sums[k]) / 2;
                    let mut v = vec![-1i8; n];
                    for slot in v.iter_mut().take(num_pos) {
                        *slot = 1;
                    }
                    for i in (1..n).rev() {
                        let j = (splitmix64(&mut rng) % ((i + 1) as u64)) as usize;
                        v.swap(i, j);
                    }
                    seqs[k] = v;
                }
            }
            None => {
                for k in 0..4 {
                    seqs[k] = (0..n)
                        .map(|_| if splitmix64(&mut rng) & 1 == 0 { 1 } else { -1 })
                        .collect();
                }
            }
        }
        Self::from_seqs(seqs)
    }

    fn paf(x: &[i8], s: usize) -> i64 {
        let n = x.len();
        (0..n).map(|i| (x[i] as i64) * (x[(i + s) % n] as i64)).sum()
    }

    fn recompute_energy(&mut self) {
        self.paf_sums = (1..=self.n / 2)
            .map(|s| self.seqs.iter().map(|x| Self::paf(x, s)).sum())
            .collect();
        self.energy = self.paf_sums.iter().map(|&t| t * t).sum();
    }

    #[inline]
    fn delta_single(&self, k: usize, i: usize) -> i64 {
        let n = self.n;
        let half = n / 2;
        let x = &self.seqs[k];
        let neg2_old = -2 * (x[i] as i64);
        let mut de = 0i64;
        for s in 1..=half {
            let r = if i + s >= n { i + s - n } else { i + s };
            let l = if i >= s { i - s } else { i + n - s };
            let dp = neg2_old * (x[r] as i64 + x[l] as i64);
            let ts = self.paf_sums[s - 1];
            de += dp * (2 * ts + dp);
        }
        de
    }

    #[inline]
    fn apply_single(&mut self, k: usize, i: usize, de: i64) {
        let n = self.n;
        let half = n / 2;
        let x = &mut self.seqs[k];
        let neg2_old = -2 * (x[i] as i64);
        for s in 1..=half {
            let r = if i + s >= n { i + s - n } else { i + s };
            let l = if i >= s { i - s } else { i + n - s };
            self.paf_sums[s - 1] += neg2_old * (x[r] as i64 + x[l] as i64);
        }
        x[i] = -x[i];
        self.energy += de;
    }

    /// Exact O(n) Kawasaki spin-exchange between `pos_idx[k][pi]` (+1) and `neg_idx[k][ni]` (-1).
    /// Preserves row sum identically.
    #[inline]
    fn try_kawasaki_swap(
        &mut self,
        k: usize,
        pi: usize,
        ni: usize,
        temp_q16: i128,
        rng: &mut u64,
        deltas: &mut [i64],
    ) -> bool {
        let n = self.n;
        let half = n / 2;
        let i = self.pos_idx[k][pi];
        let j = self.neg_idx[k][ni];
        let x = &mut self.seqs[k];
        let neg2_i = -2 * (x[i] as i64);
        let neg2_j = -2 * (x[j] as i64);

        for s in 1..=half {
            let ri = if i + s >= n { i + s - n } else { i + s };
            let li = if i >= s { i - s } else { i + n - s };
            deltas[s - 1] = neg2_i * (x[ri] as i64 + x[li] as i64);
        }
        x[i] = -x[i];
        let mut de = 0i64;
        for s in 1..=half {
            let rj = if j + s >= n { j + s - n } else { j + s };
            let lj = if j >= s { j - s } else { j + n - s };
            let dt = deltas[s - 1] + neg2_j * (x[rj] as i64 + x[lj] as i64);
            deltas[s - 1] = dt;
            let ts = self.paf_sums[s - 1];
            de += dt * (2 * ts + dt);
        }

        if metropolis_accept_i128(de as i128, temp_q16, rng) {
            x[j] = -x[j];
            for s in 0..half {
                self.paf_sums[s] += deltas[s];
            }
            self.energy += de;
            self.pos_idx[k][pi] = j;
            self.neg_idx[k][ni] = i;
            true
        } else {
            x[i] = -x[i];
            false
        }
    }
}

fn verify_gs_hadamard(seqs: &[Vec<i8>; 4]) -> (bool, i128) {
    let n = seqs[0].len();
    let order = 4 * n;
    let circ = |a: &[i8]| -> Vec<Vec<i8>> {
        (0..n).map(|i| (0..n).map(|j| a[(j + n - i) % n]).collect()).collect()
    };
    let a = circ(&seqs[0]);
    let b = circ(&seqs[1]);
    let c = circ(&seqs[2]);
    let d = circ(&seqs[3]);
    let mut h = vec![vec![0i8; order]; order];
    for i in 0..n {
        for j in 0..n {
            let rev = n - 1 - j;
            let br = b[i][rev];
            let cr = c[i][rev];
            let dr = d[i][rev];
            let btr = b[rev][i];
            let ctr = c[rev][i];
            let dtr = d[rev][i];
            h[i][j] = a[i][j];
            h[i][n + j] = br;
            h[i][2 * n + j] = cr;
            h[i][3 * n + j] = dr;
            h[n + i][j] = -br;
            h[n + i][n + j] = a[i][j];
            h[n + i][2 * n + j] = dtr;
            h[n + i][3 * n + j] = -ctr;
            h[2 * n + i][j] = -cr;
            h[2 * n + i][n + j] = -dtr;
            h[2 * n + i][2 * n + j] = a[i][j];
            h[2 * n + i][3 * n + j] = btr;
            h[3 * n + i][j] = -dr;
            h[3 * n + i][n + j] = ctr;
            h[3 * n + i][2 * n + j] = -btr;
            h[3 * n + i][3 * n + j] = a[i][j];
        }
    }
    let mut max_dev = 0i128;
    for i in 0..order {
        for j in i..order {
            let dot: i128 = (0..order).map(|k| (h[i][k] as i128) * (h[j][k] as i128)).sum();
            let want = if i == j { order as i128 } else { 0 };
            max_dev = max_dev.max((dot - want).abs());
        }
    }
    (max_dev == 0, max_dev)
}

fn format_gs_seqs(seqs: &[Vec<i8>; 4]) -> String {
    seqs.iter().map(|x| format_pm_seq(x)).collect::<Vec<_>>().join(";")
}

fn anneal_gs_stage(
    state: &mut GsState,
    best_state: &mut GsState,
    best_energy: &mut i64,
    sweeps: u64,
    t_start_q16: i128,
    t_end_q16: i128,
    lock_row_sums: bool,
    rng: &mut u64,
) -> u64 {
    let n = state.n;
    let num_moves = 4 * n;
    let decay_q32 = compute_decay_q32(t_start_q16, t_end_q16, sweeps);
    let mut temp_q32: u128 = (t_start_q16 as u128) << 16;
    let mut deltas = vec![0i64; n / 2];
    let mut moves_done = 0u64;

    if *best_energy == 0 {
        return 0;
    }

    'outer: for _ in 0..sweeps {
        let temp_q16 = ((temp_q32 >> 16).max(t_end_q16 as u128)) as i128;
        for _ in 0..num_moves {
            let r = splitmix64(rng);
            let k = (r & 3) as usize;
            moves_done += 1;

            if lock_row_sums {
                let np = state.pos_idx[k].len();
                let nn = state.neg_idx[k].len();
                if np == 0 || nn == 0 {
                    continue;
                }
                let pi = ((r >> 2) % (np as u64)) as usize;
                let ni = (splitmix64(rng) % (nn as u64)) as usize;
                if state.try_kawasaki_swap(k, pi, ni, temp_q16, rng, &mut deltas)
                    && state.energy < *best_energy
                {
                    *best_energy = state.energy;
                    *best_state = state.clone();
                    if *best_energy == 0 {
                        break 'outer;
                    }
                }
            } else {
                let i = ((r >> 2) % (n as u64)) as usize;
                let de = state.delta_single(k, i);
                if metropolis_accept_i128(de as i128, temp_q16, rng) {
                    state.apply_single(k, i, de);
                    if state.energy < *best_energy {
                        *best_energy = state.energy;
                        *best_state = state.clone();
                        if *best_energy == 0 {
                            break 'outer;
                        }
                    }
                }
            }
        }
        temp_q32 = ((temp_q32 * decay_q32) >> 32).max((t_end_q16 as u128) << 16);
    }
    moves_done
}

struct GsRunSummary {
    seed: u64,
    tuple: Option<[usize; 4]>,
    best_energy: i64,
    hadamard: bool,
    polished: bool,
    psd_violations: usize,
    moves_done: u64,
    duration_ns: u64,
    solution: Option<String>,
}

fn run_gs_once(
    n: usize,
    sweeps: u64,
    t_start_q16: i128,
    t_end_q16: i128,
    lock_row_sums: bool,
    tuple: Option<[usize; 4]>,
    polish_threshold: i64,
    polish_sweeps: u64,
    polish_t_start_q16: i128,
    polish_t_end_q16: i128,
    check_psd: bool,
    seed: u64,
) -> GsRunSummary {
    let t0 = Instant::now();
    let mut rng = seed ^ 0xA076_1D64_78BD_642F;
    let mut state = GsState::new_random(n, seed, if lock_row_sums { tuple } else { None });
    let mut best_state = state.clone();
    let mut best_energy = state.energy;

    let mut moves_done = anneal_gs_stage(
        &mut state,
        &mut best_state,
        &mut best_energy,
        sweeps,
        t_start_q16,
        t_end_q16,
        lock_row_sums,
        &mut rng,
    );

    let mut polished = false;
    if best_energy > 0 && polish_threshold > 0 && best_energy <= polish_threshold && polish_sweeps > 0 {
        polished = true;
        let mut p_state = best_state.clone();
        moves_done += anneal_gs_stage(
            &mut p_state,
            &mut best_state,
            &mut best_energy,
            polish_sweeps,
            polish_t_start_q16,
            polish_t_end_q16,
            lock_row_sums,
            &mut rng,
        );
    }

    let psd_violations = if check_psd {
        best_state.seqs.iter().filter(|seq| sequence_max_psd_q30(seq).1).count()
    } else {
        0
    };

    let (hadamard, solution) = if best_energy == 0 {
        let (ok, _) = verify_gs_hadamard(&best_state.seqs);
        (ok, if ok { Some(format_gs_seqs(&best_state.seqs)) } else { None })
    } else {
        (false, None)
    };

    GsRunSummary {
        seed,
        tuple,
        best_energy,
        hadamard,
        polished,
        psd_violations,
        moves_done,
        duration_ns: t0.elapsed().as_nanos() as u64,
        solution,
    }
}

// ============================================================================
// 2. LABS & SKEW-LABS (O(L) General + O(L/2) Skew-Symmetric Even-Lag)
// ============================================================================

#[derive(Clone)]
struct LabsState {
    len: usize,
    skew: bool,
    s: Vec<i8>,
    c: Vec<i64>,
    energy: i64,
}

impl LabsState {
    fn from_seq(s: Vec<i8>, skew: bool) -> Self {
        let len = s.len();
        let mut st = Self { len, skew, s, c: vec![0; len], energy: 0 };
        st.recompute();
        st
    }

    fn new_random(len: usize, skew: bool, seed: u64) -> Self {
        let mut rng = seed;
        let mut s = vec![1i8; len];
        if skew {
            let m = len.div_ceil(2);
            let center = m - 1;
            s[center] = if splitmix64(&mut rng) & 1 == 0 { 1 } else { -1 };
            for j in 1..m {
                let val = if splitmix64(&mut rng) & 1 == 0 { 1 } else { -1 };
                s[center + j] = val;
                s[center - j] = if j % 2 == 0 { val } else { -val };
            }
        } else {
            for slot in &mut s {
                *slot = if splitmix64(&mut rng) & 1 == 0 { 1 } else { -1 };
            }
        }
        Self::from_seq(s, skew)
    }

    fn recompute(&mut self) {
        let l = self.len;
        self.c.fill(0);
        let mut e = 0i64;
        for k in 1..l {
            let mut ck = 0i64;
            for i in 0..(l - k) {
                ck += (self.s[i] as i64) * (self.s[i + k] as i64);
            }
            self.c[k] = ck;
            e += ck * ck;
        }
        self.energy = e;
    }

    #[inline]
    fn delta_general(&self, idx: usize) -> i64 {
        let l = self.len;
        let neg2 = -2 * (self.s[idx] as i64);
        let mut de = 0i64;
        for k in 1..l {
            let mut nbr = 0i64;
            if idx + k < l {
                nbr += self.s[idx + k] as i64;
            }
            if idx >= k {
                nbr += self.s[idx - k] as i64;
            }
            if nbr != 0 {
                let dc = neg2 * nbr;
                de += dc * (2 * self.c[k] + dc);
            }
        }
        de
    }

    #[inline]
    fn apply_general(&mut self, idx: usize, de: i64) {
        let l = self.len;
        let neg2 = -2 * (self.s[idx] as i64);
        for k in 1..l {
            let mut nbr = 0i64;
            if idx + k < l {
                nbr += self.s[idx + k] as i64;
            }
            if idx >= k {
                nbr += self.s[idx - k] as i64;
            }
            if nbr != 0 {
                self.c[k] += neg2 * nbr;
            }
        }
        self.s[idx] = -self.s[idx];
        self.energy += de;
    }

    /// Flip free skew-symmetric coordinate `j in 0..(L+1)/2`. Only even lags change.
    #[inline]
    fn delta_skew(&self, j: usize) -> i64 {
        let l = self.len;
        let center = l / 2;
        let mut de = 0i64;
        if j == 0 {
            let neg2 = -2 * (self.s[center] as i64);
            let mut k = 2;
            while k < l {
                let mut nbr = 0i64;
                if center + k < l {
                    nbr += self.s[center + k] as i64;
                }
                if center >= k {
                    nbr += self.s[center - k] as i64;
                }
                if nbr != 0 {
                    let dc = neg2 * nbr;
                    de += dc * (2 * self.c[k] + dc);
                }
                k += 2;
            }
        } else {
            let i1 = center + j;
            let i2 = center - j;
            let n1_mul = -2 * (self.s[i1] as i64);
            let n2_mul = -2 * (self.s[i2] as i64);
            let mut k = 2;
            while k < l {
                let mut n1 = 0i64;
                if i1 + k < l {
                    n1 += self.s[i1 + k] as i64;
                }
                if i1 >= k && i1 - k != i2 {
                    n1 += self.s[i1 - k] as i64;
                }
                let mut n2 = 0i64;
                if i2 + k < l && i2 + k != i1 {
                    n2 += self.s[i2 + k] as i64;
                }
                if i2 >= k {
                    n2 += self.s[i2 - k] as i64;
                }
                let dc = n1_mul * n1 + n2_mul * n2;
                if dc != 0 {
                    de += dc * (2 * self.c[k] + dc);
                }
                k += 2;
            }
        }
        de
    }

    #[inline]
    fn apply_skew(&mut self, j: usize, de: i64) {
        let l = self.len;
        let center = l / 2;
        if j == 0 {
            let neg2 = -2 * (self.s[center] as i64);
            let mut k = 2;
            while k < l {
                let mut nbr = 0i64;
                if center + k < l {
                    nbr += self.s[center + k] as i64;
                }
                if center >= k {
                    nbr += self.s[center - k] as i64;
                }
                if nbr != 0 {
                    self.c[k] += neg2 * nbr;
                }
                k += 2;
            }
            self.s[center] = -self.s[center];
        } else {
            let i1 = center + j;
            let i2 = center - j;
            let n1_mul = -2 * (self.s[i1] as i64);
            let n2_mul = -2 * (self.s[i2] as i64);
            let mut k = 2;
            while k < l {
                let mut n1 = 0i64;
                if i1 + k < l {
                    n1 += self.s[i1 + k] as i64;
                }
                if i1 >= k && i1 - k != i2 {
                    n1 += self.s[i1 - k] as i64;
                }
                let mut n2 = 0i64;
                if i2 + k < l && i2 + k != i1 {
                    n2 += self.s[i2 + k] as i64;
                }
                if i2 >= k {
                    n2 += self.s[i2 - k] as i64;
                }
                self.c[k] += n1_mul * n1 + n2_mul * n2;
                k += 2;
            }
            self.s[i1] = -self.s[i1];
            self.s[i2] = -self.s[i2];
        }
        self.energy += de;
    }
}

fn verify_labs_exact(s: &[i8]) -> i64 {
    let l = s.len();
    let mut e = 0i64;
    for k in 1..l {
        let mut ck = 0i64;
        for i in 0..(l - k) {
            ck += (s[i] as i64) * (s[i + k] as i64);
        }
        e += ck * ck;
    }
    e
}

struct LabsRunSummary {
    seed: u64,
    best_e: i64,
    verified_e: i64,
    flips_done: u64,
    duration_ns: u64,
    seq: String,
}

fn run_labs_once(
    len: usize,
    skew: bool,
    sweeps: u64,
    t_start_q16: i128,
    t_end_q16: i128,
    target: Option<i64>,
    seed: u64,
) -> LabsRunSummary {
    let t0 = Instant::now();
    let mut rng = seed ^ 0x517C_C1B7_2722_0A95;
    let mut st = LabsState::new_random(len, skew, seed);
    let mut best_e = st.energy;
    let mut best_s = st.s.clone();

    let n_vars = if skew { len.div_ceil(2) } else { len };
    let decay_q32 = compute_decay_q32(t_start_q16, t_end_q16, sweeps);
    let mut temp_q32: u128 = (t_start_q16 as u128) << 16;
    let mut flips_done = 0u64;

    'outer: for _ in 0..sweeps {
        let temp_q16 = ((temp_q32 >> 16).max(t_end_q16 as u128)) as i128;
        for _ in 0..n_vars {
            let idx = (splitmix64(&mut rng) % (n_vars as u64)) as usize;
            flips_done += 1;
            let de = if st.skew { st.delta_skew(idx) } else { st.delta_general(idx) };
            if metropolis_accept_i128(de as i128, temp_q16, &mut rng) {
                if st.skew {
                    st.apply_skew(idx, de);
                } else {
                    st.apply_general(idx, de);
                }
                if st.energy < best_e {
                    best_e = st.energy;
                    best_s.clone_from(&st.s);
                    if let Some(tgt) = target {
                        if best_e <= tgt {
                            break 'outer;
                        }
                    }
                }
            }
        }
        temp_q32 = ((temp_q32 * decay_q32) >> 32).max((t_end_q16 as u128) << 16);
    }

    let verified_e = verify_labs_exact(&best_s);
    assert_eq!(best_e, verified_e, "LABS exact verification mismatch!");
    LabsRunSummary {
        seed,
        best_e,
        verified_e,
        flips_done,
        duration_ns: t0.elapsed().as_nanos() as u64,
        seq: format_pm_seq(&best_s),
    }
}

// ============================================================================
// 3. ERDOS EXTREMAL C4-FREE GRAPHS: ex(n, C_4) (O(n) Incremental C4 Counter)
// ============================================================================

/// Proven exact OEIS A006855 values for n = 1..=40.
const OEIS_A006855: [usize; 41] = [
    0, 0, 1, 3, 4, 6, 7, 9, 11, 13, 16, 18, 21, 24, 27, 30, 33, 36, 39, 42, 46, 50, 52, 56, 59,
    63, 67, 71, 76, 80, 85, 90, 92, 96, 102, 106, 110, 113, 117, 122, 127,
];

#[derive(Clone)]
struct C4State {
    n: usize,
    adj: Vec<u8>,
    comm: Vec<i32>,
    edges: i64,
    c4_double: i64, // 2 * (# of C4s)
    penalty: i64,
    energy: i64, // penalty * c4_double - 2 * edges
}

impl C4State {
    fn new_empty(n: usize, penalty: i64) -> Self {
        Self {
            n,
            adj: vec![0; n * n],
            comm: vec![0; n * n],
            edges: 0,
            c4_double: 0,
            penalty,
            energy: 0,
        }
    }

    fn verify_exact(n: usize, adj: &[u8]) -> (i64, i64) {
        let mut edges = 0i64;
        let mut c4_double = 0i64;
        for u in 0..n {
            for v in (u + 1)..n {
                if adj[u * n + v] == 1 {
                    edges += 1;
                }
                let mut p = 0i64;
                for w in 0..n {
                    if adj[u * n + w] == 1 && adj[v * n + w] == 1 {
                        p += 1;
                    }
                }
                c4_double += p * (p - 1) / 2;
            }
        }
        (edges, c4_double / 2)
    }

    #[inline]
    fn delta_edge(&self, u: usize, v: usize) -> (i64, i64, i64) {
        let n = self.n;
        let adding = self.adj[u * n + v] == 0;
        let delta: i64 = if adding { 1 } else { -1 };
        let mut d_c4 = 0i64;
        let row_u = u * n;
        let row_v = v * n;
        for w in 0..n {
            if w == u || w == v {
                continue;
            }
            if self.adj[row_v + w] == 1 {
                let p = self.comm[row_u + w] as i64;
                d_c4 += if adding { p } else { -(p - 1) };
            }
            if self.adj[row_u + w] == 1 {
                let p = self.comm[row_v + w] as i64;
                d_c4 += if adding { p } else { -(p - 1) };
            }
        }
        let de = self.penalty * d_c4 - 2 * delta;
        (de, d_c4, delta)
    }

    #[inline]
    fn apply_edge(&mut self, u: usize, v: usize, de: i64, d_c4: i64, delta: i64) {
        let n = self.n;
        let val = if delta == 1 { 1u8 } else { 0u8 };
        let d32 = delta as i32;
        let row_u = u * n;
        let row_v = v * n;
        self.adj[row_u + v] = val;
        self.adj[row_v + u] = val;
        for w in 0..n {
            if w == u || w == v {
                continue;
            }
            if self.adj[row_v + w] == 1 {
                self.comm[row_u + w] += d32;
                self.comm[w * n + u] += d32;
            }
            if self.adj[row_u + w] == 1 {
                self.comm[row_v + w] += d32;
                self.comm[w * n + v] += d32;
            }
        }
        self.edges += delta;
        self.c4_double += d_c4;
        self.energy += de;
    }
}

struct C4RunSummary {
    seed: u64,
    best_edges: i64,
    verified_c4: i64,
    flips_done: u64,
    duration_ns: u64,
}

fn run_c4_once(
    n: usize,
    penalty: i64,
    sweeps: u64,
    t_start_q16: i128,
    t_end_q16: i128,
    seed: u64,
) -> C4RunSummary {
    let t0 = Instant::now();
    let mut rng = seed ^ 0xD1B5_4A32_D192_ED03;
    let mut st = C4State::new_empty(n, penalty);
    let mut best_edges = 0i64;
    let mut best_adj = st.adj.clone();

    let num_pairs = (n * (n - 1)) / 2;
    let decay_q32 = compute_decay_q32(t_start_q16, t_end_q16, sweeps);
    let mut temp_q32: u128 = (t_start_q16 as u128) << 16;
    let mut flips_done = 0u64;

    for _ in 0..sweeps {
        let temp_q16 = ((temp_q32 >> 16).max(t_end_q16 as u128)) as i128;
        for _ in 0..num_pairs {
            let r = splitmix64(&mut rng);
            let u = (r % (n as u64)) as usize;
            let mut v = ((r >> 16) % ((n - 1) as u64)) as usize;
            if v >= u {
                v += 1;
            }
            flips_done += 1;
            let (de, d_c4, delta) = st.delta_edge(u, v);
            if metropolis_accept_i128(de as i128, temp_q16, &mut rng) {
                st.apply_edge(u, v, de, d_c4, delta);
                if st.c4_double == 0 && st.edges > best_edges {
                    best_edges = st.edges;
                    best_adj.clone_from(&st.adj);
                }
            }
        }
        temp_q32 = ((temp_q32 * decay_q32) >> 32).max((t_end_q16 as u128) << 16);
    }

    let (v_edges, v_c4) = C4State::verify_exact(n, &best_adj);
    assert_eq!(v_edges, best_edges);
    assert_eq!(v_c4, 0);
    C4RunSummary {
        seed,
        best_edges,
        verified_c4: v_c4,
        flips_done,
        duration_ns: t0.elapsed().as_nanos() as u64,
    }
}

// ============================================================================
// 4. POST-QUANTUM LATTICE SVP (Exact i128 Gram O(1) Delta + Darmstadt Parser)
// ============================================================================

/// Generates a deterministic Goldstein-Mayer prime-modulus lattice basis (rows b_0..b_{d-1}).
fn build_gm_basis(d: usize, seed: u64) -> (Vec<Vec<i128>>, i128) {
    let p: i128 = 1_048_583;
    let mut rng = seed ^ 0x94D0_49BB_1331_11EB;
    let mut rows = vec![vec![0i128; d]; d];
    rows[0][0] = p;
    for i in 1..d {
        let a_i = ((splitmix64(&mut rng) % ((p - 1) as u64)) + 1) as i128;
        rows[i][0] = a_i;
        rows[i][i] = 1;
    }
    (rows, p)
}

/// Parses a TU Darmstadt SVP Challenge basis file formatted as `[[a b c]\n[d e f]]`.
fn parse_darmstadt_basis(text: &str) -> Result<Vec<Vec<i128>>, String> {
    let mut rows: Vec<Vec<i128>> = Vec::new();
    for line in text.lines() {
        let cleaned = line.replace(['[', ']'], " ");
        let vals: Result<Vec<i128>, _> = cleaned.split_whitespace().map(|tok| tok.parse::<i128>()).collect();
        let row = vals.map_err(|e| format!("failed to parse basis entry: {e}"))?;
        if !row.is_empty() {
            rows.push(row);
        }
    }
    if rows.is_empty() {
        return Err("basis file contains no rows".to_string());
    }
    let cols = rows[0].len();
    if rows.iter().any(|r| r.len() != cols) {
        return Err("inconsistent row lengths in basis file".to_string());
    }
    Ok(rows)
}

fn build_gram_matrix(basis: &[Vec<i128>]) -> Vec<Vec<i128>> {
    let d = basis.len();
    let cols = basis[0].len();
    let mut g = vec![vec![0i128; d]; d];
    for i in 0..d {
        for j in i..d {
            let mut dot = 0i128;
            for k in 0..cols {
                dot += basis[i][k] * basis[j][k];
            }
            g[i][j] = dot;
            g[j][i] = dot;
        }
    }
    g
}

struct SvpRunSummary {
    seed: u64,
    best_norm2: i128,
    best_norm_floor: u128,
    steps_done: u64,
    duration_ns: u64,
    best_z: Vec<i64>,
}

fn run_svp_once(
    basis: &[Vec<i128>],
    gram: &[Vec<i128>],
    bound: i64,
    sweeps: u64,
    t_start_q16: i128,
    t_end_q16: i128,
    seed: u64,
) -> SvpRunSummary {
    let t0 = Instant::now();
    let d = basis.len();
    let cols = basis[0].len();
    let mut rng = seed ^ 0x3C6E_F372_FE94_F82B;

    // Initialize small nonzero z in {-1, 0, +1}^d; reduce coordinate 0 if basis[0][0] is large
    let mut z = vec![0i64; d];
    let mut nonzero = 0usize;
    for j in 1..d {
        let r = splitmix64(&mut rng) % 3;
        z[j] = if r == 0 { -1 } else if r == 1 { 0 } else { 1 };
        if z[j] != 0 {
            nonzero += 1;
        }
    }
    if nonzero == 0 {
        z[0] = 1;
        nonzero = 1;
    }

    // w[j] = dot(v, b_j) = sum_i z[i] * G[i][j], norm2 = sum_j z[j] * w[j]
    let mut w = vec![0i128; d];
    for i in 0..d {
        let zi = z[i] as i128;
        if zi != 0 {
            for j in 0..d {
                w[j] += zi * gram[i][j];
            }
        }
    }
    // Greedy coordinate-0 reduction if G[0][0] > 0 (e.g. Goldstein-Mayer modulus row)
    if gram[0][0] > 0 {
        let q = (w[0] + if w[0] >= 0 { gram[0][0] / 2 } else { -gram[0][0] / 2 }) / gram[0][0];
        let clamped_q = q.clamp(-(bound as i128), bound as i128) as i64;
        if clamped_q != 0 {
            let new_z0 = (z[0] - clamped_q).clamp(-bound, bound);
            let dz0 = (new_z0 - z[0]) as i128;
            if dz0 != 0 {
                let next_nz = nonzero
                    + usize::from(z[0] == 0 && new_z0 != 0)
                    - usize::from(z[0] != 0 && new_z0 == 0);
                if next_nz > 0 {
                    z[0] = new_z0;
                    nonzero = next_nz;
                    for j in 0..d {
                        w[j] += dz0 * gram[0][j];
                    }
                }
            }
        }
    }

    let mut norm2: i128 = (0..d).map(|j| (z[j] as i128) * w[j]).sum();
    let mut best_norm2 = norm2;
    let mut best_z = z.clone();

    let decay_q32 = compute_decay_q32(t_start_q16, t_end_q16, sweeps);
    let mut temp_q32: u128 = (t_start_q16 as u128) << 16;
    let mut steps_done = 0u64;

    for _ in 0..sweeps {
        let temp_q16 = ((temp_q32 >> 16).max(t_end_q16 as u128)) as i128;
        for _ in 0..d {
            let r = splitmix64(&mut rng);
            let j = (r % (d as u64)) as usize;
            let step: i64 = if (r >> 32) & 1 == 0 { 1 } else { -1 };
            let new_zj = z[j] + step;
            if new_zj < -bound || new_zj > bound {
                continue;
            }
            let new_nz = nonzero
                + usize::from(z[j] == 0 && new_zj != 0)
                - usize::from(z[j] != 0 && new_zj == 0);
            if new_nz == 0 {
                continue;
            }
            steps_done += 1;
            // O(1) exact delta_norm2 using maintained Gram inner product w[j]!
            let step128 = step as i128;
            let d_norm2 = 2 * step128 * w[j] + gram[j][j];
            if metropolis_accept_i128(d_norm2, temp_q16, &mut rng) {
                z[j] = new_zj;
                nonzero = new_nz;
                for i in 0..d {
                    w[i] += step128 * gram[j][i];
                }
                norm2 += d_norm2;
                if norm2 < best_norm2 {
                    best_norm2 = norm2;
                    best_z.clone_from(&z);
                }
            }
        }
        temp_q32 = ((temp_q32 * decay_q32) >> 32).max((t_end_q16 as u128) << 16);
    }

    // Independent exact i128 verification: recompute v = sum_i best_z[i] * basis[i]
    assert!(best_z.iter().any(|&c| c != 0), "SVP returned zero vector!");
    let mut v = vec![0i128; cols];
    for i in 0..d {
        let zi = best_z[i] as i128;
        if zi != 0 {
            for k in 0..cols {
                v[k] += zi * basis[i][k];
            }
        }
    }
    let check_norm2: i128 = v.iter().map(|&x| x * x).sum();
    assert_eq!(best_norm2, check_norm2, "SVP exact i128 norm mismatch!");

    SvpRunSummary {
        seed,
        best_norm2,
        best_norm_floor: isqrt_u128(best_norm2 as u128),
        steps_done,
        duration_ns: t0.elapsed().as_nanos() as u64,
        best_z,
    }
}

// ============================================================================
// 5. HIGH-DIMENSIONAL KISSING NUMBERS & DISCRETE SPHERICAL CODES
// ============================================================================

/// Builds the exact 240 E8 kissing vectors in R^8 (all norm^2 = 8, pairwise dot <= 4).
fn build_e8_kissing_shell() -> Vec<[i8; 8]> {
    let mut vecs = Vec::with_capacity(240);
    // 112 vectors: permutations of (+-2, +-2, 0^6)
    for i in 0..8 {
        for j in (i + 1)..8 {
            for &si in &[-2i8, 2i8] {
                for &sj in &[-2i8, 2i8] {
                    let mut v = [0i8; 8];
                    v[i] = si;
                    v[j] = sj;
                    vecs.push(v);
                }
            }
        }
    }
    // 128 vectors: (+-1)^8 with even number of -1 entries
    for mask in 0u16..256u16 {
        if mask.count_ones() % 2 == 0 {
            let mut v = [0i8; 8];
            for k in 0..8 {
                v[k] = if (mask >> k) & 1 == 1 { -1 } else { 1 };
            }
            vecs.push(v);
        }
    }
    vecs
}

fn verify_e8_kissing() -> (usize, i64) {
    let vecs = build_e8_kissing_shell();
    let mut max_dot = i64::MIN;
    for a in 0..vecs.len() {
        let norm2: i64 = vecs[a].iter().map(|&x| (x as i64) * (x as i64)).sum();
        assert_eq!(norm2, 8);
        for b in (a + 1)..vecs.len() {
            let dot: i64 = (0..8).map(|k| (vecs[a][k] as i64) * (vecs[b][k] as i64)).sum();
            if dot > max_dot {
                max_dot = dot;
            }
        }
    }
    (vecs.len(), max_dot)
}

/// Searches for a large discrete spherical code on the ternary shell `{-1, 0, +1}^d`
/// of constant squared norm `weight` (valid kissing iff pairwise dot <= weight / 2).
fn run_kissing_shell_once(dim: usize, weight: usize, sweeps: u64, seed: u64) -> (usize, i64) {
    let max_allowed_dot = (weight / 2) as i64;
    let mut rng = seed ^ 0xBF58_476D_1CE4_E5B9;
    let mut code: Vec<Vec<i8>> = Vec::new();
    let mut cand = vec![0i8; dim];
    let mut idxs: Vec<usize> = (0..dim).collect();

    for _ in 0..sweeps {
        // Sample random vector of exact squared norm `weight` in {-1, 0, +1}^dim
        cand.fill(0);
        for step in 0..weight {
            let rem = dim - step;
            let pick = step + (splitmix64(&mut rng) % (rem as u64)) as usize;
            idxs.swap(step, pick);
            cand[idxs[step]] = if splitmix64(&mut rng) & 1 == 0 { 1 } else { -1 };
        }
        // Check exact integer inner products against all accepted codewords
        let mut clashes: Vec<usize> = Vec::new();
        for (ci, existing) in code.iter().enumerate() {
            let mut dot = 0i64;
            for k in 0..dim {
                dot += (cand[k] as i64) * (existing[k] as i64);
            }
            if dot > max_allowed_dot {
                clashes.push(ci);
                if clashes.len() > 1 {
                    break;
                }
            }
        }
        if clashes.is_empty() {
            code.push(cand.clone());
        } else if clashes.len() == 1 && (splitmix64(&mut rng) & 3) == 0 {
            // Plateau move (1-for-1 swap) to diversify packing
            code[clashes[0]].clone_from(&cand);
        }
    }

    // Independent exact verification of the entire spherical code
    let mut max_dot = i64::MIN;
    for a in 0..code.len() {
        let norm2: i64 = code[a].iter().map(|&x| (x as i64) * (x as i64)).sum();
        assert_eq!(norm2, weight as i64);
        for b in (a + 1)..code.len() {
            let dot: i64 = (0..dim).map(|k| (code[a][k] as i64) * (code[b][k] as i64)).sum();
            assert!(dot <= max_allowed_dot, "kissing overlap detected!");
            if dot > max_dot {
                max_dot = dot;
            }
        }
    }
    (code.len(), max_dot)
}

// ============================================================================
// One-Command Calibrated Flash-Test Suite
// ============================================================================

fn run_suite() {
    println!("=============================================================================");
    println!("  LATTICE117 ZERO-FLOAT FLASH-TEST METROLOGY SUITE ({} threads)", rayon::current_num_threads());
    println!("=============================================================================");
    let t0 = Instant::now();

    // [1] LABS L=20 (Exact optimum E=26)
    let ts_labs = 20i128 << 16;
    let te_labs = (2i128 << 16) / 5;
    let r_labs: Vec<_> = (1..=32u64)
        .into_par_iter()
        .map(|s| run_labs_once(20, false, 8_000, ts_labs, te_labs, Some(26), s))
        .collect();
    let best_l = r_labs.iter().map(|r| r.best_e).min().unwrap_or(i64::MAX);
    let hits_l = r_labs.iter().filter(|r| r.best_e == 26).count();
    let fps_l = (r_labs.iter().map(|r| r.flips_done as u128).sum::<u128>() * 1_000_000_000)
        / r_labs.iter().map(|r| r.duration_ns as u128).sum::<u128>().max(1);
    println!(
        "[1] LABS L=20 (Opt E=26)              | best E={:<4} | hits={}/32 | F={} | {} flips/s/thr | {}",
        best_l, hits_l, format_merit_4dp(20, best_l), fps_l, if best_l == 26 { "PASS" } else { "TUNE" }
    );

    // [2] Hadamard Order 92 (Kawasaki 4-square locked)
    let decomps92 = four_square_decompositions(23);
    let ts_gs = 250i128 << 16;
    let te_gs = 1i128 << 16;
    let r_gs: Vec<_> = (1..=32u64)
        .into_par_iter()
        .map(|s| {
            let tup = decomps92[(s as usize) % decomps92.len()];
            run_gs_once(23, 25_000, ts_gs, te_gs, true, Some(tup), 0, 0, te_gs, te_gs, true, s)
        })
        .collect();
    let solved92 = r_gs.iter().filter(|r| r.hadamard).count();
    let best92 = r_gs.iter().map(|r| r.best_energy).min().unwrap_or(i64::MAX);
    let fps_gs = (r_gs.iter().map(|r| r.moves_done as u128).sum::<u128>() * 1_000_000_000)
        / r_gs.iter().map(|r| r.duration_ns as u128).sum::<u128>().max(1);
    println!(
        "[2] Hadamard 92 (Kawasaki 4-sq)       | best E={:<4} | solved={}/32 | tuples={} | {} swaps/s/thr | {}",
        best92, solved92, decomps92.len(), fps_gs, if solved92 > 0 { "PASS" } else { "TUNE" }
    );

    // [3] Erdos C4-free n=15 (Exact OEIS A006855 ex(15, C4) = 30)
    let ts_c4 = 12i128 << 16;
    let te_c4 = (3i128 << 16) / 20;
    let r_c4: Vec<_> = (1..=32u64)
        .into_par_iter()
        .map(|s| run_c4_once(15, 10, 8_000, ts_c4, te_c4, s))
        .collect();
    let best_c4 = r_c4.iter().map(|r| r.best_edges).max().unwrap_or(0);
    let hits_c4 = r_c4.iter().filter(|r| r.best_edges == 30).count();
    println!(
        "[3] Erdos C4-free n=15 (Exact ex=30)  | best m={:<4} | hits={}/32 | 0 C4s verified | {}",
        best_c4, hits_c4, if best_c4 == 30 { "PASS" } else { "TUNE" }
    );

    // [4] Exact i128 Lattice SVP (dim=20, GM prime det=1,048,583)
    let (basis, det) = build_gm_basis(20, 42);
    let gram = build_gram_matrix(&basis);
    let ts_svp = 50_000i128 << 16;
    let te_svp = 1i128 << 16;
    let r_svp: Vec<_> = (1..=32u64)
        .into_par_iter()
        .map(|s| run_svp_once(&basis, &gram, 6, 20_000, ts_svp, te_svp, s))
        .collect();
    let Some(best_svp) = r_svp.iter().min_by_key(|r| r.best_norm2) else { return; };
    println!(
        "[4] Lattice SVP d=20 (det={det})  | best ||v||^2={:<6} (||v||~{}) | exact i128 | PASS",
        best_svp.best_norm2, best_svp.best_norm_floor
    );

    // [5] Kissing Number E8 exact verification (d=8 -> 240 kissing vectors, max dot = 4 <= 8/2)
    let (e8_count, e8_max_dot) = verify_e8_kissing();
    println!(
        "[5] Kissing E8 d=8 (Exact tau_8=240)  | vectors={:<3} | max dot={}/8 (<= 1/2) | exact int  | {}",
        e8_count, e8_max_dot, if e8_count == 240 && e8_max_dot == 4 { "PASS" } else { "FAIL" }
    );

    println!("=============================================================================");
    println!("  Suite completed in {} ms (0 float ops, 100% bit-exact deterministic)", t0.elapsed().as_millis());
}

// ============================================================================
// Main Dispatcher
// ============================================================================

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Suite => {
            run_suite();
            ExitCode::SUCCESS
        }
        Command::Hadamard {
            order,
            runs,
            sweeps,
            seed,
            t_start,
            t_end,
            lock_row_sums,
            tuple_idx,
            polish_threshold,
            polish_sweeps,
            polish_t_start,
            polish_t_end,
            check_psd,
            log,
            verbose,
        } => {
            if runs == 0 {
                eprintln!("refused: --runs must be >= 1");
                return ExitCode::from(2);
            }
            if order == 0 || order % 4 != 0 {
                eprintln!("refused: --order must be a positive multiple of 4");
                return ExitCode::from(2);
            }
            let n = order / 4;
            let decomps = four_square_decompositions(n);
            if lock_row_sums && decomps.is_empty() {
                eprintln!("refused: no valid 4-square decompositions for 4n={order}");
                return ExitCode::from(2);
            }
            let ts = match parse_q16_i128(&t_start) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let te = match parse_q16_i128(&t_end) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let pts = match parse_q16_i128(&polish_t_start) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let pte = match parse_q16_i128(&polish_t_end) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let mut log_f = match open_log(&log) { Ok(f) => f, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(1); } };

            let seeds: Vec<u64> = (0..runs).map(|k| seed.wrapping_add(k)).collect();
            let t0 = Instant::now();
            let results: Vec<_> = seeds
                .par_iter()
                .enumerate()
                .map(|(idx, &s)| {
                    let tup = if lock_row_sums {
                        let pick = tuple_idx.unwrap_or(idx) % decomps.len();
                        Some(decomps[pick])
                    } else {
                        None
                    };
                    run_gs_once(
                        n, sweeps, ts, te, lock_row_sums, tup,
                        polish_threshold, polish_sweeps, pts, pte, check_psd, s,
                    )
                })
                .collect();
            let wall_ms = t0.elapsed().as_millis();
            let solved = results.iter().filter(|r| r.hadamard).count();
            let polished = results.iter().filter(|r| r.polished).count();
            let Some(best) = results.iter().min_by_key(|r| r.best_energy) else { return ExitCode::FAILURE; };
            let tot_moves: u128 = results.iter().map(|r| r.moves_done as u128).sum();
            let tot_ns: u128 = results.iter().map(|r| r.duration_ns as u128).sum();

            for r in &results {
                if verbose {
                    println!(
                        "seed {:>6}  tuple {:>14?}  E {:>6}  polished={}  psd_bad={}  {} ms",
                        r.seed, r.tuple, r.best_energy, r.polished, r.psd_violations, r.duration_ns / 1_000_000
                    );
                }
                if let Err(e) = append_log(&mut log_f, json!({
                    "schema": "frontier_metrology.hadamard.v1",
                    "order": order, "n": n, "seed": r.seed, "lock_row_sums": lock_row_sums,
                    "tuple": r.tuple, "best_energy": r.best_energy, "hadamard": r.hadamard,
                    "polished": r.polished, "psd_violations": r.psd_violations,
                    "moves_done": r.moves_done, "duration_ns": r.duration_ns, "solution": r.solution
                })) {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            }

            println!(
                "Hadamard Order {order} (n={n}, {} 4-sq tuples, lock={lock_row_sums}): {runs} runs, {sweeps} sweeps, T {}->{}, wall {wall_ms} ms",
                decomps.len(), format_q16_i128(ts), format_q16_i128(te)
            );
            println!("  solved (E=0)       {solved}/{runs} verified H*H^T={order}*I (reheat-polished {polished})");
            println!("  best E             {} (seed {}, tuple {:?}, psd_violations={})", best.best_energy, best.seed, best.tuple, best.psd_violations);
            println!("  moves/sec/thread   {}", (tot_moves * 1_000_000_000) / tot_ns.max(1));
            if let Some(ref sol) = best.solution {
                println!("  first solution     {sol}");
            }
            ExitCode::SUCCESS
        }
        Command::Labs { len, skew, runs, sweeps, seed, t_start, t_end, target, log, verbose } => {
            if runs == 0 {
                eprintln!("refused: --runs must be >= 1");
                return ExitCode::from(2);
            }
            if len < 3 || (skew && len % 2 == 0) {
                eprintln!("refused: --len must be >= 3 (and odd when --skew is set)");
                return ExitCode::from(2);
            }
            let ts = match parse_q16_i128(&t_start) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let te = match parse_q16_i128(&t_end) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let mut log_f = match open_log(&log) { Ok(f) => f, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(1); } };

            let seeds: Vec<u64> = (0..runs).map(|k| seed.wrapping_add(k)).collect();
            let t0 = Instant::now();
            let results: Vec<_> = seeds.par_iter().map(|&s| run_labs_once(len, skew, sweeps, ts, te, target, s)).collect();
            let wall_ms = t0.elapsed().as_millis();
            let Some(best) = results.iter().min_by_key(|r| r.best_e) else { return ExitCode::FAILURE; };
            let tot_flips: u128 = results.iter().map(|r| r.flips_done as u128).sum();
            let tot_ns: u128 = results.iter().map(|r| r.duration_ns as u128).sum();

            for r in &results {
                if verbose {
                    println!("seed {:>6}  E {:>6}  F {}  {} ms", r.seed, r.best_e, format_merit_4dp(len, r.best_e), r.duration_ns / 1_000_000);
                }
                if let Err(e) = append_log(&mut log_f, json!({
                    "schema": "frontier_metrology.labs.v1",
                    "len": len, "skew": skew, "seed": r.seed, "best_e": r.best_e,
                    "verified_e": r.verified_e, "merit": format_merit_4dp(len, r.best_e),
                    "flips_done": r.flips_done, "duration_ns": r.duration_ns, "seq": r.seq
                })) {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            }
            println!(
                "LABS{} L={len} ({} free vars): {runs} runs, {sweeps} sweeps, wall {wall_ms} ms",
                if skew { " [SKEW]" } else { "" }, if skew { len.div_ceil(2) } else { len }
            );
            println!("  best E             {} (verified {}, merit F = {})", best.best_e, best.verified_e, format_merit_4dp(len, best.best_e));
            println!("  flips/sec/thread   {}", (tot_flips * 1_000_000_000) / tot_ns.max(1));
            println!("  best seed          {} -> {}", best.seed, best.seq);
            ExitCode::SUCCESS
        }
        Command::C4free { vertices, penalty, runs, sweeps, seed, t_start, t_end, log, verbose } => {
            if runs == 0 {
                eprintln!("refused: --runs must be >= 1");
                return ExitCode::from(2);
            }
            if vertices < 4 {
                eprintln!("refused: --vertices must be >= 4");
                return ExitCode::from(2);
            }
            let ts = match parse_q16_i128(&t_start) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let te = match parse_q16_i128(&t_end) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let mut log_f = match open_log(&log) { Ok(f) => f, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(1); } };

            let seeds: Vec<u64> = (0..runs).map(|k| seed.wrapping_add(k)).collect();
            let t0 = Instant::now();
            let results: Vec<_> = seeds.par_iter().map(|&s| run_c4_once(vertices, penalty, sweeps, ts, te, s)).collect();
            let wall_ms = t0.elapsed().as_millis();
            let Some(best) = results.iter().max_by_key(|r| r.best_edges) else { return ExitCode::FAILURE; };
            let tot_flips: u128 = results.iter().map(|r| r.flips_done as u128).sum();
            let tot_ns: u128 = results.iter().map(|r| r.duration_ns as u128).sum();

            for r in &results {
                if verbose {
                    println!("seed {:>6}  edges {:>4}  C4={}  {} ms", r.seed, r.best_edges, r.verified_c4, r.duration_ns / 1_000_000);
                }
                if let Err(e) = append_log(&mut log_f, json!({
                    "schema": "frontier_metrology.c4free.v1",
                    "vertices": vertices, "seed": r.seed, "best_edges": r.best_edges,
                    "verified_c4": r.verified_c4, "flips_done": r.flips_done, "duration_ns": r.duration_ns
                })) {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            }
            let ref_txt = if vertices < OEIS_A006855.len() {
                format!("OEIS A006855 exact = {}", OEIS_A006855[vertices])
            } else {
                "open frontier (n > 40)".to_string()
            };
            println!("Erdos C4-free n={vertices} ({ref_txt}): {runs} runs, {sweeps} sweeps, wall {wall_ms} ms");
            println!("  best edges         {} (verified C4s = {}, seed {})", best.best_edges, best.verified_c4, best.seed);
            println!("  flips/sec/thread   {}", (tot_flips * 1_000_000_000) / tot_ns.max(1));
            ExitCode::SUCCESS
        }
        Command::Svp { dim, basis_file, bound, runs, sweeps, seed, t_start, t_end, log, verbose } => {
            let ts = match parse_q16_i128(&t_start) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let te = match parse_q16_i128(&t_end) { Ok(v) => v, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); } };
            let mut log_f = match open_log(&log) { Ok(f) => f, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(1); } };

            if runs == 0 {
                eprintln!("refused: --runs must be >= 1");
                return ExitCode::from(2);
            }
            let (basis, label) = match basis_file {
                Some(path) => match fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|t| parse_darmstadt_basis(&t)) {
                    Ok(b) => (b, format!("file {path}")),
                    Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(2); }
                },
                None => {
                    if dim < 4 {
                        eprintln!("refused: --dim must be >= 4");
                        return ExitCode::from(2);
                    }
                    let (b, det) = build_gm_basis(dim, seed);
                    (b, format!("GM prime det={det}"))
                }
            };
            let d = basis.len();
            let gram = build_gram_matrix(&basis);
            let seeds: Vec<u64> = (0..runs).map(|k| seed.wrapping_add(k)).collect();
            let t0 = Instant::now();
            let results: Vec<_> = seeds.par_iter().map(|&s| run_svp_once(&basis, &gram, bound, sweeps, ts, te, s)).collect();
            let wall_ms = t0.elapsed().as_millis();
            let Some(best) = results.iter().min_by_key(|r| r.best_norm2) else { return ExitCode::FAILURE; };
            let tot_steps: u128 = results.iter().map(|r| r.steps_done as u128).sum();
            let tot_ns: u128 = results.iter().map(|r| r.duration_ns as u128).sum();

            for r in &results {
                if verbose {
                    println!("seed {:>6}  ||v||^2 {:>10}  ||v||~{}  {} ms", r.seed, r.best_norm2, r.best_norm_floor, r.duration_ns / 1_000_000);
                }
                if let Err(e) = append_log(&mut log_f, json!({
                    "schema": "frontier_metrology.svp.v1",
                    "dim": d, "seed": r.seed, "best_norm2": r.best_norm2.to_string(),
                    "best_norm_floor": r.best_norm_floor.to_string(), "steps_done": r.steps_done,
                    "duration_ns": r.duration_ns, "z": r.best_z
                })) {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            }
            println!("Lattice SVP d={d} ({label}): {runs} runs, {sweeps} sweeps, wall {wall_ms} ms");
            println!("  shortest ||v||^2   {} (||v|| ~= {}, seed {}, exact i128 verified)", best.best_norm2, best.best_norm_floor, best.seed);
            println!("  steps/sec/thread   {}", (tot_steps * 1_000_000_000) / tot_ns.max(1));
            ExitCode::SUCCESS
        }
        Command::Kissing { dim, weight, runs, sweeps, seed, log } => {
            if runs == 0 {
                eprintln!("refused: --runs must be >= 1");
                return ExitCode::from(2);
            }
            if dim < 4 || weight < 2 || weight > dim {
                eprintln!("refused: need dim >= 4 and 2 <= weight <= dim");
                return ExitCode::from(2);
            }
            let mut log_f = match open_log(&log) { Ok(f) => f, Err(e) => { eprintln!("refused: {e}"); return ExitCode::from(1); } };
            if dim == 8 {
                let (e8_n, e8_dot) = verify_e8_kissing();
                println!("E8 exact kissing shell (d=8): {e8_n} vectors verified, norm^2=8, max pairwise dot={e8_dot} (<= 4)");
            }
            let seeds: Vec<u64> = (0..runs).map(|k| seed.wrapping_add(k)).collect();
            let t0 = Instant::now();
            let results: Vec<_> = seeds.par_iter().map(|&s| (s, run_kissing_shell_once(dim, weight, sweeps, s))).collect();
            let wall_ms = t0.elapsed().as_millis();
            let Some(&(best_seed, (best_sz, max_dot))) = results.iter().max_by_key(|(_, (sz, _))| *sz) else { return ExitCode::FAILURE; };
            let _ = append_log(&mut log_f, json!({
                "schema": "frontier_metrology.kissing.v1",
                "dim": dim, "weight": weight, "seed": best_seed, "code_size": best_sz, "max_dot": max_dot
            }));
            println!(
                "Discrete spherical code (d={dim}, shell weight={weight}, max dot <= {}): {runs} runs x {sweeps} probes, wall {wall_ms} ms",
                weight / 2
            );
            println!("  best verified size {best_sz} (max pairwise dot {max_dot}, seed {best_seed})");
            ExitCode::SUCCESS
        }
    }
}

#[cfg(test)]
mod tests {
    /// The cosine is exact at the quarter and half turns, and within one Q30
    /// ULP of cos(2*pi*k/n) at a few angles with exactly known values.
    #[test]
    fn cos_turn_q30_hits_known_angles() {
        let one = 1i128 << 30;
        assert_eq!(cos_turn_q30(0, 1), one);
        assert_eq!(cos_turn_q30(1, 4), 0);
        assert_eq!(cos_turn_q30(1, 2), -one);
        assert_eq!(cos_turn_q30(3, 4), 0);
        assert!((cos_turn_q30(1, 6) - one / 2).abs() <= 1, "cos 60 degrees = 1/2");
        assert!((cos_turn_q30(1, 3) + one / 2).abs() <= 1, "cos 120 degrees = -1/2");
    }

    use super::*;

    #[test]
    fn exp_table_exact_and_monotone() {
        assert_eq!(EXP_TABLE[0], u32::MAX);
        assert_eq!(EXP_TABLE[256], 1_580_030_168);
        assert_eq!(EXP_TABLE[1280], 28_939_261);
        assert_eq!(EXP_TABLE[4095], 485);
        for i in 1..EXP_TABLE_SIZE {
            assert!(EXP_TABLE[i] <= EXP_TABLE[i - 1]);
        }
    }

    #[test]
    fn four_square_668_exact_10_tuples() {
        let d = four_square_decompositions(167);
        assert_eq!(d.len(), 10);
        for tup in d {
            assert_eq!(tup[0] * tup[0] + tup[1] * tup[1] + tup[2] * tup[2] + tup[3] * tup[3], 668);
        }
    }

    #[test]
    fn hadamard_kawasaki_preserves_row_sums_energy_and_psd() {
        let tup = four_square_decompositions(23)[0];
        let mut st = GsState::new_random(23, 123, Some(tup));
        let mut rng = 999u64;
        let mut deltas = vec![0i64; 11];
        for _ in 0..250 {
            let k = (splitmix64(&mut rng) & 3) as usize;
            let pi = (splitmix64(&mut rng) % (st.pos_idx[k].len() as u64)) as usize;
            let ni = (splitmix64(&mut rng) % (st.neg_idx[k].len() as u64)) as usize;
            st.try_kawasaki_swap(k, pi, ni, parse_q16_i128("100.0").unwrap(), &mut rng, &mut deltas);
            let mut check = GsState::from_seqs(st.seqs.clone());
            check.recompute_energy();
            assert_eq!(st.energy, check.energy);
            for seq_i in 0..4 {
                let rs: i64 = st.seqs[seq_i].iter().map(|&v| v as i64).sum();
                assert_eq!(rs, tup[seq_i] as i64);
            }
        }
        // Verify Q30 PSD helper accepts a genuine Order 92 solution
        let sol_str = "+-++--++++-+------+-+--;+++-+-++--++--+-++--+++;-+--++++++--+--+++-++++;+-+++-+-+---++---+++++-";
        let parts: Vec<Vec<i8>> = sol_str
            .split(';')
            .map(|p| p.chars().map(|c| if c == '+' { 1i8 } else { -1i8 }).collect())
            .collect();
        for seq in &parts {
            assert!(!sequence_max_psd_q30(seq).1);
        }
    }

    #[test]
    fn labs_general_and_skew_incremental_exact() {
        for (len, skew) in [(13, false), (20, false), (21, true), (35, true)] {
            let mut rng = (len as u64) + 77;
            let mut st = LabsState::new_random(len, skew, rng);
            let n_vars = if skew { len.div_ceil(2) } else { len };
            for _ in 0..300 {
                let idx = (splitmix64(&mut rng) % (n_vars as u64)) as usize;
                let de = if skew { st.delta_skew(idx) } else { st.delta_general(idx) };
                if skew {
                    st.apply_skew(idx, de);
                } else {
                    st.apply_general(idx, de);
                }
                assert_eq!(st.energy, verify_labs_exact(&st.s));
                if skew {
                    for k in (1..len).step_by(2) {
                        assert_eq!(st.c[k], 0);
                    }
                }
            }
        }
    }

    #[test]
    fn c4_incremental_matches_exact() {
        let mut st = C4State::new_empty(12, 10);
        let mut rng = 777u64;
        for _ in 0..300 {
            let u = (splitmix64(&mut rng) % 12) as usize;
            let mut v = (splitmix64(&mut rng) % 11) as usize;
            if v >= u {
                v += 1;
            }
            let (de, d_c4, delta) = st.delta_edge(u, v);
            st.apply_edge(u, v, de, d_c4, delta);
            let (e_ex, c4_ex) = C4State::verify_exact(12, &st.adj);
            assert_eq!(st.edges, e_ex);
            assert_eq!(st.c4_double, 2 * c4_ex);
        }
    }

    #[test]
    fn svp_gram_and_darmstadt_parser_exact() {
        let txt = "[[10 0 0]\n[3 1 0]\n[7 0 1]]\n";
        let basis = parse_darmstadt_basis(txt).unwrap();
        assert_eq!(basis.len(), 3);
        let gram = build_gram_matrix(&basis);
        let r = run_svp_once(&basis, &gram, 4, 2_000, parse_q16_i128("500.0").unwrap(), parse_q16_i128("1.0").unwrap(), 1);
        assert!(r.best_norm2 > 0 && r.best_norm2 <= 10);
    }

    #[test]
    fn e8_kissing_exact_240_and_shell_valid() {
        let (count, max_dot) = verify_e8_kissing();
        assert_eq!(count, 240);
        assert_eq!(max_dot, 4);
        let (sz, dot) = run_kissing_shell_once(8, 4, 500, 1);
        assert!(sz >= 10 && dot <= 2);
    }
}
