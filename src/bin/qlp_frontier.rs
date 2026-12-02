//! `qlp_frontier`: Zero-float integer frontier solver and calibration harness for open
//! even-length Quaternary Legendre Pairs QLP(ell) over {1, -1, i, -i} [smallest open
//! even length as of November 2026: ell = 70 -> Real Hadamard Matrix of Order 284].
//!
//! Architectural & Mathematical Invariants:
//! - Compile-time `#![forbid(unsafe_code)]` and `#![deny(clippy::float_arithmetic)]`.
//! - Zero external crypto/derive dependencies beyond `clap`, `rayon`, and `serde_json`
//!   (includes self-contained pure-integer FIPS 180-4 SHA-256).
//! - Universal Gray bijection (p, q, r, s) in {-1, +1}^ell <-> (A, B) in {1, -1, i, -i}^ell
//!   locking sum(A) = 0 and sum(B) = 1 + i (DC invariant |A_hat(0)|^2 + |B_hat(0)|^2 = 2).
//! - Exact Nyquist Diophantine four-square profile enumeration:
//!   u_p^2 + u_q^2 + (r_e - 1)^2 + u_s^2 = ell + 1 (automatically pruning Legendre
//!   three-square obstructions such as u_r = 0 at ell = 70 where ell + 1 = 71 == 7 mod 8).
//! - Full non-reversible search over BOTH real PAF sums R_2(k) and cross-correlation
//!   skew sums I_2(k) = (C_{p,q}(k) - C_{q,p}(k)) + (C_{r,s}(k) - C_{s,r}(k)), probing
//!   chiral space outside Lebedev's exhausted reversible factor-2 queue.
//! - Replica-Exchange Parallel Tempering (`replica-tempering`), single-trajectory
//!   Parity-Split Kawasaki (`parity-kawasaki`), and unconstrained (`free-spins`) modes.


#![forbid(unsafe_code)]
#![deny(clippy::float_arithmetic)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]


use std::fs::File;
use std::io::{BufWriter, Write};
use std::process::ExitCode;
use std::time::Instant;


use clap::{Parser, Subcommand, ValueEnum};
use rayon::prelude::*;
use serde_json::{json, Value};


// ============================================================================
// Constants, Pure-Integer FIPS 180-4 SHA-256 & Fixed-Point Zero-Float Core
// ============================================================================


const SCHEMA_VERSION: &str = "qlp_frontier.v1";
const SPEC_TOL_Q30: i64 = 1i64 << 14; // 16,384 Q30 ULPs (~1.526e-5)
const EXP_TABLE_SIZE: usize = 4096;
const EXP_TABLE_SCALE_SHIFT: u32 = 8; // Covers dE / T in [0, 16)


const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];


const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];


fn sha256_hex(data: &[u8]) -> String {
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while ((padded.len() + 8) & 63) != 0 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());


    let mut h = SHA256_H0;
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let b = i * 4;
            w[i] = u32::from_be_bytes([chunk[b], chunk[b + 1], chunk[b + 2], chunk[b + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }


        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut hh = h[7];


        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);


            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }


        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }


    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for word in h {
        for byte in word.to_be_bytes() {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
    }
    out
}


#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}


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
            if (k & 1) == 1 {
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


/// Pure-integer Metropolis exchange criterion between hotter replica `t_hot_q16` (energy `e_hot`)
/// and colder replica `t_cold_q16 < t_hot_q16` (energy `e_cold`).
#[inline]
fn replica_swap_accept(
    e_hot: i64,
    e_cold: i64,
    t_hot_q16: i64,
    t_cold_q16: i64,
    rng: &mut u64,
) -> bool {
    if e_hot <= e_cold {
        return true;
    }
    if t_cold_q16 <= 0 || t_hot_q16 <= t_cold_q16 {
        return false;
    }
    let de = (e_hot - e_cold) as i128;
    let dt = (t_hot_q16 - t_cold_q16) as i128;
    let num = de * dt * (1i128 << (16 + EXP_TABLE_SCALE_SHIFT));
    let den = (t_hot_q16 as i128) * (t_cold_q16 as i128);
    let idx = num / den;
    if idx >= EXP_TABLE_SIZE as i128 {
        return false;
    }
    (splitmix64(rng) as u32) < EXP_TABLE[idx as usize]
}


fn pow_q32(mut base_q32: u128, mut exp: u64) -> u128 {
    let mut res: u128 = 1u128 << 32;
    while exp > 0 {
        if (exp & 1) == 1 {
            res = (res * base_q32) >> 32;
        }
        base_q32 = (base_q32 * base_q32) >> 32;
        exp >>= 1;
    }
    res
}


fn compute_decay_q32(t_start_q16: i64, t_end_q16: i64, steps: u64) -> u128 {
    if steps <= 1 || t_end_q16 >= t_start_q16 || t_start_q16 <= 0 {
        return 1u128 << 32;
    }
    let target_q32 = (((t_end_q16 as u128) << 32) / (t_start_q16 as u128)).max(1);
    let mut lo: u128 = 0;
    let mut hi: u128 = 1u128 << 32;
    for _ in 0..33 {
        let mid = lo + ((hi - lo) >> 1);
        if pow_q32(mid, steps - 1) < target_q32 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}


fn build_geometric_ladder_q16(t_start_q16: i64, t_end_q16: i64, replicas: usize) -> Vec<i64> {
    if replicas <= 1 {
        return vec![t_end_q16];
    }
    let ratio_q32 = compute_decay_q32(t_start_q16, t_end_q16, replicas as u64);
    let t_end_q32 = (t_end_q16 as u128) << 16;
    let mut cur_q32 = (t_start_q16 as u128) << 16;
    let mut ladder = Vec::with_capacity(replicas);
    for idx in 0..replicas {
        if idx + 1 == replicas {
            ladder.push(t_end_q16);
        } else {
            let t_q16 = ((cur_q32 >> 16).max(t_end_q16 as u128)) as i64;
            ladder.push(t_q16);
            cur_q32 = ((cur_q32 * ratio_q32) >> 32).max(t_end_q32);
        }
    }
    ladder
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
        parts[0]
            .parse()
            .map_err(|_| format!("invalid integer part in {text:?}"))?
    };
    let frac_q16: u64 = if parts.len() == 2 && !parts[1].is_empty() {
        let cut = parts[1].len().min(9);
        let num: u64 = parts[1][..cut]
            .parse()
            .map_err(|_| format!("invalid fraction in {text:?}"))?;
        let denom = 10u64.pow(cut as u32);
        (num * 65_536 + denom / 2) / denom
    } else {
        0
    };
    let val = whole.checked_mul(65_536).and_then(|w| w.checked_add(frac_q16));
    match val {
        Some(v) if v > 0 && v <= (i64::MAX as u64 >> 24) => Ok(v as i64),
        _ => Err(format!("temperature {text:?} out of safe Q16.16 range")),
    }
}


fn format_q16(v: i64) -> String {
    let whole = v >> 16;
    let milli = (((v & 0xFFFF) as u64) * 1000 + 32_768) >> 16;
    format!("{whole}.{milli:03}")
}


fn isqrt_u64(x: u64) -> u64 {
    if x < 2 {
        return x;
    }
    let shift = (64 - x.leading_zeros()).div_ceil(2);
    let mut r = 1u64 << shift;
    loop {
        let next = (r + x / r) >> 1;
        if next >= r {
            return r;
        }
        r = next;
    }
}


/// Repaired Q40->Q30 cosine evaluator for angle `2 * pi * num / den`
/// (`TWO_PI_Q40_EXACT = 6_908_435_304_715`, measured max error 0.506 Q30 ULP).
fn cos_turn_q30(num: usize, den: usize) -> i128 {
    const Q40: i128 = 1i128 << 40;
    const HALF_TURN: i128 = 1i128 << 39;
    const FULL_TURN: i128 = 1i128 << 40;
    const TWO_PI_Q40_EXACT: i128 = 6_908_435_304_715;


    if den == 0 {
        return 0;
    }
    let rem = num.rem_euclid(den) as i128;
    let frac = (rem << 40) / (den as i128);
    let quadrant = frac >> 38;
    let (sign, u) = match quadrant {
        0 => (1i128, frac),
        1 => (-1i128, HALF_TURN - frac),
        2 => (-1i128, frac - HALF_TURN),
        _ => (1i128, FULL_TURN - frac),
    };
    let theta = (u * TWO_PI_Q40_EXACT) >> 40;
    let th2 = (theta * theta) >> 40;
    let mut res = Q40;
    let mut term = Q40;
    for k in 1..10i128 {
        term = ((term * th2) >> 40) / ((2 * k - 1) * (2 * k));
        if (k & 1) == 1 {
            res -= term;
        } else {
            res += term;
        }
    }
    let rounded = if res >= 0 {
        (res + (1i128 << 9)) >> 10
    } else {
        -((-res + (1i128 << 9)) >> 10)
    };
    sign * rounded
}


/// Exact phase-shifted Q40->Q30 sine evaluator for angle `2 * pi * num / den`.
#[inline]
fn sin_turn_q30(num: usize, den: usize) -> i128 {
    if den == 0 {
        return 0;
    }
    let t = num.rem_euclid(den);
    let shifted_num = (5 * den - 4 * t).rem_euclid(4 * den);
    cos_turn_q30(shifted_num, 4 * den)
}


// ============================================================================
// Exact Nyquist Four-Square Profile Enumeration & Modes
// ============================================================================


#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum SearchMode {
    /// Deterministic multi-replica parallel tempering on exact (DC, Nyquist) manifold
    ReplicaTempering,
    /// Single-trajectory clamped geometric SA with parity-split Kawasaki swaps
    ParityKawasaki,
    /// Unconstrained single-spin Metropolis cooling
    FreeSpins,
}


impl SearchMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::ReplicaTempering => "replica_tempering",
            Self::ParityKawasaki => "parity_kawasaki",
            Self::FreeSpins => "free_spins",
        }
    }
}


#[derive(Clone, Copy, Debug)]
struct NyquistProfile {
    pos_eo: [(usize, usize); 4],
}


/// Enumerates exact (even_pos, odd_pos) counts for (p, q, r, s) of even length `ell = 2h`
/// conserving BOTH:
///   1. Universal DC sums: sum(p) = sum(q) = sum(s) = 0, sum(r) = 2
///   2. Exact Nyquist four-square invariant: u_p^2 + u_q^2 + u_r^2 + u_s^2 = ell + 1
///      modulo global 1-step cyclic shift (u -> -u).
fn enumerate_nyquist_profiles(ell: usize, limit: usize) -> Vec<NyquistProfile> {
    let h = ell / 2;
    let h_i64 = h as i64;
    let target_u2 = (ell + 1) as i64;
    let p_parity = h_i64 & 1;
    let r_parity = 1 - p_parity;


    let mut out = Vec::new();
    let ur_bound = h_i64 - 1;


    let mut ur = -ur_bound;
    while ur <= ur_bound {
        if (ur.abs() & 1) != r_parity {
            ur += 1;
            continue;
        }
        let rem1 = target_u2 - ur * ur;
        if rem1 >= 0 {
            let mut up = -h_i64;
            while up <= h_i64 {
                if (up.abs() & 1) != p_parity {
                    up += 1;
                    continue;
                }
                let rem2 = rem1 - up * up;
                if rem2 >= 0 {
                    let mut uq = -h_i64;
                    while uq <= h_i64 {
                        if (uq.abs() & 1) != p_parity {
                            uq += 1;
                            continue;
                        }
                        let rem3 = rem2 - uq * uq;
                        if rem3 >= 0 {
                            let us_abs = isqrt_u64(rem3 as u64) as i64;
                            if us_abs * us_abs == rem3
                                && us_abs <= h_i64
                                && (us_abs & 1) == p_parity
                            {
                                let signs: [i64; 2] = [us_abs, -us_abs];
                                let n_signs = if us_abs == 0 { 1 } else { 2 };
                                for &us in signs.iter().take(n_signs) {
                                    let tuple = [ur, up, uq, us];
                                    let first_nz =
                                        tuple.iter().copied().find(|&v| v != 0).unwrap_or(1);
                                    if first_nz < 0 {
                                        continue;
                                    }
                                    let pos_eo = [
                                        (((h_i64 + up) / 2) as usize, ((h_i64 - up) / 2) as usize),
                                        (((h_i64 + uq) / 2) as usize, ((h_i64 - uq) / 2) as usize),
                                        (
                                            ((h_i64 + ur + 1) / 2) as usize,
                                            ((h_i64 + 1 - ur) / 2) as usize,
                                        ),
                                        (((h_i64 + us) / 2) as usize, ((h_i64 - us) / 2) as usize),
                                    ];
                                    out.push(NyquistProfile { pos_eo });
                                    if out.len() >= limit {
                                        return out;
                                    }
                                }
                            }
                        }
                        uq += 1;
                    }
                }
                up += 1;
            }
        }
        ur += 1;
    }
    out
}


fn shuffle_profiles_deterministic(profiles: &mut [NyquistProfile], salt: u64) {
    let mut rng = salt ^ 0x517C_C1B7_2722_0A95;
    for i in (1..profiles.len()).rev() {
        let bound = (i + 1) as u64;
        let j = (splitmix64(&mut rng) % bound) as usize;
        profiles.swap(i, j);
    }
}


// ============================================================================
// Non-Reversible QLP State & O(ell) Incremental Operators
// ============================================================================


#[derive(Clone)]
struct QlpState {
    ell: usize,
    half: usize,
    seqs: [Vec<i8>; 4],
    /// Per-row parity pools: [even_pos, even_neg, odd_pos, odd_neg]
    pools: [[Vec<usize>; 4]; 4],
    /// R_2(k) = sum_{row} PAF_{row}(k) for k = 1..=ell/2 (target -4)
    r2: Vec<i64>,
    /// I_2(k) = (C_{p,q}(k)-C_{q,p}(k)) + (C_{r,s}(k)-C_{s,r}(k)) for k = 1..ell/2 (target 0)
    i2: Vec<i64>,
    /// Exact Gaussian-integer residual norm: sum_{k=1..ell-1} |PAF_A(k) + PAF_B(k) + 2|^2
    energy: i64,
}


impl QlpState {
    fn from_seqs(seqs: [Vec<i8>; 4]) -> Self {
        let ell = seqs[0].len();
        let half = ell / 2;
        let mut pools: [[Vec<usize>; 4]; 4] = Default::default();
        for row in 0..4 {
            for (idx, &v) in seqs[row].iter().enumerate() {
                let parity = idx & 1;
                let slot = if v > 0 { 2 * parity } else { 2 * parity + 1 };
                pools[row][slot].push(idx);
            }
        }
        let mut st = Self {
            ell,
            half,
            seqs,
            pools,
            r2: vec![0i64; half],
            i2: vec![0i64; half.saturating_sub(1)],
            energy: 0,
        };
        st.recompute_exact();
        st
    }


    fn new_random(ell: usize, profile: Option<NyquistProfile>, seed: u64) -> Self {
        let mut rng = seed ^ 0x243F_6A88_85A3_08D3;
        let mut seqs: [Vec<i8>; 4] = Default::default();


        match profile {
            Some(prof) => {
                for row in 0..4 {
                    let (pe, po) = prof.pos_eo[row];
                    let mut evens: Vec<usize> = (0..ell).step_by(2).collect();
                    let mut odds: Vec<usize> = (1..ell).step_by(2).collect();
                    for i in (1..evens.len()).rev() {
                        let bound = (i + 1) as u64;
                        let j = (splitmix64(&mut rng) % bound) as usize;
                        evens.swap(i, j);
                    }
                    for i in (1..odds.len()).rev() {
                        let bound = (i + 1) as u64;
                        let j = (splitmix64(&mut rng) % bound) as usize;
                        odds.swap(i, j);
                    }
                    let mut v = vec![-1i8; ell];
                    for &idx in evens.iter().take(pe) {
                        v[idx] = 1;
                    }
                    for &idx in odds.iter().take(po) {
                        v[idx] = 1;
                    }
                    seqs[row] = v;
                }
            }
            None => {
                for row in 0..4 {
                    seqs[row] = (0..ell)
                        .map(|_| if (splitmix64(&mut rng) & 1) == 0 { 1 } else { -1 })
                        .collect();
                }
            }
        }
        Self::from_seqs(seqs)
    }


    fn recompute_exact(&mut self) {
        let ell = self.ell;
        let half = self.half;
        self.r2.fill(0);
        self.i2.fill(0);


        for k in 1..=half {
            let mut rk: i64 = 0;
            for row in 0..4 {
                let x = &self.seqs[row];
                for j in 0..ell {
                    let u = if j + k >= ell { j + k - ell } else { j + k };
                    rk += (x[j] as i64) * (x[u] as i64);
                }
            }
            self.r2[k - 1] = rk;


            if k < half {
                let mut ik: i64 = 0;
                let p = &self.seqs[0];
                let q = &self.seqs[1];
                let r = &self.seqs[2];
                let s = &self.seqs[3];
                for j in 0..ell {
                    let u = if j + k >= ell { j + k - ell } else { j + k };
                    ik += (p[j] as i64) * (q[u] as i64) - (q[j] as i64) * (p[u] as i64);
                    ik += (r[j] as i64) * (s[u] as i64) - (s[j] as i64) * (r[u] as i64);
                }
                self.i2[k - 1] = ik;
            }
        }


        let mut e4: i64 = 0;
        for k in 1..half {
            let dr = self.r2[k - 1] + 4;
            let di = self.i2[k - 1];
            e4 += 2 * (dr * dr + di * di);
        }
        if half >= 1 {
            let drh = self.r2[half - 1] + 4;
            e4 += drh * drh;
        }
        self.energy = e4 / 4;
    }


    #[inline]
    fn delta_single(&self, row: usize, idx: usize) -> i64 {
        let ell = self.ell;
        let half = self.half;
        let x = &self.seqs[row];
        let y = &self.seqs[row ^ 1];
        let neg2_old = -2 * (x[idx] as i64);
        let is_first = (row & 1) == 0;


        let mut de4: i64 = 0;
        for k in 1..half {
            let r_idx = if idx + k >= ell { idx + k - ell } else { idx + k };
            let l_idx = if idx >= k { idx - k } else { idx + ell - k };
            let dr = neg2_old * ((x[r_idx] as i64) + (x[l_idx] as i64));
            let di = if is_first {
                neg2_old * ((y[r_idx] as i64) - (y[l_idx] as i64))
            } else {
                neg2_old * ((y[l_idx] as i64) - (y[r_idx] as i64))
            };
            let r_dev = self.r2[k - 1] + 4;
            let i_dev = self.i2[k - 1];
            de4 += 2 * (dr * (2 * r_dev + dr) + di * (2 * i_dev + di));
        }


        let rh_idx = if idx + half >= ell {
            idx + half - ell
        } else {
            idx + half
        };
        let drh = -4 * (x[idx] as i64) * (x[rh_idx] as i64);
        let rh_dev = self.r2[half - 1] + 4;
        de4 += drh * (2 * rh_dev + drh);
        de4 / 4
    }


    #[inline]
    fn apply_single(&mut self, row: usize, idx: usize, de: i64) {
        let ell = self.ell;
        let half = self.half;
        let neg2_old = -2 * (self.seqs[row][idx] as i64);
        let is_first = (row & 1) == 0;
        let partner = row ^ 1;


        for k in 1..half {
            let r_idx = if idx + k >= ell { idx + k - ell } else { idx + k };
            let l_idx = if idx >= k { idx - k } else { idx + ell - k };
            let dr = neg2_old * ((self.seqs[row][r_idx] as i64) + (self.seqs[row][l_idx] as i64));
            let di = if is_first {
                neg2_old
                    * ((self.seqs[partner][r_idx] as i64) - (self.seqs[partner][l_idx] as i64))
            } else {
                neg2_old
                    * ((self.seqs[partner][l_idx] as i64) - (self.seqs[partner][r_idx] as i64))
            };
            self.r2[k - 1] += dr;
            self.i2[k - 1] += di;
        }
        let rh_idx = if idx + half >= ell {
            idx + half - ell
        } else {
            idx + half
        };
        self.r2[half - 1] += -4 * (self.seqs[row][idx] as i64) * (self.seqs[row][rh_idx] as i64);
        self.seqs[row][idx] = -self.seqs[row][idx];
        self.energy += de;
    }


    /// Exact O(ell) parity-split Kawasaki swap conserving DC and Nyquist norms identically.
    #[inline]
    fn try_parity_kawasaki(
        &mut self,
        row: usize,
        parity: usize,
        pi: usize,
        ni: usize,
        temp_q16: i64,
        force_accept: bool,
        rng: &mut u64,
        dr_buf: &mut [i64],
        di_buf: &mut [i64],
    ) -> bool {
        let pos_slot = 2 * parity;
        let neg_slot = 2 * parity + 1;
        let i = self.pools[row][pos_slot][pi];
        let j = self.pools[row][neg_slot][ni];
        let ell = self.ell;
        let half = self.half;
        let partner = row ^ 1;
        let is_first = (row & 1) == 0;


        let neg2_i = -2 * (self.seqs[row][i] as i64);
        for k in 1..half {
            let ri = if i + k >= ell { i + k - ell } else { i + k };
            let li = if i >= k { i - k } else { i + ell - k };
            dr_buf[k - 1] = neg2_i * ((self.seqs[row][ri] as i64) + (self.seqs[row][li] as i64));
            di_buf[k - 1] = if is_first {
                neg2_i * ((self.seqs[partner][ri] as i64) - (self.seqs[partner][li] as i64))
            } else {
                neg2_i * ((self.seqs[partner][li] as i64) - (self.seqs[partner][ri] as i64))
            };
        }
        let rhi = if i + half >= ell {
            i + half - ell
        } else {
            i + half
        };
        dr_buf[half - 1] = -4 * (self.seqs[row][i] as i64) * (self.seqs[row][rhi] as i64);


        // Temporarily flip `i` so any lag interaction with `j` in the same row is exact
        self.seqs[row][i] = -self.seqs[row][i];


        let neg2_j = -2 * (self.seqs[row][j] as i64);
        let mut de4: i64 = 0;
        for k in 1..half {
            let rj = if j + k >= ell { j + k - ell } else { j + k };
            let lj = if j >= k { j - k } else { j + ell - k };
            let dr =
                dr_buf[k - 1] + neg2_j * ((self.seqs[row][rj] as i64) + (self.seqs[row][lj] as i64));
            let di_j = if is_first {
                neg2_j * ((self.seqs[partner][rj] as i64) - (self.seqs[partner][lj] as i64))
            } else {
                neg2_j * ((self.seqs[partner][lj] as i64) - (self.seqs[partner][rj] as i64))
            };
            let di = di_buf[k - 1] + di_j;
            dr_buf[k - 1] = dr;
            di_buf[k - 1] = di;


            let r_dev = self.r2[k - 1] + 4;
            let i_dev = self.i2[k - 1];
            de4 += 2 * (dr * (2 * r_dev + dr) + di * (2 * i_dev + di));
        }
        let rhj = if j + half >= ell {
            j + half - ell
        } else {
            j + half
        };
        let drh = dr_buf[half - 1] - 4 * (self.seqs[row][j] as i64) * (self.seqs[row][rhj] as i64);
        dr_buf[half - 1] = drh;
        let rh_dev = self.r2[half - 1] + 4;
        de4 += drh * (2 * rh_dev + drh);


        let de = de4 / 4;
        if force_accept || metropolis_accept(de, temp_q16, rng) {
            self.seqs[row][j] = -self.seqs[row][j];
            for k in 0..(half - 1) {
                self.r2[k] += dr_buf[k];
                self.i2[k] += di_buf[k];
            }
            self.r2[half - 1] += dr_buf[half - 1];
            self.energy += de;
            self.pools[row][pos_slot][pi] = j;
            self.pools[row][neg_slot][ni] = i;
            true
        } else {
            self.seqs[row][i] = -self.seqs[row][i];
            false
        }
    }


    fn perturb_on_manifold(
        &mut self,
        mode: SearchMode,
        kicks: usize,
        rng: &mut u64,
        dr_buf: &mut [i64],
        di_buf: &mut [i64],
    ) {
        match mode {
            SearchMode::ParityKawasaki | SearchMode::ReplicaTempering => {
                for _ in 0..kicks {
                    let r = splitmix64(rng);
                    let row = (r & 3) as usize;
                    let parity = ((r >> 2) & 1) as usize;
                    let np = self.pools[row][2 * parity].len();
                    let nn = self.pools[row][2 * parity + 1].len();
                    if np == 0 || nn == 0 {
                        continue;
                    }
                    let pi = ((r >> 4) % (np as u64)) as usize;
                    let ni = (splitmix64(rng) % (nn as u64)) as usize;
                    let _ = self.try_parity_kawasaki(
                        row, parity, pi, ni, 1, true, rng, dr_buf, di_buf,
                    );
                }
            }
            SearchMode::FreeSpins => {
                for _ in 0..kicks {
                    let r = splitmix64(rng);
                    let row = (r & 3) as usize;
                    let idx = ((r >> 2) % (self.ell as u64)) as usize;
                    let de = self.delta_single(row, idx);
                    self.apply_single(row, idx, de);
                }
            }
        }
    }
}


// ============================================================================
// Exact Invariants, Spectral Audit, Compression Audit & Canonical Record Seal
// ============================================================================


#[derive(Clone)]
struct QlpRecord {
    schema: String,
    record_id: String,
    ell: usize,
    hadamard_order: usize,
    seed: u64,
    mode: String,
    replicas: usize,
    sweeps: u64,
    reheats: u32,
    t_start_q16: i64,
    t_end_q16: i64,
    final_t_q16: i64,
    moves_done: u64,
    replica_swaps_accepted: u64,
    replica_swaps_attempted: u64,
    duration_ns: u64,
    near_miss_threshold: i64,
    status: String,
    energy: i64,
    r2_half_lags: Vec<i64>,
    i2_half_lags: Vec<i64>,
    non_reversible_im_norm_sq: i64,
    is_chiral_non_reversible: bool,
    dc_norm_sq: i64,
    nyquist_norm_sq: i64,
    compression_residual_sum: i64,
    max_single_psd_q30: i64,
    max_complex_spec_dev_q30: i64,
    real_only_spec_dev_q30: i64,
    binary_rows: String,
    quaternary_pair: String,
    record_sha256: String,
}


impl QlpRecord {
    fn to_json_value(&self) -> Value {
        json!({
            "schema": self.schema,
            "record_id": self.record_id,
            "ell": self.ell,
            "hadamard_order": self.hadamard_order,
            "seed": self.seed,
            "mode": self.mode,
            "replicas": self.replicas,
            "sweeps": self.sweeps,
            "reheats": self.reheats,
            "t_start_q16": self.t_start_q16,
            "t_end_q16": self.t_end_q16,
            "final_t_q16": self.final_t_q16,
            "moves_done": self.moves_done,
            "replica_swaps_accepted": self.replica_swaps_accepted,
            "replica_swaps_attempted": self.replica_swaps_attempted,
            "duration_ns": self.duration_ns,
            "near_miss_threshold": self.near_miss_threshold,
            "status": self.status,
            "energy": self.energy,
            "r2_half_lags": self.r2_half_lags,
            "i2_half_lags": self.i2_half_lags,
            "non_reversible_im_norm_sq": self.non_reversible_im_norm_sq,
            "is_chiral_non_reversible": self.is_chiral_non_reversible,
            "dc_norm_sq": self.dc_norm_sq,
            "nyquist_norm_sq": self.nyquist_norm_sq,
            "compression_residual_sum": self.compression_residual_sum,
            "max_single_psd_q30": self.max_single_psd_q30,
            "max_complex_spec_dev_q30": self.max_complex_spec_dev_q30,
            "real_only_spec_dev_q30": self.real_only_spec_dev_q30,
            "binary_rows": self.binary_rows,
            "quaternary_pair": self.quaternary_pair,
            "record_sha256": self.record_sha256,
        })
    }
}


fn format_binary_rows(seqs: &[Vec<i8>; 4]) -> String {
    let mut out = String::new();
    for (row, seq) in seqs.iter().enumerate() {
        if row > 0 {
            out.push(';');
        }
        for &v in seq {
            out.push(if v > 0 { '+' } else { '-' });
        }
    }
    out
}


fn map_gray_quaternary(u: &[i8], v: &[i8]) -> Vec<(i8, i8)> {
    let mut out = Vec::with_capacity(u.len());
    for idx in 0..u.len() {
        let re = (u[idx] + v[idx]) / 2;
        let im = (u[idx] - v[idx]) / 2;
        out.push((re, im));
    }
    out
}


fn format_quaternary_pair(a: &[(i8, i8)], b: &[(i8, i8)]) -> String {
    let mut out = String::with_capacity(a.len() * 2 + 1);
    for &(re, im) in a {
        out.push(match (re, im) {
            (1, 0) => '1',
            (-1, 0) => '-',
            (0, 1) => 'i',
            _ => 'j',
        });
    }
    out.push(';');
    for &(re, im) in b {
        out.push(match (re, im) {
            (1, 0) => '1',
            (-1, 0) => '-',
            (0, 1) => 'i',
            _ => 'j',
        });
    }
    out
}


fn is_reversible_seq(seq: &[(i8, i8)]) -> bool {
    let ell = seq.len();
    for c in 0..ell {
        let mut sym = true;
        for j in 0..ell {
            let rev = (c + ell - j) % ell;
            if seq[j] != seq[rev] {
                sym = false;
                break;
            }
        }
        if sym {
            return true;
        }
    }
    false
}


fn compute_canonical_sha256(rec: &QlpRecord) -> String {
    let r2_csv = rec
        .r2_half_lags
        .iter()
        .map(i64::to_string)
        .collect::<Vec<String>>()
        .join(",");
    let i2_csv = rec
        .i2_half_lags
        .iter()
        .map(i64::to_string)
        .collect::<Vec<String>>()
        .join(",");
    let payload = format!(
        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        rec.schema,
        rec.record_id,
        rec.ell,
        rec.hadamard_order,
        rec.seed,
        rec.mode,
        rec.replicas,
        rec.sweeps,
        rec.reheats,
        rec.t_start_q16,
        rec.t_end_q16,
        rec.final_t_q16,
        rec.moves_done,
        rec.replica_swaps_accepted,
        rec.replica_swaps_attempted,
        rec.near_miss_threshold,
        rec.status,
        rec.energy,
        r2_csv,
        i2_csv,
        rec.non_reversible_im_norm_sq,
        rec.is_chiral_non_reversible,
        rec.dc_norm_sq,
        rec.nyquist_norm_sq,
        rec.compression_residual_sum,
        rec.max_single_psd_q30,
        rec.max_complex_spec_dev_q30,
        rec.real_only_spec_dev_q30,
        rec.binary_rows,
        rec.quaternary_pair,
    );
    sha256_hex(payload.as_bytes())
}


struct ExactQlpEvaluation {
    energy: i64,
    r2_half_lags: Vec<i64>,
    i2_half_lags: Vec<i64>,
    non_reversible_im_norm_sq: i64,
    is_chiral_non_reversible: bool,
    dc_norm_sq: i64,
    nyquist_norm_sq: i64,
    compression_residual_sum: i64,
    max_single_psd_q30: i64,
    max_complex_spec_dev_q30: i64,
    real_only_spec_dev_q30: i64,
    quaternary_pair: String,
}


fn evaluate_candidate_exact(ell: usize, seqs: &[Vec<i8>; 4]) -> Result<ExactQlpEvaluation, String> {
    if ell < 2 || (ell & 1) != 0 {
        return Err(format!("ell must be an even integer >= 2, got {ell}"));
    }
    for row in 0..4 {
        if seqs[row].len() != ell {
            return Err(format!("row {row} length mismatch"));
        }
    }
    let half = ell / 2;


    let mut dc_sum_sq4: i64 = 0;
    let mut nyq_sum_sq4: i64 = 0;
    for row in 0..4 {
        let mut s_dc: i64 = 0;
        let mut s_nyq: i64 = 0;
        for (idx, &v) in seqs[row].iter().enumerate() {
            let vi = v as i64;
            s_dc += vi;
            if (idx & 1) == 0 {
                s_nyq += vi;
            } else {
                s_nyq -= vi;
            }
        }
        dc_sum_sq4 = dc_sum_sq4
            .checked_add(s_dc * s_dc)
            .ok_or_else(|| "dc_sum_sq overflow".to_string())?;
        nyq_sum_sq4 = nyq_sum_sq4
            .checked_add(s_nyq * s_nyq)
            .ok_or_else(|| "nyquist_sum_sq overflow".to_string())?;
    }
    let dc_norm_sq = dc_sum_sq4 / 2;
    let nyquist_norm_sq = nyq_sum_sq4 / 2;


    let a_seq = map_gray_quaternary(&seqs[0], &seqs[1]);
    let b_seq = map_gray_quaternary(&seqs[2], &seqs[3]);
    let is_chiral_non_reversible = !(is_reversible_seq(&a_seq) && is_reversible_seq(&b_seq));
    let quaternary_pair = format_quaternary_pair(&a_seq, &b_seq);


    // Compute per-pair and total R_2(k), I_2(k) across full lags 1..ell
    let mut re2_a = vec![0i64; ell];
    let mut im2_a = vec![0i64; ell];
    let mut re2_b = vec![0i64; ell];
    let mut im2_b = vec![0i64; ell];
    let mut r2_full = vec![0i64; ell];
    let mut i2_full = vec![0i64; ell];


    for k in 1..ell {
        let mut ra: i64 = 0;
        let mut ia: i64 = 0;
        let mut rb: i64 = 0;
        let mut ib: i64 = 0;
        for j in 0..ell {
            let u = (j + k) % ell;
            ra += (seqs[0][j] as i64) * (seqs[0][u] as i64)
                + (seqs[1][j] as i64) * (seqs[1][u] as i64);
            ia += (seqs[0][j] as i64) * (seqs[1][u] as i64)
                - (seqs[1][j] as i64) * (seqs[0][u] as i64);
            rb += (seqs[2][j] as i64) * (seqs[2][u] as i64)
                + (seqs[3][j] as i64) * (seqs[3][u] as i64);
            ib += (seqs[2][j] as i64) * (seqs[3][u] as i64)
                - (seqs[3][j] as i64) * (seqs[2][u] as i64);
        }
        re2_a[k] = ra;
        im2_a[k] = ia;
        re2_b[k] = rb;
        im2_b[k] = ib;
        r2_full[k] = ra + rb;
        i2_full[k] = ia + ib;
    }


    let r2_half_lags: Vec<i64> = r2_full[1..=half].to_vec();
    let i2_half_lags: Vec<i64> = i2_full[1..half].to_vec();


    let mut e4: i64 = 0;
    let mut im4_sq: i64 = 0;
    for k in 1..ell {
        let dr = r2_full[k] + 4;
        let di = i2_full[k];
        let term = dr
            .checked_mul(dr)
            .and_then(|x| di.checked_mul(di).and_then(|y| x.checked_add(y)))
            .ok_or_else(|| "energy term overflow".to_string())?;
        e4 = e4
            .checked_add(term)
            .ok_or_else(|| "energy sum overflow".to_string())?;
        im4_sq = im4_sq
            .checked_add(di * di)
            .ok_or_else(|| "im norm overflow".to_string())?;
    }
    let energy = e4 / 4;
    let non_reversible_im_norm_sq = im4_sq / 4;


    // Exact lag-folded cyclic compression residual across all proper divisors 1 < d < ell
    let mut compression_residual_sum: i64 = 0;
    for d in 2..ell {
        if (ell / d) * d != ell {
            continue;
        }
        let m_len = ell / d;
        for s in 1..m_len {
            let mut sum_re: i64 = 0;
            let mut sum_im: i64 = 0;
            for t in 0..d {
                let lag = s + t * m_len;
                sum_re += (r2_full[lag] / 2) + 2;
                sum_im += i2_full[lag] / 2;
            }
            let norm_sq = sum_re
                .checked_mul(sum_re)
                .and_then(|x| sum_im.checked_mul(sum_im).and_then(|y| x.checked_add(y)))
                .ok_or_else(|| "compression residual overflow".to_string())?;
            compression_residual_sum = compression_residual_sum
                .checked_add(norm_sq)
                .ok_or_else(|| "compression sum overflow".to_string())?;
        }
    }


    // Wiener-Khinchin Q30 complex spectral evaluation vs naive real-only cosine PSD
    let target_q30: i128 = ((2 * ell + 2) as i128) << 30;
    let mut max_single_psd: i128 = 0;
    let mut max_complex_dev: i128 = 0;
    let mut real_only_dev: i128 = 0;


    for m in 1..ell {
        let mut psd_a_q30: i128 = (ell as i128) << 30;
        let mut psd_b_q30: i128 = (ell as i128) << 30;
        let mut real_only_tot_q30: i128 = ((2 * ell) as i128) << 30;


        for k in 1..half {
            let c_q30 = cos_turn_q30(m * k, ell);
            let s_q30 = sin_turn_q30(m * k, ell);
            psd_a_q30 += (re2_a[k] as i128) * c_q30 - (im2_a[k] as i128) * s_q30;
            psd_b_q30 += (re2_b[k] as i128) * c_q30 - (im2_b[k] as i128) * s_q30;
            real_only_tot_q30 += (r2_full[k] as i128) * c_q30;
        }


        let sign_h: i128 = if (m & 1) == 0 { 1 } else { -1 };
        psd_a_q30 += (((re2_a[half] / 2) as i128) * sign_h) << 30;
        psd_b_q30 += (((re2_b[half] / 2) as i128) * sign_h) << 30;
        real_only_tot_q30 += (((r2_full[half] / 2) as i128) * sign_h) << 30;


        if psd_a_q30 > max_single_psd {
            max_single_psd = psd_a_q30;
        }
        if psd_b_q30 > max_single_psd {
            max_single_psd = psd_b_q30;
        }


        let tot_complex_q30 = psd_a_q30 + psd_b_q30;
        let c_dev = (tot_complex_q30 - target_q30).abs();
        if c_dev > max_complex_dev {
            max_complex_dev = c_dev;
        }


        let r_dev = (real_only_tot_q30 - target_q30).abs();
        if r_dev > real_only_dev {
            real_only_dev = r_dev;
        }
    }


    Ok(ExactQlpEvaluation {
        energy,
        r2_half_lags,
        i2_half_lags,
        non_reversible_im_norm_sq,
        is_chiral_non_reversible,
        dc_norm_sq,
        nyquist_norm_sq,
        compression_residual_sum,
        max_single_psd_q30: i64::try_from(max_single_psd)
            .map_err(|_| "max_single_psd_q30 overflowed i64".to_string())?,
        max_complex_spec_dev_q30: i64::try_from(max_complex_dev)
            .map_err(|_| "max_complex_spec_dev_q30 overflowed i64".to_string())?,
        real_only_spec_dev_q30: i64::try_from(real_only_dev)
            .map_err(|_| "real_only_spec_dev_q30 overflowed i64".to_string())?,
        quaternary_pair,
    })
}


fn build_sealed_record(
    record_id: String,
    ell: usize,
    seed: u64,
    mode: SearchMode,
    replicas: usize,
    sweeps: u64,
    reheats: u32,
    t_start_q16: i64,
    t_end_q16: i64,
    final_t_q16: i64,
    moves_done: u64,
    replica_swaps_accepted: u64,
    replica_swaps_attempted: u64,
    duration_ns: u64,
    near_miss_threshold: i64,
    seqs: &[Vec<i8>; 4],
) -> Result<QlpRecord, String> {
    let eval = evaluate_candidate_exact(ell, seqs)?;
    let target_nyq = 2 * (ell as i64) + 2;
    let psd_limit_q30 = (target_nyq << 30) + SPEC_TOL_Q30;


    let status = if eval.energy == 0
        && eval.dc_norm_sq == 2
        && eval.nyquist_norm_sq == target_nyq
        && eval.compression_residual_sum == 0
        && eval.max_complex_spec_dev_q30 <= SPEC_TOL_Q30
        && eval.max_single_psd_q30 <= psd_limit_q30
    {
        "PASS_CERTIFIED"
    } else if eval.energy <= near_miss_threshold {
        "BOUNDARY_NEAR_MISS"
    } else {
        "HARD_FAILURE"
    };


    let mut rec = QlpRecord {
        schema: SCHEMA_VERSION.to_string(),
        record_id,
        ell,
        hadamard_order: 4 * ell + 4,
        seed,
        mode: mode.as_str().to_string(),
        replicas,
        sweeps,
        reheats,
        t_start_q16,
        t_end_q16,
        final_t_q16,
        moves_done,
        replica_swaps_accepted,
        replica_swaps_attempted,
        duration_ns,
        near_miss_threshold,
        status: status.to_string(),
        energy: eval.energy,
        r2_half_lags: eval.r2_half_lags,
        i2_half_lags: eval.i2_half_lags,
        non_reversible_im_norm_sq: eval.non_reversible_im_norm_sq,
        is_chiral_non_reversible: eval.is_chiral_non_reversible,
        dc_norm_sq: eval.dc_norm_sq,
        nyquist_norm_sq: eval.nyquist_norm_sq,
        compression_residual_sum: eval.compression_residual_sum,
        max_single_psd_q30: eval.max_single_psd_q30,
        max_complex_spec_dev_q30: eval.max_complex_spec_dev_q30,
        real_only_spec_dev_q30: eval.real_only_spec_dev_q30,
        binary_rows: format_binary_rows(seqs),
        quaternary_pair: eval.quaternary_pair,
        record_sha256: String::new(),
    };
    rec.record_sha256 = compute_canonical_sha256(&rec);
    Ok(rec)
}


// ============================================================================
// Deterministic Replica-Tempering & Simulated Annealing Engine
// ============================================================================


struct RunConfig {
    record_id: String,
    ell: usize,
    mode: SearchMode,
    replicas: usize,
    swap_interval: u64,
    sweeps: u64,
    reheats: u32,
    t_start_q16: i64,
    t_end_q16: i64,
    near_miss_threshold: i64,
    seed: u64,
    profile: Option<NyquistProfile>,
}


fn execute_run(cfg: &RunConfig) -> Result<QlpRecord, String> {
    let t0 = Instant::now();
    let mut rng = cfg.seed ^ 0xA076_1D64_78BD_642F;
    let half = cfg.ell / 2;
    let total_spins = 4 * cfg.ell;
    let mut dr_buf = vec![0i64; half];
    let mut di_buf = vec![0i64; half.saturating_sub(1)];


    let mut moves_done: u64 = 0;
    let mut swaps_accepted: u64 = 0;
    let mut swaps_attempted: u64 = 0;
    let mut final_t_q16 = cfg.t_end_q16;


    let (best_energy, best_seqs, eff_replicas) = match cfg.mode {
        SearchMode::ReplicaTempering => {
            let num_rep = cfg.replicas.max(2);
            let ladder = build_geometric_ladder_q16(cfg.t_start_q16, cfg.t_end_q16, num_rep);
            final_t_q16 = ladder[num_rep - 1];


            let mut states: Vec<QlpState> = (0..num_rep)
                .map(|r_idx| {
                    let sub_seed = cfg.seed.wrapping_mul(1_000_003).wrapping_add(r_idx as u64);
                    QlpState::new_random(cfg.ell, cfg.profile, sub_seed)
                })
                .collect();


            let mut best_e = states[0].energy;
            let mut best_s = states[0].seqs.clone();
            for st in &states {
                if st.energy < best_e {
                    best_e = st.energy;
                    best_s.clone_from(&st.seqs);
                }
            }


            let swap_int = cfg.swap_interval.max(1);
            let total_stages = 1 + cfg.reheats;
            'pt_outer: for stage in 0..total_stages {
                if best_e == 0 {
                    break 'pt_outer;
                }
                if stage > 0 {
                    let kicks = (cfg.ell / 8).clamp(2, 10);
                    for (r_idx, st) in states.iter_mut().enumerate() {
                        if r_idx + 1 == num_rep {
                            *st = QlpState::from_seqs(best_s.clone());
                            st.perturb_on_manifold(cfg.mode, 2, &mut rng, &mut dr_buf, &mut di_buf);
                        } else {
                            st.perturb_on_manifold(
                                cfg.mode,
                                kicks,
                                &mut rng,
                                &mut dr_buf,
                                &mut di_buf,
                            );
                        }
                    }
                }


                let stage_sweeps = if stage == 0 {
                    cfg.sweeps
                } else {
                    (cfg.sweeps / 2).max(250)
                };


                for sw in 0..stage_sweeps {
                    for r_idx in 0..num_rep {
                        let temp_q16 = ladder[r_idx];
                        let st = &mut states[r_idx];
                        for _ in 0..total_spins {
                            let r = splitmix64(&mut rng);
                            let row = (r & 3) as usize;
                            let parity = ((r >> 2) & 1) as usize;
                            let np = st.pools[row][2 * parity].len();
                            let nn = st.pools[row][2 * parity + 1].len();
                            moves_done += 1;
                            if np == 0 || nn == 0 {
                                continue;
                            }
                            let pi = ((r >> 4) % (np as u64)) as usize;
                            let ni = (splitmix64(&mut rng) % (nn as u64)) as usize;
                            if st.try_parity_kawasaki(
                                row,
                                parity,
                                pi,
                                ni,
                                temp_q16,
                                false,
                                &mut rng,
                                &mut dr_buf,
                                &mut di_buf,
                            ) && st.energy < best_e
                            {
                                best_e = st.energy;
                                best_s.clone_from(&st.seqs);
                                if best_e == 0 {
                                    break 'pt_outer;
                                }
                            }
                        }
                    }


                    // Alternating even/odd adjacent replica-exchange passes
                    if ((sw + 1) / swap_int) * swap_int == (sw + 1) {
                        let parity_offset = ((sw / swap_int) & 1) as usize;
                        let mut idx = parity_offset;
                        while idx + 1 < num_rep {
                            swaps_attempted += 1;
                            let e_hot = states[idx].energy;
                            let e_cold = states[idx + 1].energy;
                            let t_hot = ladder[idx];
                            let t_cold = ladder[idx + 1];
                            if replica_swap_accept(e_hot, e_cold, t_hot, t_cold, &mut rng) {
                                states.swap(idx, idx + 1);
                                swaps_accepted += 1;
                            }
                            idx += 2;
                        }
                    }
                }
            }
            (best_e, best_s, num_rep)
        }
        SearchMode::ParityKawasaki | SearchMode::FreeSpins => {
            let init_prof = if cfg.mode == SearchMode::ParityKawasaki {
                cfg.profile
            } else {
                None
            };
            let mut st = QlpState::new_random(cfg.ell, init_prof, cfg.seed);
            let mut best_e = st.energy;
            let mut best_s = st.seqs.clone();
            let mut best_state = st.clone();
            let t_end_q32: u128 = (cfg.t_end_q16 as u128) << 16;


            let total_stages = 1 + cfg.reheats;
            'sa_outer: for stage in 0..total_stages {
                if best_e == 0 {
                    break 'sa_outer;
                }
                let stage_sweeps = if stage == 0 {
                    cfg.sweeps
                } else {
                    (cfg.sweeps / 2).max(250)
                };
                let stage_ts = if stage == 0 {
                    cfg.t_start_q16
                } else {
                    st = best_state.clone();
                    let kicks = (cfg.ell / 8).clamp(2, 10);
                    st.perturb_on_manifold(cfg.mode, kicks, &mut rng, &mut dr_buf, &mut di_buf);
                    (cfg.t_start_q16 / 2).max(cfg.t_end_q16)
                };


                let decay_q32 = compute_decay_q32(stage_ts, cfg.t_end_q16, stage_sweeps);
                let mut temp_q32: u128 = (stage_ts as u128) << 16;


                for _ in 0..stage_sweeps {
                    let temp_q16 = ((temp_q32 >> 16).max(cfg.t_end_q16 as u128)) as i64;
                    final_t_q16 = temp_q16;


                    for _ in 0..total_spins {
                        let r = splitmix64(&mut rng);
                        let row = (r & 3) as usize;
                        moves_done += 1;


                        if cfg.mode == SearchMode::ParityKawasaki {
                            let parity = ((r >> 2) & 1) as usize;
                            let np = st.pools[row][2 * parity].len();
                            let nn = st.pools[row][2 * parity + 1].len();
                            if np == 0 || nn == 0 {
                                continue;
                            }
                            let pi = ((r >> 4) % (np as u64)) as usize;
                            let ni = (splitmix64(&mut rng) % (nn as u64)) as usize;
                            if st.try_parity_kawasaki(
                                row,
                                parity,
                                pi,
                                ni,
                                temp_q16,
                                false,
                                &mut rng,
                                &mut dr_buf,
                                &mut di_buf,
                            ) && st.energy < best_e
                            {
                                best_e = st.energy;
                                best_s.clone_from(&st.seqs);
                                best_state = st.clone();
                                if best_e == 0 {
                                    break 'sa_outer;
                                }
                            }
                        } else {
                            let idx = ((r >> 2) % (cfg.ell as u64)) as usize;
                            let de = st.delta_single(row, idx);
                            if metropolis_accept(de, temp_q16, &mut rng) {
                                st.apply_single(row, idx, de);
                                if st.energy < best_e {
                                    best_e = st.energy;
                                    best_s.clone_from(&st.seqs);
                                    best_state = st.clone();
                                    if best_e == 0 {
                                        break 'sa_outer;
                                    }
                                }
                            }
                        }
                    }
                    temp_q32 = ((temp_q32 * decay_q32) >> 32).max(t_end_q32);
                }
            }
            (best_e, best_s, 1usize)
        }
    };


    let check_eval = evaluate_candidate_exact(cfg.ell, &best_seqs)?;
    if check_eval.energy != best_energy {
        return Err(format!(
            "internal incremental energy drift on {}: tracked {} vs exact {}",
            cfg.record_id, best_energy, check_eval.energy
        ));
    }


    let duration_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    build_sealed_record(
        cfg.record_id.clone(),
        cfg.ell,
        cfg.seed,
        cfg.mode,
        eff_replicas,
        cfg.sweeps,
        cfg.reheats,
        cfg.t_start_q16,
        cfg.t_end_q16,
        final_t_q16,
        moves_done,
        swaps_accepted,
        swaps_attempted,
        duration_ns,
        cfg.near_miss_threshold,
        &best_seqs,
    )
}


fn write_artifact_jsonl(path: &str, records: &[QlpRecord]) -> Result<String, String> {
    let file = File::create(path).map_err(|e| format!("cannot create {path}: {e}"))?;
    let mut writer = BufWriter::new(file);
    let mut manifest_buf = String::with_capacity(records.len() * 65);


    for rec in records {
        let line = serde_json::to_string(&rec.to_json_value())
            .map_err(|e| format!("JSON serialization error for {}: {e}", rec.record_id))?;
        writeln!(writer, "{line}").map_err(|e| format!("write error on {path}: {e}"))?;
        manifest_buf.push_str(&rec.record_sha256);
        manifest_buf.push('\n');
    }
    writer
        .flush()
        .map_err(|e| format!("flush error on {path}: {e}"))?;
    Ok(sha256_hex(manifest_buf.as_bytes()))
}


// ============================================================================
// CLI & Calibration / Frontier Hunt Dispatch
// ============================================================================


#[derive(Parser)]
#[command(
    name = "qlp_frontier",
    version,
    about = "Zero-float integer replica-tempering solver for open Quaternary Legendre Pairs QLP(ell)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}


#[derive(Subcommand)]
enum Command {
    /// Run deterministic calibration (ell = 2,4,6,8,10 -> Hadamard 12..44) + alias traps + ell = 70 probe
    Calibrate {
        /// Output JSONL artifact path
        #[arg(long, default_value = "artifacts_qlp_cal.jsonl")]
        out: String,
    },
    /// Execute a parallel Rayon frontier hunt on even length ell (open frontier: ell = 70 -> Hadamard 284)
    Hunt {
        /// Target even length ell in 2..=120 (smallest open even QLP: 70)
        #[arg(long, default_value_t = 70)]
        ell: usize,
        /// Search dynamics mode
        #[arg(long, value_enum, default_value_t = SearchMode::ReplicaTempering)]
        mode: SearchMode,
        /// Number of parallel-tempering replicas per seed (used when --mode replica-tempering)
        #[arg(long, default_value_t = 8)]
        replicas: usize,
        /// Sweeps between adjacent replica-exchange passes
        #[arg(long, default_value_t = 8)]
        swap_interval: u64,
        /// Number of independent parallel Rayon seeds
        #[arg(long, default_value_t = 32)]
        runs: u64,
        /// Sweeps per replica/stage
        #[arg(long, default_value_t = 15_000)]
        sweeps: u64,
        /// Reheat/perturbation polish stages
        #[arg(long, default_value_t = 2)]
        reheats: u32,
        /// Starting seed
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Highest temperature (decimal -> Q16.16)
        #[arg(long, default_value = "40.0")]
        t_start: String,
        /// Lowest temperature (decimal -> Q16.16)
        #[arg(long, default_value = "0.25")]
        t_end: String,
        /// Energy ceiling for BOUNDARY_NEAR_MISS classification
        #[arg(long)]
        near_miss: Option<i64>,
        /// Output JSONL artifact path
        #[arg(long, default_value = "artifacts_qlp70.jsonl")]
        out: String,
    },
}


fn run_calibration(out_path: &str) -> Result<ExitCode, String> {
    let ts_cal = parse_q16("16.0")?;
    let te_cal = parse_q16("0.20")?;
    let ts_front = parse_q16("40.0")?;
    let te_front = parse_q16("0.25")?;


    let cal_targets: [(&str, usize, u64, u32); 5] = [
        ("cal_qlp_l2_s1", 2, 500, 0),
        ("cal_qlp_l4_s1", 4, 2_000, 1),
        ("cal_qlp_l6_s1", 6, 4_000, 1),
        ("cal_qlp_l8_s1", 8, 6_000, 1),
        ("cal_qlp_l10_s1", 10, 10_000, 2),
    ];


    let mut records: Vec<QlpRecord> = Vec::with_capacity(8);


    // 1. Deterministic calibration solves across ell = 2, 4, 6, 8, 10
    for &(id, ell, sweeps, reheats) in &cal_targets {
        let mut profiles = enumerate_nyquist_profiles(ell, 256);
        if profiles.is_empty() {
            return Err(format!("no valid Nyquist profiles found for ell={ell}"));
        }
        shuffle_profiles_deterministic(&mut profiles, ell as u64);
        let max_attempts = (profiles.len().clamp(8, 32)) as u64;


        let mut best_rec: Option<QlpRecord> = None;
        for attempt in 0..max_attempts {
            let prof = profiles[(attempt as usize) % profiles.len()];
            let cfg = RunConfig {
                record_id: id.to_string(),
                ell,
                mode: SearchMode::ReplicaTempering,
                replicas: 4,
                swap_interval: 5,
                sweeps,
                reheats,
                t_start_q16: ts_cal,
                t_end_q16: te_cal,
                near_miss_threshold: 4 * (ell as i64),
                seed: 1u64.wrapping_add(attempt),
                profile: Some(prof),
            };
            let rec = execute_run(&cfg)?;
            let solved = rec.status == "PASS_CERTIFIED";
            let replace = match &best_rec {
                None => true,
                Some(prev) => rec.energy < prev.energy,
            };
            if replace {
                best_rec = Some(rec);
            }
            if solved {
                break;
            }
        }
        if let Some(rec) = best_rec {
            records.push(rec);
        }
    }


    // 2. Deliberate Imaginary-Lag / Odd-Bin Alias Trap at ell = 4 (`BOUNDARY_NEAR_MISS`):
    //    Satisfies DC == 2, Nyquist == 10, R_2(1) == -4, R_2(2) == -4, 2-compression == 0,
    //    and real_only_spec_dev_q30 == 0, YET I_2(1) == -4 (E == 8, complex dev == 4.0 * 2^30)!
    let alias_trap_seqs: [Vec<i8>; 4] = [
        vec![1, -1, 1, -1],
        vec![1, 1, -1, -1],
        vec![1, 1, 1, -1],
        vec![1, -1, -1, 1],
    ];
    records.push(build_sealed_record(
        "trap_imag_alias_l4".to_string(),
        4,
        9_001,
        SearchMode::ParityKawasaki,
        1,
        1,
        0,
        ts_cal,
        te_cal,
        te_cal,
        1,
        0,
        0,
        0,
        32,
        &alias_trap_seqs,
    )?);


    // 3. Deliberate Off-Manifold Degenerate Trap at ell = 6 (`HARD_FAILURE`):
    //    All-constant +1 rows violating DC, Nyquist, compression, and near-miss threshold.
    let hard_fail_seqs: [Vec<i8>; 4] = [vec![1; 6], vec![1; 6], vec![1; 6], vec![1; 6]];
    records.push(build_sealed_record(
        "trap_hard_fail_l6".to_string(),
        6,
        9_002,
        SearchMode::FreeSpins,
        1,
        1,
        0,
        ts_cal,
        te_cal,
        te_cal,
        1,
        0,
        0,
        0,
        32,
        &hard_fail_seqs,
    )?);


    // 4. Open Frontier Baseline Probe at ell = 70 (Hadamard Order 284)
    let mut profs70 = enumerate_nyquist_profiles(70, 4096);
    if profs70.is_empty() {
        return Err("no valid Nyquist profiles for ell=70".to_string());
    }
    shuffle_profiles_deterministic(&mut profs70, 70);
    let probe_cfg = RunConfig {
        record_id: "probe_qlp_l70_s1".to_string(),
        ell: 70,
        mode: SearchMode::ReplicaTempering,
        replicas: 6,
        swap_interval: 8,
        sweeps: 1_500,
        reheats: 1,
        t_start_q16: ts_front,
        t_end_q16: te_front,
        near_miss_threshold: 512,
        seed: 1,
        profile: profs70.first().copied(),
    };
    records.push(execute_run(&probe_cfg)?);


    let manifest_sha = write_artifact_jsonl(out_path, &records)?;
    print_summary("CALIBRATION", out_path, &records, &manifest_sha);


    let cal_ok = records
        .iter()
        .take(5)
        .all(|r| r.status == "PASS_CERTIFIED")
        && records.get(5).is_some_and(|r| {
            r.status == "BOUNDARY_NEAR_MISS"
                && r.energy == 8
                && r.real_only_spec_dev_q30 == 0
                && r.max_complex_spec_dev_q30 > (1i64 << 30)
        })
        && records
            .get(6)
            .is_some_and(|r| r.status == "HARD_FAILURE");


    if cal_ok {
        Ok(ExitCode::SUCCESS)
    } else {
        eprintln!("FAIL: calibration gate or edge-case trap verification did not hold");
        Ok(ExitCode::from(1))
    }
}


fn print_summary(label: &str, out_path: &str, records: &[QlpRecord], manifest_sha: &str) {
    let mut pass_cnt = 0usize;
    let mut nm_cnt = 0usize;
    let mut fail_cnt = 0usize;
    let mut best_e = i64::MAX;
    let mut best_id = "";


    for r in records {
        match r.status.as_str() {
            "PASS_CERTIFIED" => pass_cnt += 1,
            "BOUNDARY_NEAR_MISS" => nm_cnt += 1,
            _ => fail_cnt += 1,
        }
        if r.energy < best_e {
            best_e = r.energy;
            best_id = &r.record_id;
        }
    }


    println!("================================================================================");
    println!("  qlp_frontier [{label}] -> {out_path}");
    println!("================================================================================");
    println!(
        "  records: {}  |  PASS_CERTIFIED: {}  |  BOUNDARY_NEAR_MISS: {}  |  HARD_FAILURE: {}",
        records.len(),
        pass_cnt,
        nm_cnt,
        fail_cnt
    );
    println!("  best energy      : {best_e} (record {best_id})");
    println!("  manifest sha256  : {manifest_sha}");
    for r in records {
        println!(
            "  {:<20} ell={:<3} H={:<3} E={:<6} im2={:<5} chiral={:<5} status={:<18} devQ30={:<12} realAliasQ30={:<12} T_end={}",
            r.record_id,
            r.ell,
            r.hadamard_order,
            r.energy,
            r.non_reversible_im_norm_sq,
            r.is_chiral_non_reversible,
            r.status,
            r.max_complex_spec_dev_q30,
            r.real_only_spec_dev_q30,
            format_q16(r.final_t_q16),
        );
    }
}


fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Command::Calibrate { out } => run_calibration(&out),
        Command::Hunt {
            ell,
            mode,
            replicas,
            swap_interval,
            runs,
            sweeps,
            reheats,
            seed,
            t_start,
            t_end,
            near_miss,
            out,
        } => {
            if !(2..=120).contains(&ell) || (ell & 1) != 0 {
                eprintln!("refused: --ell must be an even integer in 2..=120 (got {ell})");
                return ExitCode::from(2);
            }
            if runs == 0 || sweeps == 0 {
                eprintln!("refused: --runs and --sweeps must be >= 1");
                return ExitCode::from(2);
            }
            if mode == SearchMode::ReplicaTempering && !(2..=64).contains(&replicas) {
                eprintln!("refused: --replicas must be in 2..=64 for replica-tempering");
                return ExitCode::from(2);
            }
            let ts = match parse_q16(&t_start) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("refused: --t-start: {e}");
                    return ExitCode::from(2);
                }
            };
            let te = match parse_q16(&t_end) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("refused: --t-end: {e}");
                    return ExitCode::from(2);
                }
            };
            if te > ts {
                eprintln!("refused: --t-end must be <= --t-start");
                return ExitCode::from(2);
            }


            let profiles = if mode != SearchMode::FreeSpins {
                let mut p = enumerate_nyquist_profiles(ell, 8192);
                if p.is_empty() {
                    eprintln!("refused: no feasible Nyquist profiles exist for ell={ell}");
                    return ExitCode::from(2);
                }
                shuffle_profiles_deterministic(&mut p, ell as u64);
                p
            } else {
                Vec::new()
            };


            let nm_thresh = near_miss.unwrap_or(6 * (ell as i64));
            let cfgs: Vec<RunConfig> = (0..runs)
                .map(|idx| {
                    let s = seed.wrapping_add(idx);
                    let prof = if mode != SearchMode::FreeSpins {
                        Some(profiles[(idx as usize) % profiles.len()])
                    } else {
                        None
                    };
                    RunConfig {
                        record_id: format!("qlp_l{ell}_s{s}"),
                        ell,
                        mode,
                        replicas,
                        swap_interval,
                        sweeps,
                        reheats,
                        t_start_q16: ts,
                        t_end_q16: te,
                        near_miss_threshold: nm_thresh,
                        seed: s,
                        profile: prof,
                    }
                })
                .collect();


            let t0 = Instant::now();
            let results: Result<Vec<QlpRecord>, String> =
                cfgs.par_iter().map(execute_run).collect();
            let wall_ms = t0.elapsed().as_millis();


            match results {
                Ok(records) => match write_artifact_jsonl(&out, &records) {
                    Ok(sha) => {
                        let tot_moves: u128 = records.iter().map(|r| r.moves_done as u128).sum();
                        let tot_ns: u128 = records.iter().map(|r| r.duration_ns as u128).sum();
                        let tot_sw_ok: u64 =
                            records.iter().map(|r| r.replica_swaps_accepted).sum();
                        let tot_sw_try: u64 =
                            records.iter().map(|r| r.replica_swaps_attempted).sum();
                        print_summary(
                            &format!("QLP ell={ell} H={} ({wall_ms} ms)", 4 * ell + 4),
                            &out,
                            &records,
                            &sha,
                        );
                        println!(
                            "  throughput       : {} moves/sec/thread  |  PT swaps: {tot_sw_ok}/{tot_sw_try}",
                            (tot_moves * 1_000_000_000) / tot_ns.max(1)
                        );
                        Ok(ExitCode::SUCCESS)
                    }
                    Err(e) => Err(e),
                },
                Err(e) => Err(e),
            }
        }
    };


    match res {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn fips_sha256_matches_standard_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }


    #[test]
    fn exp_table_and_trig_cardinals_exact() {
        assert_eq!(EXP_TABLE[0], u32::MAX);
        assert_eq!(EXP_TABLE[4095], 485);
        for i in 0..(EXP_TABLE_SIZE - 1) {
            assert!(EXP_TABLE[i] >= EXP_TABLE[i + 1]);
        }
        assert_eq!(cos_turn_q30(0, 4), 1i128 << 30);
        assert_eq!(cos_turn_q30(1, 4), 0);
        assert_eq!(cos_turn_q30(2, 4), -(1i128 << 30));
        assert_eq!(sin_turn_q30(0, 4), 0);
        assert_eq!(sin_turn_q30(1, 4), 1i128 << 30);
        assert_eq!(sin_turn_q30(2, 4), 0);
        assert_eq!(sin_turn_q30(3, 4), -(1i128 << 30));
    }


    #[test]
    fn nyquist_profiles_prune_legendre_three_square_obstruction_at_70() {
        let profs70 = enumerate_nyquist_profiles(70, 10_000);
        assert!(!profs70.is_empty());
        // At ell = 70 (h = 35), ell + 1 = 71 == 7 (mod 8), so u_r == 0 (pos_e == 18, pos_o == 18)
        // is number-theoretically impossible by Legendre's three-square theorem.
        for prof in &profs70 {
            let (re_pos, ro_pos) = prof.pos_eo[2];
            assert_eq!(re_pos + ro_pos, 36);
            assert_ne!(re_pos, 18, "u_r == 0 must be impossible at ell = 70");
        }
    }


    #[test]
    fn incremental_single_and_parity_kawasaki_match_exact_evaluation() {
        let profs = enumerate_nyquist_profiles(14, 16);
        assert!(!profs.is_empty());
        let mut st = QlpState::new_random(14, Some(profs[0]), 2026);
        let mut dr_buf = vec![0i64; 7];
        let mut di_buf = vec![0i64; 6];
        let mut rng = 77_777u64;


        for _ in 0..250 {
            let r = splitmix64(&mut rng);
            let row = (r & 3) as usize;
            let parity = ((r >> 2) & 1) as usize;
            let np = st.pools[row][2 * parity].len();
            let nn = st.pools[row][2 * parity + 1].len();
            if np == 0 || nn == 0 {
                continue;
            }
            let pi = ((r >> 4) % (np as u64)) as usize;
            let ni = (splitmix64(&mut rng) % (nn as u64)) as usize;
            let _ = st.try_parity_kawasaki(
                row,
                parity,
                pi,
                ni,
                20 << 16,
                true,
                &mut rng,
                &mut dr_buf,
                &mut di_buf,
            );


            let eval = match evaluate_candidate_exact(14, &st.seqs) {
                Ok(ev) => ev,
                Err(e) => panic!("eval failed: {e}"),
            };
            assert_eq!(st.energy, eval.energy);
            assert_eq!(st.r2, eval.r2_half_lags);
            assert_eq!(st.i2, eval.i2_half_lags);
            assert_eq!(eval.dc_norm_sq, 2);
            assert_eq!(eval.nyquist_norm_sq, 30);
        }


        // Also check unconstrained single-spin incremental parity
        let mut free_st = QlpState::new_random(10, None, 99);
        for _ in 0..200 {
            let row = (splitmix64(&mut rng) & 3) as usize;
            let idx = (splitmix64(&mut rng) % 10) as usize;
            let de = free_st.delta_single(row, idx);
            free_st.apply_single(row, idx, de);
            let eval = match evaluate_candidate_exact(10, &free_st.seqs) {
                Ok(ev) => ev,
                Err(e) => panic!("free eval failed: {e}"),
            };
            assert_eq!(free_st.energy, eval.energy);
            assert_eq!(free_st.r2, eval.r2_half_lags);
            assert_eq!(free_st.i2, eval.i2_half_lags);
        }
    }


    #[test]
    fn alias_trap_exposes_imaginary_lag_blind_spot_and_solver_certifies_l4_l6() {
        let trap: [Vec<i8>; 4] = [
            vec![1, -1, 1, -1],
            vec![1, 1, -1, -1],
            vec![1, 1, 1, -1],
            vec![1, -1, -1, 1],
        ];
        let ev = match evaluate_candidate_exact(4, &trap) {
            Ok(v) => v,
            Err(e) => panic!("{e}"),
        };
        assert_eq!(ev.dc_norm_sq, 2);
        assert_eq!(ev.nyquist_norm_sq, 10);
        assert_eq!(ev.r2_half_lags, vec![-4, -4]);
        assert_eq!(ev.compression_residual_sum, 0);
        assert_eq!(ev.real_only_spec_dev_q30, 0);
        assert_eq!(ev.energy, 8);
        assert!(ev.max_complex_spec_dev_q30 >= (4i64 << 30) - 16);


        let ts = match parse_q16("14.0") {
            Ok(v) => v,
            Err(e) => panic!("{e}"),
        };
        let te = match parse_q16("0.20") {
            Ok(v) => v,
            Err(e) => panic!("{e}"),
        };
        for ell in [4usize, 6usize] {
            let mut profs = enumerate_nyquist_profiles(ell, 64);
            shuffle_profiles_deterministic(&mut profs, ell as u64);
            let mut solved = false;
            for attempt in 0..16u64 {
                let cfg = RunConfig {
                    record_id: format!("unit_l{ell}"),
                    ell,
                    mode: SearchMode::ReplicaTempering,
                    replicas: 4,
                    swap_interval: 5,
                    sweeps: 3_000,
                    reheats: 1,
                    t_start_q16: ts,
                    t_end_q16: te,
                    near_miss_threshold: 24,
                    seed: 1 + attempt,
                    profile: Some(profs[(attempt as usize) % profs.len()]),
                };
                let rec = match execute_run(&cfg) {
                    Ok(r) => r,
                    Err(e) => panic!("{e}"),
                };
                if rec.status == "PASS_CERTIFIED" {
                    assert_eq!(rec.energy, 0);
                    solved = true;
                    break;
                }
            }
            assert!(solved, "failed to solve QLP ell={ell}");
        }
    }
}