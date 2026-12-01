//! `schur6_frontier`: Zero-float L1-bitmask solver & exact verifier for Schur numbers
//! S(k) [open frontier: S(6) >= 539, 540+] and Weak Schur numbers WS(k).
//!
//! Each color class on {1..=N} (N <= 600) sits in `[u64; 10]` (80 bytes) plus a
//! reversed `[u64; 10]` mask, evaluating exact monochromatic Schur triples through `x`
//! in O(10) bitwise AND + popcnt instructions with zero floating-point operations.

#![forbid(unsafe_code)]
#![deny(clippy::float_arithmetic)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use rayon::prelude::*;
use serde_json::json;

const WORDS: usize = 10;
const CAP: usize = WORDS * 64; // 640 bits (supports N <= 600)
const MAX_COLORS: usize = 8;
const EXP_TABLE_SIZE: usize = 4096;
const EXP_TABLE_SCALE_SHIFT: u32 = 8;

const SHA256_H0: [u32; 8] = [
    0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
    0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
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
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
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
        parts[0].parse().map_err(|_| format!("bad int in {text:?}"))?
    };
    let frac_q16: u64 = if parts.len() == 2 && !parts[1].is_empty() {
        let cut = parts[1].len().min(9);
        let num: u64 = parts[1][..cut].parse().map_err(|_| format!("bad frac in {text:?}"))?;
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

// ============================================================================
// L1-Resident Bitset & Exact Schur Triple Engine
// ============================================================================

#[inline]
fn has_bit(mask: &[u64; WORDS], idx: usize) -> bool {
    ((mask[idx >> 6] >> (idx & 63)) & 1) == 1
}

#[inline]
fn set_bit(mask: &mut [u64; WORDS], idx: usize) {
    mask[idx >> 6] |= 1u64 << (idx & 63);
}

#[inline]
fn clear_bit(mask: &mut [u64; WORDS], idx: usize) {
    mask[idx >> 6] &= !(1u64 << (idx & 63));
}

/// Computes `popcnt(a & (b >> shift))` across fixed 10-word bitsets in registers.
#[inline]
fn and_shr_popcnt(a: &[u64; WORDS], b: &[u64; WORDS], shift: usize) -> i64 {
    let w_shift = shift >> 6;
    let b_shift = shift & 63;
    let mut tot: u32 = 0;
    if b_shift == 0 {
        for i in 0..(WORDS - w_shift) {
            tot += (a[i] & b[i + w_shift]).count_ones();
        }
    } else {
        let inv = 64 - b_shift;
        for i in 0..(WORDS - w_shift) {
            let lo = b[i + w_shift] >> b_shift;
            let hi = if i + w_shift + 1 < WORDS {
                b[i + w_shift + 1] << inv
            } else {
                0
            };
            tot += (a[i] & (lo | hi)).count_ones();
        }
    }
    tot as i64
}

#[derive(Clone)]
struct SchurState {
    n: usize,
    weak: bool,
    color_of: Vec<u8>,
    bits: [[u64; WORDS]; MAX_COLORS],
    rev: [[u64; WORDS]; MAX_COLORS],
    energy: i64,
}

impl SchurState {
    fn from_colors(n: usize, k_colors: usize, weak: bool, color_of: Vec<u8>) -> Self {
        assert!((2..=MAX_COLORS).contains(&k_colors), "k_colors out of range");
        assert!(color_of.len() > n, "coloring must contain indices 0..=n");
        let mut bits = [[0u64; WORDS]; MAX_COLORS];
        let mut rev = [[0u64; WORDS]; MAX_COLORS];
        for x in 1..=n {
            let c = color_of[x] as usize;
            assert!(c < k_colors, "color out of range at {x}");
            set_bit(&mut bits[c], x);
            set_bit(&mut rev[c], CAP - x);
        }
        let energy = verify_schur_exact(n, k_colors, weak, &color_of);
        Self {
            n,
            weak,
            color_of,
            bits,
            rev,
            energy,
        }
    }

    /// Counts monochromatic Schur triples involving `x` assuming `x` is NOT set in `bits[c]`/`rev[c]`.
    #[inline]
    fn triples_with_x_cleared(&self, c: usize, x: usize) -> i64 {
        let s_mask = &self.bits[c];
        let r_mask = &self.rev[c];
        // 1. Pairs (y, x+y) in S with y >= 1 and x+y <= n
        let mut forward = and_shr_popcnt(s_mask, s_mask, x);
        if !self.weak && 2 * x <= self.n && has_bit(s_mask, 2 * x) {
            forward += 1;
        }
        // 2. Unordered pairs {a, b} in S summing to x
        let m_pairs = and_shr_popcnt(s_mask, r_mask, CAP - x);
        let sum_to_x = if self.weak {
            m_pairs >> 1
        } else {
            (m_pairs + 1) >> 1
        };
        forward + sum_to_x
    }

    #[inline]
    fn move_element(&mut self, x: usize, new_c: usize) {
        let old_c = self.color_of[x] as usize;
        if old_c == new_c {
            return;
        }
        clear_bit(&mut self.bits[old_c], x);
        clear_bit(&mut self.rev[old_c], CAP - x);
        let lost = self.triples_with_x_cleared(old_c, x);
        let gained = self.triples_with_x_cleared(new_c, x);
        set_bit(&mut self.bits[new_c], x);
        set_bit(&mut self.rev[new_c], CAP - x);
        self.color_of[x] = new_c as u8;
        self.energy += gained - lost;
    }

    #[inline]
    fn delta_single(&mut self, x: usize, new_c: usize) -> i64 {
        let old_c = self.color_of[x] as usize;
        if old_c == new_c {
            return 0;
        }
        clear_bit(&mut self.bits[old_c], x);
        clear_bit(&mut self.rev[old_c], CAP - x);
        let lost = self.triples_with_x_cleared(old_c, x);
        let gained = self.triples_with_x_cleared(new_c, x);
        set_bit(&mut self.bits[old_c], x);
        set_bit(&mut self.rev[old_c], CAP - x);
        gained - lost
    }
}

/// Independent exact O(N^2) brute-force Schur verifier (zero bitmasks).
fn verify_schur_exact(n: usize, k_colors: usize, weak: bool, color_of: &[u8]) -> i64 {
    let mut violations: i64 = 0;
    for x in 1..=n {
        let cx = color_of[x];
        assert!((cx as usize) < k_colors, "color out of range at {x}");
        let start_y = if weak { x + 1 } else { x };
        for y in start_y..=n {
            if x + y > n {
                break;
            }
            if color_of[y] == cx && color_of[x + y] == cx {
                violations += 1;
            }
        }
    }
    violations
}

// ============================================================================
// Symmetry Orbit Builders (Free, Palindromic, Multiplicative Z_p^* Cosets)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum SymmetryMode {
    Free,
    Palindromic,
    OrbitModP,
}

impl SymmetryMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Free => "free",
            Self::Palindromic => "palindromic",
            Self::OrbitModP => "orbit_mod_p",
        }
    }
}

fn is_prime(p: usize) -> bool {
    if p < 2 {
        return false;
    }
    if p == 2 || p == 3 {
        return true;
    }
    if p.is_multiple_of(2) {
        return false;
    }
    let mut d = 3usize;
    while d * d <= p {
        if p.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

fn mod_pow(mut base: usize, mut exp: usize, m: usize) -> usize {
    let mut res = 1usize;
    base %= m;
    while exp > 0 {
        if (exp & 1) == 1 {
            res = (res * base) % m;
        }
        base = (base * base) % m;
        exp >>= 1;
    }
    res
}

fn primitive_root_prime(p: usize) -> usize {
    let phi = p - 1;
    let mut factors = Vec::new();
    let mut rem = phi;
    let mut f = 2usize;
    while f * f <= rem {
        if rem.is_multiple_of(f) {
            factors.push(f);
            while rem.is_multiple_of(f) {
                rem /= f;
            }
        }
        f += 1;
    }
    if rem > 1 {
        factors.push(rem);
    }
    for g in 2..p {
        if factors.iter().all(|&q| mod_pow(g, phi / q, p) != 1) {
            return g;
        }
    }
    2
}

fn build_orbits(n: usize, sym: SymmetryMode, orbit_size: usize) -> Result<Vec<Vec<usize>>, String> {
    match sym {
        SymmetryMode::Free => Ok((1..=n).map(|x| vec![x]).collect()),
        SymmetryMode::Palindromic => {
            let mut orbs = Vec::new();
            let mut l = 1usize;
            let mut r = n;
            while l <= r {
                if l == r {
                    orbs.push(vec![l]);
                } else {
                    orbs.push(vec![l, r]);
                }
                l += 1;
                r -= 1;
            }
            Ok(orbs)
        }
        SymmetryMode::OrbitModP => {
            let p = n + 1;
            if !is_prime(p) {
                return Err(format!(
                    "orbit-mod-p requires N+1 to be prime (got N={n}, N+1={p}; try N=540 or N=546)"
                ));
            }
            let sz = orbit_size.max(2);
            if !(p - 1).is_multiple_of(sz) {
                return Err(format!("orbit_size={sz} must divide p-1={}", p - 1));
            }
            let g = primitive_root_prime(p);
            let mult = mod_pow(g, (p - 1) / sz, p);
            let mut visited = vec![false; p];
            let mut orbs = Vec::new();
            for x in 1..=n {
                if visited[x] {
                    continue;
                }
                let mut orb = Vec::with_capacity(sz);
                let mut cur = x;
                while !visited[cur] {
                    visited[cur] = true;
                    orb.push(cur);
                    cur = (cur * mult) % p;
                }
                orb.sort_unstable();
                orbs.push(orb);
            }
            Ok(orbs)
        }
    }
}

struct SchurRunSummary {
    seed: u64,
    best_energy: i64,
    best_colors: Vec<u8>,
    moves_done: u64,
    duration_ns: u64,
}

fn run_schur_once(
    n: usize,
    k_colors: usize,
    weak: bool,
    orbits: &[Vec<usize>],
    polish_free_sweeps: u64,
    sweeps: u64,
    reheats: u32,
    t_start_q16: i64,
    t_end_q16: i64,
    seed: u64,
) -> SchurRunSummary {
    let t0 = Instant::now();
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut init_colors = vec![0u8; n + 1];
    for orb in orbits {
        let c = (splitmix64(&mut rng) % (k_colors as u64)) as u8;
        for &x in orb {
            init_colors[x] = c;
        }
    }

    let mut st = SchurState::from_colors(n, k_colors, weak, init_colors);
    let mut best_energy = st.energy;
    let mut best_colors = st.color_of.clone();
    let num_orbs = orbits.len();
    let is_singletons = orbits.iter().all(|o| o.len() == 1);
    let t_end_q32 = (t_end_q16 as u128) << 16;
    let mut moves_done: u64 = 0;

    'stages: for stage in 0..=reheats {
        if best_energy == 0 {
            break 'stages;
        }
        let stage_sweeps = if stage == 0 {
            sweeps
        } else {
            st = SchurState::from_colors(n, k_colors, weak, best_colors.clone());
            // Perturb a few orbits
            for _ in 0..3 {
                let oi = (splitmix64(&mut rng) % (num_orbs as u64)) as usize;
                let nc = (splitmix64(&mut rng) % (k_colors as u64)) as usize;
                for &x in &orbits[oi] {
                    st.move_element(x, nc);
                }
            }
            (sweeps / 2).max(1_000)
        };
        let stage_ts = if stage == 0 {
            t_start_q16
        } else {
            (t_start_q16 / 2).max(t_end_q16)
        };
        let decay_q32 = compute_decay_q32(stage_ts, t_end_q16, stage_sweeps);
        let mut temp_q32 = (stage_ts as u128) << 16;

        for _ in 0..stage_sweeps {
            let temp_q16 = ((temp_q32 >> 16).max(t_end_q16 as u128)) as i64;
            for _ in 0..num_orbs {
                let r = splitmix64(&mut rng);
                let oi = (r % (num_orbs as u64)) as usize;
                let old_c = st.color_of[orbits[oi][0]] as usize;
                let step = 1 + ((r >> 16) % ((k_colors - 1) as u64)) as usize;
                let new_c = (old_c + step) % k_colors;
                moves_done += 1;

                if is_singletons {
                    let x = orbits[oi][0];
                    let de = st.delta_single(x, new_c);
                    if metropolis_accept(de, temp_q16, &mut rng) {
                        st.move_element(x, new_c);
                        if st.energy < best_energy {
                            best_energy = st.energy;
                            best_colors.clone_from(&st.color_of);
                            if best_energy == 0 {
                                break 'stages;
                            }
                        }
                    }
                } else {
                    let e_before = st.energy;
                    for &x in &orbits[oi] {
                        st.move_element(x, new_c);
                    }
                    let de = st.energy - e_before;
                    if metropolis_accept(de, temp_q16, &mut rng) {
                        if st.energy < best_energy {
                            best_energy = st.energy;
                            best_colors.clone_from(&st.color_of);
                            if best_energy == 0 {
                                break 'stages;
                            }
                        }
                    } else {
                        for &x in &orbits[oi] {
                            st.move_element(x, old_c);
                        }
                    }
                }
            }
            temp_q32 = ((temp_q32 * decay_q32) >> 32).max(t_end_q32);
        }
    }

    // Optional Stage-2 unconstrained symmetry-breaking polish from best orbit state
    if best_energy > 0 && !is_singletons && polish_free_sweeps > 0 {
        let mut pst = SchurState::from_colors(n, k_colors, weak, best_colors.clone());
        let p_ts = (t_start_q16 / 4).max(t_end_q16);
        let decay_q32 = compute_decay_q32(p_ts, t_end_q16, polish_free_sweeps);
        let mut temp_q32 = (p_ts as u128) << 16;
        'pol: for _ in 0..polish_free_sweeps {
            let temp_q16 = ((temp_q32 >> 16).max(t_end_q16 as u128)) as i64;
            for _ in 0..n {
                let r = splitmix64(&mut rng);
                let x = 1 + (r % (n as u64)) as usize;
                let old_c = pst.color_of[x] as usize;
                let new_c = (old_c + 1 + ((r >> 16) % ((k_colors - 1) as u64)) as usize) % k_colors;
                moves_done += 1;
                let de = pst.delta_single(x, new_c);
                if metropolis_accept(de, temp_q16, &mut rng) {
                    pst.move_element(x, new_c);
                    if pst.energy < best_energy {
                        best_energy = pst.energy;
                        best_colors.clone_from(&pst.color_of);
                        if best_energy == 0 {
                            break 'pol;
                        }
                    }
                }
            }
            temp_q32 = ((temp_q32 * decay_q32) >> 32).max(t_end_q32);
        }
    }

    let exact_e = verify_schur_exact(n, k_colors, weak, &best_colors);
    assert_eq!(exact_e, best_energy, "Schur exact verification mismatch");

    SchurRunSummary {
        seed,
        best_energy,
        best_colors,
        moves_done,
        duration_ns: u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
    }
}

#[derive(Parser)]
#[command(
    name = "schur6_frontier",
    version,
    about = "Zero-float L1-bitmask solver & verifier for Schur S(k) [S(6) >= 539+] and Weak Schur WS(k)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Calibrate on known exact S(3)=13 and S(4)=44, plus an S(6) N=540 orbit probe
    Calibrate {
        #[arg(long, default_value = "artifacts_schur_cal.jsonl")]
        out: String,
    },
    /// Hunt k-color sum-free partitions of {1..=n} (S(6) open target: --colors 6 --n 539 or 540)
    Hunt {
        #[arg(long, default_value_t = 540)]
        n: usize,
        #[arg(long, default_value_t = 6)]
        colors: usize,
        #[arg(long)]
        weak: bool,
        #[arg(long, value_enum, default_value_t = SymmetryMode::OrbitModP)]
        symmetry: SymmetryMode,
        /// Subgroup orbit size dividing N (when N+1 is prime, e.g. 6, 9, 10, 12, 18 for N=540)
        #[arg(long, default_value_t = 6)]
        orbit_size: usize,
        /// Unconstrained symmetry-breaking polish sweeps after orbit cooling
        #[arg(long, default_value_t = 15_000)]
        polish_free_sweeps: u64,
        #[arg(long, default_value_t = 64)]
        runs: u64,
        #[arg(long, default_value_t = 60_000)]
        sweeps: u64,
        #[arg(long, default_value_t = 3)]
        reheats: u32,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value = "6.0")]
        t_start: String,
        #[arg(long, default_value = "0.12")]
        t_end: String,
        #[arg(long, default_value = "artifacts_schur6.jsonl")]
        out: String,
        #[arg(long)]
        witness_out: Option<String>,
    },
    /// Verify an exported 1-indexed color string witness file (.txt)
    Verify {
        witness: String,
        #[arg(long)]
        weak: bool,
    },
}

fn format_coloring(n: usize, color_of: &[u8]) -> String {
    (1..=n)
        .map(|x| char::from(b'1' + color_of[x]))
        .collect::<String>()
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Calibrate { out } => {
            let ts = match parse_q16("5.0") {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(2);
                }
            };
            let te = match parse_q16("0.10") {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(2);
                }
            };
            let orbs13 = match build_orbits(13, SymmetryMode::Free, 1) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(1);
                }
            };
            let orbs44 = match build_orbits(44, SymmetryMode::Palindromic, 2) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(1);
                }
            };
            let orbs540 = match build_orbits(540, SymmetryMode::OrbitModP, 9) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(1);
                }
            };

            let r13 = (1..=8u64)
                .map(|s| run_schur_once(13, 3, false, &orbs13, 0, 4_000, 1, ts, te, s))
                .min_by_key(|r| r.best_energy);
            let r44 = (1..=16u64)
                .map(|s| run_schur_once(44, 4, false, &orbs44, 2_000, 15_000, 2, ts, te, s))
                .min_by_key(|r| r.best_energy);
            let r540 = run_schur_once(540, 6, false, &orbs540, 2_000, 5_000, 1, ts, te, 1);

            let (Some(b13), Some(b44)) = (r13, r44) else {
                return ExitCode::FAILURE;
            };
            let file = match File::create(&out) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("cannot create {out}: {e}");
                    return ExitCode::from(1);
                }
            };
            let mut w = BufWriter::new(file);
            for (id, n, k, sym, r) in [
                ("cal_s3_n13", 13usize, 3usize, "free", &b13),
                ("cal_s4_n44", 44usize, 4usize, "palindromic", &b44),
                ("probe_s6_n540", 540usize, 6usize, "orbit_mod_p", &r540),
            ] {
                let col_str = format_coloring(n, &r.best_colors);
                let sha = sha256_hex(format!("{id}|{n}|{k}|{sym}|{}|{col_str}", r.best_energy).as_bytes());
                let rec = json!({
                    "schema": "schur6_frontier.v1",
                    "record_id": id,
                    "n": n,
                    "colors": k,
                    "weak": false,
                    "symmetry": sym,
                    "seed": r.seed,
                    "violations": r.best_energy,
                    "status": if r.best_energy == 0 { "PASS_CERTIFIED" } else { "BOUNDARY_NEAR_MISS" },
                    "coloring": col_str,
                    "record_sha256": sha,
                });
                if writeln!(w, "{rec}").is_err() {
                    return ExitCode::FAILURE;
                }
                println!("  {id:<16} N={n:<4} k={k} violations={:<4} seed={}", r.best_energy, r.seed);
            }
            if b13.best_energy == 0 && b44.best_energy == 0 {
                println!("CALIBRATION PASS: S(3)=13 and S(4)=44 solved to 0 violations -> {out}");
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Command::Hunt {
            n,
            colors,
            weak,
            symmetry,
            orbit_size,
            polish_free_sweeps,
            runs,
            sweeps,
            reheats,
            seed,
            t_start,
            t_end,
            out,
            witness_out,
        } => {
            if !(3..=600).contains(&n) || !(2..=MAX_COLORS).contains(&colors) || runs == 0 {
                eprintln!("refused: need n in 3..=600, colors in 2..={MAX_COLORS}, runs >= 1");
                return ExitCode::from(2);
            }
            let ts = match parse_q16(&t_start) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("refused: {e}");
                    return ExitCode::from(2);
                }
            };
            let te = match parse_q16(&t_end) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("refused: {e}");
                    return ExitCode::from(2);
                }
            };
            let orbits = match build_orbits(n, symmetry, orbit_size) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("refused: {e}");
                    return ExitCode::from(2);
                }
            };

            let seeds: Vec<u64> = (0..runs).map(|idx| seed.wrapping_add(idx)).collect();
            let t0 = Instant::now();
            let results: Vec<SchurRunSummary> = seeds
                .par_iter()
                .map(|&s| {
                    run_schur_once(
                        n,
                        colors,
                        weak,
                        &orbits,
                        polish_free_sweeps,
                        sweeps,
                        reheats,
                        ts,
                        te,
                        s,
                    )
                })
                .collect();
            let wall_ms = t0.elapsed().as_millis();

            let Some(best) = results.iter().min_by_key(|r| r.best_energy) else {
                return ExitCode::FAILURE;
            };
            let file = match File::create(&out) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("cannot create {out}: {e}");
                    return ExitCode::from(1);
                }
            };
            let mut w = BufWriter::new(file);
            for r in &results {
                let id = format!("schur_k{colors}_n{n}_s{}", r.seed);
                let col_str = format_coloring(n, &r.best_colors);
                let sha = sha256_hex(
                    format!("{id}|{n}|{colors}|{}|{}|{col_str}", symmetry.as_str(), r.best_energy)
                        .as_bytes(),
                );
                let line = json!({
                    "schema": "schur6_frontier.v1",
                    "record_id": id,
                    "n": n,
                    "colors": colors,
                    "weak": weak,
                    "symmetry": symmetry.as_str(),
                    "orbits": orbits.len(),
                    "seed": r.seed,
                    "violations": r.best_energy,
                    "moves_done": r.moves_done,
                    "duration_ns": r.duration_ns,
                    "status": if r.best_energy == 0 { "PASS_CERTIFIED" } else { "BOUNDARY_NEAR_MISS" },
                    "coloring": col_str,
                    "record_sha256": sha,
                });
                if writeln!(w, "{line}").is_err() {
                    return ExitCode::FAILURE;
                }
            }

            let tot_moves: u128 = results.iter().map(|r| r.moves_done as u128).sum();
            let tot_ns: u128 = results.iter().map(|r| r.duration_ns as u128).sum();
            println!(
                "schur6_frontier N={n} k={colors} weak={weak} sym={} ({} orbits): {runs} runs, wall {wall_ms} ms",
                symmetry.as_str(),
                orbits.len()
            );
            println!(
                "  best violations  : {} (seed {}, exact O(N^2) verified)",
                best.best_energy, best.seed
            );
            println!(
                "  moves/sec/thread : {}",
                (tot_moves * 1_000_000_000) / tot_ns.max(1)
            );

            if best.best_energy == 0 {
                let wpath = witness_out.unwrap_or_else(|| format!("witness_schur_k{colors}_n{n}.txt"));
                let col_str = format_coloring(n, &best.best_colors);
                let digest = sha256_hex(col_str.as_bytes());
                if let Err(e) = fs::write(&wpath, format!("{col_str}\n")) {
                    eprintln!("failed writing witness {wpath}: {e}");
                    return ExitCode::FAILURE;
                }
                println!("  CERTIFIED S({colors}) >= {n} WITNESS SAVED: {wpath} (SHA-256: {digest})");
            }
            ExitCode::SUCCESS
        }
        Command::Verify { witness, weak } => {
            let raw = match fs::read_to_string(&witness) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("cannot read {witness}: {e}");
                    return ExitCode::from(2);
                }
            };
            let compact: String = raw
                .lines()
                .filter(|l| !l.trim_start().starts_with('#'))
                .flat_map(|l| l.chars())
                .filter(|c| !c.is_whitespace())
                .collect();
            if compact.is_empty() {
                eprintln!("empty witness");
                return ExitCode::from(1);
            }
            let n = compact.len();
            let mut color_of = vec![0u8; n + 1];
            let mut max_c = 0usize;
            for (idx, ch) in compact.chars().enumerate() {
                if !('1'..='8').contains(&ch) {
                    eprintln!("illegal color symbol {ch:?} at 1-indexed pos {}", idx + 1);
                    return ExitCode::from(1);
                }
                let c = (ch as u8 - b'1') as usize;
                color_of[idx + 1] = c as u8;
                if c + 1 > max_c {
                    max_c = c + 1;
                }
            }
            let viol = verify_schur_exact(n, max_c, weak, &color_of);
            let sha = sha256_hex(raw.as_bytes());
            println!(
                "FILE: {witness} | SHA-256: {sha} | N={n} | colors={max_c} | weak={weak} | violations={viol}"
            );
            if viol == 0 {
                println!("RESULT: VALID SUM-FREE PARTITION");
                ExitCode::SUCCESS
            } else {
                println!("RESULT: INVALID ({viol} monochromatic Schur triples)");
                ExitCode::from(1)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitwise_schur_delta_matches_exact_o_n2_for_standard_and_weak() {
        for weak in [false, true] {
            let mut rng = 2026u64 + u64::from(weak);
            let n = 95usize;
            let k = 5usize;
            let mut init = vec![0u8; n + 1];
            for slot in init.iter_mut().take(n + 1).skip(1) {
                *slot = (splitmix64(&mut rng) % (k as u64)) as u8;
            }
            let mut st = SchurState::from_colors(n, k, weak, init);
            for _ in 0..400 {
                let x = 1 + (splitmix64(&mut rng) % (n as u64)) as usize;
                let nc = (splitmix64(&mut rng) % (k as u64)) as usize;
                let de = st.delta_single(x, nc);
                let prev_e = st.energy;
                st.move_element(x, nc);
                assert_eq!(st.energy, prev_e + de);
                assert_eq!(st.energy, verify_schur_exact(n, k, weak, &st.color_of));
            }
        }
    }

    #[test]
    fn solver_cracks_exact_s3_13_and_orbit_builder_handles_p541() {
        let orbs540 = match build_orbits(540, SymmetryMode::OrbitModP, 10) {
            Ok(o) => o,
            Err(e) => panic!("{e}"),
        };
        assert_eq!(orbs540.len(), 54);
        let orbs13 = match build_orbits(13, SymmetryMode::Free, 1) {
            Ok(o) => o,
            Err(e) => panic!("{e}"),
        };
        let ts = parse_q16("4.5").unwrap_or(4 << 16);
        let te = parse_q16("0.10").unwrap_or(1 << 12);
        let solved = (1..=8u64)
            .any(|s| run_schur_once(13, 3, false, &orbs13, 0, 3_000, 1, ts, te, s).best_energy == 0);
        assert!(solved, "failed to solve exact S(3)=13");
    }
}