//! `verify_qlp_frontier`: Independent zero-float Rust auditor for JSONL artifacts
//! emitted by `qlp_frontier`.
//!
//! Alternate Independent Formulations (zero shared solver shortcuts):
//! - Direct O(ell^2) Gaussian-integer `(i128, i128)` complex conjugation autocorrelation
//!   directly on A, B in {1, -1, i, -i}^ell across ALL lags k = 1..ell-1 (explicitly
//!   verifying Hermitian symmetry PAF(ell - k) == conj(PAF(k)) rather than assuming it).
//! - Zero-pi arbitrary-denominator dyadic half-angle `isqrt_u128` Q60->Q30 cosine/sine
//!   synthesis derived strictly from cos(pi/2) = 0, sin(pi/2) = 1 via 52 integer
//!   square-root halvings and Q60 Givens rotations (works for ANY ell, including ell = 70,
//!   with zero pi literals and zero Taylor polynomials).
//! - Direct complex DFT evaluation (|A_hat(m)|^2 + |B_hat(m)|^2 via Re^2 + Im^2) +
//!   discrete Parseval identity verification.
//! - Coset-projected Gaussian-integer cyclic compression verification (summing cosets first,
//!   then computing compressed PAFs, cross-checking the solver's lag-folded formula).
//! - Constructive lift on every `PASS_CERTIFIED` record to BOTH the bordered
//!   (2*ell + 2) x (2*ell + 2) Quaternary Hadamard matrix Q (verifying Q * Q^* == (2*ell+2)*I)
//!   AND the (4*ell + 4) x (4*ell + 4) Real +-1 Hadamard matrix H (verifying
//!   H * H^T == (4*ell+4)*I in exact `i128`, e.g. Order 284 at ell = 70).


#![forbid(unsafe_code)]
#![deny(clippy::float_arithmetic)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]


use std::fs::File;
use std::io::{BufRead, BufReader};
use std::process::ExitCode;


use clap::Parser;
use serde_json::Value;


const EXPECTED_SCHEMA: &str = "qlp_frontier.v1";
const SPEC_TOL_Q30: i64 = 1i64 << 14;
const DYADIC_BITS: usize = 52;


// ============================================================================
// Pure-Integer FIPS 180-4 SHA-256 (Zero External Crypto Crates Required)
// ============================================================================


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


// ============================================================================
// Typed Artifact Parser (Zero `serde_derive` Requirement)
// ============================================================================


#[derive(Clone, Debug)]
struct ArtifactRecord {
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
    #[allow(dead_code)]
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


fn req_str(v: &Value, key: &str) -> Result<String, String> {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("missing or non-string field {key:?}"))
}


fn req_i64(v: &Value, key: &str) -> Result<i64, String> {
    v.get(key)
        .and_then(Value::as_i64)
        .ok_or_else(|| format!("missing or non-i64 field {key:?}"))
}


fn req_u64(v: &Value, key: &str) -> Result<u64, String> {
    v.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("missing or non-u64 field {key:?}"))
}


fn req_usize(v: &Value, key: &str) -> Result<usize, String> {
    let raw = req_u64(v, key)?;
    usize::try_from(raw).map_err(|_| format!("field {key:?} overflows usize"))
}


fn req_bool(v: &Value, key: &str) -> Result<bool, String> {
    v.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| format!("missing or non-bool field {key:?}"))
}


fn req_i64_vec(v: &Value, key: &str) -> Result<Vec<i64>, String> {
    let arr = v
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing or non-array field {key:?}"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let val = item
            .as_i64()
            .ok_or_else(|| format!("non-i64 element at {key}[{idx}]"))?;
        out.push(val);
    }
    Ok(out)
}


fn parse_record_json(raw_line: &str) -> Result<ArtifactRecord, String> {
    let v: Value =
        serde_json::from_str(raw_line).map_err(|e| format!("JSON syntax error: {e}"))?;
    let reheats_u64 = req_u64(&v, "reheats")?;
    let reheats = u32::try_from(reheats_u64).map_err(|_| "reheats overflows u32".to_string())?;
    Ok(ArtifactRecord {
        schema: req_str(&v, "schema")?,
        record_id: req_str(&v, "record_id")?,
        ell: req_usize(&v, "ell")?,
        hadamard_order: req_usize(&v, "hadamard_order")?,
        seed: req_u64(&v, "seed")?,
        mode: req_str(&v, "mode")?,
        replicas: req_usize(&v, "replicas")?,
        sweeps: req_u64(&v, "sweeps")?,
        reheats,
        t_start_q16: req_i64(&v, "t_start_q16")?,
        t_end_q16: req_i64(&v, "t_end_q16")?,
        final_t_q16: req_i64(&v, "final_t_q16")?,
        moves_done: req_u64(&v, "moves_done")?,
        replica_swaps_accepted: req_u64(&v, "replica_swaps_accepted")?,
        replica_swaps_attempted: req_u64(&v, "replica_swaps_attempted")?,
        duration_ns: req_u64(&v, "duration_ns")?,
        near_miss_threshold: req_i64(&v, "near_miss_threshold")?,
        status: req_str(&v, "status")?,
        energy: req_i64(&v, "energy")?,
        r2_half_lags: req_i64_vec(&v, "r2_half_lags")?,
        i2_half_lags: req_i64_vec(&v, "i2_half_lags")?,
        non_reversible_im_norm_sq: req_i64(&v, "non_reversible_im_norm_sq")?,
        is_chiral_non_reversible: req_bool(&v, "is_chiral_non_reversible")?,
        dc_norm_sq: req_i64(&v, "dc_norm_sq")?,
        nyquist_norm_sq: req_i64(&v, "nyquist_norm_sq")?,
        compression_residual_sum: req_i64(&v, "compression_residual_sum")?,
        max_single_psd_q30: req_i64(&v, "max_single_psd_q30")?,
        max_complex_spec_dev_q30: req_i64(&v, "max_complex_spec_dev_q30")?,
        real_only_spec_dev_q30: req_i64(&v, "real_only_spec_dev_q30")?,
        binary_rows: req_str(&v, "binary_rows")?,
        quaternary_pair: req_str(&v, "quaternary_pair")?,
        record_sha256: req_str(&v, "record_sha256")?,
    })
}


fn compute_expected_sha256(rec: &ArtifactRecord) -> String {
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


// ============================================================================
// Independent Zero-Pi Arbitrary-Denominator Dyadic Half-Angle `isqrt` Trig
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


#[inline]
fn shr_round_sym(val: i128, shift: u32) -> i128 {
    let half = 1i128 << (shift - 1);
    if val >= 0 {
        (val + half) >> shift
    } else {
        -((-val + half) >> shift)
    }
}


struct DyadicHalfAngleBasis {
    cos_q60: [i128; DYADIC_BITS],
    sin_q60: [i128; DYADIC_BITS],
}


impl DyadicHalfAngleBasis {
    /// Builds cos(pi / 2^{k+1}) and sin(pi / 2^{k+1}) for k = 1..=52 in Q60
    /// WITHOUT using pi or Taylor polynomials: starts from (0, 1) at pi/2 and applies
    /// cancellation-free `cos(x/2) = sqrt((1+cos x)/2)` and `sin(x/2) = sin(x)/(2 cos(x/2))`.
    fn build() -> Self {
        const Q60_U: u128 = 1u128 << 60;
        let mut cos_q60 = [0i128; DYADIC_BITS];
        let mut sin_q60 = [0i128; DYADIC_BITS];


        let mut c_prev: u128 = 0; // cos(pi/2)
        let mut s_prev: u128 = Q60_U; // sin(pi/2)


        for idx in 0..DYADIC_BITS {
            let c_curr = isqrt_u128((Q60_U + c_prev) << 59);
            let s_curr = ((s_prev << 59) + (c_curr / 2)) / c_curr;
            cos_q60[idx] = c_curr as i128;
            sin_q60[idx] = s_curr as i128;
            c_prev = c_curr;
            s_prev = s_curr;
        }
        Self { cos_q60, sin_q60 }
    }


    /// Evaluates `(cos(2*pi*num/den), sin(2*pi*num/den))` in Q30 for ANY integer `den >= 2`.
    fn cos_sin_turn_q30(&self, num: usize, den: usize) -> (i128, i128) {
        const Q60_I: i128 = 1i128 << 60;
        const Q30_I: i128 = 1i128 << 30;


        let t = num.rem_euclid(den);
        let t4 = 4 * t;
        if t4 == 0 {
            return (Q30_I, 0);
        }
        if t4 == den {
            return (0, Q30_I);
        }
        if t4 == 2 * den {
            return (-Q30_I, 0);
        }
        if t4 == 3 * den {
            return (0, -Q30_I);
        }


        let (sign_c, sign_s, q_num) = if t4 < den {
            (1i128, 1i128, t4)
        } else if t4 < 2 * den {
            (-1i128, 1i128, 2 * den - t4)
        } else if t4 < 3 * den {
            (-1i128, -1i128, t4 - 2 * den)
        } else {
            (1i128, -1i128, 4 * den - t4)
        };


        // Express q_num / den in (0, 1) as a 52-bit dyadic binary fraction of pi/2
        let den_u = den as u128;
        let frac = (((q_num as u128) << DYADIC_BITS) + (den_u / 2)) / den_u;


        let mut cx: i128 = Q60_I;
        let mut sx: i128 = 0;
        for bit_idx in 0..DYADIC_BITS {
            let shift = DYADIC_BITS - 1 - bit_idx;
            if ((frac >> shift) & 1) == 1 {
                let ck = self.cos_q60[bit_idx];
                let sk = self.sin_q60[bit_idx];
                let ncx = shr_round_sym(cx * ck - sx * sk, 60);
                let nsx = shr_round_sym(sx * ck + cx * sk, 60);
                cx = ncx;
                sx = nsx;
            }
        }
        (
            sign_c * shr_round_sym(cx, 30),
            sign_s * shr_round_sym(sx, 30),
        )
    }
}


// ============================================================================
// Independent Verification Primitives
// ============================================================================


type GaussUnit = (i8, i8);
type GaussianPaf = Vec<(i128, i128)>;


fn parse_binary_rows(raw: &str, ell: usize) -> Result<[Vec<i8>; 4], String> {
    let parts: Vec<&str> = raw.split(';').collect();
    if parts.len() != 4 {
        return Err(format!(
            "expected 4 semicolon-delimited binary rows, got {}",
            parts.len()
        ));
    }
    let mut rows: [Vec<i8>; 4] = Default::default();
    for r in 0..4 {
        if parts[r].len() != ell {
            return Err(format!(
                "binary row {r} length mismatch: got {}, expected {ell}",
                parts[r].len()
            ));
        }
        let mut vec_r = Vec::with_capacity(ell);
        for (pos, ch) in parts[r].chars().enumerate() {
            match ch {
                '+' => vec_r.push(1i8),
                '-' => vec_r.push(-1i8),
                _ => {
                    return Err(format!(
                        "illegal symbol {ch:?} in binary row {r} at index {pos}"
                    ));
                }
            }
        }
        rows[r] = vec_r;
    }
    Ok(rows)
}


fn parse_quaternary_pair(raw: &str, ell: usize) -> Result<(Vec<GaussUnit>, Vec<GaussUnit>), String> {
    let parts: Vec<&str> = raw.split(';').collect();
    if parts.len() != 2 {
        return Err(format!(
            "expected 2 semicolon-delimited quaternary sequences, got {}",
            parts.len()
        ));
    }
    let mut out = [Vec::with_capacity(ell), Vec::with_capacity(ell)];
    for idx in 0..2 {
        if parts[idx].len() != ell {
            return Err(format!(
                "quaternary sequence {idx} length mismatch: got {}, expected {ell}",
                parts[idx].len()
            ));
        }
        for (pos, ch) in parts[idx].chars().enumerate() {
            let unit = match ch {
                '1' => (1i8, 0i8),
                '-' => (-1i8, 0i8),
                'i' => (0i8, 1i8),
                'j' => (0i8, -1i8),
                _ => {
                    return Err(format!(
                        "illegal quaternary symbol {ch:?} in seq {idx} at {pos}"
                    ));
                }
            };
            out[idx].push(unit);
        }
    }
    let mut iter = out.into_iter();
    let a = iter.next().unwrap_or_default();
    let b = iter.next().unwrap_or_default();
    Ok((a, b))
}


#[inline]
fn gauss_mul_conj(x: GaussUnit, y: GaussUnit) -> (i128, i128) {
    let xr = x.0 as i128;
    let xi = x.1 as i128;
    let yr = y.0 as i128;
    let yi = y.1 as i128;
    // (xr + i xi) * (yr - i yi) = (xr*yr + xi*yi) + i*(xi*yr - xr*yi)
    (xr * yr + xi * yi, xi * yr - xr * yi)
}


/// Alternate Formulation #1: Direct O(ell^2) Gaussian-integer complex PAF across all 1..ell.
fn direct_gaussian_paf(
    a: &[GaussUnit],
    b: &[GaussUnit],
) -> Result<(GaussianPaf, i128, i128), String> {
    let ell = a.len();
    let mut paf_sum = Vec::with_capacity(ell - 1);
    let mut energy: i128 = 0;
    let mut im_norm_sq: i128 = 0;


    for k in 1..ell {
        let mut re_tot: i128 = 0;
        let mut im_tot: i128 = 0;
        for j in 0..ell {
            let u = (j + k) % ell;
            let (ar, ai) = gauss_mul_conj(a[j], a[u]);
            let (br, bi) = gauss_mul_conj(b[j], b[u]);
            re_tot = re_tot
                .checked_add(ar + br)
                .ok_or_else(|| "Gaussian PAF real overflow".to_string())?;
            im_tot = im_tot
                .checked_add(ai + bi)
                .ok_or_else(|| "Gaussian PAF imag overflow".to_string())?;
        }
        paf_sum.push((re_tot, im_tot));
        let dr = re_tot + 2;
        let term = dr
            .checked_mul(dr)
            .and_then(|x| im_tot.checked_mul(im_tot).and_then(|y| x.checked_add(y)))
            .ok_or_else(|| "Gaussian energy overflow".to_string())?;
        energy = energy
            .checked_add(term)
            .ok_or_else(|| "Gaussian energy sum overflow".to_string())?;
        im_norm_sq = im_norm_sq
            .checked_add(im_tot * im_tot)
            .ok_or_else(|| "Gaussian imag norm overflow".to_string())?;
    }


    // Explicitly verify Hermitian conjugate symmetry PAF(ell - k) == conj(PAF(k))
    for k in 1..ell {
        let (rk, ik) = paf_sum[k - 1];
        let (r_sym, i_sym) = paf_sum[ell - k - 1];
        if rk != r_sym || ik != -i_sym {
            return Err(format!(
                "Hermitian PAF symmetry violated at lag {k}: ({rk},{ik}) vs ({r_sym},{i_sym})"
            ));
        }
    }


    Ok((paf_sum, energy, im_norm_sq))
}


/// Alternate Formulation #2: Coset-projected Gaussian-integer cyclic compression check.
fn direct_coset_compression_residual(a: &[GaussUnit], b: &[GaussUnit]) -> Result<i128, String> {
    let ell = a.len();
    let mut total_res: i128 = 0;


    for d in 2..ell {
        if (ell / d) * d != ell {
            continue;
        }
        let m_len = ell / d;
        let mut comp_a = vec![(0i128, 0i128); m_len];
        let mut comp_b = vec![(0i128, 0i128); m_len];
        for idx in 0..ell {
            let bucket = idx % m_len;
            comp_a[bucket].0 += a[idx].0 as i128;
            comp_a[bucket].1 += a[idx].1 as i128;
            comp_b[bucket].0 += b[idx].0 as i128;
            comp_b[bucket].1 += b[idx].1 as i128;
        }


        let target_neg = 2 * (d as i128);
        for s in 1..m_len {
            let mut re_s: i128 = 0;
            let mut im_s: i128 = 0;
            for u in 0..m_len {
                let v = (u + s) % m_len;
                re_s += comp_a[u].0 * comp_a[v].0 + comp_a[u].1 * comp_a[v].1;
                im_s += comp_a[u].1 * comp_a[v].0 - comp_a[u].0 * comp_a[v].1;
                re_s += comp_b[u].0 * comp_b[v].0 + comp_b[u].1 * comp_b[v].1;
                im_s += comp_b[u].1 * comp_b[v].0 - comp_b[u].0 * comp_b[v].1;
            }
            let dr = re_s + target_neg;
            let norm2 = dr
                .checked_mul(dr)
                .and_then(|x| im_s.checked_mul(im_s).and_then(|y| x.checked_add(y)))
                .ok_or_else(|| "coset compression overflow".to_string())?;
            total_res = total_res
                .checked_add(norm2)
                .ok_or_else(|| "coset compression sum overflow".to_string())?;
        }
    }
    Ok(total_res)
}


/// Alternate Formulation #3: Direct Complex DFT (Re^2 + Im^2) using Zero-Pi Dyadic Trig.
fn independent_direct_complex_dft_q30(
    a: &[GaussUnit],
    b: &[GaussUnit],
    basis: &DyadicHalfAngleBasis,
) -> (i128, i128, i128) {
    let ell = a.len();
    let target_q30 = ((2 * ell + 2) as i128) << 30;
    let mut max_single_psd_q30: i128 = 0;
    let mut max_complex_dev_q30: i128 = 0;
    let mut parseval_sum_q30: i128 = 0;


    for m in 0..ell {
        let mut ar_q30: i128 = 0;
        let mut ai_q30: i128 = 0;
        let mut br_q30: i128 = 0;
        let mut bi_q30: i128 = 0;


        for j in 0..ell {
            let (c_q30, s_q30) = basis.cos_sin_turn_q30(m * j, ell);
            let xr = a[j].0 as i128;
            let xi = a[j].1 as i128;
            // (xr + i xi) * (cos - i sin) = (xr*cos + xi*sin) + i*(xi*cos - xr*sin)
            ar_q30 += xr * c_q30 + xi * s_q30;
            ai_q30 += xi * c_q30 - xr * s_q30;


            let yr = b[j].0 as i128;
            let yi = b[j].1 as i128;
            br_q30 += yr * c_q30 + yi * s_q30;
            bi_q30 += yi * c_q30 - yr * s_q30;
        }


        let pa_q30 = (ar_q30 * ar_q30 + ai_q30 * ai_q30 + (1i128 << 29)) >> 30;
        let pb_q30 = (br_q30 * br_q30 + bi_q30 * bi_q30 + (1i128 << 29)) >> 30;
        parseval_sum_q30 += pa_q30 + pb_q30;


        if m >= 1 {
            if pa_q30 > max_single_psd_q30 {
                max_single_psd_q30 = pa_q30;
            }
            if pb_q30 > max_single_psd_q30 {
                max_single_psd_q30 = pb_q30;
            }
            let dev = ((pa_q30 + pb_q30) - target_q30).abs();
            if dev > max_complex_dev_q30 {
                max_complex_dev_q30 = dev;
            }
        }
    }


    // Parseval identity: sum_{m=0..ell-1} (|A_hat(m)|^2 + |B_hat(m)|^2) == 2 * ell^2
    let want_parseval_q30 = ((2 * ell * ell) as i128) << 30;
    let parseval_err_q30 = (parseval_sum_q30 - want_parseval_q30).abs();
    (max_single_psd_q30, max_complex_dev_q30, parseval_err_q30)
}


#[inline]
fn unit_mul(x: GaussUnit, y: GaussUnit) -> GaussUnit {
    (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0)
}


#[inline]
fn unit_conj(x: GaussUnit) -> GaussUnit {
    (x.0, -x.1)
}


#[inline]
fn unit_neg(x: GaussUnit) -> GaussUnit {
    (-x.0, -x.1)
}


/// Alternate Formulation #4: Constructive lift to (2*ell + 2) Quaternary Hadamard Q
/// AND (4*ell + 4) Real +-1 Hadamard H, checking BOTH Q*Q^* == (2*ell+2)*I and
/// H*H^T == (4*ell+4)*I entry-by-entry in exact `i128` with zero tolerance!
fn verify_constructive_hadamard_lift(a_in: &[GaussUnit], b_in: &[GaussUnit]) -> Result<(), String> {
    let ell = a_in.len();
    let sum_seq = |seq: &[GaussUnit]| -> (i64, i64) {
        let mut sr = 0i64;
        let mut si = 0i64;
        for &(r, i) in seq {
            sr += r as i64;
            si += i as i64;
        }
        (sr, si)
    };


    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    let (sa_r, sa_i) = sum_seq(&a);
    let (sb_r, sb_i) = sum_seq(&b);
    let na = sa_r * sa_r + sa_i * sa_i;
    let nb = sb_r * sb_r + sb_i * sb_i;


    if na + nb != 2 {
        return Err(format!(
            "cannot lift: |sum A|^2 + |sum B|^2 = {} != 2",
            na + nb
        ));
    }
    if na == 2 && nb == 0 {
        std::mem::swap(&mut a, &mut b);
    }
    let (sb_r, sb_i) = sum_seq(&b);
    let norm_unit: GaussUnit = match (sb_r, sb_i) {
        (1, 1) => (1, 0),
        (-1, 1) => (0, -1),
        (-1, -1) => (-1, 0),
        (1, -1) => (0, 1),
        _ => {
            return Err(format!(
                "unexpected Gaussian sum(B) = ({sb_r}, {sb_i}) with norm 2"
            ));
        }
    };
    for elem in &mut b {
        *elem = unit_mul(norm_unit, *elem);
    }


    // 1. Build (2*ell + 2) x (2*ell + 2) Quaternary Hadamard matrix Q over {1, -1, i, -i}
    let q_ord = 2 * ell + 2;
    let mut q_mat = vec![vec![(0i8, 0i8); q_ord]; q_ord];


    for u in 0..ell {
        for v in 0..ell {
            let ca_uv = a[(v + ell - u) % ell];
            let cb_uv = b[(v + ell - u) % ell];
            let cb_vu = b[(u + ell - v) % ell];
            let ca_vu = a[(u + ell - v) % ell];


            q_mat[u][v] = ca_uv;
            q_mat[u][ell + v] = cb_uv;
            q_mat[ell + u][v] = unit_neg(unit_conj(cb_vu));
            q_mat[ell + u][ell + v] = unit_conj(ca_vu);
        }
        // Right 2-column border U
        q_mat[u][2 * ell] = (1, 0);
        q_mat[u][2 * ell + 1] = (1, 0);
        q_mat[ell + u][2 * ell] = (1, 0);
        q_mat[ell + u][2 * ell + 1] = (-1, 0);


        // Bottom 2-row border V
        q_mat[2 * ell][u] = (1, 0);
        q_mat[2 * ell][ell + u] = (1, 0);
        q_mat[2 * ell + 1][u] = (0, -1);
        q_mat[2 * ell + 1][ell + u] = (0, 1);
    }
    // 2x2 bottom-right corner W = [[i, -1], [-i, -1]]
    q_mat[2 * ell][2 * ell] = (0, 1);
    q_mat[2 * ell][2 * ell + 1] = (-1, 0);
    q_mat[2 * ell + 1][2 * ell] = (0, -1);
    q_mat[2 * ell + 1][2 * ell + 1] = (-1, 0);


    for r in 0..q_ord {
        for c in 0..q_ord {
            let (xr, xi) = q_mat[r][c];
            if (xr as i32) * (xr as i32) + (xi as i32) * (xi as i32) != 1 {
                return Err(format!("non-unit entry ({xr},{xi}) in Q at ({r},{c})"));
            }
        }
    }


    for r1 in 0..q_ord {
        for r2 in r1..q_ord {
            let mut dot_re: i128 = 0;
            let mut dot_im: i128 = 0;
            for c in 0..q_ord {
                let (pr, pi) = gauss_mul_conj(q_mat[r1][c], q_mat[r2][c]);
                dot_re += pr;
                dot_im += pi;
            }
            let want_re = if r1 == r2 { q_ord as i128 } else { 0 };
            if dot_re != want_re || dot_im != 0 {
                return Err(format!(
                    "Quaternary Hadamard({q_ord}) failure at ({r1},{r2}): got ({dot_re},{dot_im}), want ({want_re},0)"
                ));
            }
        }
    }


    // 2. Lift Q -> (4*ell + 4) x (4*ell + 4) Real +-1 Hadamard matrix H via (1 + i)*Q = X + i*Y
    let h_ord = 4 * ell + 4;
    let mut h_mat = vec![vec![0i8; h_ord]; h_ord];
    for r in 0..q_ord {
        for c in 0..q_ord {
            let (qr, qi) = q_mat[r][c];
            // (1 + i) * (qr + i*qi) = (qr - qi) + i*(qr + qi) in {-1, +1} + i*{-1, +1}
            let x_rc = qr - qi;
            let y_rc = qr + qi;
            if (x_rc != 1 && x_rc != -1) || (y_rc != 1 && y_rc != -1) {
                return Err(format!(
                    "non-binary entry ({x_rc},{y_rc}) in real lift at ({r},{c})"
                ));
            }
            h_mat[r][c] = x_rc;
            h_mat[r][q_ord + c] = y_rc;
            h_mat[q_ord + r][c] = -y_rc;
            h_mat[q_ord + r][q_ord + c] = x_rc;
        }
    }


    for i in 0..h_ord {
        for j in i..h_ord {
            let mut dot: i128 = 0;
            for k in 0..h_ord {
                dot += (h_mat[i][k] as i128) * (h_mat[j][k] as i128);
            }
            let want = if i == j { h_ord as i128 } else { 0 };
            if dot != want {
                return Err(format!(
                    "Real Hadamard({h_ord}) orthogonality failure at ({i},{j}): dot={dot}, want={want}"
                ));
            }
        }
    }


    Ok(())
}


fn is_reversible_seq(seq: &[GaussUnit]) -> bool {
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


fn audit_record(rec: &ArtifactRecord, basis: &DyadicHalfAngleBasis) -> Vec<String> {
    let mut errs: Vec<String> = Vec::new();


    if rec.schema != EXPECTED_SCHEMA {
        errs.push(format!(
            "schema mismatch: got {:?}, want {:?}",
            rec.schema, EXPECTED_SCHEMA
        ));
    }
    if !(2..=120).contains(&rec.ell) || (rec.ell & 1) != 0 {
        errs.push(format!("invalid even length ell={} (expected even 2..=120)", rec.ell));
        return errs;
    }
    if rec.hadamard_order != 4 * rec.ell + 4 {
        errs.push(format!(
            "hadamard_order mismatch: got {}, expected {}",
            rec.hadamard_order,
            4 * rec.ell + 4
        ));
    }


    // 1. Canonical FIPS SHA-256 tamper verification
    let want_sha = compute_expected_sha256(rec);
    if rec.record_sha256 != want_sha {
        errs.push(format!(
            "SHA-256 tamper detected: logged {} vs recomputed {}",
            rec.record_sha256, want_sha
        ));
    }


    // 2. Temperature, replica-swap & sign-wrap checks
    if rec.t_start_q16 <= 0 || rec.t_end_q16 <= 0 || rec.t_end_q16 > rec.t_start_q16 {
        errs.push(format!(
            "invalid Q16.16 temperature bounds: start={} end={}",
            rec.t_start_q16, rec.t_end_q16
        ));
    }
    if !(rec.t_end_q16..=rec.t_start_q16).contains(&rec.final_t_q16) {
        errs.push(format!(
            "cooling bound breach: final_t_q16={} outside [{}..={}]",
            rec.final_t_q16, rec.t_end_q16, rec.t_start_q16
        ));
    }
    if rec.replica_swaps_accepted > rec.replica_swaps_attempted {
        errs.push(format!(
            "impossible replica swap ratio: accepted {} > attempted {}",
            rec.replica_swaps_accepted, rec.replica_swaps_attempted
        ));
    }
    if rec.energy < 0
        || rec.non_reversible_im_norm_sq < 0
        || rec.compression_residual_sum < 0
        || rec.max_single_psd_q30 < 0
        || rec.max_complex_spec_dev_q30 < 0
        || rec.real_only_spec_dev_q30 < 0
    {
        errs.push("negative metric detected (silent wrap/overflow anomaly)".to_string());
    }


    // 3. Parse binary rows & quaternary pair and cross-verify the Gray bijection
    let rows = match parse_binary_rows(&rec.binary_rows, rec.ell) {
        Ok(r) => r,
        Err(e) => {
            errs.push(e);
            return errs;
        }
    };
    let (a_seq, b_seq) = match parse_quaternary_pair(&rec.quaternary_pair, rec.ell) {
        Ok(pair) => pair,
        Err(e) => {
            errs.push(e);
            return errs;
        }
    };


    for j in 0..rec.ell {
        let want_a = ((rows[0][j] + rows[1][j]) / 2, (rows[0][j] - rows[1][j]) / 2);
        let want_b = ((rows[2][j] + rows[3][j]) / 2, (rows[2][j] - rows[3][j]) / 2);
        if a_seq[j] != want_a || b_seq[j] != want_b {
            errs.push(format!(
                "Gray bijection mismatch between binary_rows and quaternary_pair at index {j}"
            ));
            break;
        }
    }


    // 4. Independent DC, Nyquist & chirality checks directly on complex A, B
    let mut sum_ar: i128 = 0;
    let mut sum_ai: i128 = 0;
    let mut sum_br: i128 = 0;
    let mut sum_bi: i128 = 0;
    let mut nyq_ar: i128 = 0;
    let mut nyq_ai: i128 = 0;
    let mut nyq_br: i128 = 0;
    let mut nyq_bi: i128 = 0;
    let mut all_constant = true;


    for j in 0..rec.ell {
        if a_seq[j] != a_seq[0] || b_seq[j] != b_seq[0] {
            all_constant = false;
        }
        let sgn = if (j & 1) == 0 { 1i128 } else { -1i128 };
        sum_ar += a_seq[j].0 as i128;
        sum_ai += a_seq[j].1 as i128;
        sum_br += b_seq[j].0 as i128;
        sum_bi += b_seq[j].1 as i128;


        nyq_ar += sgn * (a_seq[j].0 as i128);
        nyq_ai += sgn * (a_seq[j].1 as i128);
        nyq_br += sgn * (b_seq[j].0 as i128);
        nyq_bi += sgn * (b_seq[j].1 as i128);
    }


    let dc_exact = sum_ar * sum_ar + sum_ai * sum_ai + sum_br * sum_br + sum_bi * sum_bi;
    let nyq_exact = nyq_ar * nyq_ar + nyq_ai * nyq_ai + nyq_br * nyq_br + nyq_bi * nyq_bi;
    let target_nyq = (2 * rec.ell + 2) as i128;


    if dc_exact != rec.dc_norm_sq as i128 {
        errs.push(format!(
            "dc_norm_sq mismatch: logged {} vs exact {dc_exact}",
            rec.dc_norm_sq
        ));
    }
    if nyq_exact != rec.nyquist_norm_sq as i128 {
        errs.push(format!(
            "nyquist_norm_sq mismatch: logged {} vs exact {nyq_exact}",
            rec.nyquist_norm_sq
        ));
    }
    if !matches!(rec.mode.as_str(), "parity_kawasaki" | "replica_tempering" | "coset10_pt" | "coset14_pt" | "free_spins") { errs.push(format!("unknown mode {:?}", rec.mode)); } else if matches!(rec.mode.as_str(), "parity_kawasaki" | "replica_tempering" | "coset10_pt" | "coset14_pt")
        && (dc_exact != 2 || nyq_exact != target_nyq)
    {
        errs.push(format!(
            "manifold conservation breach under {}: dc={dc_exact} (want 2), nyq={nyq_exact} (want {target_nyq})",
            rec.mode
        ));
    }


    let want_chiral = !(is_reversible_seq(&a_seq) && is_reversible_seq(&b_seq));
    if rec.is_chiral_non_reversible != want_chiral {
        errs.push(format!(
            "is_chiral_non_reversible mismatch: logged {} vs exact {want_chiral}",
            rec.is_chiral_non_reversible
        ));
    }


    // 5. Direct Gaussian-integer O(ell^2) PAF check
    let half = rec.ell / 2;
    match direct_gaussian_paf(&a_seq, &b_seq) {
        Ok((paf_sum, exact_e, exact_im_sq)) => {
            if exact_e != rec.energy as i128 {
                errs.push(format!(
                    "energy mismatch: logged {} vs direct Gaussian PAF {exact_e}",
                    rec.energy
                ));
            }
            if exact_im_sq != rec.non_reversible_im_norm_sq as i128 {
                errs.push(format!(
                    "non_reversible_im_norm_sq mismatch: logged {} vs exact {exact_im_sq}",
                    rec.non_reversible_im_norm_sq
                ));
            }
            if rec.r2_half_lags.len() != half || rec.i2_half_lags.len() != half.saturating_sub(1) {
                errs.push("r2_half_lags / i2_half_lags length mismatch".to_string());
            } else {
                for k in 1..=half {
                    let (re_k, im_k) = paf_sum[k - 1];
                    if 2 * re_k != rec.r2_half_lags[k - 1] as i128 {
                        errs.push(format!(
                            "r2_half_lags[{}] mismatch: logged {} vs exact {}",
                            k - 1,
                            rec.r2_half_lags[k - 1],
                            2 * re_k
                        ));
                        break;
                    }
                    if k < half && 2 * im_k != rec.i2_half_lags[k - 1] as i128 {
                        errs.push(format!(
                            "i2_half_lags[{}] mismatch: logged {} vs exact {}",
                            k - 1,
                            rec.i2_half_lags[k - 1],
                            2 * im_k
                        ));
                        break;
                    }
                }
            }
        }
        Err(e) => errs.push(e),
    }


    // 6. Independent coset-projection cyclic compression verification
    match direct_coset_compression_residual(&a_seq, &b_seq) {
        Ok(comp_exact) => {
            if comp_exact != rec.compression_residual_sum as i128 {
                errs.push(format!(
                    "compression_residual_sum mismatch: logged {} vs coset projection {comp_exact}",
                    rec.compression_residual_sum
                ));
            }
        }
        Err(e) => errs.push(e),
    }


    // 7. Independent Zero-Pi Direct Complex DFT vs Wiener-Khinchin Q30 Spectral Metrics
    let (ind_single_q30, ind_dev_q30, parseval_err_q30) =
        independent_direct_complex_dft_q30(&a_seq, &b_seq, basis);
    let ell_i128 = rec.ell as i128;
    let max_drift_q30: i128 = 16 * ell_i128 * ell_i128 + 64;
    let max_parseval_q30: i128 = 16 * ell_i128 * ell_i128 * ell_i128 + 128;


    let single_drift = (ind_single_q30 - (rec.max_single_psd_q30 as i128)).abs();
    let dev_drift = (ind_dev_q30 - (rec.max_complex_spec_dev_q30 as i128)).abs();
    if single_drift > max_drift_q30 {
        errs.push(format!(
            "max_single_psd_q30 drift {single_drift} Q30 ULPs exceeds bound {max_drift_q30} (logged {}, indep {ind_single_q30})",
            rec.max_single_psd_q30
        ));
    }
    if dev_drift > max_drift_q30 {
        errs.push(format!(
            "max_complex_spec_dev_q30 drift {dev_drift} Q30 ULPs exceeds bound {max_drift_q30} (logged {}, indep {ind_dev_q30})",
            rec.max_complex_spec_dev_q30
        ));
    }
    if parseval_err_q30 > max_parseval_q30 {
        errs.push(format!(
            "discrete Parseval residual {parseval_err_q30} Q30 ULPs exceeds bound {max_parseval_q30}"
        ));
    }


    // 8. Epistemic classification, degeneracy & constructive Hadamard(4*ell + 4) lift
    let psd_limit_q30 = ((target_nyq as i64) << 30) + SPEC_TOL_Q30;
    let expected_status = if rec.energy == 0
        && dc_exact == 2
        && nyq_exact == target_nyq
        && rec.compression_residual_sum == 0
        && rec.max_complex_spec_dev_q30 <= SPEC_TOL_Q30
        && rec.max_single_psd_q30 <= psd_limit_q30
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
            errs.push("degenerate trivial constant sequence claimed PASS_CERTIFIED".to_string());
        }
        if let Err(e) = verify_constructive_hadamard_lift(&a_seq, &b_seq) {
            errs.push(format!("constructive Hadamard lift failed: {e}"));
        }
    }


    errs
}


#[derive(Parser)]
#[command(
    name = "verify_qlp_frontier",
    version,
    about = "Independent zero-float Rust auditor for qlp_frontier JSONL artifacts"
)]
struct Cli {
    /// Path to JSONL artifact produced by qlp_frontier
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


    let basis = DyadicHalfAngleBasis::build();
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
        let rec = match parse_record_json(&line) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("FAIL [line {lineno}]: malformed JSON record: {e}");
                failed_records += 1;
                continue;
            }
        };


        let errs = audit_record(&rec, &basis);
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
    println!("  verify_qlp_frontier AUDIT SUMMARY ({})", cli.artifact);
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


    println!(
        "AUDIT PASSED: 100% of records verified by independent zero-pi Gaussian PAF, coset compression, complex DFT & Hadamard(4*ell+4) lift."
    );
    ExitCode::SUCCESS
}


#[cfg(test)]
mod tests {
    use super::*;


    fn sample_qlp_l4_record(basis: &DyadicHalfAngleBasis) -> ArtifactRecord {
        // Exact QLP(4): p = ++--, q = ++--, r = +++-, s = +-+- -> A = 11--, B = 1i1-
        let a_seq: Vec<GaussUnit> = vec![(1, 0), (1, 0), (-1, 0), (-1, 0)];
        let b_seq: Vec<GaussUnit> = vec![(1, 0), (0, 1), (1, 0), (-1, 0)];
        let (max_s, max_d, _) = independent_direct_complex_dft_q30(&a_seq, &b_seq, basis);
        let mut rec = ArtifactRecord {
            schema: EXPECTED_SCHEMA.to_string(),
            record_id: "unit_qlp_l4".to_string(),
            ell: 4,
            hadamard_order: 20,
            seed: 1,
            mode: "replica_tempering".to_string(),
            replicas: 4,
            sweeps: 200,
            reheats: 0,
            t_start_q16: 16 << 16,
            t_end_q16: 1 << 14,
            final_t_q16: 1 << 14,
            moves_done: 800,
            replica_swaps_accepted: 12,
            replica_swaps_attempted: 20,
            duration_ns: 0,
            near_miss_threshold: 24,
            status: "PASS_CERTIFIED".to_string(),
            energy: 0,
            r2_half_lags: vec![-4, -4],
            i2_half_lags: vec![0],
            non_reversible_im_norm_sq: 0,
            is_chiral_non_reversible: false,
            dc_norm_sq: 2,
            nyquist_norm_sq: 10,
            compression_residual_sum: 0,
            max_single_psd_q30: max_s as i64,
            max_complex_spec_dev_q30: max_d as i64,
            real_only_spec_dev_q30: 0,
            binary_rows: "++--;++--;+++-;+-+-".to_string(),
            quaternary_pair: "11--;1i1-".to_string(),
            record_sha256: String::new(),
        };
        rec.record_sha256 = compute_expected_sha256(&rec);
        rec
    }


    #[test]
    fn zero_pi_dyadic_trig_satisfies_arbitrary_denominator_identities() {
        let basis = DyadicHalfAngleBasis::build();
        let q30 = 1i128 << 30;
        let q60 = 1i128 << 60;
        assert_eq!(basis.cos_sin_turn_q30(0, 70), (q30, 0));
        assert_eq!(basis.cos_sin_turn_q30(35, 70), (-q30, 0));
        // 60 degrees (1/6 turn): cos = 0.5 -> 2^29
        let (c60, _) = basis.cos_sin_turn_q30(1, 6);
        assert!((c60 - (1i128 << 29)).abs() <= 2);


        for m in 0..70 {
            let (c, s) = basis.cos_sin_turn_q30(m, 70);
            let norm2 = c * c + s * s;
            assert!(
                (norm2 - q60).abs() <= (1i128 << 32),
                "Pythagorean drift at m={m}/70: {norm2}"
            );
        }
    }


    #[test]
    fn verifier_certifies_valid_qlp_and_catches_tamper_and_imag_alias_false_positive() {
        let basis = DyadicHalfAngleBasis::build();
        let good = sample_qlp_l4_record(&basis);
        let errs = audit_record(&good, &basis);
        assert!(errs.is_empty(), "valid QLP(4) failed audit: {errs:?}");


        // Negative 1: SHA-256 tamper
        let mut bad_sha = sample_qlp_l4_record(&basis);
        bad_sha.record_sha256 = "0".repeat(64);
        assert!(!audit_record(&bad_sha, &basis).is_empty());


        // Negative 2: Cooling undershoot
        let mut bad_cool = sample_qlp_l4_record(&basis);
        bad_cool.final_t_q16 = bad_cool.t_end_q16 - 1;
        bad_cool.record_sha256 = compute_expected_sha256(&bad_cool);
        assert!(!audit_record(&bad_cool, &basis).is_empty());


        // Negative 3: Corrupted Q30 spectral field
        let mut bad_spec = sample_qlp_l4_record(&basis);
        bad_spec.max_complex_spec_dev_q30 += 50_000;
        bad_spec.record_sha256 = compute_expected_sha256(&bad_spec);
        assert!(!audit_record(&bad_spec, &basis).is_empty());


        // Negative 4: Imaginary-lag alias trap falsely claiming PASS_CERTIFIED
        let a_trap: Vec<GaussUnit> = vec![(1, 0), (0, -1), (0, 1), (-1, 0)];
        let b_trap: Vec<GaussUnit> = vec![(1, 0), (0, 1), (0, 1), (0, -1)];
        assert!(
            verify_constructive_hadamard_lift(&a_trap, &b_trap).is_err(),
            "Hadamard(20) lift must reject imaginary-lag alias trap"
        );
        let (ts, td, _) = independent_direct_complex_dft_q30(&a_trap, &b_trap, &basis);
        let mut fake_cert = sample_qlp_l4_record(&basis);
        fake_cert.binary_rows = "+-+-;++--;+++-;+--+,".trim_end_matches(',').to_string();
        fake_cert.quaternary_pair = "1ji-;1iij".to_string();
        fake_cert.max_single_psd_q30 = ts as i64;
        fake_cert.max_complex_spec_dev_q30 = td as i64;
        fake_cert.status = "PASS_CERTIFIED".to_string();
        fake_cert.record_sha256 = compute_expected_sha256(&fake_cert);
        let trap_errs = audit_record(&fake_cert, &basis);
        assert!(
            trap_errs.len() >= 2,
            "verifier must reject forged alias trap across multiple layers, got {trap_errs:?}"
        );
    }
}