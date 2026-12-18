# green-brierley-trent-polymath

Applied mathematics, deterministic integer search, and verifiable engineering from Nottingham, United Kingdom — continuing George Green's self-taught River Trent tradition without the formal degree.

---

## $K_{3,3}$-free witnesses for Zarankiewicz numbers $z(m, n; 3, 3)$

Using a deterministic, **zero-float (`u64` bitmask, integer Q16.16/Q60)** simulated annealing and greedy max-clash repair engine written in Rust (`zarankiewicz_hunter`), we construct four $K_{3,3}$-free binary matrices for the Zarankiewicz problem $z(m, n; 3, 3)$ (the maximum number of $1$s in an $m \times n$ binary matrix containing no $3 \times 3$ all-$1$ submatrix; OEIS [A001198](https://oeis.org/A001198) family).

**Prior work.** These four cells were settled at the same or higher values before this release. B. Borsik's table already listed $z(15,22;3,3) \ge 150$, $z(15,23;3,3) \ge 156$, $z(16,22;3,3) \ge 158$ and $z(16,23;3,3) \ge 163$ in December 2025 (BSc thesis repository, [balazsborsik/Zarankiewicz](https://github.com/balazsborsik/Zarankiewicz)). J. Amaro (24 October 2026, [joaoamaro70/zarankiewicz](https://github.com/joaoamaro70/zarankiewicz)) and O. Fedorenko (25 October 2026, [Zenodo 23637633](https://doi.org/10.5281/zenodo.23637633)) later published witnesses with the same values. Our witnesses are independent constructions by a different method: they equal the best known lower bound for $15 \times 22$ and $16 \times 23$, and fall one short of it for $15 \times 23$ and $16 \times 22$. They do not improve any known bound. Version 1.0.0 (29 November 2026) described them as improvements on bounds attributed to a preprint we have not been able to locate. That claim was withdrawn in v1.0.1 (2 December 2026), and the v1.0.0 release page now carries a withdrawal notice. Cite v1.0.1 or later, or the concept DOI below. *(Corrected 10 December 2026. This paragraph first credited J. Amaro alone; Borsik's table came first.)*

All runs were executed from an empty zero matrix on an 8-thread consumer workstation in under 4 minutes per target, with zero floating-point operations anywhere in the search binary.

| Matrix Size ($m \times n$) | Our Witness (1s) | Best Known Lower Bound | Row Deg | Col Deg | Witness File | SHA-256 |
| :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **$15 \times 22$** | 150 | 150 *(Amaro, Oct 2026)* | 9–11 | 6–7 | [`witnesses/z33/bsg_z33_15x22_ones150.txt`](witnesses/z33/bsg_z33_15x22_ones150.txt) | `44e441dd762215e1cc1b1fa31c314cd53342cb9b619332b054bb0bde7e0cf835` |
| **$15 \times 23$** | 155 | 156 *(Amaro, Oct 2026)* | 10–12 | 5–7 | [`witnesses/z33/bsg_z33_15x23_ones155.txt`](witnesses/z33/bsg_z33_15x23_ones155.txt) | `577f3543252ad3110854956372f7aed661192bd9204bd547638d40878c7587c3` |
| **$16 \times 22$** | 157 | 158 *(Amaro, Oct 2026)* | 8–12 | 6–8 | [`witnesses/z33/bsg_z33_16x22_ones157.txt`](witnesses/z33/bsg_z33_16x22_ones157.txt) | `1318e825dd5a13a3ebfa453124562c462776cbf64df634bce49f36800bfd2f16` |
| **$16 \times 23$** | 163 | 163 *(Amaro, Oct 2026)* | 8–12 | 6–8 | [`witnesses/z33/bsg_z33_16x23_ones163.txt`](witnesses/z33/bsg_z33_16x23_ones163.txt) | `9e301120e625bb437251c0ec4d42b7fda8524bb493c4a3903acd14ce7899404a` |

### Construction Provenance
* **$z(15, 22; 3, 3) \ge 150$:** Direct cold solve from the all-zero matrix (`seed = 27`, 3.1 min wall time across 8 threads, 700,700 $3\times 3$ submatrices exhaustively checked with 0 violations).
* **$z(16, 23; 3, 3) \ge 163$:** Direct cold solve from the all-zero matrix (`seed = 23`, 3.6 min wall time across 8 threads; `seed = 33` also independently achieved `162`; 991,760 $3\times 3$ submatrices exhaustively checked with 0 violations).
* **$z(15, 23; 3, 3) \ge 155$:** Derived from the $16 \times 23$ (`163`) witness by deleting its unique degree-8 row (0-indexed row `5`).
* **$z(16, 22; 3, 3) \ge 157$:** Derived from the $16 \times 23$ (`163`) witness by deleting a degree-6 column (0-indexed column `0`).

---

## Independent Verification (Zero Dependencies)

Do not trust the solver—verify every witness directly using the standalone Python 3 checker [`scripts/check.py`](scripts/check.py) (standard library only, no third-party packages):

```bash
# Run built-in positive and counter-example self-tests
python3 scripts/check.py selftest

# Verify the K_{3,3}-free witnesses (the last two added in v1.1.0)
python3 scripts/check.py z33 witnesses/z33/bsg_z33_15x22_ones150.txt
python3 scripts/check.py z33 witnesses/z33/bsg_z33_15x23_ones155.txt
python3 scripts/check.py z33 witnesses/z33/bsg_z33_16x22_ones157.txt
python3 scripts/check.py z33 witnesses/z33/bsg_z33_16x23_ones163.txt
python3 scripts/check.py z33 witnesses/z33/bsg_z33_13x19_ones120.txt
python3 scripts/check.py z33 witnesses/z33/bsg_z33_17x19_ones150.txt
```

Exit code `0` confirms the exact matrix dimensions, total $1$s count, zero $K_{3,3}$ submatrices, and SHA-256 digest.

---

## Exact Reproduction from Source

The Rust binary [`src/bin/zarankiewicz_hunter.rs`](src/bin/zarankiewicz_hunter.rs) uses a deterministic SplitMix64 PRNG, a compile-time pure-integer Q60/Q16.16 Boltzmann lookup table (`EXP_TABLE`, 0 ULP error across $[0, 16)$), Q32.32 integer geometric cooling, register-hot `u64` bitmask $K_{3,3}$ counting, and greedy max-clash repair.

```bash
# Run Rust unit tests (verifies exact incremental counts, repair, and PG(2,3) = 52 solve)
cargo test --release --bin zarankiewicz_hunter

# Reproduce z(15, 22; 3, 3) >= 150 (winning seed: 27)
cargo run --release --bin zarankiewicz_hunter -- z33 --rows 15 --cols 22 --pen-weight 3 --one-weight 10 --runs 1 --seed 27 --sweeps 80000 --reheats 4 --t-start 25.0 --t-end 1.0 --out-prefix repro

# Reproduce z(16, 23; 3, 3) >= 163 (winning seed: 23)
cargo run --release --bin zarankiewicz_hunter -- z33 --rows 16 --cols 23 --pen-weight 3 --one-weight 10 --runs 1 --seed 23 --sweeps 80000 --reheats 4 --t-start 25.0 --t-end 1.0 --out-prefix repro
```

---

## Other outputs (1 December 2026)

None of these improves a published bound.

* **Two more $z(m,n;3,3)$ cells.** [`outputs/z33_adjacent/`](outputs/z33_adjacent/) holds $16 \times 24$ with 167 ones and $17 \times 23$ with 171 ones, both $K_{3,3}$-free under `scripts/check.py`. Neither is new. B. Borsik's table (BSc thesis, 2025) already lists 168 for $16 \times 24$, one more than ours, and 171 for $17 \times 23$, the same as ours. *(Corrected 9 December 2026. This note first said the two shapes lay outside the published tables we had checked.)*
* **Quaternary Legendre pairs, calibration.** [`outputs/qlp/witnesses/`](outputs/qlp/witnesses/) holds five Hadamard matrices, of orders 12, 20, 28, 36 and 44, built by `qlp_frontier` from quaternary Legendre pairs of lengths 2 to 10. Each satisfies $HH^\top = nI$ exactly. Hadamard matrices of these orders have long been known: these files check the method, not the frontier.
* **Quaternary Legendre pairs, length 70.** Of 64 runs, none found a pair. The independent Python recomputation (`scripts/cross_verify_qlp_frontier.py`) agrees with every record ([`outputs/qlp/qlp70_report.json`](outputs/qlp/qlp70_report.json)).

The console captures in `outputs/` are UTF-16LE, as written by PowerShell. To read one, run `iconv -f UTF-16LE -t UTF-8 <file>`.

---

## Code audit (v1.0.1)

* `zarankiewicz_hunter` and `frontier_metrology` now carry `#![forbid(unsafe_code)]` and `#![deny(clippy::float_arithmetic)]`, as the newer binaries already did. `Cargo.toml` denies `unsafe_code`, `clippy::all`, `unwrap_used` and `expect_used` for the whole crate. `cargo clippy --all-targets -- -D warnings` and `cargo test --all-targets` pass.
* `zarankiewicz_hunter` refuses `--pen-weight` or `--one-weight` outside 1 to 1,000,000, where the integer energy could overflow. Its frontier notes now read $230 \le z(23,24;3,3) \le 233$ (upper bound: Albayrak, Zenodo 24734930) and $240 \le z(24,24;3,3) \le 243$ (Davies, preprint hexagon:2611.01224). Search trajectories are unchanged, so seeds 27 and 23 still reproduce the published files byte for byte.
* `frontier_metrology`'s constant for $2\pi \cdot 2^{40}$ was 15,199,741 too large, which put cosine errors of up to 3,711 Q30 units in the last place into its output. It is now $6\,908\,435\,304\,715$. The cooling schedule no longer undershoots its final temperature, and a new test pins the cosine at known angles.
* `flash_metrology.rs`, a stale duplicate of `frontier_metrology.rs` carrying the wrong constant, is removed.
* `qlp_frontier_v2`'s seed-polish schedule is back to the values that pass its own unit test.

---

## Literature update (9 December 2026)

Two frontier notes in `zarankiewicz_hunter` are now out of date, because J. Davies has settled both cells. His repository, [jasondavies/zarankiewicz-numbers](https://github.com/jasondavies/zarankiewicz-numbers), gives $z(24,24;3,3) = 240$ (2 December 2026) and $z(23,24;3,3) = 230$ (3 December 2026), each with a witness and replayable exhaustive proofs. Both witnesses pass `scripts/check.py`. The exclusions are his, and we have not replayed them. The notes in the code still give the older ranges. *(Updated in v1.1.0: the notes now give his exact values.)*

---

## Version 1.1.0: independent confirmations and a commitment (13 December 2026)

**Four values that others published first, confirmed independently.** None of them is new. What this version adds is evidence that anyone can replay. The details, credits and commands are in [`confirmations/README.md`](confirmations/README.md).

| Value | Published first | Our evidence |
| :--- | :--- | :--- |
| $z(8,24;3,3) = 97$ and $z(9,24;3,3) = 106$ | A. Dunbar's ledger (proofs not public); lower bounds B. Borsik (2025) | exhaustive search with J. Amaro's `orderly` program and with our `z33_exhaust`, equal node counts at every level |
| $z(13,19;3,3) = 120$ | O. Fedorenko (Zenodo 23637633); S. Iordanis (Zenodo 24514126) | the same two programs, 240 chunks each, no SAT solver or linear programming; a 120-one witness |
| $z(17,19;3,3) = 150$ | A. Dunbar's ledger, with a witness | our 150-one witness (seed 2017049 reproduces it); the upper bound follows from J. Davies's $z(17,18;3,3) = 143$ |

**The engine.** [`src/bin/z33_exhaust.rs`](src/bin/z33_exhaust.rs) decides whether an $R \times C$ grid with $T$ or more ones and no $3 \times 3$ block of ones exists. It uses canonical augmentation with its own canonical form (no nauty), integers only, and shares no code with Amaro's program. [`scripts/compare_engines.py`](scripts/compare_engines.py) compares the two programs level by level.

```bash
cargo run --release --bin z33_exhaust -- selftest
python3 scripts/compare_engines.py pair confirmations/z13x19_T121/orderly confirmations/z13x19_T121/exhaust
python3 scripts/compare_engines.py chain confirmations/column24/chain_N24.log --rows 3,4,5,6,7,8,9 --threads 4
```

**A commitment.** [`COMMITMENT.md`](COMMITMENT.md) gives the SHA-256 of two manifests of unpublished material. The first covers upper bounds for $z(m,n;3,3)$ with 13 to 18 rows (statements, certificates, checkers and logs), to be released after outside review. The second covers the integer-refereed results of one run on IBM quantum hardware. When a manifest and its files are released, anyone can check that they are what was committed to on this date.

**Also.** The hunter's frontier notes now give J. Davies's exact values $z(23,24;3,3) = 230$ and $z(24,24;3,3) = 240$, where they gave A. Albayrak's ceiling of 233 and the range 240 to 243; search trajectories are unchanged. `CITATION.cff` now says `type: dataset`, as the Zenodo record does, and `.zenodo.json` carries the record's description. The references below are brought up to date.

---

## Prior Art & References

1. J. Amaro, *"Improved bounds and two exact values for the Zarankiewicz numbers $z(m, n; 3, 3)$"*, [github.com/joaoamaro70/zarankiewicz](https://github.com/joaoamaro70/zarankiewicz) (24 October 2026): lower bounds `150` ($15\times 22$), `156` ($15\times 23$), `158` ($16\times 22$) and `163` ($16\times 23$), the same values as Borsik's earlier table (reference 5).
2. J. Bhan, N. Nobili, S. Raghuraman and P. Langer, *"New Bounds for Zarankiewicz Numbers via Reinforced LLM Evolutionary Search"*, arXiv:2605.01120 (May 2026).
3. A. Saurabh, *"Five improved lower bounds for Zarankiewicz numbers $z(m, n; 3, 3)$"*, arXiv:2608.26603 (August 2026); other cells.
4. J. Davies, *"Exact square and near-square Zarankiewicz numbers for $K_{3,3}$ through order 23"*, preprint hexagon:2611.01224 (November 2026), and [github.com/jasondavies/zarankiewicz-numbers](https://github.com/jasondavies/zarankiewicz-numbers): $z(24,24;3,3) = 240$ (2 December 2026) and $z(23,24;3,3) = 230$ (3 December 2026).
5. B. Borsik, BSc thesis, Budapest University of Technology and Economics (2025); matrices at [github.com/balazsborsik/Zarankiewicz](https://github.com/balazsborsik/Zarankiewicz): lower bounds `150` ($15\times 22$), `156` ($15\times 23$), `158` ($16\times 22$), `163` ($16\times 23$), `168` ($16\times 24$) and `171` ($17\times 23$), in `output/K33/current_results.txt` (last changed 23 December 2025).
6. OEIS Foundation Inc., Sequences [A001198](https://oeis.org/A001198), [A072567](https://oeis.org/A072567), and [A006855](https://oeis.org/A006855).
7. O. Fedorenko, *"The Zarankiewicz number $z(13, 19; 3, 3)$ equals 120: a certified proof"*, Zenodo, [doi:10.5281/zenodo.23637633](https://doi.org/10.5281/zenodo.23637633) (25 October 2026), with witnesses for 13 to 16 rows by 18 to 23 columns.
8. S. Iordanis, Zenodo [24514126](https://doi.org/10.5281/zenodo.24514126) (24 November 2026), [24975650](https://doi.org/10.5281/zenodo.24975650) (8 December 2026), [25012034](https://doi.org/10.5281/zenodo.25012034) (9 December 2026) and [25089051](https://doi.org/10.5281/zenodo.25089051) (11 December 2026), whose titles state $z(13,19;3,3) = 120$, $z(14,19;3,3) = 128$, $z(15,19;3,3) = 136$ and $z(15,20;3,3) \le 142$; the version of 11 December also proves $z(16,18;3,3) \le 139$ and $z(16,19;3,3) \le 145$.
9. A. Dunbar, a ledger of Zarankiewicz values with witnesses, [github.com/iscottyd/zarankiewicz](https://github.com/iscottyd/zarankiewicz) (snapshots of November and December 2026): the first to state $z(8,24;3,3) = 97$, $z(9,24;3,3) = 106$ and $z(17,19;3,3) = 150$.
10. C. D. Montilva Guillen, *"Self-Contained Lean 4 Kernel-Certified Upper and Lower Bounds for Zarankiewicz Numbers $z(m, n; 3, 3)$"*, Zenodo, [doi:10.5281/zenodo.24692101](https://doi.org/10.5281/zenodo.24692101) (30 November 2026).
11. A. Albayrak, *"An independent exclusion of weight 234 on 23 x 24: the Zarankiewicz bound $z(23,24;3,3) \le 233$"*, Zenodo [24734930](https://doi.org/10.5281/zenodo.24734930) (2 December 2026); superseded by Davies's exact value (reference 4).

---

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24665077.svg)](https://doi.org/10.5281/zenodo.24665077)

---

## Repository Layout

```text
green-brierley-trent-polymath/
├── Cargo.toml
├── CITATION.cff
├── COMMITMENT.md                         # v1.1.0: SHA-256 commitments
├── LICENSE
├── README.md
├── clippy.toml
├── .zenodo.json                          # the Zenodo record's metadata
├── confirmations/                        # v1.1.0: replayable logs, see its README
│   ├── column24/                         # z(8,24) = 97 and z(9,24) = 106
│   └── z13x19_T121/                      # z(13,19) <= 120, two programs, 240 chunks each
├── scripts/
│   ├── check.py                          # zero-dependency witness checker
│   ├── compare_engines.py                # our exhaustive search against Amaro's, level by level
│   ├── cross_verify_bs_turyn_frontier.py
│   └── cross_verify_qlp_frontier.py
├── src/
│   └── bin/
│       ├── zarankiewicz_hunter.rs
│       ├── z33_exhaust.rs                # exhaustive search, our own canonical form
│       ├── frontier_metrology.rs
│       ├── qlp_frontier.rs
│       ├── qlp_frontier_v2.rs
│       ├── verify_qlp_frontier.rs
│       ├── verify_bs_turyn_frontier.rs
│       └── schur6_frontier.rs
├── outputs/
│   ├── qlp/                              # calibration lifts and the length-70 search
│   └── z33_adjacent/                     # 16x24 and 17x23
└── witnesses/
    └── z33/
        ├── bsg_z33_13x19_ones120.txt
        ├── bsg_z33_15x22_ones150.txt
        ├── bsg_z33_15x23_ones155.txt
        ├── bsg_z33_16x22_ones157.txt
        ├── bsg_z33_16x23_ones163.txt
        └── bsg_z33_17x19_ones150.txt
```

## License

Released under the [Apache License 2.0](LICENSE).
