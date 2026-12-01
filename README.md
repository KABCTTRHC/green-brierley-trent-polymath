# green-brierley-trent-polymath

Applied mathematics, deterministic integer search, and verifiable engineering from Nottingham, United Kingdom — continuing George Green's self-taught River Trent tradition without the formal degree.

---

## $K_{3,3}$-free witnesses for Zarankiewicz numbers $z(m, n; 3, 3)$

Using a deterministic, **zero-float (`u64` bitmask, integer Q16.16/Q60)** simulated annealing and greedy max-clash repair engine written in Rust (`zarankiewicz_hunter`), we construct four $K_{3,3}$-free binary matrices for the Zarankiewicz problem $z(m, n; 3, 3)$ (the maximum number of $1$s in an $m \times n$ binary matrix containing no $3 \times 3$ all-$1$ submatrix; OEIS [A001198](https://oeis.org/A001198) family).

**Prior work.** These four cells were settled at the same or higher values before this release. J. Amaro published witnesses for $z(15,22;3,3) \ge 150$, $z(15,23;3,3) \ge 156$, $z(16,22;3,3) \ge 158$ and $z(16,23;3,3) \ge 163$ on 24 October 2026 ([joaoamaro70/zarankiewicz](https://github.com/joaoamaro70/zarankiewicz)). Our witnesses are independent constructions by a different method: they equal the best known lower bound for $15 \times 22$ and $16 \times 23$, and fall one short of it for $15 \times 23$ and $16 \times 22$. They do not improve any known bound. An earlier version of this README described them as improvements on bounds attributed to a preprint we have not been able to locate; that claim is withdrawn.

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

Do not trust the solver—verify every witness directly using the standalone Python 3 checker [`check.py`](check.py) (standard library only, no third-party packages):

```bash
# Run built-in positive and counter-example self-tests
python check.py selftest

# Verify all four K_{3,3}-free witnesses
python check.py z33 witnesses/z33/bsg_z33_15x22_ones150.txt
python check.py z33 witnesses/z33/bsg_z33_15x23_ones155.txt
python check.py z33 witnesses/z33/bsg_z33_16x22_ones157.txt
python check.py z33 witnesses/z33/bsg_z33_16x23_ones163.txt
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

## Prior Art & References

1. J. Amaro, *"Improved bounds and two exact values for the Zarankiewicz numbers $z(m, n; 3, 3)$"*, [github.com/joaoamaro70/zarankiewicz](https://github.com/joaoamaro70/zarankiewicz) (24 October 2026): best known lower bounds `150` ($15\times 22$), `156` ($15\times 23$), `158` ($16\times 22$) and `163` ($16\times 23$).
2. J. Bhan, N. Nobili, S. Raghuraman and P. Langer, *"New Bounds for Zarankiewicz Numbers via Reinforced LLM Evolutionary Search"*, arXiv:2605.01120 (May 2026).
3. A. Saurabh, *"Five improved lower bounds for Zarankiewicz numbers $z(m, n; 3, 3)$"*, arXiv:2608.26603 (August 2026); other cells.
4. OEIS Foundation Inc., Sequences [A001198](https://oeis.org/A001198), [A072567](https://oeis.org/A072567), and [A006855](https://oeis.org/A006855).

---

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24665078.svg)](https://doi.org/10.5281/zenodo.24665078)

---

## Repository Layout

```text
green-brierley-trent-polymath/
├── Cargo.toml
├── CITATION.cff
├── LICENSE
├── README.md
├── check.py
├── src/
│   └── bin/
│       └── zarankiewicz_hunter.rs
└── witnesses/
    └── z33/
        ├── bsg_z33_15x22_ones150.txt
        ├── bsg_z33_15x23_ones155.txt
        ├── bsg_z33_16x22_ones157.txt
        └── bsg_z33_16x23_ones163.txt
```

## License

Released under the [Apache License 2.0](LICENSE).
