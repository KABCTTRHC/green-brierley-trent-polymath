# Independent confirmations (version 1.1.0)

Four values of $z(m,n;3,3)$ that other people published first, checked here independently. **None
of them is new.** What this folder adds is evidence that anyone can replay: the logs of two
exhaustive-search programs that share no code, and witnesses that `scripts/check.py` checks.

| Value | Published first | What is here |
| :--- | :--- | :--- |
| $z(8,24;3,3) = 97$ | A. Dunbar's ledger (stated; proof not public); lower bound B. Borsik (2025) | the upper bound by exhaustive search, two programs agreeing at every level |
| $z(9,24;3,3) = 106$ | A. Dunbar's ledger (stated; proof not public); lower bound B. Borsik (2025) | the same |
| $z(13,19;3,3) = 120$ | O. Fedorenko, Zenodo 23637633 (certified proof); S. Iordanis, Zenodo 24514126 | a further proof of the upper bound, by two programs, with no SAT solver and no linear programming |
| $z(17,19;3,3) = 150$ | A. Dunbar's ledger (with a witness) | our own 150-one grid; the upper bound is published |

The two programs:

- **J. Amaro's `orderly`**: canonical augmentation with nauty, `approaches/orderly/orderly.c` at
  commit `d9ce644` of [joaoamaro70/zarankiewicz](https://github.com/joaoamaro70/zarankiewicz)
  (SHA-256 `9d6a6614a2333bcaa4893a37413f1f8b47b8ec46f9d172a773c9ff9967fe7c06`), built unchanged
  against nauty 2.8.8. Its repository states no licence, so it is not copied here.
- **Our `z33_exhaust`** ([`src/bin/z33_exhaust.rs`](../src/bin/z33_exhaust.rs)): canonical
  augmentation with our own canonical form (partition refinement and a search tree with
  automorphism pruning), no nauty, integers only. `cargo run --release --bin z33_exhaust --
  selftest` checks it against brute-force counts and reproduces $z(j,14;3,3)$ for $j = 1$ to 14.

Both keep one partial grid per isomorphism class, add rows longest first, and prune with the same
two counting bounds, so on the same problem they must visit the same classes. Equal node counts at
every level are therefore a check on both programs, not only on the answer.
[`scripts/compare_engines.py`](../scripts/compare_engines.py) makes the comparisons.

## $z(8,24;3,3) = 97$ and $z(9,24;3,3) = 106$

[`column24/chain_N24.log`](column24/chain_N24.log) is the descending chain for 24 columns, run
with Amaro's program on 3 December 2026. For each number of rows $j$ it starts at the density bound
$\lfloor z(j-1,24) \cdot j/(j-1) \rfloor$ and lowers the target $T$ until it finds a grid. Every
target it rejects is an exhaustive proof that no $j \times 24$ grid with $T$ ones exists, given the
values for fewer rows. It gives $z(j,24;3,3)$ for $j = 1$ to 10: 24, 48, 50, 56, 68, 77, 87, 97, 106,
116. For 8 rows it rejects 99 and 98 and finds 97; for 9 rows it rejects 109, 108 and 107 and finds
106. The grids it found are in [`column24/grids/`](column24/grids/).

[`column24/ours_rows3_9.log`](column24/ours_rows3_9.log): our engine re-ran every proof run of the
chain for 3 to 9 rows and visited the same number of partial grids at every level as Amaro's
program, in every run.

```bash
cargo build --release --bin z33_exhaust
python3 scripts/compare_engines.py chain confirmations/column24/chain_N24.log --rows 3,4,5,6,7,8,9 --threads 4
python3 scripts/check.py z33 confirmations/column24/grids/z33_8x24_ones97.txt
python3 scripts/check.py z33 confirmations/column24/grids/z33_9x24_ones106.txt
```

**Credit.** Both values were stated first in A. Dunbar's ledger
([iscottyd/zarankiewicz](https://github.com/iscottyd/zarankiewicz)): $8 \times 24 = 97$ in the
snapshot labelled 20 November 2026 (public since 2 December), $9 \times 24 = 106$ in the snapshot
labelled 23 November (public since 6 December). Its proofs are not in the public repository. The
lower bounds 97 and 106 are in B. Borsik's table (2025). From the other published values alone the
ceilings were 98 (the triple-counting bound) and 107 (deleting a column from $z(9,23;3,3) = 103$).

## $z(13,19;3,3) = 120$, a further check

O. Fedorenko proved this first (Zenodo
[23637633](https://doi.org/10.5281/zenodo.23637633), 25 October 2026) with SAT proofs and Farkas
certificates, and S. Iordanis gave another proof (Zenodo
[24514126](https://doi.org/10.5281/zenodo.24514126), 24 November 2026). Here the upper bound is
checked once more, by exhaustive generation with no SAT solver and no linear programming: there is
no $13 \times 19$ grid with 121 ones.

- [`z13x19_T121/orderly/`](z13x19_T121/orderly/): Amaro's program, the search split into 240
  chunks (`-s 4 240 i`; chunk $i$ takes the level-4 nodes whose index is $i \bmod 240$), 73.3
  CPU-hours, finished 4 December 2026.
- [`z13x19_T121/exhaust/`](z13x19_T121/exhaust/): our engine on the same split
  (`--split 4 240 i`), 20.1 CPU-hours, finished 4 December 2026.
- Every one of the 480 chunk logs ends `final (>= T=121): 0`. Summed over the chunks, the two
  programs visit the same number of partial grids at every level, about 12.4 billion in all:
  [`z13x19_T121/pair.log`](z13x19_T121/pair.log).

The search prunes with $z(j,19;3,3) \le Z_j$ for $j = 1$ to 12 (`Z` in each `config.json`). Those
bounds are published values, and they were re-established here with both programs:
[`z13x19_T121/bounds/chain_N19.log`](z13x19_T121/bounds/chain_N19.log) is Amaro's program for
$j \le 11$, and our engine re-runs all 34 of its proof runs with the same counts at every level
([`z13x19_T121/bounds/ours_chain_N19.log`](z13x19_T121/bounds/ours_chain_N19.log));
[`z13x19_T121/bounds/orderly_12x19_T115/`](z13x19_T121/bounds/orderly_12x19_T115/) (240 chunks)
proves $z(12,19;3,3) \le 114$, and our engine's single run of the same search visits the same
number of grids at every level
([`z13x19_T121/bounds/ours_12x19_T115.log`](z13x19_T121/bounds/ours_12x19_T115.log)). The
120-one witness is [`../witnesses/z33/bsg_z33_13x19_ones120.txt`](../witnesses/z33/bsg_z33_13x19_ones120.txt),
found by `zarankiewicz_hunter`.

```bash
python3 scripts/compare_engines.py pair confirmations/z13x19_T121/orderly confirmations/z13x19_T121/exhaust
python3 scripts/compare_engines.py chain confirmations/z13x19_T121/bounds/chain_N19.log
python3 scripts/compare_engines.py chunks confirmations/z13x19_T121/bounds/orderly_12x19_T115
# one chunk of the 13 x 19 search with our engine (minutes); compare with exhaust/logs/c0.log
./target/release/z33_exhaust 13 19 121 --z 19,38,40,46,57,64,72,81,89,98,106,114 --split 4 240 0
# the same chunk with Amaro's program, built from his repository
orderly 19 13 121 19,38,40,46,57,64,72,81,89,98,106,114,999 -s 4 240 0
```

## $z(17,19;3,3) = 150$

[`../witnesses/z33/bsg_z33_17x19_ones150.txt`](../witnesses/z33/bsg_z33_17x19_ones150.txt) is a
$17 \times 19$ grid with 150 ones, found on 3 December 2026 by `zarankiewicz_hunter` (32 runs of
300,000 sweeps, seeds 2017019 to 2017050; seed 2017049 found it) and committed on 4 December. The
upper bound is published: deleting a column from J. Davies's $z(17,18;3,3) = 143$ gives
$\lfloor 143 \cdot 19/18 \rfloor = 150$.

**Credit.** A. Dunbar's ledger states $z(17,19;3,3) = 150$ first, with a witness (snapshot labelled
23 November 2026, public since 6 December). The best value in Borsik's table was 149.

```bash
python3 scripts/check.py z33 witnesses/z33/bsg_z33_17x19_ones150.txt
# reproduces the file byte for byte (about 30 s on one core)
cargo run --release --bin zarankiewicz_hunter -- z33 --rows 17 --cols 19 --runs 1 --sweeps 300000 --reheats 8 --seed 2017049 --out-prefix repro
```
