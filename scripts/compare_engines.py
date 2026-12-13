#!/usr/bin/env python3
"""Compare our exhaustive search (src/bin/z33_exhaust.rs) with J. Amaro's orderly program, level by level.

    python3 scripts/compare_engines.py chain LOG [--rows 8,9] [--threads N]
    python3 scripts/compare_engines.py pair DIR_A DIR_B
    python3 scripts/compare_engines.py chunks DIR [--threads N]

`chain LOG` re-runs with our engine every run in a chain log of Amaro's program (for example
confirmations/column24/chain_N24.log) that closed without a grid (a proof), or only the runs with
the given numbers of rows, and compares the number of nodes kept at every level. `pair DIR_A DIR_B`
compares two finished chunked runs of the same problem by the two programs, from their logs alone,
with nothing re-run: the programs order the split-level nodes differently, so only the totals over
all chunks must match. `chunks DIR` runs the whole search of a chunked run directory
(config.json, logs/c<i>.log) with our engine in one go and compares its level totals with the sum
over the chunk logs (levels up to the split level are the same in every chunk, so they count once).

The two programs share no code: different canonical forms (nauty there, our own refinement and
search here), different generation code. Both keep one partial grid per isomorphism class, add rows
longest first, and prune with the same two counting bounds, so on the same problem they must visit
the same classes: equal counts at every level are a check on both. Run from the repository root
after `cargo build --release --bin z33_exhaust`. Exit code 0 means every comparison agreed.
"""
import glob
import json
import os
import re
import subprocess
import sys

ENGINE = "./target/release/z33_exhaust"
LEVEL = re.compile(r"level\s+(\d+): nodes (\d+)")


def ours(rows, cols, t, z, threads):
    args = [ENGINE, str(rows), str(cols), str(t), "--threads", str(threads)]
    if z:
        args += ["--z", z]
    out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
    return [int(n) for lvl, n in LEVEL.findall(out)]


def chain(path, rows_wanted, threads):
    same = total = 0
    blocks, cur = [], None
    for line in open(path):
        if line.startswith("$ orderly "):
            cur = [line]
            blocks.append(cur)
        elif cur is not None:
            cur.append(line)
    for b in blocks:
        if any(x.strip() == "FOUND" for x in b):
            continue
        w = b[0].split()
        cols, rows, t, z = int(w[2]), int(w[3]), int(w[4]), w[5]
        if rows_wanted and rows not in rows_wanted:
            continue
        theirs = [int(n) for lvl, n in (LEVEL.match(x).groups() for x in b if LEVEL.match(x)) if int(lvl) > 0]
        mine = ours(rows, cols, t, ",".join(z.split(",")[:-1]), threads)
        total += 1
        ok = mine == theirs
        same += ok
        print(f"{os.path.basename(path)} {rows}x{cols} T={t}: {'same' if ok else 'DIFFERENT'}"
              + f"\n  theirs {theirs}\n  ours   {mine}", flush=True)
    print(f"{same}/{total} proof runs give the same node count at every level")
    return total > 0 and same == total


def totals(d):
    """The config and the level totals of a finished chunked run (None while chunks are missing)."""
    cfg = json.load(open(os.path.join(d, "config.json")))
    tot = {}
    logs = glob.glob(os.path.join(d, "logs", "c*.log"))
    if len(logs) != cfg["W"]:
        print(f"{d}: {len(logs)} of {cfg['W']} chunk logs; compare a finished run")
        return cfg, None
    for f in logs:
        closed = False
        for line in open(f):
            m = LEVEL.match(line)
            if m:
                lvl, n = int(m.group(1)), int(m.group(2))
                tot[lvl] = n if lvl <= cfg["S"] else tot.get(lvl, 0) + n
            if line.startswith(f"final (>= T={cfg['T']}): 0"):
                closed = True
        if not closed:
            print(f"{f}: does not end with a count of 0")
            return cfg, None
    return cfg, [tot[lvl] for lvl in sorted(tot) if lvl > 0]


def chunks(d, threads):
    cfg, theirs = totals(d)
    if theirs is None:
        return False
    z = ",".join(cfg["Z"].split(",")[:-1])
    mine = ours(cfg["F"], cfg["N"], cfg["T"], z, threads)
    ok = mine == theirs
    print(f"{d}: {cfg['F']}x{cfg['N']} T={cfg['T']}, {cfg['W']} chunks: {'same' if ok else 'DIFFERENT'}")
    print(f"  theirs {theirs}\n  ours   {mine}")
    return ok


def pair(a, b):
    ca, ta = totals(a)
    cb, tb = totals(b)
    if ta is None or tb is None:
        return False
    problem = lambda c: (c["F"], c["N"], c["T"], c["Z"], c["S"], c["W"])
    if problem(ca) != problem(cb):
        print(f"{a} and {b} are not the same problem: {problem(ca)} and {problem(cb)}")
        return False
    ok = ta == tb
    print(f"{ca['F']}x{ca['N']} T={ca['T']}, {ca['W']} chunks each, every chunk ending with a count of 0: "
          f"{'same' if ok else 'DIFFERENT'} node totals at every level")
    print(f"  {a}\n    {ta}\n  {b}\n    {tb}")
    return ok


def main():
    args = sys.argv[1:]
    threads = 1
    rows = set()
    if "--threads" in args:
        i = args.index("--threads")
        threads = int(args[i + 1])
        del args[i:i + 2]
    if "--rows" in args:
        i = args.index("--rows")
        rows = {int(x) for x in args[i + 1].split(",")}
        del args[i:i + 2]
    if args[:1] == ["chain"] and len(args) == 2:
        ok = chain(args[1], rows, threads)
    elif args[:1] == ["chunks"] and len(args) == 2:
        ok = chunks(args[1], threads)
    elif args[:1] == ["pair"] and len(args) == 3:
        ok = pair(args[1], args[2])
    else:
        print(__doc__)
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
