#!/usr/bin/env python3
"""
Standalone, zero-dependency mathematical witness verifier for Brierley Sovereign Group.
Supports:
  - `c4`  : Undirected C4-free graphs ex(n, C4) (.txt edge list or .g6 Graph6)
  - `z22` : Zarankiewicz K_{2,2}-free m x n binary matrices z(m, n; 2, 2) (OEIS A072567)
  - `z23` : Zarankiewicz K_{2,3}-free m x n binary matrices z(m, n; 2, 3) (OEIS A006613)
  - `z33` : Zarankiewicz K_{3,3}-free m x n binary matrices z(m, n; 3, 3) (OEIS A001198)
  - `selftest` : Runs positive and negative (injected cycle/submatrix) checks.

Exit code 0 = VALID witness; Exit code 1 = INVALID / violation found.
"""

import hashlib
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode_graph6(line: str):
    s = line.strip()
    if s.startswith(">>graph6<<"):
        s = s[len(">>graph6<<"):]
    if not s:
        raise ValueError("Empty Graph6 input")
    n = ord(s[0]) - 63
    if n < 1 or n > 62:
        raise ValueError(f"Only 1 <= n <= 62 single-byte Graph6 supported (got n={n})")
    bits = []
    for ch in s[1:]:
        val = ord(ch) - 63
        if val < 0 or val > 63:
            raise ValueError(f"Invalid Graph6 byte {ch!r}")
        for shift in (5, 4, 3, 2, 1, 0):
            bits.append((val >> shift) & 1)
    edges = []
    idx = 0
    for j in range(1, n):
        for i in range(j):
            if idx >= len(bits):
                raise ValueError("Truncated Graph6 payload")
            if bits[idx]:
                edges.append((i, j))
            idx += 1
    return n, edges


def load_edge_list(text: str, expected_n: int | None = None):
    edges = []
    seen = set()
    max_v = -1
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"Line {lineno}: expected 'u v', got {raw!r}")
        u, v = int(parts[0]), int(parts[1])
        if u < 0 or v < 0:
            raise ValueError(f"Line {lineno}: negative vertex index ({u}, {v})")
        if u == v:
            raise ValueError(f"Line {lineno}: self-loop ({u}, {v})")
        a, b = (u, v) if u < v else (v, u)
        if (a, b) in seen:
            raise ValueError(f"Line {lineno}: duplicate edge ({a}, {b})")
        seen.add((a, b))
        edges.append((a, b))
        if b > max_v:
            max_v = b
    n = expected_n if expected_n is not None else (max_v + 1)
    if max_v >= n:
        raise ValueError(f"Vertex index {max_v} out of range for n={n}")
    return n, edges


def verify_c4_graph(n: int, edges: list[tuple[int, int]]):
    adj = [0] * n
    for u, v in edges:
        if u == v or u < 0 or v < 0 or u >= n or v >= n:
            return False, f"Invalid edge ({u}, {v})"
        if (adj[u] >> v) & 1:
            return False, f"Duplicate edge ({u}, {v})"
        adj[u] |= 1 << v
        adj[v] |= 1 << u

    c4_double = 0
    first_c4 = None
    for u in range(n):
        au = adj[u]
        for v in range(u + 1, n):
            common = au & adj[v]
            k = common.bit_count()
            if k >= 2:
                c4_double += k * (k - 1) // 2
                if first_c4 is None:
                    nbrs = [w for w in range(n) if (common >> w) & 1]
                    first_c4 = (u, nbrs[0], v, nbrs[1])

    degs = [adj[u].bit_count() for u in range(n)]
    hist = sorted({d: degs.count(d) for d in set(degs)}.items())
    tris = sum((adj[u] & adj[v]).bit_count() for u, v in edges) // 3
    info = {
        "vertices": n,
        "edges": len(edges),
        "c4_count": c4_double // 2,
        "triangles": tris,
        "deg_min": min(degs) if degs else 0,
        "deg_max": max(degs) if degs else 0,
        "deg_hist": hist,
        "first_c4": first_c4,
    }
    return c4_double == 0, info


def load_binary_matrix(text: str):
    rows = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        compact = line.replace(" ", "").replace(",", "")
        if any(ch not in ("0", "1") for ch in compact):
            raise ValueError(f"Line {lineno}: expected only 0/1 entries")
        rows.append(compact)
    if not rows:
        raise ValueError("Empty matrix file")
    m = len(rows)
    n = len(rows[0])
    if any(len(r) != n for r in rows):
        raise ValueError("Inconsistent row lengths in binary matrix")
    row_bits = [int(r[::-1], 2) for r in rows]
    ones = sum(rb.bit_count() for rb in row_bits)
    return m, n, row_bits, ones


def verify_zarankiewicz(m: int, n: int, row_bits: list[int], s: int, t: int):
    violations = 0
    first_witness = None
    if s == 2:
        for r1 in range(m):
            for r2 in range(r1 + 1, m):
                common = row_bits[r1] & row_bits[r2]
                k = common.bit_count()
                if k >= t:
                    if t == 2:
                        violations += k * (k - 1) // 2
                    elif t == 3:
                        violations += k * (k - 1) * (k - 2) // 6
                    if first_witness is None:
                        cols = [c for c in range(n) if (common >> c) & 1][:t]
                        first_witness = ((r1, r2), tuple(cols))
    elif s == 3 and t == 3:
        for r1 in range(m):
            for r2 in range(r1 + 1, m):
                m12 = row_bits[r1] & row_bits[r2]
                if m12.bit_count() < 3:
                    continue
                for r3 in range(r2 + 1, m):
                    common = m12 & row_bits[r3]
                    k = common.bit_count()
                    if k >= 3:
                        violations += k * (k - 1) * (k - 2) // 6
                        if first_witness is None:
                            cols = [c for c in range(n) if (common >> c) & 1][:3]
                            first_witness = ((r1, r2, r3), tuple(cols))
    else:
        raise ValueError(f"Unsupported forbidden K_{{{s},{t}}}")

    rdegs = [rb.bit_count() for rb in row_bits]
    cdegs = [sum((rb >> c) & 1 for rb in row_bits) for c in range(n)]
    info = {
        "rows": m,
        "cols": n,
        "ones": sum(rdegs),
        "forbidden": f"K_{s},{t}",
        "violations": violations,
        "row_deg_range": (min(rdegs), max(rdegs)),
        "col_deg_range": (min(cdegs), max(cdegs)),
        "first_violation": first_witness,
    }
    return violations == 0, info


def run_selftest() -> int:
    # 1. Valid C4-free graph (K_3 + leaf = 4v, 4e) vs invalid C_4 (4v, 4e cycle)
    ok1, info1 = verify_c4_graph(4, [(0, 1), (1, 2), (2, 0), (2, 3)])
    ok2, info2 = verify_c4_graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    assert ok1 and info1["c4_count"] == 0
    assert (not ok2) and info2["c4_count"] == 1

    # 2. Valid Z(4,4;2,2) = 9 vs invalid 10 ones
    m_ok = [0b0111, 0b1010, 0b1100, 0b1001]
    ok3, info3 = verify_zarankiewicz(4, 4, m_ok, 2, 2)
    assert ok3 and info3["ones"] == 9 and info3["violations"] == 0
    m_bad = [0b1111, 0b1010, 0b1100, 0b1001]
    ok4, info4 = verify_zarankiewicz(4, 4, m_bad, 2, 2)
    assert (not ok4) and info4["violations"] >= 1

    # 3. Valid Z(4,4;3,3) = 13 (missing 3 diagonal entries) vs invalid 14
    z3_ok = [0b1110, 0b1101, 0b1011, 0b1111]
    ok5, info5 = verify_zarankiewicz(4, 4, z3_ok, 3, 3)
    assert ok5 and info5["ones"] == 13 and info5["violations"] == 0
    z3_bad = [0b1111, 0b1101, 0b1011, 0b1111]
    ok6, info6 = verify_zarankiewicz(4, 4, z3_bad, 3, 3)
    assert (not ok6) and info6["violations"] >= 1

    print("SELFTEST PASS: positive and counter-test checks all behaved as expected.")
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage:\n"
              "  python check.py c4  <witness.txt|witness.g6> [expected_n]\n"
              "  python check.py z22 <matrix.txt>\n"
              "  python check.py z23 <matrix.txt>\n"
              "  python check.py z33 <matrix.txt>\n"
              "  python check.py selftest")
        return 2

    mode = sys.argv[1].lower()
    if mode == "selftest":
        return run_selftest()

    if len(sys.argv) < 3:
        print("Error: missing witness file path")
        return 2

    path = Path(sys.argv[2])
    if not path.exists():
        print(f"Error: file not found: {path}")
        return 2

    digest = sha256_file(path)
    text = path.read_text(encoding="utf-8")

    if mode == "c4":
        expected_n = int(sys.argv[3]) if len(sys.argv) >= 4 else None
        if path.suffix.lower() == ".g6":
            n, edges = decode_graph6(text)
            if expected_n is not None and n != expected_n:
                print(f"FAIL: Graph6 has n={n}, expected {expected_n}")
                return 1
        else:
            n, edges = load_edge_list(text, expected_n)
        ok, info = verify_c4_graph(n, edges)
        print(f"FILE      : {path.name}")
        print(f"SHA-256   : {digest}")
        print(f"RESULT    : {'VALID C4-FREE GRAPH' if ok else 'INVALID (CONTAINS C4)'}")
        print(f"VERTICES  : {info['vertices']}  |  EDGES: {info['edges']}  |  C4s: {info['c4_count']}  |  TRIANGLES: {info['triangles']}")
        print(f"DEGREES   : min={info['deg_min']} max={info['deg_max']} hist={info['deg_hist']}")
        if not ok:
            print(f"VIOLATION : C4 cycle {info['first_c4']}")
        return 0 if ok else 1

    if mode in ("z22", "z23", "z33"):
        s, t = (2, 2) if mode == "z22" else ((2, 3) if mode == "z23" else (3, 3))
        m, n, row_bits, _ = load_binary_matrix(text)
        ok, info = verify_zarankiewicz(m, n, row_bits, s, t)
        print(f"FILE      : {path.name}")
        print(f"SHA-256   : {digest}")
        print(f"RESULT    : {'VALID ' + info['forbidden'] + '-FREE MATRIX' if ok else 'INVALID (CONTAINS ' + info['forbidden'] + ')'}")
        print(f"SHAPE     : {info['rows']} x {info['cols']}  |  ONES: {info['ones']}  |  VIOLATIONS: {info['violations']}")
        print(f"DEGREES   : rows={info['row_deg_range']}  cols={info['col_deg_range']}")
        if not ok:
            print(f"VIOLATION : rows={info['first_violation'][0]} cols={info['first_violation'][1]}")
        return 0 if ok else 1

    print(f"Unknown mode: {mode}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
