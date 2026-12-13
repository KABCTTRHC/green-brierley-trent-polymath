//! `z33_exhaust`: our own exhaustive search for z(m,n;3,3) ceilings, written to check published
//! values independently (`confirmations/README.md`). It shares no code with J. Amaro's orderly
//! program and uses no nauty.
//!
//! It decides whether an R × C 0/1 grid with T or more ones and no 3 × 3 block of ones exists,
//! by McKay's canonical augmentation (B. D. McKay, *Isomorph-free exhaustive generation*,
//! J. Algorithms 26 (1998) 306–324). The grid is built one row at a time. Each isomorphism
//! class of partial grids (rows and columns permuted freely) is visited exactly once:
//!
//! * a row may be added only if it is no longer than any row already there, so rows arrive
//!   longest first;
//! * a child P + r is kept only if r lies in the same automorphism orbit as the child's
//!   canonical deletion row (the shortest row with the highest canonical position), so each
//!   class comes from one parent class; children of one parent that turn out isomorphic are
//!   merged by their canonical form;
//! * new rows are tried only up to permutations of columns that the parent cannot tell apart
//!   (ones go to the first columns of each class of identical columns).
//!
//! The canonical form is our own: partition refinement on the bipartite graph of rows and
//! columns, then a search tree over individualised vertices with automorphism pruning; the
//! largest leaf certificate is canonical, and the automorphisms met on the way give the orbits.
//!
//! A branch is cut when the grid can no longer reach T, by two counting bounds. Rows come longest
//! first, so the first j rows hold at most min(what the rows so far allow, Z(j)) ones and every
//! later row is at most that divided by j, while any m of the rows still to come hold at most
//! Z(m); and three rows share at most two columns, so in the finished grid the column sums c
//! satisfy Σ C(c,3) ≤ 2·C(R,3), which caps how many ones can still be added. The
//! values Z(j) are assumptions, z(j, C) ≤ Z(j), that the caller must have proved; 999 or a
//! missing value means none.
//!
//! New rows are listed with bitsets. A new row may take at most two columns of each pairwise
//! intersection of the rows so far that has three or more columns; the row is built column by
//! column, and a column is barred as soon as an intersection it lies in has two. From five rows
//! on, a node also keeps a pool: every row the intersections allow, of every length its children
//! may need. A child's pool is its parent's pool less the rows its new row rules out, so deep in
//! the search rows are filtered rather than listed again. However they were found, the children
//! are put in the order of the class-by-class listing (count vectors ascending), so the counts,
//! and how a run splits into chunks, do not depend on the listing; the tests compare the two.
//!
//! ```text
//! z33_exhaust R C T [--z Z1,..,Z(R-1)] [--split S W I] [--count] [--out FILE] [--threads N]
//! z33_exhaust brute R C T        labelled count by plain enumeration, for checking
//! z33_exhaust selftest           the checks below, then exit 0 or 1
//! ```
//!
//! Every run prints, per level, the nodes kept, the candidate rows tried and the canonical
//! forms computed, then `final (>= T=…): N`. Two runs of the same problem must print the same
//! counts. With `--count` it counts the classes of complete grids and also their labelled total
//! Σ R!·C!/|Aut|, which must equal what `brute` counts; `selftest` checks that on many small
//! problems, and reproduces the exact values z(j,14) for j = 1..14.
//!
//! Integers only; no unsafe code.

#![forbid(unsafe_code)]
#![deny(clippy::float_arithmetic)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::collections::HashSet;
use std::fmt::Write as _;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use rayon::prelude::*;

/// Most rows or columns a grid may have here (row masks are u32).
const MAXN: usize = 32;
const NO_BOUND: u32 = 999;

// ============================================================================
// Ordered partitions of up to 32 points
// ============================================================================

#[derive(Clone, Copy)]
struct Part {
    n: usize,
    /// The points, in partition order.
    lab: [u8; MAXN],
    /// `start[p]` is the first position of the cell that holds position `p`.
    start: [u8; MAXN],
}

impl Part {
    fn unit(n: usize) -> Part {
        let mut lab = [0u8; MAXN];
        for (i, l) in lab.iter_mut().enumerate().take(n) {
            *l = i as u8;
        }
        Part { n, lab, start: [0u8; MAXN] }
    }

    fn cell_end(&self, s: usize) -> usize {
        let mut e = s + 1;
        while e < self.n && self.start[e] as usize == s {
            e += 1;
        }
        e
    }

    fn first_nonsingleton(&self) -> Option<(usize, usize)> {
        let mut s = 0;
        while s < self.n {
            let e = self.cell_end(s);
            if e - s > 1 {
                return Some((s, e));
            }
            s = e;
        }
        None
    }

    /// Sorts the cell [s, e) by `key` (ascending, stable) and splits it where the key changes.
    /// Writes the starts of the resulting cells to `starts` and returns how many there are
    /// (0 when the cell did not split).
    fn split_by(&mut self, s: usize, e: usize, key: &[u8; MAXN], starts: &mut [u8; MAXN]) -> usize {
        let first = key[self.lab[s] as usize];
        if (s + 1..e).all(|p| key[self.lab[p] as usize] == first) {
            return 0;
        }
        // insertion sort of lab[s..e] by key
        for i in s + 1..e {
            let x = self.lab[i];
            let kx = key[x as usize];
            let mut j = i;
            while j > s && key[self.lab[j - 1] as usize] > kx {
                self.lab[j] = self.lab[j - 1];
                j -= 1;
            }
            self.lab[j] = x;
        }
        starts[0] = s as u8;
        let mut n = 1;
        let mut cur = s;
        for p in s + 1..e {
            if key[self.lab[p] as usize] != key[self.lab[p - 1] as usize] {
                cur = p;
                starts[n] = p as u8;
                n += 1;
            }
            self.start[p] = cur as u8;
        }
        n
    }

    /// Makes `v` (in the cell [s, e)) a cell of its own, placed first.
    fn individualise(&mut self, s: usize, e: usize, v: u8) {
        let p = (s..e).find(|&p| self.lab[p] == v).unwrap_or(s);
        self.lab.swap(s, p);
        self.start[s] = s as u8;
        for q in s + 1..e {
            self.start[q] = (s + 1) as u8;
        }
    }
}

// ============================================================================
// Canonical form of a grid under row and column permutations
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Row = 0,
    Col = 1,
}

/// Cells waiting to be used as splitters: each (side, start) at most once at a time, so 64
/// slots are enough.
struct Queue {
    items: [(Side, u8); 2 * MAXN],
    head: usize,
    len: usize,
    pending: [[bool; MAXN]; 2],
}

impl Queue {
    fn new() -> Queue {
        Queue { items: [(Side::Row, 0); 2 * MAXN], head: 0, len: 0, pending: [[false; MAXN]; 2] }
    }
    fn push(&mut self, side: Side, start: usize) {
        let flag = &mut self.pending[side as usize][start];
        if !*flag {
            *flag = true;
            self.items[(self.head + self.len) % (2 * MAXN)] = (side, start as u8);
            self.len += 1;
        }
    }
    fn pop(&mut self) -> Option<(Side, usize)> {
        if self.len == 0 {
            return None;
        }
        let (side, start) = self.items[self.head];
        self.head = (self.head + 1) % (2 * MAXN);
        self.len -= 1;
        self.pending[side as usize][start as usize] = false;
        Some((side, start as usize))
    }
}

/// Refines both partitions to the coarsest equitable pair, starting from the queued cells.
fn refine(rows: &[u32], rp: &mut Part, cp: &mut Part, queue: &mut Queue) {
    let mut starts = [0u8; MAXN];
    while let Some((side, s)) = queue.pop() {
        match side {
            Side::Col => {
                let e = cp.cell_end(s);
                let w: u32 = (s..e).fold(0, |m, p| m | 1u32 << cp.lab[p]);
                let mut key = [0u8; MAXN];
                for (v, row) in rows.iter().enumerate() {
                    key[v] = (row & w).count_ones() as u8;
                }
                let mut x = 0;
                while x < rp.n {
                    let xe = rp.cell_end(x);
                    if xe - x > 1 {
                        let n = rp.split_by(x, xe, &key, &mut starts);
                        for &ns in &starts[..n] {
                            queue.push(Side::Row, ns as usize);
                        }
                    }
                    x = xe;
                }
            }
            Side::Row => {
                let e = rp.cell_end(s);
                let mut key = [0u8; MAXN];
                for p in s..e {
                    let mut m = rows[rp.lab[p] as usize];
                    while m != 0 {
                        key[m.trailing_zeros() as usize] += 1;
                        m &= m - 1;
                    }
                }
                let mut y = 0;
                while y < cp.n {
                    let ye = cp.cell_end(y);
                    if ye - y > 1 {
                        let n = cp.split_by(y, ye, &key, &mut starts);
                        for &ns in &starts[..n] {
                            queue.push(Side::Col, ns as usize);
                        }
                    }
                    y = ye;
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Leaf {
    cert: [u32; MAXN],
    rlab: [u8; MAXN],
    clab: [u8; MAXN],
}

struct Aut {
    rows: [u8; MAXN],
    cols: [u8; MAXN],
}

/// The deepest a search path can go: one individualised vertex per row and column.
const MAXPATH: usize = 2 * MAXN;

struct Labeller<'a> {
    rows: &'a [u32],
    k: usize,
    c: usize,
    first: Option<Leaf>,
    best: Option<Leaf>,
    first_path: [(Side, u8); MAXPATH],
    first_len: usize,
    auts: Vec<Aut>,
}

fn certificate(rows: &[u32], rp: &Part, cp: &Part, k: usize, c: usize) -> [u32; MAXN] {
    let mut colpos = [0u8; MAXN];
    for j in 0..c {
        colpos[cp.lab[j] as usize] = j as u8;
    }
    let mut cert = [0u32; MAXN];
    for i in 0..k {
        let mut m = rows[rp.lab[i] as usize];
        let mut out = 0u32;
        while m != 0 {
            out |= 1u32 << colpos[m.trailing_zeros() as usize];
            m &= m - 1;
        }
        cert[i] = out;
    }
    cert
}

fn uf_find(parent: &mut [u8; MAXN], x: u8) -> u8 {
    let mut r = x;
    while parent[r as usize] != r {
        r = parent[r as usize];
    }
    let mut y = x;
    while parent[y as usize] != r {
        let next = parent[y as usize];
        parent[y as usize] = r;
        y = next;
    }
    r
}

fn uf_union(parent: &mut [u8; MAXN], a: u8, b: u8) {
    let (ra, rb) = (uf_find(parent, a), uf_find(parent, b));
    if ra != rb {
        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
        parent[hi as usize] = lo;
    }
}

impl Labeller<'_> {
    fn fixes(a: &Aut, path: &[(Side, u8)]) -> bool {
        path.iter().all(|&(side, v)| match side {
            Side::Row => a.rows[v as usize] == v,
            Side::Col => a.cols[v as usize] == v,
        })
    }

    fn leaf(&mut self, rp: &Part, cp: &Part, path: &[(Side, u8)]) {
        let leaf = Leaf { cert: certificate(self.rows, rp, cp, self.k, self.c), rlab: rp.lab, clab: cp.lab };
        let k = self.k;
        let (Some(first), Some(best)) = (self.first, self.best) else {
            self.first = Some(leaf);
            self.best = Some(leaf);
            self.first_path[..path.len()].copy_from_slice(path);
            self.first_len = path.len();
            return;
        };
        let aut_from = |a: &Leaf, b: &Leaf, k: usize, c: usize| {
            let mut rows = [0u8; MAXN];
            let mut cols = [0u8; MAXN];
            for i in 0..k {
                rows[a.rlab[i] as usize] = b.rlab[i];
            }
            for j in 0..c {
                cols[a.clab[j] as usize] = b.clab[j];
            }
            Aut { rows, cols }
        };
        if leaf.cert[..k] == first.cert[..k] {
            self.auts.push(aut_from(&first, &leaf, k, self.c));
        } else if leaf.cert[..k] == best.cert[..k] {
            self.auts.push(aut_from(&best, &leaf, k, self.c));
        } else if leaf.cert[..k] > best.cert[..k] {
            self.best = Some(leaf);
        }
    }

    /// Explores the search tree below the partition pair (rp, cp), reached by `path[..depth]`.
    fn search(&mut self, rp: Part, cp: Part, path: &mut [(Side, u8); MAXPATH], depth: usize) {
        let (side, s, e) = match (rp.first_nonsingleton(), cp.first_nonsingleton()) {
            (Some((s, e)), _) => (Side::Row, s, e),
            (None, Some((s, e))) => (Side::Col, s, e),
            (None, None) => {
                self.leaf(&rp, &cp, &path[..depth]);
                return;
            }
        };
        let mut cell = [0u8; MAXN];
        let n = e - s;
        cell[..n].copy_from_slice(match side {
            Side::Row => &rp.lab[s..e],
            Side::Col => &cp.lab[s..e],
        });
        let cell = &cell[..n];
        let mut tried = [0u8; MAXN];
        let mut nt = 0;
        for &v in cell {
            // Skip v if an automorphism fixing the path maps an explored vertex onto it.
            let mut parent = [0u8; MAXN];
            for (i, p) in parent.iter_mut().enumerate() {
                *p = i as u8;
            }
            for a in self.auts.iter().filter(|a| Self::fixes(a, &path[..depth])) {
                let perm = match side {
                    Side::Row => &a.rows,
                    Side::Col => &a.cols,
                };
                for &x in cell {
                    uf_union(&mut parent, x, perm[x as usize]);
                }
            }
            let rv = uf_find(&mut parent, v);
            if tried[..nt].iter().any(|&t| uf_find(&mut parent, t) == rv) {
                continue;
            }
            tried[nt] = v;
            nt += 1;
            let (mut r2, mut c2) = (rp, cp);
            let mut queue = Queue::new();
            match side {
                Side::Row => {
                    r2.individualise(s, e, v);
                    queue.push(Side::Row, s);
                }
                Side::Col => {
                    c2.individualise(s, e, v);
                    queue.push(Side::Col, s);
                }
            }
            refine(self.rows, &mut r2, &mut c2, &mut queue);
            path[depth] = (side, v);
            self.search(r2, c2, path, depth + 1);
        }
    }
}

/// The canonical form of a grid, how its rows map to it, and its row orbits.
struct Canon {
    /// The canonical grid: the merged rows in canonical order, then the class sizes in canonical
    /// column order (zeros after). The search keeps grids as built and does not need it; the
    /// tests compare it.
    #[allow(dead_code)]
    cert: [u32; MAXPATH],
    /// The canonical position of each input row.
    row_pos: [u8; MAXN],
    /// A representative of each input row's automorphism orbit (equal means same orbit).
    row_orbit: [u8; MAXN],
    /// |Aut|, from the orbits along the first path of the search.
    aut_order: u128,
    /// The automorphisms met in the search; they generate Aut.
    auts: Vec<Aut>,
}

fn canon(rows: &[u32], c: usize) -> Canon {
    let k = rows.len();
    // Identical columns are interchangeable, and every swap of two of them is an automorphism.
    // The search would have to discover each such swap; instead, merge each class of identical
    // columns into one column coloured by its size, label that, and put the swaps back after.
    let mut col_vec = [0u32; MAXN];
    for (i, row) in rows.iter().enumerate() {
        for (col, cv) in col_vec.iter_mut().enumerate().take(c) {
            *cv |= (row >> col & 1) << i;
        }
    }
    // the classes as column masks, in order of their first column
    let mut class_cols = [0u32; MAXN];
    let mut class_vec = [0u32; MAXN];
    let mut nc = 0usize;
    for col in 0..c {
        match class_vec[..nc].iter().position(|&v| v == col_vec[col]) {
            Some(j) => class_cols[j] |= 1 << col,
            None => {
                class_vec[nc] = col_vec[col];
                class_cols[nc] = 1 << col;
                nc += 1;
            }
        }
    }
    let mut red = [0u32; MAXN];
    for (rd, row) in red.iter_mut().zip(rows.iter()) {
        *rd = (0..nc).fold(0u32, |m, j| m | (u32::from(row & class_cols[j] != 0) << j));
    }
    let red = &red[..k];
    let mult = |j: usize| class_cols[j].count_ones() as u8;

    let mut rp = Part::unit(k);
    let mut cp = Part::unit(nc);
    let mut queue = Queue::new();
    queue.push(Side::Row, 0);
    // columns start in cells of equal class size, smallest size first
    let mut order_cols = [0u8; MAXN];
    for (j, o) in order_cols.iter_mut().enumerate().take(nc) {
        *o = j as u8;
    }
    order_cols[..nc].sort_by_key(|&j| mult(j as usize));
    cp.lab[..nc].copy_from_slice(&order_cols[..nc]);
    let mut cell_start = 0;
    for p in 0..nc {
        if p > 0 && mult(cp.lab[p] as usize) != mult(cp.lab[p - 1] as usize) {
            cell_start = p;
        }
        cp.start[p] = cell_start as u8;
    }
    let mut p = 0;
    while p < nc {
        queue.push(Side::Col, p);
        p = cp.cell_end(p);
    }
    refine(red, &mut rp, &mut cp, &mut queue);
    let mut lab = Labeller { rows: red, k, c: nc, first: None, best: None, first_path: [(Side::Row, 0); MAXPATH], first_len: 0, auts: Vec::new() };
    let mut path = [(Side::Row, 0u8); MAXPATH];
    lab.search(rp, cp, &mut path, 0);
    let best = lab.best.unwrap_or(Leaf { cert: [0; MAXN], rlab: rp.lab, clab: cp.lab });
    let mut row_pos = [0u8; MAXN];
    for i in 0..k {
        row_pos[best.rlab[i] as usize] = i as u8;
    }
    let mut parent = [0u8; MAXN];
    for (i, p) in parent.iter_mut().enumerate() {
        *p = i as u8;
    }
    for a in &lab.auts {
        for v in 0..k {
            uf_union(&mut parent, v as u8, a.rows[v]);
        }
    }
    let mut row_orbit = [0u8; MAXN];
    for v in 0..k {
        row_orbit[v] = uf_find(&mut parent, v as u8);
    }
    // |Aut| of the merged grid: product over the first path of the orbit of each
    // individualised vertex under the automorphisms that fix the vertices before it.
    let mut order: u128 = 1;
    for i in 0..lab.first_len {
        let (side, v) = lab.first_path[i];
        let prefix = &lab.first_path[..i];
        let n = if side == Side::Row { k } else { nc };
        let mut par = [0u8; MAXN];
        for (j, p) in par.iter_mut().enumerate() {
            *p = j as u8;
        }
        for a in lab.auts.iter().filter(|a| Labeller::fixes(a, prefix)) {
            let perm = if side == Side::Row { &a.rows } else { &a.cols };
            for x in 0..n {
                uf_union(&mut par, x as u8, perm[x]);
            }
        }
        let rv = uf_find(&mut par, v);
        let size = (0..n).filter(|&x| uf_find(&mut par, x as u8) == rv).count() as u128;
        order = order.saturating_mul(size);
    }
    // ... times the swaps inside each class of identical columns.
    for &cc in &class_cols[..nc] {
        order = order.saturating_mul(factorial(cc.count_ones() as usize));
    }
    // Automorphisms on the real columns: the i-th column of class j goes to the i-th column of
    // the class it is mapped to (automorphisms keep class sizes).
    let auts: Vec<Aut> = lab
        .auts
        .iter()
        .map(|a| {
            let mut cols = [0u8; MAXN];
            for (j, &cc) in class_cols[..nc].iter().enumerate() {
                let (mut from, mut to) = (cc, class_cols[a.cols[j] as usize]);
                while from != 0 {
                    let col = from.trailing_zeros() as usize;
                    cols[col] = if to != 0 { to.trailing_zeros() as u8 } else { col as u8 };
                    from &= from - 1;
                    to &= to.wrapping_sub(1);
                }
            }
            Aut { rows: a.rows, cols }
        })
        .collect();
    let mut cert = [0u32; MAXPATH];
    cert[..k].copy_from_slice(&best.cert[..k]);
    for (x, &j) in cert[k..k + nc].iter_mut().zip(best.clab[..nc].iter()) {
        *x = u32::from(mult(j as usize));
    }
    Canon { cert, row_pos, row_orbit, aut_order: order, auts }
}

// ============================================================================
// The search
// ============================================================================

struct Problem {
    r: usize,
    c: usize,
    t: u32,
    /// `z[j]` for j = 0..=r: the assumed bound on j rows (NO_BOUND for none).
    z: Vec<u32>,
    /// List new rows with bitsets where there are at most 128 limits (the default). The
    /// class-by-class listing gives the same rows in the same order; the tests compare the two.
    bits: bool,
}

#[derive(Clone, Default)]
struct Counts {
    nodes: Vec<u64>,
    cand: Vec<u64>,
    canon: Vec<u64>,
    found: u64,
    labelled: u128,
}

impl Counts {
    fn new(levels: usize) -> Counts {
        Counts { nodes: vec![0; levels + 1], cand: vec![0; levels + 1], canon: vec![0; levels + 1], found: 0, labelled: 0 }
    }
    fn add(&mut self, o: &Counts) {
        for i in 0..self.nodes.len() {
            self.nodes[i] += o.nodes[i];
            self.cand[i] += o.cand[i];
            self.canon[i] += o.canon[i];
        }
        self.found += o.found;
        self.labelled = self.labelled.saturating_add(o.labelled);
    }
}

struct Node {
    rows: Vec<u32>,
    ones: u32,
    dmin: u32,
}

/// Whether k rows holding `s` ones, the last of length `d`, can still grow to T ones. Rows come
/// longest first, so the first j rows hold at most E(j) = min(s + (j − k)·d, Z(j)) and every row
/// after them is at most min(d, ⌊E(j)/j⌋) long; and any m of the rows still to come hold at
/// most Z(m).
fn reach_ok(p: &Problem, k: usize, s: u32, d: u32) -> bool {
    for j in k..=p.r {
        let mut ej = s + (j - k) as u32 * d;
        if p.z[j] != NO_BOUND {
            ej = ej.min(p.z[j]);
        }
        let da = d.min(ej / j as u32);
        if ej + (p.r - j) as u32 * da < p.t {
            return false;
        }
    }
    let rest = p.r - k;
    (1..=rest).all(|m| p.z[m] == NO_BOUND || s + p.z[m] + (rest - m) as u32 * d >= p.t)
}

fn c3(v: i64) -> i64 {
    v * (v - 1) * (v - 2) / 6
}

/// The most ones `rest` more rows can add without three rows sharing three columns: in the
/// finished R-row grid Σ over columns of C(column sum, 3) ≤ 2·C(R, 3), and one more one in a
/// column with sum v costs C(v, 2), which only grows, so taking the cheapest first is optimal.
/// `deg` holds the column sums so far; each column can gain at most `rest`.
fn triple_budget_room(p: &Problem, deg: &[i64; MAXN], rest: usize) -> u32 {
    let mut budget = 2 * c3(p.r as i64) - deg[..p.c].iter().map(|&v| c3(v)).sum::<i64>();
    // The step from v to v + 1 is open to the columns now at v − rest + 1 ..= v; take the steps
    // level by level, cheapest first, until the budget runs out.
    let mut hist = [0i64; MAXN + 1];
    for &v in &deg[..p.c] {
        hist[v as usize] += 1;
    }
    let mut added = 0u32;
    let mut open = 0i64;
    for v in 0..p.r {
        open += hist[v];
        if v >= rest {
            open -= hist[v - rest];
        }
        if open == 0 {
            continue;
        }
        let cost = (v * v.saturating_sub(1) / 2) as i64;
        if budget < cost {
            return added;
        }
        if cost > 0 && budget / cost < open {
            return added + (budget / cost) as u32;
        }
        budget -= cost * open;
        added += open as u32;
    }
    added
}

/// The same, one step at a time (for the tests).
#[cfg(test)]
fn triple_budget_room_steps(p: &Problem, deg: &[i64; MAXN], rest: usize) -> u32 {
    let mut deg = *deg;
    let mut budget = 2 * c3(p.r as i64) - deg[..p.c].iter().map(|&v| c3(v)).sum::<i64>();
    let mut cap = [rest as i64; MAXN];
    let mut added = 0u32;
    let mut v = deg[..p.c].iter().copied().min().unwrap_or(0);
    while v < p.r as i64 {
        let cost = v * (v - 1) / 2;
        for col in 0..p.c {
            if deg[col] == v && cap[col] > 0 {
                if budget < cost {
                    return added;
                }
                budget -= cost;
                deg[col] += 1;
                cap[col] -= 1;
                added += 1;
            }
        }
        v += 1;
    }
    added
}

/// The smallest and largest length the k-th row may have (k counts from 1).
fn degree_range(p: &Problem, k: usize, ones: u32, dmin: u32) -> Option<(u32, u32)> {
    let mut hi = dmin.min(p.c as u32);
    if p.z[k] != NO_BOUND {
        hi = hi.min(p.z[k].checked_sub(ones)?);
    }
    let lo = (0..=hi).find(|&d| reach_ok(p, k, ones + d, d))?;
    Some((lo, hi))
}

/// All children of `node` that canonical augmentation keeps, in a fixed order.
///
/// New rows are tried as count vectors over the classes of identical columns (the ones go to
/// the first columns of each class). Two count vectors give isomorphic children exactly when an
/// automorphism of the parent carries one to the other, permuting the classes; only the
/// lexicographically smallest of each such orbit is tried. A new row shorter than every parent
/// row is the child's only shortest row, so canonical augmentation keeps it without more work;
/// a new row as short as the shortest parent row needs the child's canonical form.
fn children(p: &Problem, node: &Node, plist: Option<&Pool>, cnt: &mut Counts) -> (Vec<Node>, Option<Pool>) {
    let k = node.rows.len() + 1;
    let Some((dlo, dhi)) = degree_range(p, k, node.ones, node.dmin) else {
        return (Vec::new(), None);
    };
    // Classes of identical columns, in order of their first column, as column masks.
    let mut col_vec = [0u32; MAXN];
    for (i, row) in node.rows.iter().enumerate() {
        for (col, cv) in col_vec.iter_mut().enumerate().take(p.c) {
            *cv |= (row >> col & 1) << i;
        }
    }
    let mut class_vec = [0u32; MAXN];
    let mut class_arr = [0u32; MAXN];
    let mut nc = 0usize;
    let mut class_of = [0u8; MAXN];
    for col in 0..p.c {
        match class_vec[..nc].iter().position(|&v| v == col_vec[col]) {
            Some(j) => {
                class_arr[j] |= 1 << col;
                class_of[col] = j as u8;
            }
            None => {
                class_vec[nc] = col_vec[col];
                class_arr[nc] = 1 << col;
                class_of[col] = nc as u8;
                nc += 1;
            }
        }
    }
    let class_cols = &class_arr[..nc];
    // Pairs of rows sharing three or more columns: the new row may meet each such
    // intersection in at most two columns. Each intersection is a union of classes; `limits`
    // holds them as class masks, `lim_cols` as column masks.
    let mut limits: Vec<u32> = Vec::new();
    let mut lim_cols: Vec<u32> = Vec::new();
    for a in 0..node.rows.len() {
        for b in a + 1..node.rows.len() {
            let both = node.rows[a] & node.rows[b];
            if both.count_ones() >= 3 && !lim_cols.contains(&both) {
                lim_cols.push(both);
                limits.push((0..nc).filter(|&j| both & class_cols[j] != 0).fold(0u32, |m, j| m | 1 << j));
            }
        }
    }
    let mut pdeg = [0i64; MAXN];
    for row in &node.rows {
        let mut m = *row;
        while m != 0 {
            pdeg[m.trailing_zeros() as usize] += 1;
            m &= m - 1;
        }
    }
    // For the canonical deletion test, the parts of the row invariant that do not depend on the
    // new row (see `try_candidate`): for each parent row, the sum of the squares of its
    // intersections with the other parent rows, and the sum of the parent column sums over it.
    let mut psq = [0u32; MAXN];
    let mut pcs = [0i64; MAXN];
    if dhi == node.dmin {
        for (v, &rv) in node.rows.iter().enumerate() {
            psq[v] = node.rows.iter().enumerate().filter(|&(u, _)| u != v).map(|(_, &x)| (x & rv).count_ones().pow(2)).sum();
            let mut m = rv;
            while m != 0 {
                pcs[v] += pdeg[m.trailing_zeros() as usize];
                m &= m - 1;
            }
        }
    }
    let ctx = Ctx { p, node, class_cols, class_of, dlo, dhi, pdeg, psq, pcs };
    let mut st = State { cnt, out: Vec::new(), class_perms: None };
    if !p.bits {
        by_class(&ctx, &mut st, &limits);
        return (st.out, None);
    }
    // The pool: every row (not only the first columns of each class) that the limits allow,
    // from the shortest that this node's children may still need. A child's pool is this pool
    // less the rows its new row rules out, so deep in the search pools shrink as rows are added
    // and the rows need not be listed again.
    let lmin = if k < p.r { degree_range(p, k + 1, node.ones + dhi, dhi).map_or(dlo, |(lo, _)| lo.min(dlo)) } else { dlo };
    let pool = match plist {
        Some(pl) if pl.lmin <= lmin => Some(pl.narrow(node, lmin, dhi)),
        _ if node.rows.len() >= POOL_FROM && lim_cols.len() <= 128 => {
            let mut rows = Vec::new();
            let bits = Bits::new(p.c, &lim_cols, None);
            bits.list(lmin, dhi, &mut rows, 0, 0, 0, bits.firsts, 0, 0, 0);
            Some(Pool { rows, lmin })
        }
        _ => None,
    };
    let mut rows = Vec::new();
    match &pool {
        Some(pool) => {
            // the rows of this node's own length that put their ones in the first columns of
            // each class
            let mut multi = [0u32; MAXN];
            let mut nm = 0;
            for &cc in class_cols.iter().filter(|cc| cc.count_ones() > 1) {
                multi[nm] = cc;
                nm += 1;
            }
            rows.reserve(pool.rows.len());
            for &r in &pool.rows {
                if r.count_ones() >= dlo
                    && multi[..nm].iter().all(|&cc| {
                        let (x, y) = (r & cc, cc & !r);
                        x == 0 || y == 0 || 31 - x.leading_zeros() < y.trailing_zeros()
                    })
                {
                    rows.push(r);
                }
            }
        }
        None if lim_cols.len() <= 128 => {
            let bits = Bits::new(p.c, &lim_cols, Some(class_cols));
            bits.list(dlo, dhi, &mut rows, 0, 0, 0, bits.firsts, 0, 0, 0);
        }
        None => {
            by_class(&ctx, &mut st, &limits);
            return (st.out, None);
        }
    }
    let mut counts = [0u32; MAXN];
    for r in rows {
        for (a, &cc) in counts.iter_mut().zip(class_cols.iter()) {
            *a = (r & cc).count_ones();
        }
        try_candidate(&ctx, &mut st, &counts[..nc], r.count_ones());
    }
    // The pool and the bitset listing meet the rows in another order. Put the children back in
    // the order of the class-by-class listing (count vectors ascending), so that a run, and how
    // it splits into chunks, does not depend on which listing was used.
    st.out.sort_by_cached_key(|n| {
        let row = n.rows.last().copied().unwrap_or(0);
        let mut key = [0u8; MAXN];
        for (x, &cc) in key.iter_mut().zip(class_cols.iter()) {
            *x = (row & cc).count_ones() as u8;
        }
        key
    });
    (st.out, pool)
}

/// Parents with at least this many rows start a pool of rows (see `children`).
const POOL_FROM: usize = 5;

/// The rows a node's children may take, with the shortest length kept.
struct Pool {
    rows: Vec<u32>,
    lmin: u32,
}

impl Pool {
    /// The pool of `node`, from the pool of its parent (`self`): the rows of length lmin..=dhi
    /// that meet no intersection of the new last row with an earlier row in three columns.
    fn narrow(&self, node: &Node, lmin: u32, dhi: u32) -> Pool {
        let k = node.rows.len();
        let last = node.rows[k - 1];
        let mut new = [0u32; MAXN];
        let mut nn = 0;
        for &r in &node.rows[..k - 1] {
            let m = r & last;
            if m.count_ones() >= 3 {
                new[nn] = m;
                nn += 1;
            }
        }
        let new = &new[..nn];
        let mut rows = Vec::with_capacity(self.rows.len());
        for &r in &self.rows {
            let d = r.count_ones();
            if d >= lmin && d <= dhi && new.iter().all(|&m| (r & m).count_ones() <= 2) {
                rows.push(r);
            }
        }
        Pool { rows, lmin }
    }
}

/// The class-by-class listing of new rows: count vectors over the classes, in ascending order.
fn by_class(ctx: &Ctx, st: &mut State, limits: &[u32]) {
    let classes = ctx.class_cols;
    // For pruning: the limits each class lies in, and an upper bound on how many ones classes
    // j.. can still take. A class in no limit can take all its columns; every other class is
    // charged to the first limit it lies in, and the classes charged to a limit can together
    // take no more than what that limit has left.
    let nl = limits.len();
    let class_limits: Vec<Vec<u16>> = (0..classes.len()).map(|j| (0..nl).filter(|&l| limits[l] >> j & 1 == 1).map(|l| l as u16).collect()).collect();
    let mut free_suffix = vec![0u32; classes.len() + 1];
    // only limits that some class is charged to matter for the bound: at most one per class
    let mut charged_limits: Vec<u16> = class_limits.iter().filter_map(|ls| ls.first().copied()).collect();
    charged_limits.sort_unstable();
    charged_limits.dedup();
    let mut charged_suffix: Vec<(u16, Vec<u32>)> = charged_limits.iter().map(|&l| (l, vec![0u32; classes.len() + 1])).collect();
    for j in (0..classes.len()).rev() {
        let size = classes[j].count_ones();
        free_suffix[j] = free_suffix[j + 1];
        for (_, cs) in charged_suffix.iter_mut() {
            cs[j] = cs[j + 1];
        }
        match class_limits[j].first() {
            None => free_suffix[j] += size,
            Some(&l) => {
                if let Some((_, cs)) = charged_suffix.iter_mut().find(|(cl, _)| *cl == l) {
                    cs[j] += size;
                }
            }
        }
    }
    let mut counts = vec![0u32; classes.len()];
    let mut used = vec![0u32; nl];
    let bc = ByClass { class_limits: &class_limits, free_suffix: &free_suffix, charged_suffix: &charged_suffix };
    enumerate(ctx, &bc, st, 0, 0, &mut counts, &mut used);
}

/// The listing of new rows column by column, with bitsets (at most 128 limits). A new row is a
/// set of columns taken in increasing order. With `classes`, a column of a class of identical
/// columns may be taken only after the one before it, so the ones go to the first columns of
/// each class, as in the class-by-class listing; without, every row the limits allow is listed.
/// The limits the row already meets once (`one`) and twice (`full`) are bitsets, and every
/// column of a full limit is barred.
struct Bits {
    /// The limits each column lies in.
    lm: [u128; MAXN],
    /// The columns of each limit.
    lim_cols: Vec<u32>,
    /// The next column of the same class (MAXN for none).
    nxt: [u8; MAXN],
    /// The columns that may be taken first: the first column of each class.
    firsts: u32,
    /// `ge[f]`: the columns from position f on.
    ge: [u32; MAXN + 1],
    /// `later[f]`: the columns whose class predecessor is at position f or after; they can still
    /// become available.
    later: [u32; MAXN + 1],
    /// Disjoint parts of limits, for the bound: (columns, limit). A part can take no more than
    /// its limit has left.
    parts: Vec<(u32, usize)>,
    /// The columns in some part.
    covered: u32,
}

impl Bits {
    fn new(c: usize, lim_cols: &[u32], classes: Option<&[u32]>) -> Bits {
        let mut lm = [0u128; MAXN];
        for (l, &cols) in lim_cols.iter().enumerate() {
            let mut m = cols;
            while m != 0 {
                lm[m.trailing_zeros() as usize] |= 1u128 << l;
                m &= m - 1;
            }
        }
        let mut ge = [0u32; MAXN + 1];
        for f in (0..c).rev() {
            ge[f] = ge[f + 1] | 1 << f;
        }
        let mut nxt = [MAXN as u8; MAXN];
        let mut firsts = ge[0];
        let mut later = [0u32; MAXN + 1];
        if let Some(classes) = classes {
            firsts = 0;
            for &cc in classes {
                let mut prev = cc.trailing_zeros() as usize;
                firsts |= 1 << prev;
                let mut m = cc & (cc - 1);
                while m != 0 {
                    let col = m.trailing_zeros() as usize;
                    nxt[prev] = col as u8;
                    for lt in later.iter_mut().take(prev + 1) {
                        *lt |= 1 << col;
                    }
                    prev = col;
                    m &= m - 1;
                }
            }
        }
        // Greedily: the limit with the most columns not yet in a part, while that is 3 or more.
        let mut parts = Vec::new();
        let mut uncovered = ge[0];
        while let Some(l) = (0..lim_cols.len()).max_by_key(|&l| ((lim_cols[l] & uncovered).count_ones(), std::cmp::Reverse(l))) {
            let part = lim_cols[l] & uncovered;
            if part.count_ones() < 3 {
                break;
            }
            parts.push((part, l));
            uncovered &= !part;
        }
        Bits { lm, lim_cols: lim_cols.to_vec(), nxt, firsts, ge, later, parts, covered: ge[0] & !uncovered }
    }

    /// At most how many more columns of `open` the row can take.
    fn room(&self, open: u32, one: u128, full: u128) -> u32 {
        let mut r = (open & !self.covered).count_ones();
        for &(part, l) in &self.parts {
            let bit = 1u128 << l;
            let left = 2 - u32::from(one & bit != 0) - u32::from(full & bit != 0);
            r += (part & open).count_ones().min(left);
        }
        r
    }

    /// Pushes to `out` every row of length lo..=hi that extends `row` (m columns, all before
    /// position `from`).
    fn list(&self, lo: u32, hi: u32, out: &mut Vec<u32>, from: usize, m: u32, row: u32, avail: u32, barred: u32, one: u128, full: u128) {
        if m >= lo {
            out.push(row);
        }
        if m == hi {
            return;
        }
        if m < lo {
            let open = self.ge[from] & !barred & (avail | self.later[from]);
            if m + self.room(open, one, full) < lo {
                return;
            }
        }
        let mut next = self.ge[from] & !barred & avail;
        while next != 0 {
            let y = next.trailing_zeros() as usize;
            // taking y or a later column: at most what is open from y on
            if m < lo && m + (self.ge[y] & !barred & (avail | self.later[y])).count_ones() < lo {
                break;
            }
            next &= next - 1;
            let newly = one & self.lm[y];
            let mut bar = barred;
            let mut t = newly;
            while t != 0 {
                bar |= self.lim_cols[t.trailing_zeros() as usize];
                t &= t - 1;
            }
            let av = if (self.nxt[y] as usize) < MAXN { avail | 1 << self.nxt[y] } else { avail };
            self.list(lo, hi, out, y + 1, m + 1, row | 1 << y, av, bar, one | self.lm[y], full | newly);
        }
    }
}

/// What the enumeration of one parent's children accumulates.
struct State<'a> {
    cnt: &'a mut Counts,
    out: Vec<Node>,
    /// How the parent's automorphisms permute the column classes; computed the first time a
    /// candidate needs it, since most parents never get that far.
    class_perms: Option<Vec<Vec<u8>>>,
}

impl State<'_> {
    fn class_perms(&mut self, ctx: &Ctx) -> &[Vec<u8>] {
        if self.class_perms.is_none() {
            let mut perms: Vec<Vec<u8>> = Vec::new();
            if !ctx.node.rows.is_empty() {
                self.cnt.canon[ctx.node.rows.len()] += 1;
                for a in canon(&ctx.node.rows, ctx.p.c).auts {
                    let pi: Vec<u8> = ctx.class_cols.iter().map(|&cc| ctx.class_of[a.cols[cc.trailing_zeros() as usize] as usize]).collect();
                    if pi.iter().enumerate().any(|(j, &x)| x as usize != j) && !perms.contains(&pi) {
                        perms.push(pi);
                    }
                }
            }
            self.class_perms = Some(perms);
        }
        self.class_perms.as_deref().unwrap_or(&[])
    }
}

struct Ctx<'a> {
    p: &'a Problem,
    node: &'a Node,
    /// The classes of identical columns, as column masks, in order of their first column.
    class_cols: &'a [u32],
    class_of: [u8; MAXN],
    dlo: u32,
    dhi: u32,
    /// Column sums of the parent.
    pdeg: [i64; MAXN],
    /// Per parent row: the sum of the squares of its intersections with the other parent rows,
    /// and the sum of the parent column sums over its columns (set when ties are possible).
    psq: [u32; MAXN],
    pcs: [i64; MAXN],
}

/// What the class-by-class listing prunes with.
struct ByClass<'a> {
    class_limits: &'a [Vec<u16>],
    free_suffix: &'a [u32],
    /// (limit, suffix sums of the sizes of the classes charged to it)
    charged_suffix: &'a [(u16, Vec<u32>)],
}

fn enumerate(ctx: &Ctx, bc: &ByClass, st: &mut State, j: usize, deg: u32, counts: &mut [u32], used: &mut [u32]) {
    let room = bc.free_suffix[j] + bc.charged_suffix.iter().map(|(l, cs)| cs[j].min(2 - used[*l as usize])).sum::<u32>();
    if deg + room < ctx.dlo {
        return;
    }
    if j == ctx.class_cols.len() {
        try_candidate(ctx, st, counts, deg);
        return;
    }
    // a ones in class j: every limit containing class j must stay at most 2
    let lim_room = bc.class_limits[j].iter().map(|&l| 2 - used[l as usize]).min().unwrap_or(u32::MAX);
    let max_here = ctx.class_cols[j].count_ones().min(ctx.dhi - deg).min(lim_room);
    for a in 0..=max_here {
        for &l in &bc.class_limits[j] {
            used[l as usize] += a;
        }
        counts[j] = a;
        enumerate(ctx, bc, st, j + 1, deg + a, counts, used);
        for &l in &bc.class_limits[j] {
            used[l as usize] -= a;
        }
    }
    counts[j] = 0;
}

/// Whether `a` is the lexicographically smallest count vector in its orbit under the class
/// permutations (a'[π(j)] = a[j]).
fn orbit_min(a: &[u32], perms: &[Vec<u8>]) -> bool {
    if perms.is_empty() {
        return true;
    }
    let mut seen: HashSet<Vec<u32>> = HashSet::new();
    let mut stack = vec![a.to_vec()];
    seen.insert(a.to_vec());
    while let Some(e) = stack.pop() {
        for pi in perms {
            let mut img = vec![0u32; e.len()];
            for (j, &v) in e.iter().enumerate() {
                img[pi[j] as usize] = v;
            }
            if img.as_slice() < a {
                return false;
            }
            if seen.insert(img.clone()) {
                stack.push(img);
            }
        }
    }
    true
}

/// An isomorphism invariant of row v: the sum of the squares of its intersections with the
/// other rows, then the sum over its columns of the column sums (`tie_keys` computes it
/// incrementally; the tests compare the two).
#[cfg(test)]
fn row_key(rows: &[u32], v: usize, coldeg: &[i64; MAXN]) -> (u32, i64) {
    let sq: u32 = rows.iter().enumerate().filter(|&(u, _)| u != v).map(|(_, &x)| (x & rows[v]).count_ones().pow(2)).sum();
    let mut m = rows[v];
    let mut cs = 0;
    while m != 0 {
        cs += coldeg[m.trailing_zeros() as usize];
        m &= m - 1;
    }
    (sq, cs)
}

/// The rows of length `deg` in the child (the parent rows `rows`, then the new row `r`), in
/// order, with their invariant keys (as `row_key`), from the parent's parts `psq` and `pcs`: a
/// parent row meeting the new row in x columns gains x² in the first part and x in the second,
/// since the new row raises the column sums of its own columns by one. Returns how many.
fn tie_keys(rows: &[u32], r: u32, deg: u32, pdeg: &[i64; MAXN], psq: &[u32; MAXN], pcs: &[i64; MAXN], short: &mut [usize; MAXN], keys: &mut [(u32, i64); MAXN]) -> usize {
    let mut ns = 0;
    let mut sq_new = 0u32;
    let mut cs_new = i64::from(r.count_ones());
    let mut m = r;
    while m != 0 {
        cs_new += pdeg[m.trailing_zeros() as usize];
        m &= m - 1;
    }
    for (v, &rv) in rows.iter().enumerate() {
        let x = (rv & r).count_ones();
        sq_new += x * x;
        if rv.count_ones() == deg {
            short[ns] = v;
            keys[ns] = (psq[v] + x * x, pcs[v] + i64::from(x));
            ns += 1;
        }
    }
    short[ns] = rows.len();
    keys[ns] = (sq_new, cs_new);
    ns + 1
}

fn try_candidate(ctx: &Ctx, st: &mut State, counts: &[u32], deg: u32) {
    let (p, node) = (ctx.p, ctx.node);
    let k = node.rows.len() + 1;
    let mut r = 0u32;
    for (&cc, &a) in ctx.class_cols.iter().zip(counts.iter()) {
        let mut m = cc;
        for _ in 0..a {
            // Take the lowest set bit. Written as m ^ (m & (m - 1)) rather
            // than m & m.wrapping_neg(): the same bit, but clippy 1.100's
            // manual_isolate_lowest_one rejects the second form, and its
            // suggested isolate_lowest_one() would not build on the older
            // compilers the field devices run (rustc 1.96 on the Pixel).
            let rest = m & (m - 1);
            r |= m ^ rest;
            m = rest;
        }
    }
    st.cnt.cand[k] += 1;
    let mut cdeg = ctx.pdeg;
    let mut m = r;
    while m != 0 {
        cdeg[m.trailing_zeros() as usize] += 1;
        m &= m - 1;
    }
    if k < p.r && node.ones + deg + triple_budget_room(p, &cdeg, p.r - k) < p.t {
        return;
    }
    if !orbit_min(counts, st.class_perms(ctx)) {
        return;
    }
    if !node.rows.is_empty() && deg == node.dmin {
        // A tie for the shortest row. The canonical deletion row is, among the shortest rows,
        // one with the largest invariant key, and among those the highest canonical position;
        // keep the child only if the new row lies in its automorphism orbit.
        let mut short = [0usize; MAXN];
        let mut keys = [(0u32, 0i64); MAXN];
        let ns = tie_keys(&node.rows, r, deg, &ctx.pdeg, &ctx.psq, &ctx.pcs, &mut short, &mut keys);
        let (short, keys) = (&short[..ns], &keys[..ns]);
        let best = keys.iter().copied().max().unwrap_or((0, 0));
        let mine = keys[ns - 1];
        if mine < best {
            return;
        }
        if keys.iter().filter(|&&x| x == best).count() > 1 {
            st.cnt.canon[k] += 1;
            let mut rows = [0u32; MAXN];
            rows[..k - 1].copy_from_slice(&node.rows);
            rows[k - 1] = r;
            let cf = canon(&rows[..k], p.c);
            let del = short.iter().zip(keys.iter()).filter(|(_, &x)| x == best).map(|(&v, _)| v).max_by_key(|&v| cf.row_pos[v]).unwrap_or(k - 1);
            if cf.row_orbit[del] != cf.row_orbit[k - 1] {
                return;
            }
        }
    }
    let mut rows = Vec::with_capacity(k);
    rows.extend_from_slice(&node.rows);
    rows.push(r);
    st.out.push(Node { rows, ones: node.ones + deg, dmin: deg });
}

fn factorial(n: usize) -> u128 {
    (1..=n as u128).fold(1u128, |acc, x| acc.saturating_mul(x))
}

/// R!·C!/|Aut|: how many labelled grids one class stands for (saturating; for checks only).
fn labelled_size(r: usize, c: usize, aut: u128) -> u128 {
    factorial(r).saturating_mul(factorial(c)) / aut.max(1)
}

/// `Z33_DUMP_LEVEL=k` prints every node kept at level k (diagnostics), read once.
fn dump_level() -> Option<usize> {
    static DUMP: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *DUMP.get_or_init(|| std::env::var("Z33_DUMP_LEVEL").ok().and_then(|v| v.parse::<usize>().ok()))
}

/// Depth-first search below `node`, whose parent's pool is `plist`. Returns true to stop
/// everything (a grid was found and only existence was asked).
fn dfs(p: &Problem, node: &Node, plist: Option<&Pool>, cnt: &mut Counts, count_all: bool, stop: &AtomicBool, found: &mut Option<Vec<u32>>) -> bool {
    if stop.load(Ordering::Relaxed) {
        return true;
    }
    let k = node.rows.len() + 1;
    let dump = dump_level();
    let (kids, pool) = children(p, node, plist, cnt);
    for child in kids {
        cnt.nodes[k] += 1;
        if dump == Some(k) {
            let mut probe = Counts::new(p.r);
            let kids = if k < p.r { children(p, &child, pool.as_ref(), &mut probe).0.len() } else { 0 };
            let degs: Vec<u32> = child.rows.iter().map(|r| r.count_ones()).collect();
            println!("node ones {} dmin {} degrees {:?} children {} rows {:x?}", child.ones, child.dmin, degs, kids, child.rows);
        }
        if k == p.r {
            cnt.found += 1;
            if count_all {
                cnt.labelled = cnt.labelled.saturating_add(labelled_size(p.r, p.c, canon(&child.rows, p.c).aut_order));
            }
            if found.is_none() {
                *found = Some(child.rows.clone());
            }
            if !count_all {
                stop.store(true, Ordering::Relaxed);
                return true;
            }
        } else if dfs(p, &child, pool.as_ref(), cnt, count_all, stop, found) {
            return true;
        }
    }
    false
}

/// The nodes at level `s`, in the order the search meets them, with the counts above them.
fn level_nodes(p: &Problem, node: Node, s: usize, cnt: &mut Counts, out: &mut Vec<Node>) {
    let k = node.rows.len() + 1;
    for child in children(p, &node, None, cnt).0 {
        cnt.nodes[k] += 1;
        if k == s {
            out.push(child);
        } else {
            level_nodes(p, child, s, cnt, out);
        }
    }
}

struct Outcome {
    counts: Counts,
    found: Option<Vec<u32>>,
}

fn run(p: &Problem, split: Option<(usize, u64, u64)>, count_all: bool) -> Outcome {
    let root = Node { rows: Vec::new(), ones: 0, dmin: p.c as u32 };
    let stop = AtomicBool::new(false);
    let s = split.map_or(1.min(p.r), |(s, _, _)| s.clamp(1, p.r));
    let mut top = Counts::new(p.r);
    let mut nodes = Vec::new();
    level_nodes(p, root, s, &mut top, &mut nodes);
    let (w, i) = split.map_or((1, 0), |(_, w, i)| (w, i));
    let mine: Vec<Node> = nodes.into_iter().enumerate().filter(|(idx, _)| *idx as u64 % w == i).map(|(_, n)| n).collect();
    if s == p.r {
        // the split level is the last level: its nodes are complete grids
        top.found = mine.len() as u64;
        if count_all {
            for n in &mine {
                top.labelled = top.labelled.saturating_add(labelled_size(p.r, p.c, canon(&n.rows, p.c).aut_order));
            }
        }
        let found = mine.first().map(|n| n.rows.clone());
        return Outcome { counts: top, found };
    }
    let parts: Vec<(Counts, Option<Vec<u32>>)> = mine
        .par_iter()
        .map(|n| {
            let mut c = Counts::new(p.r);
            let mut f = None;
            dfs(p, n, None, &mut c, count_all, &stop, &mut f);
            (c, f)
        })
        .collect();
    let mut counts = top;
    let mut found = None;
    for (c, f) in parts {
        counts.add(&c);
        if found.is_none() {
            found = f;
        }
    }
    Outcome { counts, found }
}

// ============================================================================
// Plain enumeration, for checking
// ============================================================================

/// Labelled R × C grids with no 3 × 3 block and at least T ones, by plain enumeration.
fn brute(r: usize, c: usize, t: u32) -> u128 {
    fn go(rows: &mut Vec<u32>, r: usize, c: usize, t: u32, ones: u32) -> u128 {
        let k = rows.len();
        if k == r {
            return u128::from(ones >= t);
        }
        if ones + (((r - k) * c) as u32) < t {
            return 0;
        }
        let mut total = 0;
        for x in 0u32..(1u32 << c) {
            let ok = (0..k).all(|a| (a + 1..k).all(|b| (rows[a] & rows[b] & x).count_ones() <= 2));
            if ok {
                rows.push(x);
                total += go(rows, r, c, t, ones + x.count_ones());
                rows.pop();
            }
        }
        total
    }
    go(&mut Vec::new(), r, c, t, 0)
}

// ============================================================================
// Command line
// ============================================================================

fn parse_z(text: &str, r: usize) -> Result<Vec<u32>, String> {
    let mut z = vec![NO_BOUND; r + 1];
    if text.is_empty() {
        return Ok(z);
    }
    for (j, v) in text.split(',').enumerate() {
        let v: u32 = v.trim().parse().map_err(|_| format!("bad Z value {v:?}"))?;
        if j + 1 >= r {
            if v != NO_BOUND {
                return Err(format!("Z has a value for {} rows; give Z1..Z{} only", j + 1, r - 1));
            }
            continue;
        }
        z[j + 1] = v;
    }
    Ok(z)
}

fn report(p: &Problem, split: Option<(usize, u64, u64)>, zs: &str, out: &Outcome, secs: u64, millis: u32) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "z33_exhaust R={} C={} T={} Z={}", p.r, p.c, p.t, if zs.is_empty() { "-" } else { zs });
    if let Some((sl, w, i)) = split {
        let _ = writeln!(s, "split level {sl}: chunk {i} of {w}");
    }
    for lvl in 1..=p.r {
        let _ = writeln!(
            s,
            "level {lvl:2}: nodes {}  cand {}  canon {}",
            out.counts.nodes[lvl], out.counts.cand[lvl], out.counts.canon[lvl]
        );
    }
    let _ = writeln!(s, "final (>= T={}): {}", p.t, out.counts.found);
    if out.counts.labelled > 0 {
        let _ = writeln!(s, "labelled: {}", out.counts.labelled);
    }
    let _ = writeln!(s, "time {secs}.{millis:03}s");
    s
}

fn grid_text(rows: &[u32], c: usize, t: u32) -> String {
    let mut s = format!("# z33_exhaust: {} x {} grid with {} ones (target {t})\n", rows.len(), c, rows.iter().map(|r| r.count_ones()).sum::<u32>());
    for r in rows {
        for col in 0..c {
            s.push(if r >> col & 1 == 1 { '1' } else { '0' });
        }
        s.push('\n');
    }
    s
}

// ============================================================================
// Exact row repair, for grids (lower bounds)
// ============================================================================

/// Reads a grid file: one row per line of 0 and 1 (column c is the c-th character), blank lines
/// and lines starting with `#` ignored.
fn read_grid(text: &str) -> Result<(Vec<u32>, usize), String> {
    let mut rows = Vec::new();
    let mut c = 0;
    for (lineno, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.len() > MAXN || line.bytes().any(|b| b != b'0' && b != b'1') {
            return Err(format!("line {}: expected at most {MAXN} characters, each 0 or 1", lineno + 1));
        }
        if c == 0 {
            c = line.len();
        } else if line.len() != c {
            return Err(format!("line {}: {} columns after {c}", lineno + 1, line.len()));
        }
        rows.push(line.bytes().enumerate().fold(0u32, |m, (i, b)| m | (u32::from(b == b'1') << i)));
    }
    if rows.is_empty() || rows.len() > MAXN {
        return Err(format!("expected 1 to {MAXN} rows"));
    }
    Ok((rows, c))
}

/// Whether no three rows share three columns.
fn k33_free(rows: &[u32]) -> bool {
    for a in 0..rows.len() {
        for b in a + 1..rows.len() {
            let ab = rows[a] & rows[b];
            if ab.count_ones() >= 3 && rows[b + 1..].iter().any(|&d| (ab & d).count_ones() >= 3) {
                return false;
            }
        }
    }
    true
}

fn transpose_grid(rows: &[u32], c: usize) -> Vec<u32> {
    (0..c).map(|col| rows.iter().enumerate().fold(0u32, |m, (r, &x)| m | ((x >> col & 1) << r))).collect()
}

/// The limits a row joining `others` must respect, for `longest_row`: the pairwise
/// intersections of three or more columns that no other such intersection contains (a row
/// meeting a larger one in at most two columns meets every part of it in at most two), each
/// column's limits, and disjoint parts of limits for the bound.
struct RowLimits {
    cols: Vec<u32>,
    col_lims: Vec<Vec<u16>>,
    parts: Vec<(u32, usize)>,
    covered: u32,
}

impl RowLimits {
    fn new(others: &[u32], c: usize) -> RowLimits {
        let mut all: Vec<u32> = Vec::new();
        for a in 0..others.len() {
            for b in a + 1..others.len() {
                let m = others[a] & others[b];
                if m.count_ones() >= 3 && !all.contains(&m) {
                    all.push(m);
                }
            }
        }
        let cols: Vec<u32> = all.iter().copied().filter(|&m| !all.iter().any(|&o| o != m && m & o == m)).collect();
        let col_lims = (0..c).map(|col| (0..cols.len()).filter(|&l| cols[l] >> col & 1 == 1).map(|l| l as u16).collect()).collect();
        let full = if c == 32 { u32::MAX } else { (1u32 << c) - 1 };
        let mut parts = Vec::new();
        let mut uncovered = full;
        while let Some(l) = (0..cols.len()).max_by_key(|&l| ((cols[l] & uncovered).count_ones(), std::cmp::Reverse(l))) {
            let part = cols[l] & uncovered;
            if part.count_ones() < 3 {
                break;
            }
            parts.push((part, l));
            uncovered &= !part;
        }
        RowLimits { cols, col_lims, parts, covered: full & !uncovered }
    }

    /// At most how many more columns of `open` the row can take.
    fn room(&self, open: u32, used: &[u8]) -> u32 {
        let mut r = (open & !self.covered).count_ones();
        for &(part, l) in &self.parts {
            r += (part & open).count_ones().min(2 - u32::from(used[l]));
        }
        r
    }

    /// Depth-first over columns from `from` on; keeps in `best` the longest row found.
    fn search(&self, ge: &[u32; MAXN + 1], from: usize, row: u32, m: u32, barred: u32, used: &mut [u8], best: &mut (u32, u32)) {
        if m > best.0 {
            *best = (m, row);
        }
        let open = ge[from] & !barred;
        if m + self.room(open, used) <= best.0 {
            return;
        }
        let mut next = open;
        while next != 0 {
            let y = next.trailing_zeros() as usize;
            if m + (ge[y] & !barred).count_ones() <= best.0 {
                break;
            }
            next &= next - 1;
            let mut bar = barred;
            for &l in &self.col_lims[y] {
                used[l as usize] += 1;
                if used[l as usize] == 2 {
                    bar |= self.cols[l as usize];
                }
            }
            self.search(ge, y + 1, row | 1 << y, m + 1, bar, used, best);
            for &l in &self.col_lims[y] {
                used[l as usize] -= 1;
            }
        }
    }
}

/// The longest row of `c` columns that can join `others` with no three rows sharing three
/// columns, if it is longer than `beat` (the first such in column order).
fn longest_row(others: &[u32], c: usize, beat: u32) -> Option<u32> {
    let lims = RowLimits::new(others, c);
    let mut ge = [0u32; MAXN + 1];
    for f in (0..c).rev() {
        ge[f] = ge[f + 1] | 1 << f;
    }
    let mut used = vec![0u8; lims.cols.len()];
    let mut best = (beat, 0u32);
    lims.search(&ge, 0, 0, 0, 0, &mut used, &mut best);
    (best.0 > beat).then_some(best.1)
}

/// Exact row repair: replace each row, then each column, by the longest line that fits with
/// the others, until a whole round gains nothing. Every step keeps the grid free of 3 × 3
/// blocks and never loses a one. Returns the grid and the ones gained.
fn polish(mut rows: Vec<u32>, c: usize) -> (Vec<u32>, u32) {
    let (mut rr, mut cc) = (rows.len(), c);
    let mut gained = 0;
    loop {
        let mut round = 0;
        for _side in 0..2 {
            for i in 0..rows.len() {
                let others: Vec<u32> = rows.iter().enumerate().filter(|&(j, _)| j != i).map(|(_, &x)| x).collect();
                if let Some(x) = longest_row(&others, cc, rows[i].count_ones()) {
                    round += x.count_ones() - rows[i].count_ones();
                    rows[i] = x;
                }
            }
            rows = transpose_grid(&rows, cc);
            std::mem::swap(&mut rr, &mut cc);
        }
        gained += round;
        if round == 0 {
            return (rows, gained);
        }
    }
}

/// Cuts `rows` (`c` columns) down to `tr` × `tc`, one line at a time: of all the rows and
/// columns it could delete next, it deletes the one that leaves the most ones after exact row
/// repair (the first such on a tie, rows before columns). Returns the grid and its columns.
fn shrink(rows: Vec<u32>, c: usize, tr: usize, tc: usize) -> (Vec<u32>, usize) {
    let ones = |g: &[u32]| g.iter().map(|x| x.count_ones()).sum::<u32>();
    let (mut g, mut cc) = (rows, c);
    while g.len() > tr || cc > tc {
        let mut best: Option<(u32, Vec<u32>, usize)> = None;
        if g.len() > tr {
            for i in 0..g.len() {
                let mut h = g.clone();
                h.remove(i);
                let (p, _) = polish(h, cc);
                if best.as_ref().is_none_or(|b| ones(&p) > b.0) {
                    best = Some((ones(&p), p, cc));
                }
            }
        }
        if cc > tc {
            for j in 0..cc {
                let low = (1u32 << j) - 1;
                let h: Vec<u32> = g.iter().map(|&x| (x & low) | ((x >> 1) & !low)).collect();
                let (p, _) = polish(h, cc - 1);
                if best.as_ref().is_none_or(|b| ones(&p) > b.0) {
                    best = Some((ones(&p), p, cc - 1));
                }
            }
        }
        match best {
            Some((_, p, ncc)) => {
                g = p;
                cc = ncc;
            }
            None => break,
        }
    }
    (g, cc)
}

fn shrink_command(args: &[String]) -> ExitCode {
    let [input, output, tr, tc] = args else {
        eprintln!("z33_exhaust shrink IN OUT R C: cut the grid in IN down to R x C, deleting at each step the line that leaves the most ones after row repair; write it to OUT");
        return ExitCode::from(2);
    };
    let (Ok(tr), Ok(tc)) = (tr.parse::<usize>(), tc.parse::<usize>()) else {
        eprintln!("R and C must be numbers");
        return ExitCode::from(2);
    };
    let (rows, c) = match std::fs::read_to_string(input).map_err(|e| e.to_string()).and_then(|t| read_grid(&t)) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("{input}: {e}");
            return ExitCode::from(2);
        }
    };
    if !k33_free(&rows) || tr == 0 || tc == 0 || tr > rows.len() || tc > c {
        eprintln!("{input}: not a valid grid, or {tr} x {tc} does not fit inside it");
        return ExitCode::from(2);
    }
    let (out, cc) = shrink(rows, c, tr, tc);
    let w: u32 = out.iter().map(|x| x.count_ones()).sum();
    if !k33_free(&out) || out.len() != tr || cc != tc {
        eprintln!("internal error: the cut grid failed its check");
        return ExitCode::from(1);
    }
    println!("shrink to {tr} x {tc}: {w} ones");
    if let Err(e) = std::fs::write(output, grid_text(&out, cc, w)) {
        eprintln!("{output}: {e}");
        return ExitCode::from(2);
    }
    ExitCode::SUCCESS
}

fn polish_command(args: &[String]) -> ExitCode {
    let [input, output] = args else {
        eprintln!("z33_exhaust polish IN OUT: repair the grid in IN row by row and column by column; write it to OUT if it gained");
        return ExitCode::from(2);
    };
    let text = match std::fs::read_to_string(input) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{input}: {e}");
            return ExitCode::from(2);
        }
    };
    let (rows, c) = match read_grid(&text) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("{input}: {e}");
            return ExitCode::from(2);
        }
    };
    if !k33_free(&rows) {
        eprintln!("{input}: three rows share three columns");
        return ExitCode::from(2);
    }
    let before: u32 = rows.iter().map(|x| x.count_ones()).sum();
    let (out, gained) = polish(rows, c);
    let after: u32 = out.iter().map(|x| x.count_ones()).sum();
    if !k33_free(&out) || after != before + gained {
        eprintln!("internal error: the repaired grid failed its check");
        return ExitCode::from(1);
    }
    println!("polish {} x {}: {before} -> {after} ones", out.len(), c);
    if gained > 0 {
        if let Err(e) = std::fs::write(output, grid_text(&out, c, after)) {
            eprintln!("{output}: {e}");
            return ExitCode::from(2);
        }
    }
    ExitCode::SUCCESS
}

fn selftest() -> bool {
    let mut ok = true;
    // 1. classes and labelled totals against plain enumeration
    let cases = [
        (3, 3, 0),
        (3, 4, 9),
        (4, 4, 10),
        (4, 4, 13),
        (4, 5, 14),
        (5, 4, 14),
        (4, 6, 15),
        (5, 5, 17),
        (5, 5, 20),
        (6, 4, 15),
        (5, 6, 20),
        (6, 5, 21),
        (6, 6, 24),
        (6, 6, 26),
        (4, 7, 17),
        (7, 4, 17),
    ];
    for (r, c, t) in cases {
        let p = Problem { r, c, t, z: vec![NO_BOUND; r + 1], bits: true };
        let out = run(&p, None, true);
        let want = brute(r, c, t);
        let good = out.counts.labelled == want;
        ok &= good;
        println!("{r} x {c}, T >= {t}: {} classes, labelled {} (plain enumeration {want}) {}", out.counts.found, out.counts.labelled, if good { "ok" } else { "MISMATCH" });
    }
    // 2. the exact values z(j,14) by the descending chain (published: Guy, Tan, Collins)
    let want = [14u32, 28, 30, 36, 44, 50, 56, 64, 70, 77, 84, 91, 98, 105];
    let mut zs: Vec<u32> = Vec::new();
    for (idx, &w) in want.iter().enumerate() {
        let j = idx + 1;
        let mut t = if j == 1 { 14 } else { (zs[idx - 1] * j as u32 / (j as u32 - 1)).min(14 * j as u32) };
        loop {
            let mut z = vec![NO_BOUND; j + 1];
            for (i, &v) in zs.iter().enumerate() {
                z[i + 1] = v;
            }
            let p = Problem { r: j, c: 14, t, z, bits: true };
            if run(&p, None, false).counts.found > 0 {
                break;
            }
            t -= 1;
        }
        let good = t == w;
        ok &= good;
        println!("z({j},14) = {t} {}", if good { "ok" } else { "MISMATCH" });
        zs.push(t);
    }
    ok
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: z33_exhaust R C T [--z Z1,..,Z(R-1)] [--split S W I] [--count] [--out FILE] [--threads N]\n       z33_exhaust polish IN OUT\n       z33_exhaust shrink IN OUT R C\n       z33_exhaust brute R C T\n       z33_exhaust selftest";
    match args.first().map(String::as_str) {
        Some("selftest") => {
            let ok = selftest();
            println!("{}", if ok { "SELFTEST PASSED" } else { "SELFTEST FAILED" });
            return if ok { ExitCode::SUCCESS } else { ExitCode::from(1) };
        }
        Some("polish") => return polish_command(&args[1..]),
        Some("shrink") => return shrink_command(&args[1..]),
        Some("brute") => {
            let nums: Vec<usize> = args[1..].iter().filter_map(|a| a.parse().ok()).collect();
            if nums.len() != 3 || nums[0] > 8 || nums[1] > 8 {
                eprintln!("brute R C T, with R and C at most 8");
                return ExitCode::from(2);
            }
            println!("labelled: {}", brute(nums[0], nums[1], nums[2] as u32));
            return ExitCode::SUCCESS;
        }
        _ => {}
    }
    let mut pos = Vec::new();
    let (mut zs, mut split, mut count_all, mut outfile, mut threads) = (String::new(), None, false, None, 0usize);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--z" if i + 1 < args.len() => {
                zs = args[i + 1].clone();
                i += 2;
            }
            "--split" if i + 3 < args.len() => {
                let v: Vec<u64> = args[i + 1..i + 4].iter().filter_map(|a| a.parse().ok()).collect();
                if v.len() != 3 || v[1] == 0 || v[2] >= v[1] {
                    eprintln!("--split S W I needs 0 <= I < W");
                    return ExitCode::from(2);
                }
                split = Some((v[0] as usize, v[1], v[2]));
                i += 4;
            }
            "--count" => {
                count_all = true;
                i += 1;
            }
            "--out" if i + 1 < args.len() => {
                outfile = Some(args[i + 1].clone());
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            a => {
                pos.push(a.to_string());
                i += 1;
            }
        }
    }
    let nums: Vec<usize> = pos.iter().filter_map(|a| a.parse().ok()).collect();
    if nums.len() != 3 || pos.len() != 3 || nums[0] == 0 || nums[1] == 0 || nums[0] > MAXN || nums[1] > MAXN {
        eprintln!("{usage}");
        return ExitCode::from(2);
    }
    let (r, c, t) = (nums[0], nums[1], nums[2] as u32);
    let z = match parse_z(&zs, r) {
        Ok(z) => z,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    if threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(threads).build_global();
    }
    let p = Problem { r, c, t, z, bits: true };
    let t0 = Instant::now();
    let out = run(&p, split, count_all);
    let el = t0.elapsed();
    print!("{}", report(&p, split, &zs, &out, el.as_secs(), el.subsec_millis()));
    if let (Some(path), Some(rows)) = (outfile, &out.found) {
        if let Err(e) = std::fs::write(&path, grid_text(rows, c, t)) {
            eprintln!("{path}: {e}");
            return ExitCode::from(2);
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labelled(r: usize, c: usize, t: u32) -> (u64, u128) {
        let p = Problem { r, c, t, z: vec![NO_BOUND; r + 1], bits: true };
        let out = run(&p, None, true);
        (out.counts.found, out.counts.labelled)
    }

    #[test]
    fn labelled_totals_match_plain_enumeration() {
        for (r, c, t) in [(3, 3, 0), (3, 4, 8), (4, 4, 12), (4, 5, 14), (5, 4, 14), (5, 5, 17), (4, 6, 15)] {
            assert_eq!(labelled(r, c, t).1, brute(r, c, t), "{r}x{c} T>={t}");
        }
    }

    #[test]
    fn canonical_form_is_invariant() {
        // the same grid with rows and columns permuted has the same canonical form
        let g = [0b1110001u32, 0b0111010, 0b1011100, 0b0001111, 0b1100110];
        let perm_cols = |x: u32| (0..7).fold(0u32, |m, col| m | ((x >> col & 1) << ((col * 3 + 2) % 7)));
        let h: Vec<u32> = [3, 0, 4, 1, 2].iter().map(|&i| perm_cols(g[i])).collect();
        assert_eq!(canon(&g, 7).cert, canon(&h, 7).cert);
        let mut other = g;
        other[0] = 0b1110010;
        assert_ne!(canon(&g, 7).cert, canon(&other, 7).cert);
    }

    #[test]
    fn small_exact_values() {
        // z(3,n) = 2n + 2 and z(4,4) = 13 (Guy; Tan, Table 3)
        for (r, c, want) in [(3usize, 5usize, 12u32), (3, 6, 14), (4, 4, 13)] {
            let p = Problem { r, c, t: want, z: vec![NO_BOUND; r + 1], bits: true };
            assert!(run(&p, None, false).counts.found > 0);
            let p = Problem { r, c, t: want + 1, z: vec![NO_BOUND; r + 1], bits: true };
            assert_eq!(run(&p, None, false).counts.found, 0);
        }
    }

    #[test]
    fn listings_agree() {
        // the bitset listing with pools gives the same counts at every level as the
        // class-by-class listing, on searches with many complete grids and with assumed bounds
        let cases: [(usize, usize, u32, &str); 7] = [
            (7, 9, 38, ""),
            (7, 10, 42, ""),
            (9, 9, 48, ""),
            (6, 12, 43, ""),
            (8, 8, 38, ""),
            (10, 14, 77, "14,28,30,36,44,50,56,64,70"),
            (11, 14, 84, "14,28,30,36,44,50,56,64,70,77"),
        ];
        for (r, c, t, z) in cases {
            let z = parse_z(z, r).unwrap();
            let a = run(&Problem { r, c, t, z: z.clone(), bits: true }, None, true).counts;
            let b = run(&Problem { r, c, t, z, bits: false }, None, true).counts;
            assert_eq!((&a.nodes, &a.cand, &a.canon, a.found, a.labelled), (&b.nodes, &b.cand, &b.canon, b.found, b.labelled), "{r}x{c} T>={t}");
        }
    }

    #[test]
    fn triple_budget_room_matches_steps() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..20000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let r = 3 + (x % 14) as usize;
            let c = 3 + (x >> 8) as usize % 20;
            let k = 1 + (x >> 16) as usize % (r - 1);
            let mut deg = [0i64; MAXN];
            for (i, d) in deg.iter_mut().enumerate().take(c) {
                *d = ((x >> (20 + i % 40)) % (k as u64 + 1)) as i64;
            }
            let p = Problem { r, c, t: 0, z: vec![NO_BOUND; r + 1], bits: true };
            assert_eq!(triple_budget_room(&p, &deg, r - k), triple_budget_room_steps(&p, &deg, r - k), "r {r} c {c} k {k} {:?}", &deg[..c]);
        }
    }

    #[test]
    fn tie_keys_match_row_key() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..5000 {
            let c = 3 + (next() % 20) as usize;
            let k = 1 + (next() % 12) as usize;
            let deg = 1 + (next() % c as u64) as u32;
            let full = (1u64 << c) as u32 - 1;
            // parent rows of length at least deg, some exactly deg; the new row of length deg
            let mut rows: Vec<u32> = Vec::new();
            while rows.len() < k {
                let r = next() as u32 & full;
                if r.count_ones() >= deg {
                    rows.push(r);
                }
            }
            let mut r = next() as u32 & full;
            while r.count_ones() != deg {
                r = if r.count_ones() > deg { r & (r - 1) } else { r | (1 << (next() % c as u64)) };
            }
            let mut pdeg = [0i64; MAXN];
            for &rv in &rows {
                for col in 0..c {
                    pdeg[col] += i64::from(rv >> col & 1);
                }
            }
            let mut psq = [0u32; MAXN];
            let mut pcs = [0i64; MAXN];
            for (v, &rv) in rows.iter().enumerate() {
                psq[v] = rows.iter().enumerate().filter(|&(u, _)| u != v).map(|(_, &y)| (y & rv).count_ones().pow(2)).sum();
                pcs[v] = (0..c).filter(|&col| rv >> col & 1 == 1).map(|col| pdeg[col]).sum();
            }
            let (mut short, mut keys) = ([0usize; MAXN], [(0u32, 0i64); MAXN]);
            let ns = tie_keys(&rows, r, deg, &pdeg, &psq, &pcs, &mut short, &mut keys);
            let mut child = rows.clone();
            child.push(r);
            let mut cdeg = pdeg;
            for col in 0..c {
                cdeg[col] += i64::from(r >> col & 1);
            }
            let want: Vec<(usize, (u32, i64))> = (0..=k).filter(|&v| child[v].count_ones() == deg).map(|v| (v, row_key(&child, v, &cdeg))).collect();
            let got: Vec<(usize, (u32, i64))> = (0..ns).map(|i| (short[i], keys[i])).collect();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn polish_restores_a_removed_one_and_keeps_the_grid_valid() {
        // a 6 x 7 grid with 29 ones (z(6,7) = 29), found by the search itself
        let p = Problem { r: 6, c: 7, t: 29, z: vec![NO_BOUND; 7], bits: true };
        let rows = run(&p, None, false).found.unwrap();
        assert!(k33_free(&rows));
        for i in 0..rows.len() {
            // take one 1 out of row i: the repair must put back at least as many ones
            let mut cut = rows.clone();
            cut[i] &= cut[i] - 1;
            let (out, gained) = polish(cut.clone(), 7);
            assert!(k33_free(&out));
            assert!(gained >= 1);
            assert_eq!(out.iter().map(|x| x.count_ones()).sum::<u32>(), cut.iter().map(|x| x.count_ones()).sum::<u32>() + gained);
        }
        // a grid that is already 1-row optimal gains nothing
        assert_eq!(polish(rows, 7).1, 0);
        // the longest row that joins two rows sharing four columns takes at most two of them
        assert_eq!(longest_row(&[0b1111, 0b1111], 4, 0), Some(0b0011));
        assert_eq!(read_grid("# a comment\n101\n011\n").unwrap(), (vec![0b101, 0b110], 3));
        assert!(!k33_free(&[0b111, 0b111, 0b111]));
        // cutting the 6 x 7 grid down by a row and a column keeps it valid and the right shape
        let p = Problem { r: 6, c: 7, t: 29, z: vec![NO_BOUND; 7], bits: true };
        let rows = run(&p, None, false).found.unwrap();
        let (cut, cc) = shrink(rows, 7, 5, 6);
        assert!(k33_free(&cut) && cut.len() == 5 && cc == 6);
        assert!(cut.iter().all(|&x| x >> 6 == 0));
        // z(5,6) = 22: the cut grid can have no more
        assert!(cut.iter().map(|x| x.count_ones()).sum::<u32>() <= 22);
    }

    #[test]
    fn split_chunks_add_up() {
        let p = Problem { r: 5, c: 5, t: 17, z: vec![NO_BOUND; 6], bits: true };
        let whole = run(&p, None, true).counts;
        let mut sum = 0;
        for i in 0..3 {
            sum += run(&p, Some((2, 3, i)), true).counts.found;
        }
        assert_eq!(sum, whole.found);
    }
}
