//! Endgame database: perfect-play win/loss/draw by retrograde analysis.
//!
//! Values are game-theoretic under the pure rules (no 40-move or repetition
//! draws): a side with no legal move loses, and positions neither side can
//! force are draws.
//!
//! Layout. A *composition* `(a, b, c, d)` = player-1 men, player-1 kings,
//! player-2 men, player-2 kings. Each composition has one table that stores
//! only player-1-to-move positions; a player-2-to-move position is looked up
//! by rotating the board 180 degrees (square `s` -> `31 - s`) and swapping
//! colours. Index = colex rank of p1 men over squares 4..31, p2 men over 0..27,
//! p1 kings over the squares left free by men, p2 kings over the rest. Entries
//! where the two men sets overlap are marked invalid.
//!
//! Build order is (total pieces, total men) ascending, so captures and
//! promotions always lead to finished tables. A composition and its mirror
//! `(c, d, a, b)` reach each other by quiet moves and are solved together.
//! Files: `<dir>/<n>/<a><b><c><d>.egdb`, 2 bits per entry
//! (0 draw, 1 win, 2 loss, 3 invalid for the side to move), written atomically.

use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::LazyLock;
use std::time::Instant;

use crate::board::{step, Move, Position};

pub const DRAW: u8 = 0;
pub const WIN: u8 = 1;
pub const LOSS: u8 = 2;
pub const INVALID: u8 = 3;
/// In-build marker: draw already certain (a child is a finished draw and no
/// child loses), so the position needs no further work.
const DRAW_FINAL: u8 = 4;
/// Added to a move count when some child is a finished draw: the position can
/// then never become a loss, because the count never reaches zero.
const HAS_DRAW: u8 = 128;
const MAGIC: &[u8; 8] = b"CKEGDB01";

static BINOM: LazyLock<[[u64; 33]; 33]> = LazyLock::new(|| {
    let mut c = [[0u64; 33]; 33];
    for n in 0..33 {
        c[n][0] = 1;
        for k in 1..=n {
            c[n][k] = c[n - 1][k - 1] + c[n - 1][k];
        }
    }
    c
});

#[inline]
fn binom(n: usize, k: usize) -> u64 {
    if k > n { 0 } else { BINOM[n][k] }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Comp {
    pub a: u8,
    pub b: u8,
    pub c: u8,
    pub d: u8,
}

impl Comp {
    pub fn of(p: &Position) -> Comp {
        Comp { a: p.m1.count_ones() as u8, b: p.k1.count_ones() as u8,
               c: p.m2.count_ones() as u8, d: p.k2.count_ones() as u8 }
    }

    pub fn mirror(&self) -> Comp {
        Comp { a: self.c, b: self.d, c: self.a, d: self.b }
    }

    pub fn pieces(&self) -> u32 {
        (self.a + self.b + self.c + self.d) as u32
    }

    pub fn name(&self) -> String {
        format!("{}{}{}{}", self.a, self.b, self.c, self.d)
    }

    fn dims(&self) -> [u64; 4] {
        let (a, b, c, d) = (self.a as usize, self.b as usize, self.c as usize, self.d as usize);
        [binom(28, a), binom(28, c), binom(32 - a - c, b), binom(32 - a - b - c, d)]
    }

    /// Table length, including invalid (overlapping-men) entries.
    pub fn len(&self) -> u64 {
        self.dims().iter().product()
    }
}

#[inline]
fn bits(mut mask: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            None
        } else {
            let s = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            Some(s)
        }
    })
}

fn colex_rank(mask: u32) -> u64 {
    bits(mask).enumerate().map(|(i, p)| binom(p, i + 1)).sum()
}

fn colex_unrank(mut r: u64, k: usize, n: usize) -> u32 {
    let mut mask = 0u32;
    let mut hi = n;
    for i in (1..=k).rev() {
        let mut p = hi - 1;
        while binom(p, i) > r {
            p -= 1;
        }
        r -= binom(p, i);
        mask |= 1 << p;
        hi = p;
    }
    mask
}

/// Compress the bits of `x` that lie in `mask` to the low end (software PEXT).
fn pext(x: u32, mask: u32) -> u32 {
    bits(x).fold(0, |acc, s| acc | 1 << (mask & ((1u32 << s) - 1)).count_ones())
}

/// Inverse of `pext`: spread the low bits of `y` onto the set bits of `mask`.
fn pdep(y: u32, mask: u32) -> u32 {
    bits(mask).enumerate().filter(|(j, _)| y >> j & 1 == 1).fold(0, |acc, (_, s)| acc | 1 << s)
}

/// Index of a player-1-to-move position within its composition's table.
pub fn rank(p: &Position) -> u64 {
    let comp = Comp::of(p);
    let [_, n_m2, n_k1, n_k2] = comp.dims();
    let free = !(p.m1 | p.m2);
    let r_k1 = colex_rank(pext(p.k1, free));
    let r_k2 = colex_rank(pext(p.k2, free & !p.k1));
    ((colex_rank(p.m1 >> 4) * n_m2 + colex_rank(p.m2)) * n_k1 + r_k1) * n_k2 + r_k2
}

/// Position at `idx` (player 1 to move), or None for an invalid entry.
pub fn unrank(comp: Comp, mut idx: u64) -> Option<Position> {
    let [_, n_m2, n_k1, n_k2] = comp.dims();
    let (a, b, c, d) = (comp.a as usize, comp.b as usize, comp.c as usize, comp.d as usize);
    let r_k2 = idx % n_k2;
    idx /= n_k2;
    let r_k1 = idx % n_k1;
    idx /= n_k1;
    let r_m2 = idx % n_m2;
    let m1 = colex_unrank(idx / n_m2, a, 28) << 4;
    let m2 = colex_unrank(r_m2, c, 28);
    if m1 & m2 != 0 {
        return None;
    }
    let free = !(m1 | m2);
    let k1 = pdep(colex_unrank(r_k1, b, 32 - a - c), free);
    let k2 = pdep(colex_unrank(r_k2, d, 32 - a - b - c), free & !k1);
    Some(Position { m1, k1, m2, k2, turn: 1, hmc: 0, hash: 0 })
}

/// Rotate 180 degrees and swap colours; the side to move swaps too. Hashes
/// are not maintained: the database never uses them.
#[inline]
pub fn flip(p: &Position) -> Position {
    Position { m1: p.m2.reverse_bits(), k1: p.k2.reverse_bits(),
               m2: p.m1.reverse_bits(), k2: p.k1.reverse_bits(),
               turn: 3 - p.turn, hmc: 0, hash: 0 }
}

pub struct Table {
    pub comp: Comp,
    data: Vec<u8>,
}

impl Table {
    #[inline]
    pub fn get(&self, idx: u64) -> u8 {
        self.data[(idx >> 2) as usize] >> ((idx & 3) * 2) & 3
    }

    fn pack(comp: Comp, values: impl Iterator<Item = u8>) -> Table {
        let mut data = vec![0u8; ((comp.len() + 3) / 4) as usize];
        for (i, v) in values.enumerate() {
            let v = match v { WIN | LOSS | INVALID => v, _ => DRAW };
            data[i >> 2] |= v << ((i & 3) * 2);
        }
        Table { comp, data }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub win: u64,
    pub loss: u64,
    pub draw: u64,
    pub invalid: u64,
    /// Retrograde: sweeps until no change, i.e. the longest forced sequence
    /// (in plies) inside this pair of compositions before a capture or crowning.
    pub levels: u32,
    pub seconds: f64,
}

pub struct Db {
    dir: PathBuf,
    pub max_pieces: u32,
    tables: HashMap<Comp, Table>,
}

impl std::fmt::Debug for Db {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Db({:?}, <= {} pieces, {} tables)", self.dir, self.max_pieces,
               self.tables.len())
    }
}

fn table_path(dir: &Path, comp: Comp) -> PathBuf {
    dir.join(comp.pieces().to_string()).join(format!("{}.egdb", comp.name()))
}

impl Db {
    /// Load every finished table with at most `max_pieces` pieces from `dir`.
    pub fn open(dir: &str, max_pieces: u32) -> io::Result<Db> {
        let mut db = Db { dir: PathBuf::from(dir), max_pieces, tables: HashMap::new() };
        for group in groups(max_pieces) {
            for comp in group {
                let path = table_path(&db.dir, comp);
                if path.exists() {
                    db.tables.insert(comp, read_table(&path, comp)?);
                }
            }
        }
        Ok(db)
    }

    pub fn has(&self, comp: Comp) -> bool {
        self.tables.contains_key(&comp)
    }

    pub fn table_count(&self) -> usize {
        self.tables.len()
    }

    pub fn save(&mut self, table: Table) -> io::Result<()> {
        let path = table_path(&self.dir, table.comp);
        fs::create_dir_all(path.parent().unwrap())?;
        let tmp = path.with_extension("tmp");
        {
            let mut f = fs::File::create(&tmp)?;
            let c = table.comp;
            f.write_all(MAGIC)?;
            f.write_all(&[c.a, c.b, c.c, c.d])?;
            f.write_all(&c.len().to_le_bytes())?;
            f.write_all(&table.data)?;
            f.sync_all()?;
        }
        fs::rename(&tmp, &path)?;
        self.tables.insert(table.comp, table);
        Ok(())
    }

    /// Value for player 1 to move; None if the table is not loaded.
    #[inline]
    fn canonical(&self, p: &Position) -> Option<u8> {
        if p.m1 | p.k1 == 0 {
            return Some(LOSS);
        }
        if p.m2 | p.k2 == 0 {
            return Some(WIN);
        }
        self.tables.get(&Comp::of(p)).map(|t| t.get(rank(p)))
    }

    /// Value for the side to move (WIN, LOSS or DRAW); None when the position
    /// has more pieces than the database covers.
    pub fn value(&self, p: &Position) -> Option<u8> {
        let canon = if p.turn == 1 { *p } else { flip(p) };
        match self.canonical(&canon) {
            Some(INVALID) | None => None,
            v => v,
        }
    }

    /// Check one entry against its children: WIN iff some child loses,
    /// LOSS iff every child (or no move) wins. Returns false on mismatch.
    pub fn consistent(&self, p: &Position, buf: &mut Vec<Move>) -> bool {
        let Some(v) = self.value(p) else { return true };
        p.legal_moves_into(buf);
        let mut any_loss = false;
        let mut all_win = true;
        for mv in buf.iter() {
            match self.value(&p.apply(mv)) {
                Some(LOSS) => any_loss = true,
                Some(WIN) => {}
                _ => all_win = false,
            }
        }
        let expect = if any_loss { WIN } else if all_win { LOSS } else { DRAW };
        v == expect
    }

    /// Count inconsistent entries among `samples` random valid positions
    /// (both sides to move) drawn uniformly over the loaded tables.
    pub fn sample_check(&self, samples: u64, seed: u64) -> u64 {
        let mut comps: Vec<Comp> = self.tables.keys().copied().collect();
        comps.sort();
        if comps.is_empty() {
            return 0;
        }
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut buf = Vec::new();
        let (mut bad, mut done) = (0, 0);
        while done < samples {
            let comp = comps[(next() % comps.len() as u64) as usize];
            let Some(p) = unrank(comp, next() % comp.len()) else { continue };
            let p = if next() & 1 == 0 { p } else { flip(&p) };
            if !self.consistent(&p, &mut buf) {
                bad += 1;
            }
            done += 1;
        }
        bad
    }
}

fn read_table(path: &Path, comp: Comp) -> io::Result<Table> {
    let mut f = fs::File::open(path)?;
    let mut head = [0u8; 20];
    f.read_exact(&mut head)?;
    let len = u64::from_le_bytes(head[12..20].try_into().unwrap());
    if &head[..8] != MAGIC || head[8..12] != [comp.a, comp.b, comp.c, comp.d] || len != comp.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("bad header: {}", path.display())));
    }
    let mut data = Vec::with_capacity(((len + 3) / 4) as usize);
    f.read_to_end(&mut data)?;
    if data.len() as u64 != (len + 3) / 4 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("truncated: {}", path.display())));
    }
    Ok(Table { comp, data })
}

/// Composition groups in build order: each is a composition and its mirror.
/// Compositions where one side has no pieces are not stored (decided).
pub fn groups(max_pieces: u32) -> Vec<Vec<Comp>> {
    let mut out = Vec::new();
    for n in 2..=max_pieces as u8 {
        for men in 0..=n {
            for a in 0..=men {
                let c = men - a;
                for b in 0..=n - men {
                    let d = n - men - b;
                    let comp = Comp { a, b, c, d };
                    let mirror = comp.mirror();
                    if a + b == 0 || c + d == 0 || mirror < comp {
                        continue;
                    }
                    out.push(if mirror == comp { vec![comp] } else { vec![comp, mirror] });
                }
            }
        }
    }
    out
}

/// Run `f(i, out, buf)` for i in 0..n on `threads` threads; collect `out`.
fn par_for<F>(n: u64, threads: usize, f: F) -> Vec<u64>
where
    F: Fn(u64, &mut Vec<u64>, &mut Vec<Move>) + Sync,
{
    const CHUNK: u64 = 1 << 12;
    let next = AtomicU64::new(0);
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads.max(1))
            .map(|_| {
                s.spawn(|| {
                    let mut out = Vec::new();
                    let mut buf = Vec::with_capacity(32);
                    loop {
                        let lo = next.fetch_add(CHUNK, Relaxed);
                        if lo >= n {
                            break;
                        }
                        for i in lo..(lo + CHUNK).min(n) {
                            f(i, &mut out, &mut buf);
                        }
                    }
                    out
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

struct Slice {
    comp: Comp,
    val: Vec<AtomicU8>,
    cnt: Vec<AtomicU8>,
}

const SLICE_SHIFT: u32 = 48;

/// Solve one composition group. `db` must hold every table its captures and
/// promotions lead to. `iterative` selects the slow forward-iteration solver
/// (used only to cross-check the retrograde solver).
pub fn solve_group(db: &Db, group: &[Comp], threads: usize, iterative: bool) -> (Vec<Table>, Vec<Stats>) {
    let start = Instant::now();
    let slices: Vec<Slice> = group
        .iter()
        .map(|&comp| {
            let len = comp.len() as usize;
            Slice { comp,
                    val: (0..len).map(|_| AtomicU8::new(DRAW)).collect(),
                    cnt: (0..len).map(|_| AtomicU8::new(0)).collect() }
        })
        .collect();
    let other = |si: usize| if slices.len() == 1 { 0 } else { 1 - si };
    let levels = if iterative {
        solve_iterative(db, &slices, other)
    } else {
        solve_retrograde(db, &slices, other, threads)
    };
    let seconds = start.elapsed().as_secs_f64();
    let mut tables = Vec::new();
    let mut stats = Vec::new();
    for s in &slices {
        let mut st = Stats { levels, seconds, ..Default::default() };
        for v in &s.val {
            match v.load(Relaxed) {
                WIN => st.win += 1,
                LOSS => st.loss += 1,
                INVALID => st.invalid += 1,
                _ => st.draw += 1,
            }
        }
        tables.push(Table::pack(s.comp, s.val.iter().map(|v| v.load(Relaxed))));
        stats.push(st);
    }
    (tables, stats)
}

/// Child value for the side to move in the child, reading the group's own
/// slices for quiet moves and finished tables otherwise. `in_group` is set
/// when the child lies in the group (its value may still be unknown).
#[inline]
fn child_value(db: &Db, slices: &[Slice], target: usize, child: &Position) -> (u8, Option<u64>) {
    let f = flip(child);
    if f.m1 | f.k1 == 0 {
        return (LOSS, None);
    }
    if Comp::of(&f) == slices[target].comp {
        let idx = rank(&f);
        return (slices[target].val[idx as usize].load(Relaxed), Some(idx));
    }
    (db.canonical(&f).expect("dependency table missing"), None)
}

fn solve_retrograde(db: &Db, slices: &[Slice], other: impl Fn(usize) -> usize + Sync, threads: usize) -> u32 {
    // Initial sweep: decide what finished tables decide; count quiet moves.
    let mut frontier = Vec::new();
    for (si, s) in slices.iter().enumerate() {
        let target = other(si);
        frontier.extend(par_for(s.comp.len(), threads, |idx, out, buf| {
            let Some(p) = unrank(s.comp, idx) else {
                s.val[idx as usize].store(INVALID, Relaxed);
                return;
            };
            p.legal_moves_into(buf);
            let (mut quiet, mut has_draw, mut win) = (0u8, false, false);
            for mv in buf.iter() {
                match child_value(db, slices, target, &p.apply(mv)) {
                    (_, Some(_)) => quiet += 1,
                    (LOSS, None) => {
                        win = true;
                        break;
                    }
                    (WIN, None) => {}
                    _ => has_draw = true,
                }
            }
            let v = if win {
                WIN
            } else if quiet == 0 {
                if has_draw { DRAW_FINAL } else { LOSS }
            } else {
                debug_assert!(quiet < HAS_DRAW);
                s.cnt[idx as usize].store(quiet + if has_draw { HAS_DRAW } else { 0 }, Relaxed);
                DRAW
            };
            s.val[idx as usize].store(v, Relaxed);
            if v == WIN || v == LOSS {
                out.push((si as u64) << SLICE_SHIFT | idx);
            }
        }));
    }
    // Backward sweeps: each decided position updates its predecessors, which
    // are positions of the mirror composition whose quiet move led to it.
    let mut levels = 0;
    while !frontier.is_empty() {
        levels += 1;
        let current = std::mem::take(&mut frontier);
        frontier = par_for(current.len() as u64, threads, |i, out, buf| {
            let entry = current[i as usize];
            let si = (entry >> SLICE_SHIFT) as usize;
            let idx = entry & ((1 << SLICE_SHIFT) - 1);
            let s = &slices[si];
            let ps = other(si);
            let pred_slice = &slices[ps];
            let v = s.val[idx as usize].load(Relaxed);
            // y: the same position seen from the mover, who is player 1.
            let y = flip(&unrank(s.comp, idx).unwrap());
            let occ = y.occupied();
            for t in bits(y.m1 | y.k1) {
                let is_king = y.k1 >> t & 1 == 1;
                let dirs: &[usize] = if is_king { &[0, 1, 2, 3] } else { &[2, 3] };
                for &d in dirs {
                    let f = step(d, t);
                    if f < 0 || occ >> f & 1 == 1 {
                        continue;
                    }
                    let (from, to) = (1u32 << f, 1u32 << t);
                    let mut q = y;
                    q.turn = 1;
                    if is_king {
                        q.k1 = (q.k1 & !to) | from;
                    } else {
                        q.m1 = (q.m1 & !to) | from;
                    }
                    // A quiet move is legal only when no capture exists.
                    q.legal_moves_into(buf);
                    if buf[0].cap != 0 {
                        continue;
                    }
                    let qi = rank(&q) as usize;
                    if pred_slice.val[qi].load(Relaxed) != DRAW {
                        continue;
                    }
                    let decided = if v == LOSS {
                        Some(WIN)
                    } else if pred_slice.cnt[qi].fetch_sub(1, Relaxed) == 1 {
                        Some(LOSS)
                    } else {
                        None
                    };
                    if let Some(nv) = decided {
                        if pred_slice.val[qi].compare_exchange(DRAW, nv, Relaxed, Relaxed).is_ok() {
                            out.push((ps as u64) << SLICE_SHIFT | qi as u64);
                        }
                    }
                }
            }
        });
    }
    levels
}

fn solve_iterative(db: &Db, slices: &[Slice], other: impl Fn(usize) -> usize) -> u32 {
    let mut buf = Vec::new();
    let mut sweeps = 0;
    loop {
        let mut changed = false;
        for (si, s) in slices.iter().enumerate() {
            for idx in 0..s.comp.len() {
                if s.val[idx as usize].load(Relaxed) != DRAW {
                    continue;
                }
                let Some(p) = unrank(s.comp, idx) else {
                    s.val[idx as usize].store(INVALID, Relaxed);
                    continue;
                };
                p.legal_moves_into(&mut buf);
                let (mut any_loss, mut all_win) = (false, true);
                for mv in buf.iter() {
                    match child_value(db, slices, other(si), &p.apply(mv)).0 {
                        LOSS => {
                            any_loss = true;
                            break;
                        }
                        WIN => {}
                        _ => all_win = false,
                    }
                }
                if any_loss || all_win {
                    s.val[idx as usize].store(if any_loss { WIN } else { LOSS }, Relaxed);
                    changed = true;
                }
            }
        }
        sweeps += 1;
        if !changed {
            return sweeps;
        }
    }
}
