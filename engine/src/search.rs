//! Iterative-deepening negamax alpha-beta: a port of `ai/search.py`.
//!
//! Semantics match the Python reference (draw rules, mate scoring, forced
//! capture continuation, single-reply extension, TT bounds and replacement,
//! move ordering, root iteration). Differences are deliberate and harmless:
//! the repetition context in the TT key is a 64-bit digest instead of a
//! frozenset, root shuffling uses this crate's PRNG, and timeouts unwind via
//! a flag instead of an exception.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;
use std::time::Instant;

use crate::board::{Move, Position};
use crate::egdb::{Db, LOSS, WIN};
use crate::net::Network;

pub const MATE: f64 = 100_000.0;
pub const MATE_BAND: f64 = MATE - 500.0;
pub const MAX_HMC_PLIES: u32 = 80;
/// Endgame-database win score (below MATE_BAND, so real mates still rank
/// higher and the TT treats it as an ordinary value).
pub const DB_WIN: f64 = 20_000.0;
const MAX_PLY: u32 = 100;
/// Principal-variation leaf kinds (`Searcher::best_move_leaf`).
pub const LEAF_EVAL: u8 = 0;
pub const LEAF_MATE: u8 = 1;
pub const LEAF_DRAW: u8 = 2;
const EXACT: u8 = 0;
const LOWER: u8 = 1;
const UPPER: u8 = 2;

/// SplitMix64: small, fast, deterministic PRNG for tie-breaking and agents.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }
}

#[derive(Clone, Debug)]
pub enum Eval {
    /// `benchmark_eval`: material plus advancement / back rank / center.
    Benchmark,
    /// `material_eval`: man 100, king 140.
    Material,
    /// `expert::expert_eval`: the strong hand-crafted baseline.
    Expert,
    /// NEAT value network, clamped to [-1, 1] and scaled by VALUE_SCALE.
    Network(Network),
}

pub fn benchmark_eval(pos: &Position) -> f64 {
    let mut score = 100.0 * (pos.m1.count_ones() as f64 - pos.m2.count_ones() as f64)
        + 140.0 * (pos.k1.count_ones() as f64 - pos.k2.count_ones() as f64);
    for (bits, sign, home) in [(pos.m1, 1.0f64, 7i32), (pos.m2, -1.0, 0)] {
        let mut b = bits;
        while b != 0 {
            let sq = b.trailing_zeros() as usize;
            b &= b - 1;
            let (r, c) = crate::board::sq_to_rc(sq);
            let adv = if home == 7 { 7 - r } else { r };
            score += sign * 4.0 * adv as f64;
            if r == home {
                score += sign * 6.0;
            }
            if (2..=5).contains(&r) && (2..=5).contains(&c) {
                score += sign * 3.0;
            }
        }
    }
    if pos.turn == 1 { score } else { -score }
}

pub fn material_eval(pos: &Position) -> f64 {
    let diff = pos.material_p1() as f64;
    if pos.turn == 1 { diff } else { -diff }
}

#[inline]
fn rep_mix(hash: u64, count: i32) -> u64 {
    let mut z = hash ^ (count as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Hasher for keys that are already Zobrist hashes: use the bits as is.
#[derive(Default)]
struct IdHasher(u64);

impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("IdHasher only hashes u64 keys")
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = n;
    }
}

type RepMap = HashMap<u64, i32, BuildHasherDefault<IdHasher>>;

/// Transposition-table slot. The full key (position hash, half-move clock,
/// repetition digest) is stored and compared, so a slot collision can only
/// cost a lookup, never return a wrong value. `age` invalidates the whole
/// table at each new root search in O(1), which gives the same per-search
/// lifetime as clearing it.
#[derive(Clone, Copy, Default)]
struct TtSlot {
    hash: u64,
    rep: u64,
    hmc: u32,
    age: u32,
    depth: i32,
    flag: u8,
    val: f64,
    mv: (u8, u8, u32),
}

/// Quiet-move ordering memory: two killer moves per ply plus a history table
/// indexed by side to move, origin and destination square.
const MAX_KILLER_PLY: usize = MAX_PLY as usize + 2;

pub struct Searcher {
    pub eval: Eval,
    pub depth: i32,
    pub rng: Rng,
    pub nodes: u64,
    pub evaluations: u64,
    tt: Vec<TtSlot>,
    tt_age: u32,
    rep: RepMap,
    rep_digest: u64,
    deadline: Option<Instant>,
    timed_out: bool,
    vals: Vec<f64>,
    move_bufs: Vec<Vec<Move>>,
    killers: [[(u8, u8); 2]; MAX_KILLER_PLY],
    history: Box<[[[u32; 32]; 32]; 2]>,
    /// Endgame database probed at every non-root node (showcase agent only;
    /// research agents never get one).
    pub egdb: Option<Arc<Db>>,
    pub db_hits: u64,
    /// Root side and its database value when the root is in the database.
    db_root: Option<(u8, u8)>,
    /// Depth and root score of the last completed iteration of `best_move`.
    pub last_depth: i32,
    pub last_score: f64,
}

/// Slots for a search of `depth` plies: grows with the tree, about 64 bytes
/// per slot, so 2^12 (256 KB) at depth 4 up to 2^22 (256 MB) for deep or
/// timed searches.
fn tt_bits(depth: i32, timed: bool) -> u32 {
    if timed { 22 } else { (6 + depth.max(0) as u32 * 3 / 2).clamp(12, 22) }
}

impl Searcher {
    pub fn new(eval: Eval, depth: i32, seed: u64) -> Searcher {
        Searcher { eval, depth, rng: Rng::new(seed), nodes: 0, evaluations: 0,
                   tt: Vec::new(), tt_age: 0, rep: RepMap::default(),
                   rep_digest: 0, deadline: None, timed_out: false, vals: Vec::new(),
                   move_bufs: Vec::new(), killers: [[(0, 0); 2]; MAX_KILLER_PLY],
                   history: Box::new([[[0; 32]; 32]; 2]), egdb: None, db_hits: 0, db_root: None,
                   last_depth: 0, last_score: 0.0 }
    }

    /// Database result as a search score for the side to move. Wins rank
    /// above every non-database score; inside a won (lost) region the expert
    /// eval and the half-move clock steer toward (away from) progress, since
    /// the database stores win/draw/loss only and the 40-move rule applies.
    /// `exact_draw`: score a draw as 0 (a result) rather than by the
    /// heuristic (a drawn region still played for chances).
    fn db_score(pos: &Position, v: u8, exact_draw: bool) -> f64 {
        let h = crate::expert::expert_eval(pos).clamp(-2000.0, 2000.0);
        let clock = 20.0 * pos.hmc as f64;
        match v {
            WIN => DB_WIN + h - clock,
            LOSS => -DB_WIN + h + clock,
            _ if exact_draw => 0.0,
            _ => h,
        }
    }

    /// Database value (side to move) if the position is covered.
    #[inline]
    fn db_value(&mut self, pos: &Position) -> Option<u8> {
        let db = self.egdb.as_ref()?;
        if pos.occupied().count_ones() > db.max_pieces {
            return None;
        }
        let v = db.value(pos)?;
        self.db_hits += 1;
        Some(v)
    }

    /// Whether `v` (for the side to move at `pos`) keeps the root's result.
    /// Nodes that change it are scored from the database and cut; nodes that
    /// keep it are searched on, so the engine still makes progress (wins
    /// within the 40-move rule, sidesteps repetitions) inside an endgame.
    #[inline]
    fn db_keeps_root_result(&self, pos: &Position, v: u8) -> bool {
        let Some((root_turn, root_v)) = self.db_root else { return false };
        let flip = |v| match v { WIN => LOSS, LOSS => WIN, d => d };
        (if pos.turn == root_turn { v } else { flip(v) }) == root_v
    }

    fn set_db_root(&mut self, pos: &Position) {
        self.db_root = self.db_value(pos).map(|v| (pos.turn, v));
    }

    #[inline]
    fn tt_index(&self, hash: u64, hmc: u32, rep: u64) -> usize {
        (rep_mix(hash ^ rep, hmc as i32) as usize) & (self.tt.len() - 1)
    }

    fn evaluate(&mut self, pos: &Position) -> f64 {
        self.evaluations += 1;
        match &self.eval {
            Eval::Benchmark => benchmark_eval(pos),
            Eval::Material => material_eval(pos),
            Eval::Expert => crate::expert::expert_eval(pos),
            Eval::Network(net) => net.value(pos, &mut self.vals) * crate::net::VALUE_SCALE,
        }
    }

    fn rep_inc(&mut self, h: u64) {
        let n = self.rep.entry(h).or_insert(0);
        if *n > 0 {
            self.rep_digest ^= rep_mix(h, *n);
        }
        *n += 1;
        self.rep_digest ^= rep_mix(h, *n);
    }

    fn rep_dec(&mut self, h: u64) {
        let n = self.rep.get_mut(&h).expect("repetition count underflow");
        self.rep_digest ^= rep_mix(h, *n);
        *n -= 1;
        if *n > 0 {
            self.rep_digest ^= rep_mix(h, *n);
        }
    }

    fn reset_root(&mut self, history: &[u64], depth: i32, timed: bool) {
        let want = 1usize << tt_bits(depth, timed);
        if self.tt.len() < want {
            self.tt = vec![TtSlot::default(); want];
            self.tt_age = 0;
        }
        self.tt_age = self.tt_age.wrapping_add(1);
        if self.tt_age == 0 {
            self.tt.fill(TtSlot::default());
            self.tt_age = 1;
        }
        self.killers = [[(0, 0); 2]; MAX_KILLER_PLY];
        *self.history = [[[0; 32]; 32]; 2];
        self.rep.clear();
        self.rep_digest = 0;
        // Occurrences strictly before the current node (drop its own entry).
        for &h in &history[..history.len().saturating_sub(1)] {
            self.rep_inc(h);
        }
        self.timed_out = false;
    }

    /// Exact minimax value of `pos` at `depth` (full windows at every root
    /// child; used for differential tests against the Python searcher).
    pub fn root_value(&mut self, pos: &Position, history: &[u64], depth: i32) -> f64 {
        self.reset_root(history, depth, false);
        self.set_db_root(pos);
        self.deadline = None;
        let moves = pos.legal_moves();
        if moves.is_empty() {
            return -MATE;
        }
        self.rep_inc(pos.hash);
        let mut best = f64::NEG_INFINITY;
        for mv in &moves {
            let v = -self.negamax(&pos.apply(mv), depth - 1, f64::NEG_INFINITY,
                                  f64::INFINITY, 1);
            best = best.max(v);
        }
        self.rep_dec(pos.hash);
        best
    }

    pub fn best_move(&mut self, pos: &Position, history: &[u64],
                     max_seconds: Option<f64>) -> Option<Move> {
        self.reset_root(history, self.depth, max_seconds.is_some());
        self.set_db_root(pos);
        let moves = pos.legal_moves();
        if moves.is_empty() {
            return None;
        }
        self.last_depth = 0;
        self.last_score = 0.0;
        if moves.len() == 1 {
            return Some(moves[0]);
        }
        self.deadline = max_seconds.map(|s| Instant::now() + std::time::Duration::from_secs_f64(s));
        let mut order = moves;
        self.rng.shuffle(&mut order);
        let mut best = order[0];
        for d in 1..=self.depth {
            let mut alpha = f64::NEG_INFINITY;
            let mut scores: Vec<f64> = Vec::with_capacity(order.len());
            self.rep_inc(pos.hash);
            for mv in &order {
                let v = -self.negamax(&pos.apply(mv), d - 1, f64::NEG_INFINITY, -alpha, 1);
                if self.timed_out {
                    break;
                }
                scores.push(v);
                if v > alpha {
                    alpha = v;
                }
            }
            self.rep_dec(pos.hash);
            if self.timed_out {
                break; // keep the best move of the last completed iteration
            }
            let mut ranked: Vec<(f64, Move)> = scores.into_iter().zip(order).collect();
            // Stable descending sort, like Python's sort(reverse=True).
            ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            order = ranked.into_iter().map(|(_, m)| m).collect();
            best = order[0];
            self.last_depth = d;
            self.last_score = alpha;
            if alpha >= MATE_BAND {
                break;
            }
        }
        Some(best)
    }

    /// Fixed-depth search that also returns the principal-variation leaf, for
    /// TD-Leaf training: `(move, value, leaf, kind)`, `kind` one of `LEAF_*`.
    /// Same rules, extensions, move ordering and root tie-breaking (shuffled
    /// order, first best) as `best_move`, but no transposition table, so the
    /// leaf is the one that actually produced the value.
    pub fn best_move_leaf(&mut self, pos: &Position, history: &[u64])
                          -> Option<(Move, f64, Position, u8)> {
        self.reset_root(history, 0, false);
        self.deadline = None;
        let mut order = pos.legal_moves();
        if order.is_empty() {
            return None;
        }
        self.rng.shuffle(&mut order);
        let mut best: Option<(Move, f64, Position, u8)> = None;
        let mut alpha = f64::NEG_INFINITY;
        self.rep_inc(pos.hash);
        for mv in &order {
            let (v, leaf, kind) = self.pv_negamax(&pos.apply(mv), self.depth - 1,
                                                  f64::NEG_INFINITY, -alpha, 1);
            let v = -v;
            if best.is_none_or(|b| v > b.1) {
                best = Some((*mv, v, leaf, kind));
            }
            alpha = alpha.max(v);
        }
        self.rep_dec(pos.hash);
        best
    }

    /// The reusable move list for `ply` (taken out; give it back with
    /// `put_buf` so its allocation is reused).
    #[inline]
    fn take_buf(&mut self, ply: u32) -> Vec<Move> {
        let ply = ply as usize;
        if self.move_bufs.len() <= ply {
            self.move_bufs.resize_with(ply + 1, || Vec::with_capacity(32));
        }
        std::mem::take(&mut self.move_bufs[ply])
    }

    #[inline]
    fn put_buf(&mut self, ply: u32, buf: Vec<Move>) {
        self.move_bufs[ply as usize] = buf;
    }

    /// Order `moves` in place: captures by number of pieces taken, quiet
    /// moves by killer slot then history score; `tt_move` always first.
    /// Stable, so equal scores keep generation order (deterministic).
    fn order_moves(&self, moves: &mut [Move], ply: u32, turn: u8,
                   tt_move: Option<(u8, u8, u32)>) {
        if moves.len() > 1 {
            if moves[0].cap != 0 {
                moves.sort_by_key(|m| std::cmp::Reverse(m.cap.count_ones()));
            } else {
                let killers = self.killers[(ply as usize).min(MAX_KILLER_PLY - 1)];
                let hist = &self.history[(turn - 1) as usize];
                moves.sort_by_key(|m| {
                    let fr_to = (m.fr, m.to);
                    std::cmp::Reverse(if fr_to == killers[0] {
                        u32::MAX
                    } else if fr_to == killers[1] {
                        u32::MAX - 1
                    } else {
                        hist[m.fr as usize][m.to as usize].min(u32::MAX - 2)
                    })
                });
            }
        }
        if let Some(tm) = tt_move {
            if let Some(i) = moves.iter().position(|m| m.key() == tm) {
                moves[..=i].rotate_right(1);
            }
        }
    }

    /// Remember a quiet move that caused a beta cutoff.
    #[inline]
    fn record_cutoff(&mut self, mv: &Move, ply: u32, turn: u8, depth: i32) {
        if mv.cap != 0 {
            return;
        }
        let k = &mut self.killers[(ply as usize).min(MAX_KILLER_PLY - 1)];
        let fr_to = (mv.fr, mv.to);
        if k[0] != fr_to {
            k[1] = k[0];
            k[0] = fr_to;
        }
        let d = depth.max(1) as u32;
        let h = &mut self.history[(turn - 1) as usize][mv.fr as usize][mv.to as usize];
        *h = h.saturating_add(d * d);
    }

    fn pv_negamax(&mut self, pos: &Position, depth: i32, alpha: f64, beta: f64,
                  ply: u32) -> (f64, Position, u8) {
        let mut moves = self.take_buf(ply);
        let out = self.pv_negamax_in(pos, depth, alpha, beta, ply, &mut moves);
        self.put_buf(ply, moves);
        out
    }

    fn pv_negamax_in(&mut self, pos: &Position, depth: i32, mut alpha: f64, beta: f64,
                     ply: u32, moves: &mut Vec<Move>) -> (f64, Position, u8) {
        self.nodes += 1;
        pos.legal_moves_into(moves);
        if moves.is_empty() {
            return (-(MATE - ply as f64), *pos, LEAF_MATE);
        }
        if pos.hmc >= MAX_HMC_PLIES || self.rep.get(&pos.hash).copied().unwrap_or(0) >= 2 {
            return (0.0, *pos, LEAF_DRAW);
        }
        let is_jump = moves[0].cap != 0;
        if (depth <= 0 && !is_jump) || ply >= MAX_PLY {
            return (self.evaluate(pos), *pos, LEAF_EVAL);
        }
        self.order_moves(moves, ply, pos.turn, None);
        let child_depth = if moves.len() == 1 && depth > 0 { depth } else { depth - 1 };
        let mut best = (f64::NEG_INFINITY, *pos, LEAF_EVAL);
        self.rep_inc(pos.hash);
        for mv in moves.iter() {
            let (v, leaf, kind) = self.pv_negamax(&pos.apply(mv), child_depth, -beta, -alpha,
                                                  ply + 1);
            let v = -v;
            if v > best.0 {
                best = (v, leaf, kind);
            }
            alpha = alpha.max(v);
            if alpha >= beta {
                self.record_cutoff(mv, ply, pos.turn, depth);
                break;
            }
        }
        self.rep_dec(pos.hash);
        best
    }

    fn negamax(&mut self, pos: &Position, depth: i32, alpha: f64, beta: f64,
               ply: u32) -> f64 {
        let mut moves = self.take_buf(ply);
        let v = self.negamax_in(pos, depth, alpha, beta, ply, &mut moves);
        self.put_buf(ply, moves);
        v
    }

    fn negamax_in(&mut self, pos: &Position, depth: i32, mut alpha: f64, mut beta: f64,
                  ply: u32, moves: &mut Vec<Move>) -> f64 {
        self.nodes += 1;
        if let Some(deadline) = self.deadline {
            if self.nodes & 0xFFF == 0 && Instant::now() > deadline {
                self.timed_out = true;
            }
        }
        if self.timed_out {
            return 0.0;
        }
        pos.legal_moves_into(moves);
        if moves.is_empty() {
            return -(MATE - ply as f64);
        }
        if pos.hmc >= MAX_HMC_PLIES {
            return 0.0;
        }
        if self.rep.get(&pos.hash).copied().unwrap_or(0) >= 2 {
            return 0.0;
        }
        let db = self.db_value(pos);
        if let Some(v) = db {
            if !self.db_keeps_root_result(pos, v) {
                return Self::db_score(pos, v, true);
            }
        }
        let idx = self.tt_index(pos.hash, pos.hmc, self.rep_digest);
        let slot = self.tt[idx];
        let hit = slot.age == self.tt_age && slot.hash == pos.hash && slot.hmc == pos.hmc
            && slot.rep == self.rep_digest;
        let mut tt_move = None;
        if hit {
            tt_move = Some(slot.mv);
            if slot.depth >= depth {
                if slot.flag == EXACT {
                    return slot.val;
                }
                if slot.flag == LOWER {
                    if slot.val > alpha {
                        alpha = slot.val;
                    }
                } else if slot.val < beta {
                    beta = slot.val;
                }
                if alpha >= beta {
                    return slot.val;
                }
            }
        }
        let is_jump = moves[0].cap != 0;
        if (depth <= 0 && !is_jump) || ply >= MAX_PLY {
            return match db {
                Some(v) => Self::db_score(pos, v, false),
                None => self.evaluate(pos),
            };
        }
        self.order_moves(moves, ply, pos.turn, tt_move);
        let child_depth = if moves.len() == 1 && depth > 0 { depth } else { depth - 1 };
        let mut best_val = f64::NEG_INFINITY;
        let mut best_mv = moves[0];
        let orig_alpha = alpha;
        self.rep_inc(pos.hash);
        for (i, mv) in moves.iter().enumerate() {
            let child = pos.apply(mv);
            // Principal-variation search: after the first move, test with a
            // zero-width window just above alpha and re-search only moves
            // that beat it. Values stay exact (alpha-beta bounds are sound
            // for any window).
            let v = if i > 0 && alpha.is_finite() && alpha.next_up() < beta {
                let v = -self.negamax(&child, child_depth, -alpha.next_up(), -alpha, ply + 1);
                if v > alpha && v < beta && !self.timed_out {
                    -self.negamax(&child, child_depth, -beta, -alpha, ply + 1)
                } else {
                    v
                }
            } else {
                -self.negamax(&child, child_depth, -beta, -alpha, ply + 1)
            };
            if self.timed_out {
                break;
            }
            if v > best_val {
                best_val = v;
                best_mv = *mv;
            }
            if v > alpha {
                alpha = v;
            }
            if alpha >= beta {
                self.record_cutoff(mv, ply, pos.turn, depth);
                break;
            }
        }
        self.rep_dec(pos.hash);
        if self.timed_out {
            return 0.0;
        }
        if depth >= 1 && best_val.abs() < MATE_BAND {
            let flag = if best_val <= orig_alpha {
                UPPER
            } else if best_val >= beta {
                LOWER
            } else {
                EXACT
            };
            let slot = &mut self.tt[idx];
            let same = slot.hash == pos.hash && slot.hmc == pos.hmc && slot.rep == self.rep_digest;
            if slot.age != self.tt_age || same || depth >= slot.depth {
                *slot = TtSlot { hash: pos.hash, rep: self.rep_digest, hmc: pos.hmc,
                                 age: self.tt_age, depth, flag, val: best_val,
                                 mv: best_mv.key() };
            }
        }
        best_val
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::{Activation, Step};

    /// Plain minimax with the same rules (mate, draw rules, capture and
    /// single-reply extensions, ply cap) but no pruning, TT or ordering.
    fn minimax(s: &mut Searcher, pos: &Position, depth: i32, ply: u32) -> f64 {
        let moves = pos.legal_moves();
        if moves.is_empty() {
            return -(MATE - ply as f64);
        }
        if pos.hmc >= MAX_HMC_PLIES || s.rep.get(&pos.hash).copied().unwrap_or(0) >= 2 {
            return 0.0;
        }
        let is_jump = moves[0].cap != 0;
        if (depth <= 0 && !is_jump) || ply >= MAX_PLY {
            return s.evaluate(pos);
        }
        let child_depth = if moves.len() == 1 && depth > 0 { depth } else { depth - 1 };
        s.rep_inc(pos.hash);
        let best = moves.iter()
            .map(|mv| -minimax(s, &pos.apply(mv), child_depth, ply + 1))
            .fold(f64::NEG_INFINITY, f64::max);
        s.rep_dec(pos.hash);
        best
    }

    fn network(rng: &mut Rng) -> Network {
        let mut w = || (rng.next_u64() % 2001) as f64 / 2000.0 - 0.5;
        let mut steps: Vec<Step> = (0..4).map(|h| Step {
            target: 37 + h, act: Activation::Tanh, bias: w(), response: 1.0,
            inputs: (0..36).map(|i| (i, w())).collect() }).collect();
        steps.push(Step { target: 36, act: Activation::Tanh, bias: w(), response: 1.0,
                          inputs: (0..41).filter(|&i| i != 36).map(|i| (i, w())).collect() });
        Network::new(41, 36, steps).unwrap()
    }

    /// Positions with game histories that contain repetitions (kings shuffle).
    fn games(rng: &mut Rng, n: usize) -> Vec<(Position, Vec<u64>)> {
        let mut out = Vec::new();
        while out.len() < n {
            let mut pos = Position::initial();
            let mut history = vec![pos.hash];
            for _ in 0..rng.below(140) {
                let moves = pos.legal_moves();
                if moves.is_empty() {
                    break;
                }
                pos = pos.apply(&moves[rng.below(moves.len())]);
                history.push(pos.hash);
            }
            if pos.legal_moves().len() > 1 {
                out.push((pos, history));
            }
        }
        out
    }

    #[test]
    fn pruned_search_equals_plain_minimax() {
        let mut rng = Rng::new(42);
        let evals = [Eval::Material, Eval::Benchmark, Eval::Expert,
                     Eval::Network(network(&mut rng))];
        for (pos, history) in games(&mut rng, 60) {
            for eval in &evals {
                for depth in 1..=5 {
                    let mut s = Searcher::new(eval.clone(), depth, 0);
                    let fast = s.root_value(&pos, &history, depth);
                    let mut plain = Searcher::new(eval.clone(), depth, 0);
                    plain.reset_root(&history, depth, false);
                    plain.rep_inc(pos.hash);
                    let slow = pos.legal_moves().iter()
                        .map(|mv| -minimax(&mut plain, &pos.apply(mv), depth - 1, 1))
                        .fold(f64::NEG_INFINITY, f64::max);
                    assert_eq!(fast, slow, "depth {depth} {eval:?}");
                }
            }
        }
    }

    #[test]
    fn best_move_is_a_minimax_maximizer() {
        let mut rng = Rng::new(7);
        let eval = Eval::Network(network(&mut rng));
        for (i, (pos, history)) in games(&mut rng, 40).into_iter().enumerate() {
            let depth = 4 + (i % 3) as i32;
            let mv = Searcher::new(eval.clone(), depth, i as u64)
                .best_move(&pos, &history, None).unwrap();
            let best = Searcher::new(eval.clone(), depth, 0).root_value(&pos, &history, depth);
            let child = pos.apply(&mv);
            let mut s = Searcher::new(eval.clone(), depth, 0);
            s.reset_root(&history, depth, false);
            s.rep_inc(pos.hash);
            let got = -minimax(&mut s, &child, depth - 1, 1);
            assert_eq!(got, best, "position {i} depth {depth}");
        }
    }
}
