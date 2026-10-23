//! Bitboard rules engine: a line-by-line port of `checkers/bitboard.py`.
//!
//! Square numbering, move-generation order, Zobrist keys and the half-move
//! clock all match the Python reference exactly, so move lists and hashes
//! can be compared one-to-one in differential tests.

use crate::zobrist::{Z_PIECE, Z_TURN};

pub const NUM_SQUARES: usize = 32;
pub const FULL_MASK: u32 = u32::MAX;
const DIR_DELTAS: [(i32, i32); 4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)];
const ALL_DIRS: [usize; 4] = [0, 1, 2, 3];
const MAN_DIRS_P1: [usize; 2] = [0, 1];
const MAN_DIRS_P2: [usize; 2] = [2, 3];
const CROWN_P1: u32 = 0x0000_000F;
const CROWN_P2: u32 = 0xF000_0000;
/// Longest possible jump path is bounded by the 12 opponent pieces.
pub const MAX_PATH: usize = 13;

pub fn sq_to_rc(s: usize) -> (i32, i32) {
    let row = (s >> 2) as i32;
    let col = 2 * (s & 3) as i32 + if row % 2 == 0 { 1 } else { 0 };
    (row, col)
}

fn rc_to_sq(row: i32, col: i32) -> i32 {
    if !(0..8).contains(&row) || !(0..8).contains(&col) || (row + col) % 2 == 0 {
        return -1;
    }
    row * 4 + (col - if row % 2 == 0 { 1 } else { 0 }) / 2
}

struct Tables {
    step: [[i8; NUM_SQUARES]; 4],
    jump: [[i8; NUM_SQUARES]; 4],
}

static TABLES: std::sync::LazyLock<Tables> = std::sync::LazyLock::new(|| {
    let mut t = Tables { step: [[-1; NUM_SQUARES]; 4], jump: [[-1; NUM_SQUARES]; 4] };
    for s in 0..NUM_SQUARES {
        let (r, c) = sq_to_rc(s);
        for (d, (dr, dc)) in DIR_DELTAS.iter().enumerate() {
            t.step[d][s] = rc_to_sq(r + dr, c + dc) as i8;
            t.jump[d][s] = rc_to_sq(r + 2 * dr, c + 2 * dc) as i8;
        }
    }
    t
});

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    pub fr: u8,
    pub to: u8,
    pub cap: u32,
    pub path_len: u8,
    pub path: [u8; MAX_PATH],
}

impl Move {
    fn simple(fr: usize, to: usize) -> Move {
        let mut path = [0u8; MAX_PATH];
        path[0] = fr as u8;
        path[1] = to as u8;
        Move { fr: fr as u8, to: to as u8, cap: 0, path_len: 2, path }
    }

    pub fn path(&self) -> &[u8] {
        &self.path[..self.path_len as usize]
    }

    /// Identity used by search (matches Python's `(fr, to, cap)` keys).
    pub fn key(&self) -> (u8, u8, u32) {
        (self.fr, self.to, self.cap)
    }
}

/// Neighbour of `s` in direction `d` (0=NW, 1=NE, 2=SW, 3=SE), or -1.
#[inline]
pub fn step(d: usize, s: usize) -> i8 {
    TABLES.step[d][s]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Position {
    pub m1: u32,
    pub k1: u32,
    pub m2: u32,
    pub k2: u32,
    pub turn: u8,
    pub hmc: u32,
    pub hash: u64,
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

impl Position {
    pub fn new(m1: u32, k1: u32, m2: u32, k2: u32, turn: u8, hmc: u32) -> Position {
        let mut p = Position { m1, k1, m2, k2, turn, hmc, hash: 0 };
        p.hash = p.compute_hash();
        p
    }

    pub fn initial() -> Position {
        Position::new(0xFFF0_0000, 0, 0x0000_0FFF, 0, 1, 0)
    }

    pub fn compute_hash(&self) -> u64 {
        let mut h = 0u64;
        for (kind, mask) in [self.m1, self.k1, self.m2, self.k2].into_iter().enumerate() {
            for s in bits(mask) {
                h ^= Z_PIECE[kind][s];
            }
        }
        if self.turn == 2 {
            h ^= Z_TURN;
        }
        h
    }

    #[inline]
    pub fn occupied(&self) -> u32 {
        self.m1 | self.k1 | self.m2 | self.k2
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        let mut out = Vec::with_capacity(16);
        self.legal_moves_into(&mut out);
        out
    }

    pub fn legal_moves_into(&self, out: &mut Vec<Move>) {
        out.clear();
        let (my_men, my_kings, opp_all, crown, man_dirs): (u32, u32, u32, u32, &[usize]) =
            if self.turn == 1 {
                (self.m1, self.k1, self.m2 | self.k2, CROWN_P1, &MAN_DIRS_P1)
            } else {
                (self.m2, self.k2, self.m1 | self.k1, CROWN_P2, &MAN_DIRS_P2)
            };
        let occ = self.occupied();
        for s in bits(my_men) {
            jump_dfs(s, false, occ & !(1 << s), opp_all, man_dirs, crown, out);
        }
        for s in bits(my_kings) {
            jump_dfs(s, true, occ & !(1 << s), opp_all, man_dirs, crown, out);
        }
        if !out.is_empty() {
            return;
        }
        let t = &*TABLES;
        let empty = !occ;
        for s in bits(my_men) {
            for &d in man_dirs {
                let to = t.step[d][s];
                if to >= 0 && (empty >> to) & 1 == 1 {
                    out.push(Move::simple(s, to as usize));
                }
            }
        }
        for s in bits(my_kings) {
            for d in ALL_DIRS {
                let to = t.step[d][s];
                if to >= 0 && (empty >> to) & 1 == 1 {
                    out.push(Move::simple(s, to as usize));
                }
            }
        }
    }

    pub fn apply(&self, mv: &Move) -> Position {
        let fr_bit = 1u32 << mv.fr;
        let to_bit = 1u32 << mv.to;
        let (mut m1, mut k1, mut m2, mut k2) = (self.m1, self.k1, self.m2, self.k2);
        let mut h = self.hash;
        let (fr, to) = (mv.fr as usize, mv.to as usize);
        let was_king;
        if self.turn == 1 {
            was_king = k1 & fr_bit != 0;
            let crowned = !was_king && to_bit & CROWN_P1 != 0;
            if was_king {
                k1 = (k1 & !fr_bit) | to_bit;
                h ^= Z_PIECE[1][fr] ^ Z_PIECE[1][to];
            } else {
                m1 &= !fr_bit;
                h ^= Z_PIECE[0][fr];
                if crowned {
                    k1 |= to_bit;
                    h ^= Z_PIECE[1][to];
                } else {
                    m1 |= to_bit;
                    h ^= Z_PIECE[0][to];
                }
            }
            if mv.cap != 0 {
                for s in bits(mv.cap & m2) {
                    h ^= Z_PIECE[2][s];
                }
                for s in bits(mv.cap & k2) {
                    h ^= Z_PIECE[3][s];
                }
                m2 &= !mv.cap;
                k2 &= !mv.cap;
            }
        } else {
            was_king = k2 & fr_bit != 0;
            let crowned = !was_king && to_bit & CROWN_P2 != 0;
            if was_king {
                k2 = (k2 & !fr_bit) | to_bit;
                h ^= Z_PIECE[3][fr] ^ Z_PIECE[3][to];
            } else {
                m2 &= !fr_bit;
                h ^= Z_PIECE[2][fr];
                if crowned {
                    k2 |= to_bit;
                    h ^= Z_PIECE[3][to];
                } else {
                    m2 |= to_bit;
                    h ^= Z_PIECE[2][to];
                }
            }
            if mv.cap != 0 {
                for s in bits(mv.cap & m1) {
                    h ^= Z_PIECE[0][s];
                }
                for s in bits(mv.cap & k1) {
                    h ^= Z_PIECE[1][s];
                }
                m1 &= !mv.cap;
                k1 &= !mv.cap;
            }
        }
        h ^= Z_TURN;
        let hmc = if mv.cap != 0 || !was_king { 0 } else { self.hmc + 1 };
        Position { m1, k1, m2, k2, turn: if self.turn == 1 { 2 } else { 1 }, hmc, hash: h }
    }

    /// Material in centipawns from player 1's perspective (man 100, king 140).
    pub fn material_p1(&self) -> i32 {
        100 * (self.m1.count_ones() as i32 - self.m2.count_ones() as i32)
            + 140 * (self.k1.count_ones() as i32 - self.k2.count_ones() as i32)
    }
}

fn jump_dfs(origin: usize, is_king: bool, occ_wo_origin: u32, opp_all: u32,
            man_dirs: &[usize], crown: u32, out: &mut Vec<Move>) {
    let dirs: &[usize] = if is_king { &ALL_DIRS } else { man_dirs };
    let mut path = [0u8; MAX_PATH];
    path[0] = origin as u8;
    rec(origin, 0, &mut path, 1, origin, is_king, occ_wo_origin, opp_all, dirs, crown, out);
}

#[allow(clippy::too_many_arguments)]
fn rec(s: usize, cap: u32, path: &mut [u8; MAX_PATH], len: usize, origin: usize,
       is_king: bool, occ: u32, opp_all: u32, dirs: &[usize], crown: u32,
       out: &mut Vec<Move>) {
    let t = &*TABLES;
    let mut extended = false;
    for &d in dirs {
        let m = t.step[d][s];
        let l = t.jump[d][s];
        if m < 0 || l < 0 {
            continue;
        }
        let mb = 1u32 << m;
        if opp_all & mb == 0 || cap & mb != 0 {
            continue;
        }
        if (occ >> l) & 1 == 1 {
            continue;
        }
        extended = true;
        let ncap = cap | mb;
        path[len] = l as u8;
        if !is_king && (1u32 << l) & crown != 0 {
            out.push(jump_move(origin, l as usize, ncap, path, len + 1));
        } else {
            rec(l as usize, ncap, path, len + 1, origin, is_king, occ, opp_all, dirs, crown, out);
        }
    }
    if !extended && cap != 0 {
        out.push(jump_move(origin, s, cap, path, len));
    }
}

fn jump_move(origin: usize, to: usize, cap: u32, path: &[u8; MAX_PATH], len: usize) -> Move {
    let mut p = [0u8; MAX_PATH];
    p[..len].copy_from_slice(&path[..len]);
    Move { fr: origin as u8, to: to as u8, cap, path_len: len as u8, path: p }
}

pub fn perft(pos: &Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = pos.legal_moves();
    if depth == 1 {
        return moves.len() as u64;
    }
    moves.iter().map(|mv| perft(&pos.apply(mv), depth - 1)).sum()
}
