//! "Expert" hand-crafted evaluation: the strong hand-crafted baseline.
//!
//! Terms are standard checkers knowledge (material with kings worth more,
//! trading down when ahead, back-rank and bridge defence, centre control,
//! king centralisation, mobility, runaway men, endgame king handling).
//! Weights are fixed a priori in `W` below and were NOT tuned against any
//! learned evaluator, so comparisons against it stay fair. Units: a man = 100.
//!
//! Geometry (see `board::sq_to_rc`): player 1 (Black, moves first) starts on
//! rows 5-7 and crowns on row 0; player 2 starts on rows 0-2 and crowns on
//! row 7. The position is symmetric under a 180-degree rotation with colours
//! swapped, and the evaluation respects that symmetry exactly.

use std::sync::LazyLock;

use crate::board::{sq_to_rc, step, Position, NUM_SQUARES};

/// Fixed weights (centipawns: man = 100).
pub struct Weights {
    pub man: f64,
    pub king: f64,
    /// Per removed piece (24 - pieces on board), to the side ahead in material.
    pub trade: f64,
    /// Per row a man has advanced from its home row.
    pub advance: f64,
    /// Per man on its own home row while the opponent has no king.
    pub back_rank: f64,
    /// Both bridge squares held while the opponent has no king.
    pub bridge: f64,
    /// Man on one of the 8 centre squares (rows 2-5, cols 2-5; standard
    /// 10, 11, 14, 15, 18, 19, 22, 23).
    pub centre_man: f64,
    /// King on one of the 12 central squares (rows 2-5, cols 1-6).
    pub centre_king: f64,
    /// King on the board edge.
    pub edge_king: f64,
    /// Per empty square a piece could step to.
    pub mobility: f64,
    /// Runaway man (no opposing piece in its forward cone): base bonus,
    /// minus `runaway_row` per row still to go.
    pub runaway: f64,
    pub runaway_row: f64,
    /// Endgame (<= `endgame_pieces` pieces, one side ahead by a man or more):
    /// weaker side's king in a double corner; stronger side's king per
    /// square of distance to the nearest opposing piece (a penalty).
    pub endgame_pieces: u32,
    pub double_corner: f64,
    pub hunt_distance: f64,
}

pub const W: Weights = Weights {
    man: 100.0,
    king: 135.0,
    trade: 3.0,
    advance: 2.0,
    back_rank: 5.0,
    bridge: 12.0,
    centre_man: 3.0,
    centre_king: 6.0,
    edge_king: -4.0,
    mobility: 2.0,
    runaway: 30.0,
    runaway_row: 4.0,
    endgame_pieces: 10,
    double_corner: 10.0,
    hunt_distance: -2.0,
};

struct Masks {
    /// Home (back) row of player 1 / 2.
    home: [u32; 2],
    /// Bridge squares of player 1 / 2 (standard 1 & 3 for Black, 30 & 32 for White).
    bridge: [u32; 2],
    centre_man: u32,
    centre_king: u32,
    edge: u32,
    double_corner: u32,
    /// Forward cone of a man of player 1 / 2 on each square (rows ahead,
    /// within the diagonal spread), excluding the square itself.
    cone: [[u32; NUM_SQUARES]; 2],
}

fn mask(pred: impl Fn(i32, i32) -> bool) -> u32 {
    (0..NUM_SQUARES).filter(|&s| { let (r, c) = sq_to_rc(s); pred(r, c) })
        .fold(0, |m, s| m | 1 << s)
}

static MASKS: LazyLock<Masks> = LazyLock::new(|| {
    let mut cone = [[0u32; NUM_SQUARES]; 2];
    for s in 0..NUM_SQUARES {
        let (r, c) = sq_to_rc(s);
        cone[0][s] = mask(|r2, c2| r2 < r && (c2 - c).abs() <= r - r2);
        cone[1][s] = mask(|r2, c2| r2 > r && (c2 - c).abs() <= r2 - r);
    }
    let bridge_p1 = mask(|r, c| r == 7 && (c == 2 || c == 6));
    Masks {
        home: [mask(|r, _| r == 7), mask(|r, _| r == 0)],
        bridge: [bridge_p1, bridge_p1.reverse_bits()],
        centre_man: mask(|r, c| (2..=5).contains(&r) && (2..=5).contains(&c)),
        centre_king: mask(|r, c| (2..=5).contains(&r) && (1..=6).contains(&c)),
        edge: mask(|r, c| r == 0 || r == 7 || c == 0 || c == 7),
        double_corner: mask(|r, c| matches!((r, c), (0, 1) | (1, 0) | (7, 6) | (6, 7))),
        cone,
    }
});

#[inline]
fn bits(mut m: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (m != 0).then(|| { let s = m.trailing_zeros() as usize; m &= m - 1; s })
    })
}

fn chebyshev(a: usize, b: usize) -> i32 {
    let ((r1, c1), (r2, c2)) = (sq_to_rc(a), sq_to_rc(b));
    (r1 - r2).abs().max((c1 - c2).abs())
}

/// Positional terms for one side (`p` = 0 for player 1, 1 for player 2).
fn side_terms(p: usize, men: u32, kings: u32, opp_men: u32, opp_kings: u32) -> f64 {
    let m = &*MASKS;
    let empty = !(men | kings | opp_men | opp_kings);
    let opp_all = opp_men | opp_kings;
    let man_dirs: [usize; 2] = if p == 0 { [0, 1] } else { [2, 3] };
    let mut score = 0.0;

    for s in bits(men) {
        let (r, _) = sq_to_rc(s);
        let to_go = if p == 0 { r } else { 7 - r };
        score += W.advance * (7 - to_go) as f64;
        if m.cone[p][s] & opp_all == 0 {
            score += W.runaway - W.runaway_row * to_go as f64;
        }
        for d in man_dirs {
            let t = step(d, s);
            if t >= 0 && empty >> t & 1 == 1 {
                score += W.mobility;
            }
        }
    }
    for s in bits(kings) {
        for d in 0..4 {
            let t = step(d, s);
            if t >= 0 && empty >> t & 1 == 1 {
                score += W.mobility;
            }
        }
    }
    score += W.centre_man * (men & m.centre_man).count_ones() as f64;
    score += W.centre_king * (kings & m.centre_king).count_ones() as f64;
    score += W.edge_king * (kings & m.edge).count_ones() as f64;
    if opp_kings == 0 {
        score += W.back_rank * (men & m.home[p]).count_ones() as f64;
        if men & m.bridge[p] == m.bridge[p] {
            score += W.bridge;
        }
    }
    score
}

/// Expert evaluation from the side to move's point of view.
pub fn expert_eval(pos: &Position) -> f64 {
    let pieces = (pos.m1 | pos.k1 | pos.m2 | pos.k2).count_ones();
    let material = W.man * (pos.m1.count_ones() as f64 - pos.m2.count_ones() as f64)
        + W.king * (pos.k1.count_ones() as f64 - pos.k2.count_ones() as f64);
    let mut score = material;
    let lead = if material > 0.0 { 1.0 } else if material < 0.0 { -1.0 } else { 0.0 };
    score += W.trade * (24 - pieces as i32) as f64 * lead;
    score += side_terms(0, pos.m1, pos.k1, pos.m2, pos.k2);
    score -= side_terms(1, pos.m2, pos.k2, pos.m1, pos.k1);

    if pieces <= W.endgame_pieces && material.abs() >= W.man {
        // Stronger side hunts with its kings; weaker side hides in double corners.
        let (strong_k, weak_all, weak_k, sign) = if material > 0.0 {
            (pos.k1, pos.m2 | pos.k2, pos.k2, 1.0)
        } else {
            (pos.k2, pos.m1 | pos.k1, pos.k1, -1.0)
        };
        let mut hunt = 0.0;
        for k in bits(strong_k) {
            let d = bits(weak_all).map(|o| chebyshev(k, o)).min().unwrap_or(0);
            hunt += W.hunt_distance * d as f64;
        }
        let hide = W.double_corner * (weak_k & MASKS.double_corner).count_ones() as f64;
        score += sign * (hunt - hide);
    }
    if pos.turn == 1 { score } else { -score }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::Rng;

    /// 180-degree rotation with colours and side to move swapped.
    fn mirror(p: &Position) -> Position {
        Position::new(p.m2.reverse_bits(), p.k2.reverse_bits(), p.m1.reverse_bits(),
                      p.k1.reverse_bits(), 3 - p.turn, p.hmc)
    }

    #[test]
    fn symmetric_under_colour_mirror() {
        let mut rng = Rng::new(5);
        for _ in 0..300 {
            let mut pos = Position::initial();
            for _ in 0..rng.below(120) {
                let moves = pos.legal_moves();
                if moves.is_empty() {
                    break;
                }
                pos = pos.apply(&moves[rng.below(moves.len())]);
            }
            assert_eq!(expert_eval(&pos), expert_eval(&mirror(&pos)), "{pos:?}");
        }
    }

    #[test]
    fn masks_match_the_geometry() {
        let m = &*MASKS;
        assert_eq!(m.home[0], 0xF000_0000);
        assert_eq!(m.home[1], 0x0000_000F);
        assert_eq!(m.centre_man.count_ones(), 8);
        assert_eq!(m.centre_king.count_ones(), 12);
        assert_eq!(m.double_corner.count_ones(), 4);
        // Standard squares 1 and 3 (engine 31 and 29) are Black's bridge.
        assert_eq!(m.bridge[0], 1 << 31 | 1 << 29);
        assert_eq!(m.bridge[1], 1 << 0 | 1 << 2);
        // Cones point toward the crown row: a Black man's never includes its home row.
        assert_eq!(m.cone[0][24] & m.home[0], 0);
        assert_eq!(m.cone[0][24] & m.home[1], m.home[1]);
        assert_eq!(expert_eval(&Position::initial()), 0.0);
    }
}
