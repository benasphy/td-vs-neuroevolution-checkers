//! Agents and the game loop: ports of `ai/ladder.py` agents,
//! `checkers/game.py` draw rules and `ai/arena.py::play_game` termination.

use std::collections::HashMap;

use crate::board::{Move, Position};
use crate::search::{Eval, Rng, Searcher, MAX_HMC_PLIES};

#[derive(Clone, Debug)]
pub enum AgentSpec {
    Random,
    Search { eval: Eval, depth: i32, max_seconds: Option<f64>,
             egdb: Option<std::sync::Arc<crate::egdb::Db>> },
}

pub enum Agent {
    Random(Rng),
    Search(Box<Searcher>, Option<f64>),
}

impl Agent {
    pub fn new(spec: &AgentSpec, seed: u64) -> Agent {
        match spec {
            AgentSpec::Random => Agent::Random(Rng::new(seed)),
            AgentSpec::Search { eval, depth, max_seconds, egdb } => {
                let mut searcher = Searcher::new(eval.clone(), *depth, seed);
                searcher.egdb = egdb.clone();
                Agent::Search(Box::new(searcher), *max_seconds)
            }
        }
    }

    pub fn select(&mut self, pos: &Position, history: &[u64]) -> Option<Move> {
        match self {
            Agent::Random(rng) => {
                let moves = pos.legal_moves();
                if moves.is_empty() { None } else { Some(moves[rng.below(moves.len())]) }
            }
            Agent::Search(searcher, max_seconds) => searcher.best_move(pos, history, *max_seconds),
        }
    }

    pub fn counters(&self) -> (u64, u64) {
        match self {
            Agent::Random(_) => (0, 0),
            Agent::Search(s, _) => (s.nodes, s.evaluations),
        }
    }
}

pub struct GameResult {
    /// 1 or 2 for a natural win, 0 for a rule draw, -1 when stopped at max_plies.
    pub winner: i32,
    pub reason: &'static str,
    pub plies: u32,
    pub material_p1: i32,
    pub moves: Vec<Move>,
    pub final_pos: Position,
    pub counters: [(u64, u64); 2],
}

/// Play from `pos`, whose game history (including `pos` itself) is `history`;
/// `start_plies` opening plies already count toward `max_plies`.
pub fn play_game(spec_p1: &AgentSpec, seed_p1: u64, spec_p2: &AgentSpec, seed_p2: u64,
                 mut pos: Position, mut history: Vec<u64>, start_plies: u32,
                 max_plies: u32) -> GameResult {
    let mut agents = [Agent::new(spec_p1, seed_p1), Agent::new(spec_p2, seed_p2)];
    let mut counts: HashMap<u64, u32> = HashMap::new();
    for &h in &history {
        *counts.entry(h).or_insert(0) += 1;
    }
    let drawn = |pos: &Position, counts: &HashMap<u64, u32>| -> Option<&'static str> {
        if pos.hmc >= MAX_HMC_PLIES {
            Some("40-move rule")
        } else if counts.get(&pos.hash).copied().unwrap_or(0) >= 3 {
            Some("threefold repetition")
        } else {
            None
        }
    };
    let mut plies = start_plies;
    let mut moves = Vec::new();
    loop {
        let legal = pos.legal_moves();
        if legal.is_empty() {
            let winner = if pos.turn == 1 { 2 } else { 1 };
            return finish(winner, "natural", plies, pos, moves, &agents);
        }
        if let Some(reason) = drawn(&pos, &counts) {
            return finish(0, reason, plies, pos, moves, &agents);
        }
        if plies >= max_plies {
            return finish(-1, "max_plies", plies, pos, moves, &agents);
        }
        let side = (pos.turn - 1) as usize;
        let mv = agents[side].select(&pos, &history)
            .expect("agent returned no move in a non-terminal position");
        pos = pos.apply(&mv);
        history.push(pos.hash);
        *counts.entry(pos.hash).or_insert(0) += 1;
        moves.push(mv);
        plies += 1;
    }
}

fn finish(winner: i32, reason: &'static str, plies: u32, pos: Position, moves: Vec<Move>,
          agents: &[Agent; 2]) -> GameResult {
    GameResult { winner, reason, plies, material_p1: pos.material_p1(), moves,
                 final_pos: pos, counters: [agents[0].counters(), agents[1].counters()] }
}

/// One move of a TD-Leaf self-play game: the side that moved, its search
/// value (side-to-move scale) and the principal-variation leaf.
pub struct LeafRecord {
    pub root_turn: u8,
    pub value: f64,
    pub leaf: Position,
    pub kind: u8,
}

/// Self-play with one evaluator for both sides, recording every move's PV
/// leaf. Termination and draw rules match `play_game`.
pub fn tdleaf_game(eval: &Eval, depth: i32, seed: u64, mut pos: Position, mut history: Vec<u64>,
                   start_plies: u32, max_plies: u32) -> (i32, &'static str, u32, Vec<LeafRecord>) {
    let mut searcher = Searcher::new(eval.clone(), depth, seed);
    let mut counts: HashMap<u64, u32> = HashMap::new();
    for &h in &history {
        *counts.entry(h).or_insert(0) += 1;
    }
    let mut plies = start_plies;
    let mut records = Vec::new();
    loop {
        if pos.legal_moves().is_empty() {
            return (if pos.turn == 1 { 2 } else { 1 }, "natural", plies, records);
        }
        if pos.hmc >= MAX_HMC_PLIES {
            return (0, "40-move rule", plies, records);
        }
        if counts.get(&pos.hash).copied().unwrap_or(0) >= 3 {
            return (0, "threefold repetition", plies, records);
        }
        if plies >= max_plies {
            return (-1, "max_plies", plies, records);
        }
        let (mv, value, leaf, kind) = searcher.best_move_leaf(&pos, &history)
            .expect("no move in a non-terminal position");
        records.push(LeafRecord { root_turn: pos.turn, value, leaf, kind });
        pos = pos.apply(&mv);
        history.push(pos.hash);
        *counts.entry(pos.hash).or_insert(0) += 1;
        plies += 1;
    }
}
