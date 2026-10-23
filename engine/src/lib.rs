//! `checkers_rs`: Rust core for the NEAT checkers study.
//!
//! Positions cross the boundary as `(m1, k1, m2, k2, turn, hmc)` tuples and
//! moves as `(fr, to, cap, path)`. Hashes equal `checkers.bitboard` hashes.
//! The Python wrapper is `ai/rust_backend.py`.

pub mod board;
pub mod egdb;
pub mod expert;
pub mod game;
pub mod net;
pub mod search;
mod zobrist;

use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;

use board::{Move, Position};
use game::AgentSpec;
use net::{Activation, Network, Step};
use search::{Eval, Searcher};

type PosTuple = (u32, u32, u32, u32, u8, u32);
type MoveTuple = (u8, u8, u32, Vec<u32>);
type FinalPos = (u32, u32, u32, u32, u8, u32, u64);

fn position(p: PosTuple) -> PyResult<Position> {
    let (m1, k1, m2, k2, turn, hmc) = p;
    if turn != 1 && turn != 2 {
        return Err(PyValueError::new_err("turn must be 1 or 2"));
    }
    if (m1 | k1) & (m2 | k2) != 0 || m1 & k1 != 0 || m2 & k2 != 0 {
        return Err(PyValueError::new_err("overlapping piece bitboards"));
    }
    Ok(Position::new(m1, k1, m2, k2, turn, hmc))
}

fn move_tuple(mv: &Move) -> MoveTuple {
    (mv.fr, mv.to, mv.cap, mv.path().iter().map(|&s| s as u32).collect())
}

/// A playing agent: random mover or alpha-beta with a chosen evaluation.
#[pyclass(module = "checkers_rs", frozen)]
#[derive(Clone)]
struct Agent {
    spec: AgentSpec,
}

#[pymethods]
impl Agent {
    #[staticmethod]
    fn random() -> Agent {
        Agent { spec: AgentSpec::Random }
    }

    /// Alpha-beta with the reference `benchmark_eval` ("material-dN" rungs).
    #[staticmethod]
    #[pyo3(signature = (depth, max_seconds=None))]
    fn benchmark(depth: i32, max_seconds: Option<f64>) -> Agent {
        Agent { spec: AgentSpec::Search { eval: Eval::Benchmark, depth, max_seconds, egdb: None } }
    }

    /// Alpha-beta with the expert hand-crafted evaluation (`expert.rs`).
    #[staticmethod]
    #[pyo3(signature = (depth, max_seconds=None))]
    fn expert(depth: i32, max_seconds: Option<f64>) -> Agent {
        Agent { spec: AgentSpec::Search { eval: Eval::Expert, depth, max_seconds, egdb: None } }
    }

    /// Alpha-beta with pure `material_eval`.
    #[staticmethod]
    #[pyo3(signature = (depth, max_seconds=None))]
    fn material(depth: i32, max_seconds: Option<f64>) -> Agent {
        Agent { spec: AgentSpec::Search { eval: Eval::Material, depth, max_seconds, egdb: None } }
    }

    /// Alpha-beta with a compiled NEAT network. `steps` items are
    /// `(target, activation, bias, response, [(source, weight), ...])`.
    #[staticmethod]
    #[pyo3(signature = (depth, size, output, steps, max_seconds=None))]
    fn network(depth: i32, size: usize, output: usize,
               steps: Vec<(usize, String, f64, f64, Vec<(usize, f64)>)>,
               max_seconds: Option<f64>) -> PyResult<Agent> {
        let mut compiled = Vec::with_capacity(steps.len());
        for (target, act, bias, response, inputs) in steps {
            let act = Activation::parse(&act).map_err(PyValueError::new_err)?;
            compiled.push(Step { target, act, bias, response, inputs });
        }
        let net = Network::new(size, output, compiled).map_err(PyValueError::new_err)?;
        Ok(Agent { spec: AgentSpec::Search { eval: Eval::Network(net), depth, max_seconds, egdb: None } })
    }

    /// Static evaluation of `pos` (network: clamped value in [-1, 1]).
    fn static_value(&self, pos: PosTuple) -> PyResult<f64> {
        let pos = position(pos)?;
        Ok(match &self.spec {
            AgentSpec::Random => 0.0,
            AgentSpec::Search { eval, .. } => match eval {
                Eval::Benchmark => search::benchmark_eval(&pos),
                Eval::Material => search::material_eval(&pos),
                Eval::Expert => expert::expert_eval(&pos),
                Eval::Network(net) => net.value(&pos, &mut Vec::new()),
            },
        })
    }

    /// Exact search value of `pos` at `depth` given the game hash history.
    fn root_value(&self, pos: PosTuple, history: Vec<u64>, depth: i32) -> PyResult<f64> {
        let pos = position(pos)?;
        match &self.spec {
            AgentSpec::Random => Err(PyValueError::new_err("random agent does not search")),
            AgentSpec::Search { eval, .. } => {
                Ok(Searcher::new(eval.clone(), depth, 0).root_value(&pos, &history, depth))
            }
        }
    }

    /// TD-Leaf self-play game (this agent on both sides). Returns
    /// `(winner, reason, plies, records)` with winner -1 at `max_plies`, and
    /// one `(root_turn, value, leaf (m1, k1, m2, k2, turn), kind)` per move;
    /// kind 0 = network leaf, 1 = mate, 2 = rule draw.
    fn tdleaf_game(&self, py: Python<'_>, seed: u64, pos: PosTuple, history: Vec<u64>,
                   start_plies: u32, max_plies: u32)
                   -> PyResult<(i32, String, u32, Vec<(u8, f64, (u32, u32, u32, u32, u8), u8)>)> {
        let pos = position(pos)?;
        let AgentSpec::Search { eval, depth, .. } = &self.spec else {
            return Err(PyValueError::new_err("tdleaf_game needs a search agent"));
        };
        let (winner, reason, plies, records) = py.detach(|| {
            game::tdleaf_game(eval, *depth, seed, pos, history, start_plies, max_plies)
        });
        Ok((winner, reason.to_string(), plies, records.into_iter()
            .map(|r| (r.root_turn, r.value, (r.leaf.m1, r.leaf.k1, r.leaf.m2, r.leaf.k2, r.leaf.turn), r.kind))
            .collect()))
    }

    /// The same agent probing `egdb` at every non-root search node (the
    /// showcase agent; never used for research agents).
    fn with_egdb(&self, egdb: &Egdb) -> PyResult<Agent> {
        let AgentSpec::Search { eval, depth, max_seconds, .. } = &self.spec else {
            return Err(PyValueError::new_err("only search agents can use a database"));
        };
        Ok(Agent { spec: AgentSpec::Search { eval: eval.clone(), depth: *depth,
                                             max_seconds: *max_seconds,
                                             egdb: Some(egdb.db.clone()) } })
    }

    /// Search `pos` for the showcase UI: `(move, score, depth, nodes,
    /// db_hits)`, score from the mover's view of the last completed
    /// iteration (0 and depth 0 for a forced move). Releases the GIL.
    fn think(&self, py: Python<'_>, pos: PosTuple, history: Vec<u64>, seed: u64)
             -> PyResult<(Option<MoveTuple>, f64, i32, u64, u64)> {
        let pos = position(pos)?;
        let AgentSpec::Search { eval, depth, max_seconds, egdb } = &self.spec else {
            return Err(PyValueError::new_err("think needs a search agent"));
        };
        let (mv, score, reached, nodes, hits) = py.detach(|| {
            let mut s = Searcher::new(eval.clone(), *depth, seed);
            s.egdb = egdb.clone();
            let mv = s.best_move(&pos, &history, *max_seconds);
            (mv, s.last_score, s.last_depth, s.nodes, s.db_hits)
        });
        Ok((mv.as_ref().map(move_tuple), score, reached, nodes, hits))
    }

    /// Move chosen from `pos`; returns `(move, nodes, evaluations)`.
    fn best_move(&self, pos: PosTuple, history: Vec<u64>, seed: u64)
                 -> PyResult<(Option<MoveTuple>, u64, u64)> {
        let pos = position(pos)?;
        let mut agent = game::Agent::new(&self.spec, seed);
        let mv = agent.select(&pos, &history);
        let (nodes, evals) = agent.counters();
        Ok((mv.as_ref().map(move_tuple), nodes, evals))
    }
}

#[pyfunction]
fn perft(pos: PosTuple, depth: u32) -> PyResult<u64> {
    Ok(board::perft(&position(pos)?, depth))
}

#[pyfunction]
fn legal_moves(pos: PosTuple) -> PyResult<Vec<MoveTuple>> {
    Ok(position(pos)?.legal_moves().iter().map(move_tuple).collect())
}

/// Apply the legal move identified by `(fr, to, cap)`; returns the new
/// position tuple plus its hash.
#[pyfunction]
fn apply_move(pos: PosTuple, fr: u8, to: u8, cap: u32) -> PyResult<FinalPos> {
    let pos = position(pos)?;
    let mv = pos.legal_moves().into_iter().find(|m| m.key() == (fr, to, cap))
        .ok_or_else(|| PyValueError::new_err("illegal move"))?;
    let p = pos.apply(&mv);
    Ok((p.m1, p.k1, p.m2, p.k2, p.turn, p.hmc, p.hash))
}

#[pyfunction]
fn position_hash(pos: PosTuple) -> PyResult<u64> {
    Ok(position(pos)?.hash)
}

#[pyfunction]
fn encode(pos: PosTuple) -> PyResult<Vec<f64>> {
    let mut x = [0.0; net::NUM_INPUTS];
    net::encode(&position(pos)?, &mut x);
    Ok(x.to_vec())
}

/// Play one game. Returns `(winner, reason, plies, material_p1, moves,
/// final_position, (nodes_p1, evals_p1), (nodes_p2, evals_p2))`; winner is
/// 1/2, 0 for a rule draw, or -1 when stopped at `max_plies`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn play_game(agent_p1: &Agent, seed_p1: u64, agent_p2: &Agent, seed_p2: u64,
             pos: PosTuple, history: Vec<u64>, start_plies: u32, max_plies: u32)
             -> PyResult<(i32, String, u32, i32, Vec<MoveTuple>, FinalPos, (u64, u64), (u64, u64))> {
    let pos = position(pos)?;
    if history.last() != Some(&pos.hash) {
        return Err(PyValueError::new_err("history must end with the start position's hash"));
    }
    let r = game::play_game(&agent_p1.spec, seed_p1, &agent_p2.spec, seed_p2, pos, history,
                            start_plies, max_plies);
    let f = r.final_pos;
    Ok((r.winner, r.reason.to_string(), r.plies, r.material_p1,
        r.moves.iter().map(move_tuple).collect(),
        (f.m1, f.k1, f.m2, f.k2, f.turn, f.hmc, f.hash), r.counters[0], r.counters[1]))
}

fn io_err(e: std::io::Error) -> PyErr {
    PyIOError::new_err(e.to_string())
}

/// Build (or resume) the endgame database in `dir` up to `max_pieces`.
/// Finished compositions are skipped, so rerunning after an interruption
/// continues where it stopped. Ctrl-C is honoured between compositions.
#[pyfunction]
#[pyo3(signature = (dir, max_pieces, threads=0, iterative=false))]
fn egdb_build(py: Python<'_>, dir: String, max_pieces: u32, threads: usize,
              iterative: bool) -> PyResult<usize> {
    let threads = if threads > 0 {
        threads
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
    };
    let mut db = egdb::Db::open(&dir, max_pieces).map_err(io_err)?;
    let mut built = 0;
    for group in egdb::groups(max_pieces) {
        if group.iter().all(|&c| db.has(c)) {
            continue;
        }
        let (tables, stats) = py.detach(|| egdb::solve_group(&db, &group, threads, iterative));
        for (table, st) in tables.into_iter().zip(stats) {
            let comp = table.comp;
            db.save(table).map_err(io_err)?;
            let line = format!(
                "{{\"comp\": \"{}\", \"pieces\": {}, \"win\": {}, \"loss\": {}, \"draw\": {}, \"invalid\": {}, \"levels\": {}, \"seconds\": {:.2}, \"iterative\": {}}}\n",
                comp.name(), comp.pieces(), st.win, st.loss, st.draw, st.invalid, st.levels,
                st.seconds, iterative);
            use std::io::Write;
            std::fs::OpenOptions::new().create(true).append(true)
                .open(std::path::Path::new(&dir).join("stats.jsonl"))
                .and_then(|mut f| f.write_all(line.as_bytes()))
                .map_err(io_err)?;
            println!("{} pieces  {}  win {:>11}  loss {:>11}  draw {:>11}  levels {:>3}  {:.1}s",
                     comp.pieces(), comp.name(), st.win, st.loss, st.draw, st.levels, st.seconds);
        }
        built += 1;
        py.check_signals()?;
    }
    Ok(built)
}

/// Read-only endgame database probe.
#[pyclass(module = "checkers_rs", frozen)]
struct Egdb {
    db: std::sync::Arc<egdb::Db>,
}

#[pymethods]
impl Egdb {
    #[new]
    fn new(dir: String, max_pieces: u32) -> PyResult<Egdb> {
        Ok(Egdb { db: std::sync::Arc::new(egdb::Db::open(&dir, max_pieces).map_err(io_err)?) })
    }

    #[getter]
    fn max_pieces(&self) -> u32 {
        self.db.max_pieces
    }

    #[getter]
    fn table_count(&self) -> usize {
        self.db.table_count()
    }

    /// +1 win / 0 draw / -1 loss for the side to move; None if not covered.
    fn value(&self, pos: PosTuple) -> PyResult<Option<i8>> {
        let p = position(pos)?;
        Ok(self.db.value(&p).map(|v| match v {
            egdb::WIN => 1,
            egdb::LOSS => -1,
            _ => 0,
        }))
    }

    /// Check `samples` random stored positions against their children's
    /// values; returns the number of inconsistent entries (should be 0).
    fn check(&self, py: Python<'_>, samples: u64, seed: u64) -> u64 {
        py.detach(|| self.db.sample_check(samples, seed))
    }
}

#[pymodule]
fn checkers_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Agent>()?;
    m.add_class::<Egdb>()?;
    m.add_function(wrap_pyfunction!(egdb_build, m)?)?;
    m.add_function(wrap_pyfunction!(perft, m)?)?;
    m.add_function(wrap_pyfunction!(legal_moves, m)?)?;
    m.add_function(wrap_pyfunction!(apply_move, m)?)?;
    m.add_function(wrap_pyfunction!(position_hash, m)?)?;
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    m.add_function(wrap_pyfunction!(play_game, m)?)?;
    Ok(())
}
