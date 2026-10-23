//! Micro-benchmark: network evaluation vs search overhead (not part of tests).
//!     cargo run --release --example evalbench
use std::time::Instant;

use checkers_rs::board::Position;
use checkers_rs::net::{Activation, Network, Step};
use checkers_rs::search::{Eval, Rng, Searcher};

fn skip_net(rng: &mut Rng) -> Network {
    let mut w = || (rng.next_u64() % 2001) as f64 / 10000.0 - 0.1;
    let mut steps = Vec::new();
    for h in 0..8 {
        steps.push(Step { target: 37 + h, act: Activation::Tanh, bias: w(), response: 1.0,
                          inputs: (0..36).map(|i| (i, w())).collect() });
    }
    let mut out: Vec<(usize, f64)> = (0..36).map(|i| (i, w())).collect();
    out.extend((37..45).map(|i| (i, w())));
    steps.push(Step { target: 36, act: Activation::Tanh, bias: w(), response: 1.0, inputs: out });
    Network::new(45, 36, steps).unwrap()
}

fn main() {
    let mut rng = Rng::new(1);
    let net = skip_net(&mut rng);
    let mut positions = Vec::new();
    while positions.len() < 2000 {
        let mut pos = Position::initial();
        for _ in 0..(10 + rng.below(30)) {
            let moves = pos.legal_moves();
            if moves.is_empty() { break; }
            pos = pos.apply(&moves[rng.below(moves.len())]);
        }
        positions.push(pos);
    }
    let mut vals = Vec::new();
    let t = Instant::now();
    let mut acc = 0.0;
    for _ in 0..200 {
        for p in &positions { acc += net.value(p, &mut vals); }
    }
    let n = 200.0 * positions.len() as f64;
    println!("net.value: {:.0} ns/eval (acc {acc:.3})", t.elapsed().as_nanos() as f64 / n);

    let t = Instant::now();
    let mut z = 0.0f64;
    for i in 0..(n as usize * 9) { z += ((i % 1000) as f64 * 0.001 - 0.5).tanh(); }
    println!("9 x tanh: {:.0} ns (z {z:.1})", t.elapsed().as_nanos() as f64 / n);
    let mut x = [0.0f64; 36];
    let t = Instant::now();
    for _ in 0..200 { for p in &positions { checkers_rs::net::encode(p, &mut x); z += x[3]; } }
    println!("encode: {:.0} ns (z {z:.1})", t.elapsed().as_nanos() as f64 / n);
    for (name, eval) in [("material", Eval::Material), ("network", Eval::Network(net))] {
        for depth in [6, 8] {
            let mut s = Searcher::new(eval.clone(), depth, 3);
            let t = Instant::now();
            for p in positions.iter().take(100) { s.best_move(p, &[p.hash], None); }
            let secs = t.elapsed().as_secs_f64();
            println!("{name} d{depth}: {:.1} ms/move, {:.2} Mnps, {:.2} evals/node",
                     secs * 10.0, s.nodes as f64 / secs / 1e6,
                     s.evaluations as f64 / s.nodes as f64);
        }
    }
}
