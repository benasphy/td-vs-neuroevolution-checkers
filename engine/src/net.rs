//! Feature encoding (`ai/features.py`) and compiled NEAT network evaluation
//! (`ai/value_net.py::FastFeedForwardNetwork`).
//!
//! The Python side compiles the genome (reachability pruning, topological
//! order) and hands over the evaluation steps; this module only executes
//! them: `act(bias + response * sum(w * x))` with neat-python's scaled
//! activations. The weighted sum uses four independent partial sums (fast,
//! vectorisable), so values can differ from Python's compensated `sum()` in
//! the last bits (tests allow 1e-9); the Rust engine is the reference.

use crate::board::{Position, NUM_SQUARES};

pub const KING_VALUE: f64 = 1.3;
pub const NUM_INPUTS: usize = NUM_SQUARES + 4;
pub const VALUE_SCALE: f64 = 600.0;

pub fn encode(pos: &Position, x: &mut [f64; NUM_INPUTS]) {
    let (my_m, my_k, op_m, op_k, flip) = if pos.turn == 1 {
        (pos.m1, pos.k1, pos.m2, pos.k2, false)
    } else {
        (pos.m2, pos.k2, pos.m1, pos.k1, true)
    };
    x[..NUM_SQUARES].fill(0.0);
    for (mut mask, v) in [(my_m, 1.0), (my_k, KING_VALUE), (op_m, -1.0), (op_k, -KING_VALUE)] {
        while mask != 0 {
            let s = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            x[if flip { NUM_SQUARES - 1 - s } else { s }] = v;
        }
    }
    x[32] = my_m.count_ones() as f64 / 12.0;
    x[33] = my_k.count_ones() as f64 / 12.0;
    x[34] = op_m.count_ones() as f64 / 12.0;
    x[35] = op_k.count_ones() as f64 / 12.0;
}

#[derive(Clone, Copy, Debug)]
pub enum Activation {
    Tanh,
    Sigmoid,
    Relu,
    Identity,
}

impl Activation {
    pub fn parse(name: &str) -> Result<Activation, String> {
        match name {
            "tanh" => Ok(Activation::Tanh),
            "sigmoid" => Ok(Activation::Sigmoid),
            "relu" => Ok(Activation::Relu),
            "identity" => Ok(Activation::Identity),
            other => Err(format!("unsupported activation {other:?}")),
        }
    }

    #[inline]
    fn apply(self, z: f64) -> f64 {
        match self {
            Activation::Tanh => (2.5 * z).clamp(-60.0, 60.0).tanh(),
            Activation::Sigmoid => 1.0 / (1.0 + (-(5.0 * z).clamp(-60.0, 60.0)).exp()),
            Activation::Relu => if z > 0.0 { z } else { 0.0 },
            Activation::Identity => z,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Step {
    pub target: usize,
    pub act: Activation,
    pub bias: f64,
    pub response: f64,
    pub inputs: Vec<(usize, f64)>,
}

#[derive(Clone, Debug)]
pub struct Network {
    pub size: usize,
    pub output: usize,
    pub steps: Vec<Step>,
    /// `steps` flattened for evaluation: step i reads `src[ends[i-1]..ends[i]]`.
    src: Vec<u32>,
    w: Vec<f64>,
    ends: Vec<usize>,
}

/// Dot product of `w` with `vals` gathered at `src`, four lanes at a time.
#[inline]
fn gather_dot(vals: &[f64], src: &[u32], w: &[f64]) -> f64 {
    debug_assert_eq!(src.len(), w.len());
    // SAFETY: `Network::new` checks every source index is < `size`, and
    // `activate` sizes `vals` to `size`.
    let at = |i: usize| unsafe { *vals.get_unchecked(*src.get_unchecked(i) as usize) };
    let mut acc = [0.0f64; 4];
    let chunks = src.len() / 4 * 4;
    for i in (0..chunks).step_by(4) {
        for l in 0..4 {
            acc[l] += at(i + l) * w[i + l];
        }
    }
    for i in chunks..src.len() {
        acc[i - chunks] += at(i) * w[i];
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

impl Network {
    pub fn new(size: usize, output: usize, steps: Vec<Step>) -> Result<Network, String> {
        if size < NUM_INPUTS || output >= size {
            return Err(format!("bad network shape: size={size} output={output}"));
        }
        for step in &steps {
            if step.target >= size || step.inputs.iter().any(|&(i, _)| i >= size) {
                return Err("network step index out of range".into());
            }
        }
        let (mut src, mut w, mut ends) = (Vec::new(), Vec::new(), Vec::new());
        for step in &steps {
            for &(i, wt) in &step.inputs {
                src.push(i as u32);
                w.push(wt);
            }
            ends.push(src.len());
        }
        Ok(Network { size, output, steps, src, w, ends })
    }

    /// Raw network output for the given features.
    pub fn activate(&self, x: &[f64; NUM_INPUTS], vals: &mut Vec<f64>) -> f64 {
        vals.clear();
        vals.resize(self.size, 0.0);
        vals[..NUM_INPUTS].copy_from_slice(x);
        let mut begin = 0;
        for (step, &end) in self.steps.iter().zip(&self.ends) {
            let agg = gather_dot(vals, &self.src[begin..end], &self.w[begin..end]);
            vals[step.target] = step.act.apply(step.bias + step.response * agg);
            begin = end;
        }
        vals[self.output]
    }

    /// Clamped value in [-1, 1] for the side to move (`ValueNetwork.value`).
    pub fn value(&self, pos: &Position, vals: &mut Vec<f64>) -> f64 {
        let mut x = [0.0f64; NUM_INPUTS];
        encode(pos, &mut x);
        self.activate(&x, vals).clamp(-1.0, 1.0)
    }
}
