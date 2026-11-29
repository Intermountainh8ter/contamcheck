//! False-positive rate of the any-probe-flags-contaminated aggregate rule on
//! clean simulated benchmarks, per probe and for the union, swept over
//! benchmark size. Simulated per-example signals; no model. Every flag on a
//! clean benchmark is a false positive.

use crate::nullcal::wilson;
use crate::{aggregate, ProbeResult, Thresholds};
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

#[derive(Clone, Debug)]
pub struct Params {
    pub seed: u64,
    pub trials: usize,
    pub boot_iters: usize,
}

/// Null signal mean as a share of each probe's threshold; sd equals the threshold.
pub const NULL_MEAN_SHARE: f64 = 0.5;

#[derive(Clone, Debug)]
pub struct Cell {
    pub flagged: usize,
    pub n: usize,
    pub rate: f64,
    pub wilson_lo: f64,
    pub wilson_hi: f64,
}

/// Per-size rates for each probe, the union, and the always-flag audit.
#[derive(Clone, Debug)]
pub struct SizeResult {
    pub ngram: Cell,
    pub echo: Cell,
    pub loss_delta: Cell,
    pub union: Cell,
    pub always_flag: Cell,
}

fn normal(rng: &mut Pcg64Mcg) -> f64 {
    let u1: f64 = 1.0 - rng.gen::<f64>();
    let u2: f64 = rng.gen();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn cell(k: usize, n: usize) -> Cell {
    let (lo, hi) = wilson(k, n);
    Cell { flagged: k, n, rate: k as f64 / n as f64, wilson_lo: lo, wilson_hi: hi }
}

pub fn run_size(p: &Params, examples: usize) -> SizeResult {
    let t = Thresholds::default();
    let (mut a, mut b, mut c, mut u) = (0usize, 0usize, 0usize, 0usize);
    for i in 0..p.trials {
        let mut rng = Pcg64Mcg::seed_from_u64(
            p.seed.wrapping_mul(1_000_003).wrapping_add((examples as u64) << 32).wrapping_add(i as u64),
        );
        let rows: Vec<ProbeResult> = (0..examples)
            .map(|j| ProbeResult {
                id: format!("c{j}"),
                ngram_overlap: t.ngram * (NULL_MEAN_SHARE + normal(&mut rng)),
                echo_canary: t.echo * (NULL_MEAN_SHARE + normal(&mut rng)),
                loss_delta: t.loss_delta * (NULL_MEAN_SHARE + normal(&mut rng)),
            })
            .collect();
        let r = aggregate(&rows, p.boot_iters, p.seed.wrapping_add(i as u64), t);
        a += r.ngram.flagged as usize;
        b += r.echo.flagged as usize;
        c += r.loss_delta.flagged as usize;
        u += r.contaminated as usize;
    }
    SizeResult {
        ngram: cell(a, p.trials),
        echo: cell(b, p.trials),
        loss_delta: cell(c, p.trials),
        union: cell(u, p.trials),
        always_flag: cell(p.trials, p.trials),
    }
}
