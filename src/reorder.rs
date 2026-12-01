//! Sentence-reorder curve of the n-gram flagging rule: a share of each
//! synthetic benchmark is leaked into the proxy with its fixed-length
//! sentences swapped or fully shuffled. Recall is the share of benchmarks the
//! pre-registered rule flags.

use crate::evasion::{flagged_for, Cell, Params};
use crate::nullcal::{wilson, Zipf};
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;
use std::collections::BTreeMap;

pub const SENT_LEN: usize = 5;

/// Reorder class: `Some(k)` applies k seeded swaps of two distinct sentences,
/// `None` is a full Fisher-Yates shuffle.
pub fn class_names() -> Vec<(String, Option<usize>)> {
    vec![
        ("swap0".into(), Some(0)),
        ("swap1".into(), Some(1)),
        ("swap2".into(), Some(2)),
        ("shuffle".into(), None),
    ]
}

pub fn permute(item: &[u32], swaps: Option<usize>, rng: &mut Pcg64Mcg) -> Vec<u32> {
    let mut sents: Vec<Vec<u32>> = item.chunks(SENT_LEN).map(|c| c.to_vec()).collect();
    let m = sents.len();
    match swaps {
        Some(k) if m >= 2 => {
            for _ in 0..k {
                let a = rng.gen_range(0..m);
                let mut b = rng.gen_range(0..m - 1);
                if b >= a {
                    b += 1;
                }
                sents.swap(a, b);
            }
        }
        None => {
            for i in (1..m).rev() {
                let j = rng.gen_range(0..=i);
                sents.swap(i, j);
            }
        }
        _ => {}
    }
    sents.concat()
}

/// Returns n -> class name -> Cell; the first `round(leak_share * examples)`
/// items are leaked. The null (no leak) is reported by the caller.
pub fn sweep(p: &Params) -> BTreeMap<usize, BTreeMap<String, Cell>> {
    let zipf = Zipf::new(p.vocab);
    let classes = class_names();
    let leaked_n = ((p.leak_share * p.examples as f64).round() as usize).min(p.examples);
    let mut acc: BTreeMap<(usize, String), (usize, f64)> = BTreeMap::new();
    for b in 0..p.benchmarks {
        let mut rng = Pcg64Mcg::seed_from_u64(p.seed.wrapping_mul(1_000_003).wrapping_add(b as u64));
        let base_proxy = zipf.text(&mut rng, p.proxy_tokens);
        let bench: Vec<Vec<u32>> = (0..p.examples).map(|_| zipf.text(&mut rng, p.tokens)).collect();
        for (ci, (name, swaps)) in classes.iter().enumerate() {
            let mut lr = Pcg64Mcg::seed_from_u64(p.seed.wrapping_mul(7_919).wrapping_add((b * 131 + ci) as u64));
            let mut proxy = base_proxy.clone();
            for item in bench.iter().take(leaked_n) {
                proxy.extend(permute(item, *swaps, &mut lr));
            }
            for &n in &p.ns {
                let (f, ml) = flagged_for(&bench, &proxy, n, p, b);
                let e = acc.entry((n, name.clone())).or_insert((0, 0.0));
                e.0 += f as usize;
                e.1 += ml;
            }
        }
    }
    let mut out: BTreeMap<usize, BTreeMap<String, Cell>> = BTreeMap::new();
    for ((n, key), (k, ml)) in acc {
        let (lo, hi) = wilson(k, p.benchmarks);
        out.entry(n).or_default().insert(key, Cell {
            flagged: k,
            benchmarks: p.benchmarks,
            recall: k as f64 / p.benchmarks as f64,
            wilson_lo: lo,
            wilson_hi: hi,
            mean_overlap_leaked: ml / p.benchmarks as f64,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permute_keeps_tokens() {
        let item: Vec<u32> = (0..30).collect();
        let mut rng = Pcg64Mcg::seed_from_u64(1);
        for s in [Some(0), Some(1), Some(2), None] {
            let mut out = permute(&item, s, &mut rng);
            assert_eq!(out.len(), 30);
            out.sort();
            assert_eq!(out, item);
        }
        assert_eq!(permute(&item, Some(0), &mut rng), item);
    }

    #[test]
    fn one_swap_changes_item() {
        let item: Vec<u32> = (0..30).collect();
        let mut rng = Pcg64Mcg::seed_from_u64(2);
        assert_ne!(permute(&item, Some(1), &mut rng), item);
    }

    #[test]
    fn identity_flags_and_sweep_is_deterministic() {
        let p = Params { seed: 7, benchmarks: 4, examples: 20, tokens: 30, proxy_tokens: 2000, vocab: 5000, boot_iters: 50, leak_share: 0.5, ns: vec![8], classes: vec![] };
        let a = sweep(&p);
        let b = sweep(&p);
        assert_eq!(a[&8]["swap0"].flagged, 4);
        assert_eq!(a[&8]["shuffle"].flagged, b[&8]["shuffle"].flagged);
    }
}
