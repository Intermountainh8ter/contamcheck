//! Clean-set false-flag share of the n-gram rule on short template-like
//! items: benchmark and proxy are drawn independently from a small seeded
//! Zipf vocabulary, so every flag is a false positive.

use crate::nullcal::{run, NCell, Params};
use std::collections::BTreeMap;

/// For each item length, the per-n false-flag cells.
pub fn sweep(base: &Params, lens: &[usize]) -> BTreeMap<usize, BTreeMap<usize, NCell>> {
    lens.iter()
        .map(|&l| {
            let p = Params { tokens: l, ns: base.ns.clone(), ..*base };
            (l, run(&p))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> Params {
        Params { seed: 7, benchmarks: 6, examples: 20, tokens: 0, proxy_tokens: 5000, vocab: 50, boot_iters: 50, ns: vec![2, 8] }
    }

    #[test]
    fn deterministic() {
        let a = sweep(&base(), &[5, 10]);
        let b = sweep(&base(), &[5, 10]);
        for l in [5, 10] {
            for n in [2, 8] {
                assert_eq!(a[&l][&n].flagged, b[&l][&n].flagged);
            }
        }
    }

    #[test]
    fn items_shorter_than_n_never_flag() {
        let r = sweep(&base(), &[5]);
        assert_eq!(r[&5][&8].flagged, 0);
    }

    #[test]
    fn small_n_false_flags_on_small_vocab() {
        let r = sweep(&base(), &[10]);
        assert_eq!(r[&10][&2].flagged, 6);
    }
}
