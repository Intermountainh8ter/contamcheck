//! Proxy-size sweep of the n-gram rule's false-flag rate on clean text:
//! benchmark and proxy are independent seeded Zipf draws, so every flag is
//! a false positive; only the proxy size varies.

use crate::nullcal::{run, NCell, Params};
use std::collections::BTreeMap;

pub fn sweep(base: &Params, sizes: &[usize]) -> BTreeMap<usize, BTreeMap<usize, NCell>> {
    let mut out: BTreeMap<usize, BTreeMap<usize, NCell>> = BTreeMap::new();
    for &size in sizes {
        let p = Params { seed: base.seed, benchmarks: base.benchmarks, examples: base.examples, tokens: base.tokens, proxy_tokens: size, vocab: base.vocab, boot_iters: base.boot_iters, ns: base.ns.clone() };
        for (n, cell) in run(&p) {
            out.entry(n).or_default().insert(size, cell);
        }
    }
    out
}
