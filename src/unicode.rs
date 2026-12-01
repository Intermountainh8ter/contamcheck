//! Unicode-edit sweep of the n-gram flagging rule: half of each synthetic
//! benchmark is leaked into the proxy with invisible, fullwidth or homoglyph
//! edits, and the rule is applied after four normalisations of both sides.
//! Recall is the share of benchmarks the pre-registered rule flags.

use crate::evasion::Params;
use crate::nullcal::{overlap_ids, wilson, Zipf};
use crate::{aggregate, ProbeResult, Thresholds};
use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;
use std::collections::{BTreeMap, HashMap, HashSet};

pub const EDITS: [&str; 4] = ["none", "zero_width", "fullwidth", "homoglyph"];
pub const NORMS: [&str; 4] = ["raw", "fold", "strip", "fold_strip"];

const ZWSP: char = '\u{200B}';
/// Cyrillic small letter we, visually close to Latin w.
const HOMOGLYPH_W: char = '\u{051D}';
const FULLWIDTH_W: char = '\u{FF57}';

pub fn is_format(c: char) -> bool {
    matches!(c, '\u{200B}'..='\u{200F}' | '\u{2060}' | '\u{FEFF}' | '\u{00AD}')
}

/// NFKC-style fold restricted to fullwidth ASCII, plus lowercasing.
pub fn fold(s: &str) -> String {
    s.chars()
        .map(|c| match c as u32 {
            0xFF01..=0xFF5E => char::from_u32(c as u32 - 0xFEE0).unwrap(),
            _ => c,
        })
        .flat_map(|c| c.to_lowercase())
        .collect()
}

pub fn strip(s: &str) -> String {
    s.chars().filter(|c| !is_format(*c)).collect()
}

pub fn normalise(s: &str, norm: &str) -> String {
    match norm {
        "fold" => fold(s),
        "strip" => strip(s),
        "fold_strip" => strip(&fold(s)),
        _ => s.to_string(),
    }
}

pub fn edit_token(id: u32, edit: &str) -> String {
    match edit {
        "zero_width" => format!("w{id}{ZWSP}"),
        "fullwidth" => format!("{FULLWIDTH_W}{id}"),
        "homoglyph" => format!("{HOMOGLYPH_W}{id}"),
        _ => format!("w{id}"),
    }
}

pub struct Cell {
    pub flagged: usize,
    pub benchmarks: usize,
    pub recall: f64,
    pub wilson_lo: f64,
    pub wilson_hi: f64,
}

fn intern(map: &mut HashMap<String, u32>, s: String) -> u32 {
    let k = map.len() as u32;
    *map.entry(s).or_insert(k)
}

fn flag(bench: &[Vec<String>], proxy: &[String], norm: &str, n: usize, p: &Params, b: usize) -> bool {
    let mut map = HashMap::new();
    let px: Vec<u32> = proxy.iter().map(|t| intern(&mut map, normalise(t, norm))).collect();
    let set: HashSet<Vec<u32>> = if px.len() >= n { px.windows(n).map(|w| w.to_vec()).collect() } else { HashSet::new() };
    let rows: Vec<ProbeResult> = bench
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let ids: Vec<u32> = e.iter().map(|t| intern(&mut map, normalise(t, norm))).collect();
            ProbeResult { id: format!("b{b}e{i}"), ngram_overlap: overlap_ids(&ids, &set, n), echo_canary: 0.0, loss_delta: 0.0 }
        })
        .collect();
    aggregate(&rows, p.boot_iters, p.seed.wrapping_add(b as u64), Thresholds::default()).ngram.flagged
}

/// Returns edit -> norm -> Cell at one n. Edit "none" with the leak share
/// zero is reported separately as the null by `null_rates`.
pub fn sweep(p: &Params, n: usize, leak: bool) -> BTreeMap<String, BTreeMap<String, Cell>> {
    let zipf = Zipf::new(p.vocab);
    let leaked_n = if leak { ((p.leak_share * p.examples as f64).round() as usize).min(p.examples) } else { 0 };
    let mut acc: BTreeMap<(String, String), usize> = BTreeMap::new();
    for b in 0..p.benchmarks {
        let mut rng = Pcg64Mcg::seed_from_u64(p.seed.wrapping_mul(1_000_003).wrapping_add(b as u64));
        let base: Vec<u32> = zipf.text(&mut rng, p.proxy_tokens);
        let items: Vec<Vec<u32>> = (0..p.examples).map(|_| zipf.text(&mut rng, p.tokens)).collect();
        let bench: Vec<Vec<String>> = items.iter().map(|i| i.iter().map(|&t| edit_token(t, "none")).collect()).collect();
        for edit in EDITS {
            let mut proxy: Vec<String> = base.iter().map(|&t| edit_token(t, "none")).collect();
            for it in items.iter().take(leaked_n) {
                proxy.extend(it.iter().map(|&t| edit_token(t, edit)));
            }
            for norm in NORMS {
                let f = flag(&bench, &proxy, norm, n, p, b);
                *acc.entry((edit.to_string(), norm.to_string())).or_insert(0) += f as usize;
            }
        }
    }
    let mut out: BTreeMap<String, BTreeMap<String, Cell>> = BTreeMap::new();
    for ((e, m), k) in acc {
        let (lo, hi) = wilson(k, p.benchmarks);
        out.entry(e).or_default().insert(m, Cell { flagged: k, benchmarks: p.benchmarks, recall: k as f64 / p.benchmarks as f64, wilson_lo: lo, wilson_hi: hi });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> Params {
        Params { seed: 7, benchmarks: 4, examples: 20, tokens: 30, proxy_tokens: 2000, vocab: 5000, boot_iters: 50, leak_share: 0.5, ns: vec![8], classes: vec![] }
    }

    #[test]
    fn normalisers() {
        let z = edit_token(5, "zero_width");
        assert_ne!(z, "w5");
        assert_eq!(normalise(&z, "strip"), "w5");
        assert_ne!(normalise(&z, "fold"), "w5");
        let f = edit_token(5, "fullwidth");
        assert_eq!(normalise(&f, "fold"), "w5");
        assert_ne!(normalise(&f, "strip"), "w5");
        let h = edit_token(5, "homoglyph");
        assert_ne!(normalise(&h, "fold_strip"), "w5");
    }

    #[test]
    fn sweep_pattern_and_determinism() {
        let a = sweep(&params(), 8, true);
        let b = sweep(&params(), 8, true);
        assert_eq!(a["zero_width"]["raw"].flagged, b["zero_width"]["raw"].flagged);
        assert_eq!(a["none"]["raw"].flagged, 4);
        assert_eq!(a["zero_width"]["raw"].flagged, 0);
        assert_eq!(a["zero_width"]["strip"].flagged, 4);
        assert_eq!(a["fullwidth"]["fold"].flagged, 4);
        assert_eq!(a["fullwidth"]["strip"].flagged, 0);
    }

    #[test]
    fn null_never_flags() {
        let r = sweep(&params(), 8, false);
        for e in EDITS {
            for m in NORMS {
                assert_eq!(r[e][m].flagged, 0);
            }
        }
    }
}
