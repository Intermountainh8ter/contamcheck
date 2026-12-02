use contamcheck::evasion::Params;
use contamcheck::ratecurve::{first_rate_at_or_below, sweep};

fn params() -> Params {
    Params { seed: 7, benchmarks: 6, examples: 20, tokens: 30, proxy_tokens: 5000, vocab: 2000, boot_iters: 50, leak_share: 0.5, ns: vec![13], classes: vec![] }
}

#[test]
fn rate_zero_flags_all_rate_half_flags_none_and_deterministic() {
    let a = sweep(&params(), &[0.0, 0.5]);
    let b = sweep(&params(), &[0.0, 0.5]);
    assert_eq!(a[&13][0], (0.0, 1.0));
    assert_eq!(a[&13][1], (0.5, 0.0));
    assert_eq!(a, b);
}

#[test]
fn first_rate_scan() {
    let c = [(0.2, 0.3), (0.1, 0.9), (0.15, 0.5)];
    assert_eq!(first_rate_at_or_below(&c, 0.5), Some(0.15));
    assert_eq!(first_rate_at_or_below(&c, 0.1), None);
}
