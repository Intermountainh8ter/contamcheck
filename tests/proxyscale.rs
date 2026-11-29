use contamcheck::nullcal::Params;
use contamcheck::proxyscale::sweep;

fn base() -> Params {
    Params { seed: 3, benchmarks: 6, examples: 10, tokens: 30, proxy_tokens: 0, vocab: 200, boot_iters: 50, ns: vec![2, 13] }
}

#[test]
fn deterministic_and_covers_every_cell() {
    let a = sweep(&base(), &[500, 5000]);
    let b = sweep(&base(), &[500, 5000]);
    assert_eq!(a.len(), 2);
    assert_eq!(a[&2][&500].flagged, b[&2][&500].flagged);
    assert_eq!(a[&13].len(), 2);
}

#[test]
fn overlap_grows_with_proxy_size_and_long_n_stays_clean() {
    let r = sweep(&base(), &[500, 20000]);
    assert!(r[&2][&20000].mean_overlap > r[&2][&500].mean_overlap);
    assert_eq!(r[&13][&20000].flagged, 0);
}
