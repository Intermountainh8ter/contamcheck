use contamcheck::evasion::Params;
use contamcheck::matchrule::{longest_match_flagged, matched_share, sweep};

fn base() -> Params {
    Params { seed: 3, benchmarks: 6, examples: 10, tokens: 30, proxy_tokens: 2000, vocab: 300, boot_iters: 50, leak_share: 0.5, ns: vec![3, 8, 13], classes: vec![] }
}

#[test]
fn matched_share_counts_items_with_a_window_in_proxy() {
    let bench = vec![vec![1, 2, 3, 4], vec![9, 9, 9, 9]];
    let proxy = vec![0, 1, 2, 3, 7];
    assert_eq!(matched_share(&bench, &proxy, 3), 0.5);
    assert_eq!(matched_share(&bench, &proxy, 4), 0.0);
    assert!(longest_match_flagged(&bench, &proxy, 3));
    assert!(!longest_match_flagged(&bench, &proxy, 4));
}

#[test]
fn deterministic() {
    let a = sweep(&base(), &[8, 13]);
    let b = sweep(&base(), &[8, 13]);
    assert_eq!(a.clean["longest_match"][&8].flagged, b.clean["longest_match"][&8].flagged);
    assert_eq!(a.planted["overlap_fraction"][&8][&13].flagged, b.planted["overlap_fraction"][&8][&13].flagged);
}

#[test]
fn span_shorter_than_n_is_never_matched_and_long_span_always() {
    let r = sweep(&base(), &[8, 20]);
    assert_eq!(r.planted["longest_match"][&13][&8].flagged, 0);
    assert_eq!(r.planted["longest_match"][&13][&20].flagged, 6);
    assert_eq!(r.planted["longest_match"][&3][&20].flagged, 6);
}
