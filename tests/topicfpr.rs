use contamcheck::evasion::Params;
use contamcheck::topicfpr::{sweep, topic_item, TOPICS};
use contamcheck::nullcal::Zipf;
use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;

fn params() -> Params {
    Params { seed: 7, benchmarks: 6, examples: 20, tokens: 30, proxy_tokens: 5000, vocab: 2000, boot_iters: 50, leak_share: 0.0, ns: vec![3, 13], classes: vec![] }
}

#[test]
fn full_concentration_stays_inside_the_topic_slice() {
    let g = Zipf::new(2000);
    let sl = 2000 / TOPICS;
    let s = Zipf::new(sl);
    let mut r = Pcg64Mcg::seed_from_u64(3);
    let item = topic_item(&g, &s, sl, 4, 1.0, 200, &mut r);
    assert!(item.iter().all(|&t| (t as usize) >= 4 * sl && (t as usize) < 5 * sl));
}

#[test]
fn deterministic_and_keyed_by_concentration() {
    let a = sweep(&params(), &[0.0, 0.9]);
    let b = sweep(&params(), &[0.0, 0.9]);
    assert_eq!(a[&3]["0.9"].flagged, b[&3]["0.9"].flagged);
    assert!(a[&13].contains_key("0"));
    assert_eq!(a[&13]["0.9"].recall, 0.0);
}
