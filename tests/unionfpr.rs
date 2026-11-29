use contamcheck::unionfpr::{run_size, Params};

fn params() -> Params {
    Params { seed: 7, trials: 100, boot_iters: 50 }
}

#[test]
fn deterministic_and_always_flag_is_one() {
    let a = run_size(&params(), 5);
    let b = run_size(&params(), 5);
    assert_eq!(a.union.flagged, b.union.flagged);
    assert_eq!(a.always_flag.rate, 1.0);
}

#[test]
fn union_at_least_max_single_probe() {
    let r = run_size(&params(), 5);
    let m = r.ngram.flagged.max(r.echo.flagged).max(r.loss_delta.flagged);
    assert!(r.union.flagged >= m);
}

#[test]
fn larger_benchmarks_flag_less() {
    let small = run_size(&params(), 5);
    let big = run_size(&params(), 50);
    assert!(big.union.rate < small.union.rate);
}
