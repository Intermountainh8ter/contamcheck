## 2026-11-27T06:23:30Z nullcal proposal:5828ca9db121e14c1ab92cb7586730b8cd236f409b34f5723ac50853526f1061

Hypothesis: on independent seeded Zipf text (vocabulary 5000, 30 tokens per example, proxy of 20000 tokens), the share of 100 null benchmarks of 50 examples that the pre-registered n-gram rule (threshold 0.05, bootstrap CI lower bound above threshold) flags is exactly 0 at n=13 and at least 0.95 at n=2, so the false-positive floor depends on n rather than on the benchmark.

Metric: /null_flag_rate/by_n/13 (also by_n/2). Expected: flag rate at n=13 equals 0.0; flag rate at n=2 is at least 0.95.

Falsifier: a flag rate above 0 at n=13, or below 0.95 at n=2, on the seeded null set.

Run: cargo run --locked -q --release -- nullcal --seed 7 --benchmarks 100 --examples 50 --out results/635-nullcal.json (bootstrap 200 iterations per benchmark, default n sweep 1,2,3,4,5,8,13).

## 2026-11-28T01:51:23Z evasion proposal:db82a50f729ee48243d25534729b8b57efae5132dad7559c38618ae9729e02a8

Hypothesis: on seeded Zipf text (vocabulary 5000, 30 tokens per example, 50 examples per benchmark, 100 benchmarks, 50% of items leaked into the proxy), the pre-registered n-gram rule at n=13 flags 100% of benchmarks when leaks are verbatim but at most 5% when each token of a leaked item is independently rewritten at rate 0.5 (the paraphrase class), while at n=2 the same paraphrase class is flagged in at least 95% of benchmarks only because the n=2 rule already false-flags at 1.0 under the null.

Metric: /recall_by_edit_rate/paraphrase/recall (n=13, edit rate 0.5). Expected: at most 0.05, with verbatim recall at n=13 equal to 1.0.

Falsifier: paraphrase-class recall at n=13 above 0.05, or verbatim recall at n=13 below 1.0, on the seeded set.

Run: cargo run --locked -q --release -- evasion --seed 7 --benchmarks 100 --examples 50 --leak-share 0.5 --out results/775-evasion.json (classes: verbatim edit rate 0, light 0.1, moderate 0.25, paraphrase 0.5; n sweep 2,3,4,5,8,13; bootstrap 200).

## 2026-11-28T02:22:38Z leakcurve proposal:4dab30be9f0094582059d5223964264ddb607f6e877f41a97209d4f941e81f3e

Hypothesis: on seeded Zipf text (vocabulary 5000, 30 tokens per example, 50 examples per benchmark, 100 benchmarks, bootstrap 200), verbatim leakage of 10% of a benchmark is flagged by the n=13 pre-registered rule in at most 50% of benchmarks, because the bootstrap CI lower bound of a 0/1-heavy per-item overlap falls below the 0.05 threshold, while verbatim leakage of 20% is flagged in at least 95%; so the detection limit sits well above the 0.05 threshold itself.

Metric: /recall_by_leak_share/verbatim/by_n/13/0.10/recall. Expected: at most 0.50; recall at 0.20 (same path with 0.20) at least 0.95.

Falsifier: verbatim recall at n=13 above 0.50 at leak share 0.10, or below 0.95 at leak share 0.20, on the seeded set.

Run: cargo run --locked -q --release -- leakcurve --seed 7 --benchmarks 100 --examples 50 --out results/782-leakcurve.json (shares 0.02,0.05,0.1,0.2,0.3,0.5; classes verbatim and light at rewrite rate 0.1; n sweep 5,8,13).

## 2026-11-28T02:47:09Z paracurve proposal:b034299b6530a8eb785f8287f5a598b245ffaeba0a43ff1eec77c3b3ba88155c

Hypothesis: on seeded Zipf text (vocabulary 5000, 30 tokens per example, 50 examples per benchmark, 100 benchmarks, bootstrap 200) with 50% of items leaked into the proxy, the n=13 pre-registered rule flags at least 95% of benchmarks when half of the leaked items are paraphrased (token rewrite rate 0.5), because the remaining verbatim leak is 25% of the benchmark, but at most 20% of benchmarks when 90% of leaked items are paraphrased (verbatim leak 5%); recall is set by the verbatim remainder, not by the paraphrase share itself.

Metric: /recall_by_paraphrase_share/by_n/13/0.5/recall. Expected: at least 0.95; recall at share 0.9 (same path with 0.9) at most 0.20.

Falsifier: n=13 recall below 0.95 at paraphrase share 0.5, or above 0.20 at paraphrase share 0.9, on the seeded set.

Run: cargo run --locked -q --release -- paracurve --seed 7 --benchmarks 100 --examples 50 --leak-share 0.5 --out results/788-paracurve.json (paraphrase shares 0,0.25,0.5,0.75,0.9,1.0; rewrite rate 0.5; n sweep 5,8,13; bootstrap 200).

## 2026-11-28T04:45:09Z boilerplate proposal:ea9f8ff3fde880d207d7af24a8099022929e3574bb740e4bd5801d226f328c2b

Hypothesis: on seeded Zipf text (vocabulary 5000, 30 tokens per example, 50 examples per benchmark, 100 benchmarks, bootstrap 200, proxy of 20000 independent tokens plus one verbatim copy of a shared boilerplate prefix that is also the first tokens of every item, no item copied), the pre-registered n-gram rule at n=13 false-flags at most 5% of clean benchmarks when the boilerplate prefix is 12 tokens and at least 95% when it is 13 tokens; the clean-set false-positive rate is a step function of boilerplate length relative to n.

Metric: /boilerplate_null/by_n/13/by_len/13/rate. Expected: at least 0.95; the same path with 12 at most 0.05.

Falsifier: n=13 false-flag rate below 0.95 at boilerplate length 13, or above 0.05 at length 12, on the seeded set.

Run: cargo run --locked -q --release -- boilerplate --seed 7 --benchmarks 100 --examples 50 --out results/815-boilerplate.json (boilerplate lengths 0,6,12,13,20; n sweep 5,8,13).

## 2026-11-28T05:14:42Z boilerplate-share proposal:30bc4c24fbc73ec0b54ff14a538715e67191739e5a50cf0af0cc39789cef097d

Hypothesis: on seeded Zipf text (vocabulary 5000, 30 tokens per example, 50 examples per benchmark, 100 benchmarks, bootstrap 200, proxy of 20000 independent tokens plus one copy of the boilerplate), with a 20-token boilerplate prefix on a swept share of items and no item copied, the pre-registered n=13 rule false-flags at least 95% of benchmarks when 50% of items carry the boilerplate and at most 5% when 5% of items carry it, because the mean per-item overlap crosses the 0.05 threshold between those shares.

Metric: /boilerplate_share/by_n/13/by_share/0.5/rate. Expected: at least 0.95; the same path with 0.05 at most 0.05.

Falsifier: n=13 false-flag rate below 0.95 at boilerplate share 0.5, or above 0.05 at share 0.05, on the seeded set.

Run: cargo run --locked -q --release -- boilerplate-share --seed 7 --benchmarks 100 --examples 50 --out results/823-boilerplate-share.json (shares 0,0.05,0.1,0.2,0.5,1.0; boilerplate length 20; n sweep 5,8,13).

## 2026-11-28T05:27:22Z datedrift proposal:500cf1a335741c8a1c8171fefe673ef5f84de84a89e9f9880de4a040898b4778

Hypothesis: on seeded Zipf text (vocabulary 5000, 30 tokens per example, 50 examples per benchmark, 100 benchmarks, bootstrap 200, 20000-token proxy with no item copied), permuting a share of vocabulary ranks in the proxy does not raise the pre-registered n-gram rule's false-positive rate: at n=3 the rate at shift share 0.5 is at most the rate at shift 0 (0.14 in the shipped null calibration), and at n=13 and n=5 it stays 0.0 at every shift.

Metric: /datedrift/by_n/3/by_shift/0.5/rate. Expected: at most 0.14 (decreases or stays equal vs shift 0).

Falsifier: n=3 false-positive rate at shift 0.5 above 0.14 with shift 0 at or below 0.14, or any nonzero flag rate at n=5 or n=13 at any shift.

Run: cargo run --locked -q --release -- datedrift --seed 7 --benchmarks 100 --examples 50 --out results/826-datedrift.json (shifts 0,0.1,0.25,0.5,1.0; n sweep 3,5,13).

## 2026-11-28T05:41:07Z minkfpr proposal:20dce8f35ccfdff891d19e13994a5a5554505047976e7d9bf01d75c9460966b3

Hypothesis: on seeded simulated token log-probabilities (200 calibration and 200 clean examples per trial, 100 trials, 64 tokens per example, Min-K% with k=0.2), a Min-K% threshold calibrated at target false positive rate 0.05 gives a clean-split false positive rate of at most 0.08 when the clean bank has the same distribution (drift 0), and a rate of at least 0.15 when the clean bank's mean token log-probability is shifted by 0.25 per-token standard deviations toward higher likelihood.

Metric: /false_positive/by_score/mink/by_drift/0.25/rate. Expected: at least 0.15 (and at most 0.08 at drift 0).

Falsifier: Min-K% clean-split false positive rate at drift 0.25 below 0.15, or above 0.08 at drift 0, on the seeded set.

Run: cargo run --locked -q --release -- minkfpr --seed 7 --trials 100 --examples 200 --tokens 64 --target-fpr 0.05 --drifts 0,0.1,0.25,0.5 --out results/830-minkfpr.json

## 2026-11-29T16:15:22Z unionfpr proposal:c24fffb7e13b1279af75782f4d8c60a91f153514348cbf32940e731cc626f240

Hypothesis: on clean simulated benchmarks where each of the three probes has an i.i.d. normal per-example null signal (mean 0.5 x its pre-registered threshold, sd equal to its threshold) and the unmodified `aggregate` rule is applied (bootstrap 200 iters, 500 trials per size, seed 7), the union false-flag rate is at least 0.25 at 5 examples per benchmark and at most 0.01 at 50, and at 5 examples it is at least 1.5 times the largest single-probe rate.

Metric: /union/fpr_by_examples/5/rate. Expected: at least 0.25 (and at most 0.01 at 50 examples).

Falsifier: union false-flag rate at 5 examples below 0.25, or below 1.5 times the largest single-probe rate, or above 0.01 at 50 examples.

Run: cargo run --locked -q --release -- unionfpr --seed 7 --trials 500 --sizes 5,20,50 --boot-iters 200 --out results/962-unionfpr.json

## 2026-11-29T16:49:53Z topicfpr proposal:b7b55b0953365df1fa800ea80100cfe6e6dfe45ed450404f604a36e754d4d219

Hypothesis: with benchmark and proxy sharing a topic-conditioned vocabulary but no copied items (100 benchmarks of 50 examples, 30 tokens, vocabulary 5000, 20 topics), the pre-registered n-gram rule at n=13 has false-positive rate at most 0.05 at the highest topic concentration, while at n=3 the rate is at least 0.5 at that concentration.

Metric: /overlap/false_positive_rate_clean_paraphrase (n=13, highest concentration 0.9). Expected: at most 0.05.

Falsifier: n=13 false-positive rate above 0.05 at the highest topic concentration, or n=3 rate below 0.5 there.

Run: cargo run --locked -q --release -- topicfpr --seed 7 --benchmarks 100 --examples 50 --out results/970-topicfpr.json (concentrations 0,0.25,0.5,0.75,0.9; n sweep 3,5,13).

## 2026-11-29T16:57:18Z proxyscale proposal:99e2e513d3c61a876ac62bac7db0bf55b6ded95fc43821cae9436bdc5615ffde

Hypothesis: on seeded Zipf text (vocabulary 5000, 30 tokens per example, 100 benchmarks of 50 examples, no item copied), the pre-registered n-gram rule false-flags at least 90% of clean benchmarks at n=4 when the proxy has 2,000,000 tokens and at most 5% at 20,000 tokens, while n=13 stays at 0.0 at every size, because the expected matched share grows linearly with proxy size.

Metric: /proxy_scale/by_n/4/by_size/2000000/rate. Expected: at least 0.90 (and at most 0.05 at 20,000 tokens; n=13 at 0.0 at every size).

Falsifier: n=4 false-flag rate below 0.90 at 2,000,000 proxy tokens, or above 0.05 at 20,000, or any n=13 false flag at any proxy size.

Run: cargo run --locked -q --release -- proxyscale --seed 7 --benchmarks 100 --examples 50 --out results/972-proxyscale.json (sizes 20000,200000,2000000; n 4,13).

## 2026-11-29T22:44:28Z matchrule proposal:39be2d4f3b6c119b62251c73fcdc6696c82ef19d44bc6a5b6d5585be7ae20128

Hypothesis: at n=8 the longest-match rule (item matched when a contiguous run of at least n tokens appears in the proxy; benchmark flagged when the matched-item share reaches 0.05) has a clean false-positive rate of at most 0.02 and recall of at least 0.95 on planted spans of 13 tokens, while at n=3 its clean false-positive rate is at least 0.30; the distinct n-gram overlap-fraction rule at n=8 has recall of at most 0.20 on planted spans of 8 tokens.

Metric: /matchrule/false_positive_rate_longest_match_n8. Expected: at most 0.02.

Falsifier: clean false-positive rate above 0.02 at n=8, or recall below 0.95 at span 13, or n=3 clean rate below 0.30 for longest match, or overlap-fraction recall above 0.20 at n=8 span 8.

Run: cargo run --locked -q --release -- matchrule --seed 7 --benchmarks 100 --examples 50 --out results/1039-matchrule.json (n 3,5,8,13; spans 8,13,20 of 30 tokens).

## 2026-12-01T04:18:28Z reorder proposal:a558e0c476f3f496e88f8c4448a2b70c3922f18c5a3ed59231c30f1564b533a8

Hypothesis: with items of 6 sentences of 5 whitespace tokens (30 tokens) and 50% of items leaked into the proxy, the pre-registered n-gram rule at n=8 flags 1.0 of 100 benchmarks with 0 sentence swaps but at most 0.20 with a full sentence shuffle, because every n=8 window spans a sentence boundary and a shuffle breaks most boundaries; the null flag rate stays 0.0.

Metric: /reorder/detected_share_n8_full_shuffle. Expected: at most 0.20 (identity 1.0).

Falsifier: detected share above 0.20 at n=8 under full shuffle, or a null flag rate above 0.0 at n=8.

Run: cargo run --locked -q --release -- reorder --seed 7 --benchmarks 100 --examples 50 --leak-share 0.5 --out results/1323-reorder.json (classes 0, 1, 2 swaps and full shuffle; n 5,8,13).

## 2026-12-01T04:42:32Z shortitems proposal:92bca1b3f2fdba5a60551a789a748bb0619d6a8047e50cdfa2ddc2605b073f51

Hypothesis: with clean seeded benchmarks of 50 items drawn from a Zipf vocabulary of 50 template words, a 20000-token proxy drawn independently from the same vocabulary, and the pre-registered n-gram rule, the false-flag share over 100 benchmarks at n=8 and item length 10 is at most 0.05, while at n=4 and item length 10 it is at least 0.50.

Metric: /shortitems/false_flag_share_n8_len10. Expected: at most 0.05 (n=4 at least 0.50).

Falsifier: false-flag share above 0.05 at n=8 with item length 10, or below 0.50 at n=4 with item length 10.

Run: cargo run --locked -q --release -- shortitems --seed 7 --benchmarks 100 --examples 50 --vocab 50 --proxy-tokens 20000 --out results/1325-shortitems.json (item lengths 5,10,20,30; n 4,8,13).

## 2026-12-01T04:46:23Z unicode proposal:f363faae0b885e39b86312551230420d96ffc18626a7b501dec121afe7c35d9b

Hypothesis: at n=8 with a zero-width space inserted after every word of each leaked item, recall of the pre-registered n-gram rule is at most 0.05 with no normalisation and with an NFKC-style fold alone, and at least 0.95 once format characters are stripped; fullwidth-letter edits are recovered (recall at least 0.95) by the NFKC-style fold but not by the strip alone (at most 0.05); the null flag rate stays 0.0 under every normalisation.

Metric: /unicode/detected_share_n8_zero_width. Expected: at most 0.05 (raw match, no normalisation).

Falsifier: raw-match recall at n=8 on zero-width-edited leaked items above 0.05, or recall under the format-character strip below 0.95, or a null flag rate above 0.0 under any normalisation.

Run: cargo run --locked -q --release -- unicode --seed 7 --benchmarks 100 --examples 50 --leak-share 0.5 --out results/1326-unicode.json

## 2026-12-01T04:50:55Z partialcut proposal:7c8830c62ccda2c9ea719cd5d08c2c766e23862397298b069bcfdda2e9b50a63

Hypothesis: with items of 30 whitespace tokens at n=8, a contiguous leaked fraction of 0.5 of each item gives an overlap ratio of about 0.35 of its 23 distinct n-grams, so the item-level detected share is at least 0.95 at per-item cutoff 0.25 and at most 0.05 at cutoff 0.50; a leaked fraction of 0.25 (7 tokens, shorter than n) is detected at share 0.0 at every cutoff; the clean-item false-flag share is 0.0 at n=8. New relative to matchrule (1039): that run used fixed spans with a benchmark-level rule; this one sweeps leaked fraction against a per-item cutoff.

Metric: /partialcut/detected_share_frac50_cut25. Expected: at least 0.95 (cutoff 0.50: at most 0.05).

Falsifier: detected share at fraction 0.5 and cutoff 0.25 below 0.95, or above 0.05 at cutoff 0.50, or above 0.0 at fraction 0.25, or a clean-item false-flag share above 0.0 at n=8.

Run: cargo run --locked -q --release -- partialcut --seed 7 --benchmarks 100 --examples 50 --out results/1327-partialcut.json

## 2026-12-01T04:56:52Z copies proposal:a98540fefb1b006ff45df51dc4f509b23680a75e8feb0443b9801653fb604ce8

Hypothesis: at n=8 on seeded Zipf benchmarks (100 benchmarks of 50 items, 30 tokens, vocabulary 5000, proxy of 20000 tokens) with half of the items leaked verbatim, a minimum-count-2 rule detects at most 5% of leaked items when each is planted once and at least 95% when each is planted twice or more, while the any-match rule detects at least 95% at every copy count and both rules flag at most 1% of clean items. Item match count is the largest number of proxy occurrences of any n-gram of the item.

Metric: /copies/detected_share_count_rule_copies1. Expected: at most 0.05.

Falsifier: detected share of the min-count-2 rule at 1 copy above 0.05, or at 2 copies below 0.95, or any-match detection below 0.95 at any copy count, or clean false-flag share above 0.01.

Run: cargo run --locked -q --release -- copies --seed 7 --benchmarks 100 --examples 50 --out results/1329-copies.json (copies 1,2,5,20).

## 2026-12-01T05:01:40Z split proposal:f2266357d44555e43d10edd2437bbd402fe83a7ef64f5a18edfc713c19e448c6

Hypothesis: with 30-token items, n=8, and halves placed in separate proxy documents joined by an out-of-vocabulary separator, the any-match rule detects at least 0.95 of leaked items at every cut position (10%, 25%, 50%), while a per-item cutoff rule requiring at least 0.8 of the item's n-grams to match detects at most 0.05 of items cut at 50% (matched fraction 16/23 = 0.70) against at least 0.95 of items planted whole; the clean-item false-flag share stays at or below 0.01 for both rules.

Metric: /split/detected_share_cut50_cutoff80. Expected: at most 0.05.

Falsifier: cutoff-rule detected share at the 50% cut above 0.05, or whole-item cutoff-rule detected share below 0.95, or any-match detected share below 0.95 at any cut, or clean false-flag share above 0.01.

Run: cargo run --locked -q --release -- split --seed 7 --benchmarks 100 --examples 50 --out results/1330-split.json

## 2026-12-01T05:20:20Z options proposal:3932c49d933a701e987a44accd5d90b4e6e282096aae20198a31bd84c898c945

Hypothesis: on a seeded synthetic multiple-choice benchmark (stem of 14 tokens plus 4 options of 4 tokens, 50% of items leaked), the whitespace n-gram rule at n=8 flags at least 0.95 of benchmarks with identity option order and one swap, and a full option shuffle lowers the flagged share to at most 0.60, while the null flag share stays 0.0.

Metric: /options/detected_share_fullshuffle_n8. Expected: decreases relative to identity order, to at most 0.60 (range 0.0 to 0.6).

Falsifier: the full-shuffle detected share at n=8 is above 0.60 (stem n-grams alone carry the detection), or the null flag share at n=8 is above 0.0.

Run: cargo run --locked -q --release -- options --seed 7 --benchmarks 100 --examples 50 --out results/1335-options.json

## 2026-12-02T08:58:07Z ratecurve proposal:d81148e28cac09b37190d2687473a35756a734c4de516b16fb81f6a53c8fe591

Hypothesis: at n=13 with 50% of each seeded Zipf benchmark leaked into the proxy, the token rewrite rate at which flag recall first falls to 0.5 or below lies between 0.12 and 0.20; at n=5 that rate is above 0.30; the null flag rate stays 0.0 at both.

Metric: /summary/rate_at_half_recall_n13. Expected: between 0.12 and 0.20.

Falsifier: the n=13 half-recall rate is below 0.12 or above 0.20, or the n=5 half-recall rate is at or below 0.30, or the null flag rate is above 0.0 at either n.

Run: cargo run --locked -q --release -- ratecurve --seed 7 --benchmarks 100 --examples 50 --leak-share 0.5 --out results/1548-ratecurve.json
