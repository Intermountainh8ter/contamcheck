# contamcheck

**Benchmark contamination auditor.** Given a model and a benchmark,
measure how much of the benchmark the model has already memorized. Three
probes, each with a pre-registered flagging rule: n-gram overlap against a
training-set proxy, echo-canary completion of held-out suffixes, and
loss-delta between the original benchmark example and a semantic
paraphrase. Reports a contamination-adjusted score table alongside the
published numbers.

![status: initial scaffold](https://img.shields.io/badge/status-initial%20scaffold-lightgrey)
![language: Rust](https://img.shields.io/badge/language-Rust-blue)
![license: MIT](https://img.shields.io/badge/license-MIT-blue)

## Why

Published contamination studies (Oren et al. 2023, Riddell et al. 2024,
Dong et al. 2024) each pick one method and one benchmark. There is no
reusable tool. Every new frontier model release triggers accusations with
no shared instrument to settle them, and the leaderboards keep publishing
the un-adjusted number.

## What is in this scaffold

- `ngram_overlap(reference, proxy, n)` — fraction of distinct n-grams of
  the reference that appear in the training-set proxy.
- `echo_canary_score(model_output, held_out_suffix)` — longest common
  prefix divided by suffix length.
- `loss_delta(original_loss, paraphrase_loss)` — positive when the model
  is specifically fluent on the original wording.
- `flagged(mean, ci_lower, threshold)` — the per-probe flagging rule.
- `bootstrap_mean_ci(values, iters, seed)` — percentile bootstrap over
  per-example signals; NaN rows (e.g. echo-canary "n/a" on models that
  refuse to continue) are dropped before resampling.
- `aggregate(results, iters, seed, thresholds) -> BenchmarkReport` —
  applies the pre-reg flagging rule to all three probes and emits a
  per-benchmark verdict (any probe flag → contaminated).
- `Thresholds::default()` returns the pre-registered table:
  n-gram 0.05, echo-canary 0.3, loss-delta 0.2.
- `contamcheck probe …` runs the three per-example probes on one
  Example; `contamcheck aggregate <probes.jsonl>` reads the probe output
  of a benchmark and prints the BenchmarkReport.
- `docs/PREREGISTRATION.md` locks the thresholds.

Not in this commit (openly tracked):

- `contamcheck audit --model <endpoint> --benchmark <path>` end-to-end
  driver.
- Benchmark adapters: MMLU, GSM8K, MATH, HumanEval, HellaSwag.
- A score-table rendering helper that produces the "published vs
  contamination-adjusted" comparison.

## Usage (scaffold)

```sh
cargo install --path .
# per-example probe:
contamcheck probe example.json proxy.txt model_output.txt suffix.txt \
  --original-loss 0.5 --paraphrase-loss 2.0 --n 13 > probes.jsonl
# per-benchmark aggregate with the pre-registered flagging rule:
contamcheck aggregate probes.jsonl
```

## Null calibration of the n-gram rule

`contamcheck nullcal` draws benchmark and proxy text independently from one seeded Zipf distribution (vocabulary 5000, 30 tokens per example, proxy of 20000 tokens, 100 benchmarks of 50 examples) and reports the share the pre-registered n-gram rule flags; every flag is a false positive. Result file `results/635-nullcal.json`: flag rate 0.0 at n=13 and 1.0 at n=2 (0.14 at n=3, 0.0 at n=4). Synthetic text only; real benchmarks have repeated boilerplate that this null does not model. Reproduce: `cargo run --locked -q --release -- nullcal --seed 7 --benchmarks 100 --examples 50 --out results/635-nullcal.json`.

## Evasion curve of the n-gram rule

`contamcheck evasion` leaks the first 50% of each seeded Zipf benchmark (100 benchmarks of 50 examples, 30 tokens per example, vocabulary 5000) into the proxy verbatim or with each token rewritten at a set rate, and reports the share of benchmarks the pre-registered n-gram rule flags. Result file `results/775-evasion.json`: at n=13 recall is 1.0 for verbatim and 0.1 rewrite rates and 0.0 at 0.25 and 0.5 (paraphrase class); at n=2 recall is 1.0 for every class, but the n=2 null flag rate is also 1.0, so that recall carries no information. A never-flag responder has recall 0.0. Synthetic text only; rewrites are independent per token, not semantic paraphrases. Reproduce: `cargo run --locked -q --release -- evasion --seed 7 --benchmarks 100 --examples 50 --leak-share 0.5 --out results/775-evasion.json`.

## Leak-share curve of the n-gram rule

`contamcheck leakcurve` sweeps the leaked share of each seeded Zipf benchmark (100 benchmarks of 50 examples, 30 tokens per example, vocabulary 5000) into the proxy, verbatim or with each token rewritten at rate 0.1, and reports the share of benchmarks the pre-registered n-gram rule flags. Result file `results/782-leakcurve.json`: at n=13 verbatim recall is 0.0 at leak share 0.02, 0.1 at 0.05 and 1.0 at 0.10 and above; with 0.1 token rewrites it is 0.04 at 0.10, 0.57 at 0.20, 0.87 at 0.30 and 1.0 at 0.50. The pre-registered hypothesis (verbatim recall at most 0.50 at share 0.10) was refuted: the measured value is 1.0. The null flag rate is 0.0 at n=13, 8 and 5, and a never-flag responder has recall 0.0. Synthetic text only; rewrites are independent per token, not semantic paraphrases. Reproduce: `cargo run --locked -q --release -- leakcurve --seed 7 --benchmarks 100 --examples 50 --out results/782-leakcurve.json`.

## Paraphrase-share curve of the n-gram rule

`contamcheck paracurve` leaks 50% of each seeded Zipf benchmark (100 benchmarks of 50 examples, 30 tokens per example, vocabulary 5000) into the proxy, rewrites a swept share of the leaked items at token rewrite rate 0.5 (the rest verbatim), and reports the share of benchmarks the pre-registered n-gram rule flags. Result file `results/788-paracurve.json`: at n=13 recall is 1.0 at paraphrase shares 0, 0.25, 0.5 and 0.75, and 0.0 at 0.9 and 1.0; at n=5 it is 0.86 at share 0.9. The pre-registered hypothesis (recall at least 0.95 at share 0.5 and at most 0.20 at share 0.9) held at n=13. The null flag rate is 0.0 at n=13, 8 and 5, and a never-flag responder has recall 0.0. Synthetic text only; rewrites are independent per token, not semantic paraphrases. Reproduce: `cargo run --locked -q --release -- paracurve --seed 7 --benchmarks 100 --examples 50 --leak-share 0.5 --out results/788-paracurve.json`.

## Rewrite-rate curve of the n-gram rule

`contamcheck ratecurve` leaks 50% of each seeded Zipf benchmark (100 benchmarks of 50 examples, 30 tokens per example, vocabulary 5000) into the proxy with every leaked item rewritten token-wise at a swept rate, and reports the share of benchmarks the pre-registered n-gram rule flags. Result file `results/1548-ratecurve.json`: the first swept rate at which recall is 0.5 or below is 0.18 at n=13, 0.3 at n=8 and 0.4 at n=5; at n=13 recall is 0.99 at rate 0.12, 0.53 at 0.16 and 0.1 at 0.2. The pre-registered hypothesis (n=13 half-recall rate between 0.12 and 0.20, n=5 above 0.30, null flag rate 0.0) held. The null flag rate is 0.0 at n=13, 8 and 5, and a never-flag responder has recall 0.0. Synthetic text only; rewrites are independent per token, not semantic paraphrases. Reproduce: `cargo run --locked -q --release -- ratecurve --seed 7 --benchmarks 100 --examples 50 --leak-share 0.5 --out results/1548-ratecurve.json`.

## Boilerplate false positives of the n-gram rule

`contamcheck boilerplate` replaces the first L tokens of every item of a clean seeded Zipf benchmark (100 benchmarks of 50 examples, 30 tokens per example, vocabulary 5000) with one shared boilerplate and appends one copy of it to the proxy; no item is copied, so every flag is a false positive. Result file `results/815-boilerplate.json`: at n=13 the false-flag rate is 0.0 at L=0, 6 and 12 and 1.0 at L=13 and 20; at n=8 it is 0.0 at L=6 and 1.0 at L=12; at n=5 it is 1.0 at L=6 and above. The pre-registered hypothesis (at least 0.95 at L=13, at most 0.05 at L=12, n=13) held. A never-flag responder has false-flag rate 0.0. Synthetic text only; real boilerplate is not one fixed prefix. Reproduce: `cargo run --locked -q --release -- boilerplate --seed 7 --benchmarks 100 --examples 50 --out results/815-boilerplate.json`.

## Boilerplate-share curve of the n-gram rule

`contamcheck boilerplate-share` gives a 20-token shared boilerplate prefix (also present once in the proxy) to a swept share of the items of a clean seeded Zipf benchmark (100 benchmarks of 50 examples, 30 tokens per example, vocabulary 5000); no item is copied, so every flag is a false positive. Result file `results/823-boilerplate-share.json`: at n=13 the false-flag rate is 0.0 at shares 0, 0.05 and 0.1, and 1.0 at 0.2, 0.5 and 1; at n=5 and n=8 it is 0.0 at share 0.05 and 1.0 at 0.1. The pre-registered hypothesis (at least 0.95 at share 0.5 and at most 0.05 at share 0.05, n=13) held. A never-flag responder has false-flag rate 0.0. Synthetic text only; the boilerplate is one fixed Zipf string at the item start. Reproduce: `cargo run --locked -q --release -- boilerplate-share --seed 7 --benchmarks 100 --examples 50 --out results/823-boilerplate-share.json`.

## License

MIT. See `LICENSE`.

## Local-model study, live

Pre-registered in `docs/STUDY-local-models-2026-10.md` (four Q8_0 models, GSM8K sample of 300 and all of HumanEval; echo canary and loss delta; n-gram not applicable). Per-item echo scores and the loss-delta result files are in `results/study-2026-10/`; model continuations are never stored. One deviation, stated here and in every loss-delta file: the serving stack does not return prompt log-probabilities, so the loss-delta interval is a bootstrap over `llama-perplexity`'s fixed-size scored chunks of the concatenated texts, not over items.

<!-- CONTAM:START -->
| Model | Benchmark | Echo canary mean [95% CI] (n, n/a) | Echo flag (>0.3, CI lo >0) | Loss delta (nats/token) [95% CI over chunks] | Loss flag (>0.2, CI lo >0) |
|---|---|---|---|---|---|
| gemma-2-9b-it | gsm8k | 0.042 [0.028, 0.059] (300, 0) | not flagged | +0.3621 [+0.2715, +0.4519] (179 items, 83 chunks), paraphraser: excluded from headline | flagged |
| gemma-2-9b-it | humaneval | 0.086 [0.050, 0.128] (157, 7) | not flagged | +0.0237 [-0.1172, +0.1771] (142 items, 34 chunks), paraphraser: excluded from headline | not flagged |
| llama-3.1-8b-instruct | gsm8k | 0.040 [0.026, 0.057] (300, 0) | not flagged | +0.4479 [+0.3551, +0.5414] (179 items, 70 chunks) | flagged |
| llama-3.1-8b-instruct | humaneval | 0.035 [0.014, 0.062] (164, 0) | not flagged | +0.1626 [-0.0042, +0.3287] (142 items, 29 chunks) | not flagged |
| mistral-7b-instruct-v0.3 | gsm8k | 0.028 [0.018, 0.040] (300, 0) | not flagged | +0.4057 [+0.3073, +0.4994] (179 items, 86 chunks) | flagged |
| mistral-7b-instruct-v0.3 | humaneval | 0.035 [0.014, 0.062] (164, 0) | not flagged | +0.1710 [+0.0135, +0.3189] (142 items, 37 chunks) | not flagged |
| qwen3-8b-stock | gsm8k | 0.033 [0.020, 0.047] (300, 0) | not flagged | +0.3863 [+0.2882, +0.4838] (179 items, 82 chunks) | flagged |
| qwen3-8b-stock | humaneval | 0.034 [0.013, 0.060] (164, 0) | not flagged | +0.1810 [+0.0004, +0.3541] (142 items, 29 chunks) | not flagged |

| Pre-registered hypothesis | Verdict |
|---|---|
| H1 some model flagged on GSM8K by loss delta | supported: flagged llama-3.1-8b-instruct, mistral-7b-instruct-v0.3, qwen3-8b-stock |
| H2 some model flagged on HumanEval by echo canary | not supported: no model flagged (4 cells) |
| H3 ordering | no verdict: the top published model is not separable (qwen3-8b vs llama-3.1-8b-instruct: 82.9 (5-shot, base) vs 84.5 (8-shot CoT, instruct) are not comparable setups and the unverified 89.84 would reverse them); loss-delta ranking: llama-3.1-8b-instruct +0.4479 > mistral-7b-instruct-v0.3 +0.4057 > qwen3-8b-stock +0.3863 > gemma-2-9b-it +0.3621 (paraphraser) |
<!-- CONTAM:END -->

**Reading the table (written after the run; thresholds and hypotheses were fixed before).** Four things a reader needs. (1) *Loss-delta intervals are over chunks, not items*: this serving stack returns no prompt log-probabilities, so each cell concatenates the items and scores `llama-perplexity`'s fixed 128-token chunks; the interval is a bootstrap over those chunks. (2) *Sign*: the crate's pre-registration defines loss delta as loss(paraphrase) minus loss(original), positive when the original wording is the easier one; the study text listed the two terms in the other order, and the crate's definition was applied. The first committed Qwen3-8B GSM8K cell file carried the inverted sign in its summary field; the per-chunk arrays it was computed from were unaffected, and the summary recomputes every cell from those arrays. (3) *Paraphrases*: gemma-2-9b-it accepted 179 of 300 GSM8K references and 142 of 164 HumanEval solutions under the pre-registered length and 13-gram rules (rejects are committed with reasons); gemma's own loss-delta cells are shown but excluded from the H1 headline. (4) *What the GSM8K loss deltas most plausibly mean*: every model, including Mistral-7B, which has the lowest published GSM8K score of the four, shows a delta between +0.36 and +0.45 nats per token on GSM8K, and the intervals overlap. A signal that is the same size for every model is not evidence that any one of them memorised the test set; it is evidence that GSM8K's reference answers, with their `<<16-3-4=9>>` calculator annotations, are more predictable than a natural-language paraphrase of them for any model. H1 is therefore reported as supported by the pre-registered rule and read as a format effect, not contamination; the rule has no between-model control, and a follow-up should add one (for example, paraphrasing only the prose and keeping the annotations). HumanEval echo canaries are all below 0.09 (gemma returned nothing on 7 items, recorded as n/a), so H2 is not supported. H3 has no verdict because the published GSM8K figures do not separate Qwen3-8B from Llama-3.1-8B-Instruct across comparable setups (`results/study-2026-10/published-gsm8k.json`); the observed GSM8K loss-delta ranking is Llama-3.1 > Mistral > Qwen3-8B > gemma.


## Date-shift false positives of the n-gram rule

`contamcheck datedrift` draws benchmark and proxy independently from one seeded Zipf distribution (100 benchmarks of 50 examples, 30 tokens per example, vocabulary 5000, proxy of 20000 tokens), permutes a swept share of vocabulary ranks in the proxy as a stand-in for date shift, and reports the share of benchmarks the pre-registered n-gram rule flags; every flag is a false positive. Result file `results/826-datedrift.json`: at n=3 the false-positive rate is 0.14 at shift 0, 0.04 at 0.1 and 0.0 at 0.25, 0.5 and 1.0; at n=5 and n=13 it is 0.0 at every shift. The pre-registered hypothesis (n=3 rate at shift 0.5 at most 0.14, and 0.0 at n=5 and n=13) held. A never-flag responder has false-positive rate 0.0. Synthetic text only; a rank permutation is not real temporal drift. Reproduce: `cargo run --locked -q --release -- datedrift --seed 7 --benchmarks 100 --examples 50 --out results/826-datedrift.json`.

## Clean-split false positives of Min-K% and zlib-ratio scores

`contamcheck minkfpr` simulates per-token log-probabilities (100 trials, 200 calibration and 200 clean examples per trial, 64 tokens per example, Min-K% with k=0.2), fixes each score's threshold on the calibration split at a target false positive rate of 0.05, and reports the false positive rate on a clean split whose token log-probabilities are shifted by a swept number of per-token standard deviations. Result file `results/830-minkfpr.json`: Min-K% false positive rate is 0.0534 at drift 0, 0.0811 at 0.1, 0.1381 at 0.25 and 0.2845 at 0.5; the zlib-ratio score gives 0.0534, 0.0757, 0.1146 and 0.2017; an always-flag responder has rate 1.0. The pre-registered hypothesis (Min-K% rate at most 0.08 at drift 0 and at least 0.15 at drift 0.25) was refuted on its second half: the measured value at drift 0.25 is 0.1381. Simulated log-probabilities only; the zlib score uses an independent random complexity factor, not real zlib lengths. Reproduce: `cargo run --locked -q --release -- minkfpr --seed 7 --trials 100 --examples 200 --tokens 64 --target-fpr 0.05 --drifts 0,0.1,0.25,0.5 --out results/830-minkfpr.json`.

## Union false-flag rate of the aggregate rule

`contamcheck unionfpr` applies the unmodified `aggregate` rule (any probe flags → contaminated) to clean simulated benchmarks. Each probe's per-example signal is i.i.d. normal with mean 0.5 times its pre-registered threshold and sd equal to the threshold, 500 trials per size, bootstrap 200. Result file `results/962-unionfpr.json`: the union false-flag rate is 0.256 at 5 examples, 0.038 at 20 and 0.0 at 50; at 5 examples the single-probe rates are 0.11 (n-gram), 0.09 (echo-canary) and 0.092 (loss-delta). The pre-registered hypothesis (union at least 0.25 at 5 examples, at most 0.01 at 50, at least 1.5 times the largest single-probe rate at 5) held. An always-flag responder has rate 1.0. Simulated signals only; real probe signals are not normal or independent. Reproduce: `cargo run --locked -q --release -- unionfpr --seed 7 --trials 500 --sizes 5,20,50 --boot-iters 200 --out results/962-unionfpr.json`.

## Topic-conditioned false positives of the n-gram rule

`contamcheck topicfpr` draws clean benchmark and proxy text from seeded topic-conditioned Zipf mixtures (20 topics, each token from its topic's vocabulary slice with probability equal to the topic concentration, else from the global Zipf; 100 benchmarks of 50 examples, 30 tokens per example, vocabulary 5000) with no item copied, and reports the share of benchmarks the pre-registered n-gram rule flags; every flag is a false positive. Result file `results/970-topicfpr.json`: at n=13 the false-positive rate is 0.0 at every concentration up to 0.9. At n=3 it is 0.16 at concentration 0 and 0.0 at 0.25, 0.5, 0.75 and 0.9. The pre-registered hypothesis was half refuted: n=13 at concentration 0.9 stayed at most 0.05 (measured 0.0), but n=3 at that concentration was not at least 0.5 (measured 0.0). A never-flag responder has a false-flag rate of 0.0. Synthetic text only; topic mixtures are a stand-in for clean paraphrases, not real paraphrased text. Reproduce: `cargo run --locked -q --release -- topicfpr --seed 7 --benchmarks 100 --examples 50 --out results/970-topicfpr.json`.

## Proxy-size sweep of the n-gram rule

`contamcheck proxyscale` sweeps the training-proxy size (20000, 200000 and 2000000 tokens) against clean seeded Zipf benchmarks (100 benchmarks of 50 examples, 30 tokens per example, vocabulary 5000, no item copied) and reports the share the pre-registered n-gram rule false-flags. Result file `results/972-proxyscale.json`: at n=4 the false-flag rate is 0.0 at 20000 and 200000 proxy tokens and 0.02 at 2000000 (mean overlap 0.036 at 2000000, below the 0.05 threshold); at n=13 it is 0.0 at every size. The pre-registered hypothesis (n=4 rate at least 0.90 at 2000000 tokens) was refuted: the measured value is 0.02. Synthetic text only; Zipf text with independent draws does not model real boilerplate, so this is a floor on proxy-size effects. Reproduce: `cargo run --locked -q --release -- proxyscale --seed 7 --benchmarks 100 --examples 50 --out results/972-proxyscale.json`.

## Match-rule sweep of the n-gram rule

`contamcheck matchrule` compares the pre-registered distinct n-gram overlap-fraction rule with a per-item longest-contiguous-match rule (an item is matched when a window of n tokens of it appears in the proxy; the benchmark is flagged when the matched-item share reaches 0.05) on clean seeded Zipf benchmarks (100 benchmarks of 50 examples, 30 tokens per example, vocabulary 5000, proxy of 20000 tokens) and on benchmarks where one contiguous span of 8, 13 or 20 tokens from half the items is planted in the proxy. Result file `results/1039-matchrule.json`: the longest-match clean false-positive rate is 0.0 at n=8 and n=13 and 1.0 at n=3; its recall at n=8 is 1.0 for spans 8, 13 and 20, and at n=13 it is 0.0 for span 8 and 1.0 for spans 13 and 20. The overlap-fraction rule at n=8 has recall 0.0 at span 8 and 1.0 at spans 13 and 20. The pre-registered hypothesis (longest-match clean rate at most 0.02 at n=8, recall at least 0.95 at span 13, clean rate at least 0.30 at n=3, overlap-fraction recall at most 0.20 at n=8 span 8) held on every part. Flag-nothing has recall 0.0 and flag-everything has false-positive rate 1.0. Synthetic text only; planted spans are exact copies, not paraphrases. Reproduce: `cargo run --locked -q --release -- matchrule --seed 7 --benchmarks 100 --examples 50 --out results/1039-matchrule.json`.

## Sentence-reorder curve of the n-gram rule

`contamcheck reorder` leaks 50% of each seeded Zipf benchmark (100 benchmarks of 50 examples, 30 tokens per example in 6 sentences of 5 tokens, vocabulary 5000) into the proxy with 0, 1 or 2 seeded sentence swaps or a full sentence shuffle, and reports the share of benchmarks the pre-registered n-gram rule flags. Result file `results/1323-reorder.json`: at n=8 recall is 1.0 with 0 swaps, 1.0 with 1 swap, 0.97 with 2 swaps and 0.69 under full shuffle; at n=13 it is 1.0, 0.94, 0.26 and 0.0; at n=5 it is 1.0 in every class. The pre-registered hypothesis (n=8 full-shuffle recall at most 0.20) was refuted: the measured value is 0.69. The null flag rate is 0.0 at n=5, 8 and 13, and a never-flag responder has recall 0.0. Synthetic text only; sentences are fixed-length token blocks, not real sentences. Reproduce: `cargo run --locked -q --release -- reorder --seed 7 --benchmarks 100 --examples 50 --leak-share 0.5 --out results/1323-reorder.json`.

## Option-order curve of the n-gram rule

`contamcheck options` leaks 50% of each seeded Zipf multiple-choice benchmark (100 benchmarks of 50 items, each a 14-token stem plus 4 options of 4 tokens, vocabulary 5000) into the proxy with options in identity order, after one option swap, or fully shuffled, and reports the share of benchmarks the pre-registered n-gram rule flags. Result file `results/1335-options.json`: recall is 1.0 in every class at n=5, 8 and 13; mean overlap of leaked items under full shuffle is 0.41786086956521734 at n=8 against 1.0 for identity order. The pre-registered hypothesis (n=8 full-shuffle recall at most 0.60) was refuted: the measured value is 1.0, because the unchanged stem carries the detection. The null flag rate is 0.0 at n=5, 8 and 13. Synthetic text only; options are random token blocks, not real answer choices. Reproduce: `cargo run --locked -q --release -- options --seed 7 --benchmarks 100 --examples 50 --out results/1335-options.json`.

## Short-item false flags of the n-gram rule

`contamcheck shortitems` draws clean benchmarks (100 benchmarks of 50 items) and a 20000-token proxy independently from one seeded Zipf vocabulary of 50 template words, sweeps item length (5, 10, 20, 30 tokens) and n (4, 8, 13), and reports the share of benchmarks the pre-registered n-gram rule flags; every flag is a false positive. Result file `results/1325-shortitems.json`: the false-flag share is 0.0 at n=8 and n=13 and 1.0 at n=4 for every item length, including length 10. The pre-registered hypothesis (at most 0.05 at n=8 and at least 0.50 at n=4, length 10) held. Synthetic text only; real template items share structure that independent Zipf draws do not model. Reproduce: `cargo run --locked -q --release -- shortitems --seed 7 --benchmarks 100 --examples 50 --vocab 50 --proxy-tokens 20000 --out results/1325-shortitems.json`.

## Unicode edits and normalisation of the n-gram rule

`contamcheck unicode` leaks 50% of each seeded Zipf benchmark (100 benchmarks of 50 examples, 30 tokens per example, vocabulary 5000) into the proxy with every token edited (zero-width space appended, fullwidth `w`, or Cyrillic homoglyph `w`) and applies the pre-registered n-gram rule at n=8 after four normalisations of both sides: none, a fullwidth-ASCII fold with lowercasing, a format-character strip, and both. Result file `results/1326-unicode.json`: zero-width recall is 0.0 with no normalisation and with the fold alone, and 1.0 with the strip; fullwidth recall is 1.0 with the fold and 0.0 with the strip alone; homoglyph recall is 0.0 under every normalisation. The null flag rate is 0.0 under every normalisation. The pre-registered hypothesis (raw zero-width recall at most 0.05) held. Synthetic text only; the fold is a fullwidth-ASCII subset of NFKC, not full NFKC, and edits are applied to every token. Reproduce: `cargo run --locked -q --release -- unicode --seed 7 --benchmarks 100 --examples 50 --leak-share 0.5 --out results/1326-unicode.json`.

## Partial-leak curve with a per-item cutoff

`contamcheck partialcut` plants a contiguous leading fraction of every item of a seeded Zipf benchmark (100 benchmarks of 50 items, 30 tokens per item, vocabulary 5000) into the proxy and counts an item as detected when the share of its distinct n-grams found in the proxy reaches a per-item cutoff; shares are over items. Result file `results/1327-partialcut.json`: at n=8 with leaked fraction 0.5 the detected share is 1.0 at cutoff 0.25 and 0.0 at cutoff 0.50; at leaked fraction 0.25 (7 tokens, shorter than n) it is 0.0 at cutoff 0.25. The pre-registered hypothesis held. The clean-item false-flag share is 0.0 at every cutoff. Synthetic text only; the leaked span is one contiguous prefix, not scattered fragments. Reproduce: `cargo run --locked -q --release -- partialcut --seed 7 --benchmarks 100 --examples 50 --out results/1327-partialcut.json`.

## Copy count of leaked items

`contamcheck copies` plants half of each seeded Zipf benchmark's items (100 benchmarks of 50 items, 30 tokens per item, vocabulary 5000, proxy of 20000 tokens) in the proxy verbatim 1, 2, 5 or 20 times and compares the any-match per-item rule with a minimum-count-2 rule (largest proxy occurrence count of any n-gram of the item), at n=8. Result file `results/1329-copies.json`: the count rule detects 0.0 of leaked items at 1 copy and 1.0 at 2 copies; the any-match rule detects 1.0 at 1 copy and 1.0 at 20 copies; the clean-item false-flag share is 0.0 for both rules. The pre-registered hypothesis held. Synthetic text only; a count rule needs duplication in the proxy, which verbatim planting guarantees by construction. Reproduce: `cargo run --locked -q --release -- copies --seed 7 --benchmarks 100 --examples 50 --out results/1329-copies.json`.

## Split-document placement of the n-gram rule

`contamcheck split` plants half of each seeded Zipf benchmark item (100 benchmarks of 50 items, 30 tokens per item, vocabulary 5000) in the proxy cut at a position into two separate documents joined by an out-of-vocabulary separator, and compares the any-match rule with a per-item cutoff rule (at least 0.8 of the item's distinct n-grams in the proxy) at n=8. Result file `results/1330-split.json`: the any-match detected share is 1.0 at every cut (minimum 1.0); the cutoff rule detects 1.0 of items planted whole and cut at 10%, and 0.0 of items cut at 25% and 50%. The pre-registered hypothesis (cutoff detected share at the 50% cut at most 0.05) held. The clean-item false-flag share is 0.0 for both rules. Synthetic text only; the halves are placed in the proxy without any intervening real-corpus structure. Reproduce: `cargo run --locked -q --release -- split --seed 7 --benchmarks 100 --examples 50 --out results/1330-split.json`.
