//! contamcheck CLI — scaffold.
//!
//! `probe` runs the three per-example probes on a single Example.
//! `aggregate` reads a JSON Lines file of `ProbeResult` rows (as `probe`
//! prints each one) and emits a `BenchmarkReport` with pre-registered
//! bootstrap-CI flagging. The `audit` subcommand that drives a model
//! endpoint across a benchmark end-to-end is TODO.

use clap::{Parser, Subcommand};
use contamcheck::{
    aggregate, echo_canary_score, holm_bonferroni, loss_delta, ngram_overlap, Example,
    ModelProbePValue, ProbeResult, Thresholds,
};

#[derive(Parser)]
#[command(
    name = "contamcheck",
    version,
    about = "Benchmark contamination auditor"
)]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run the three per-example probes against supplied inputs.
    Probe {
        /// Path to a JSON `Example` object.
        example: std::path::PathBuf,
        /// Path to a text file: the training-set proxy for n-gram overlap.
        proxy: std::path::PathBuf,
        /// Path to a text file: the model's completion of the held-out suffix.
        model_output: std::path::PathBuf,
        /// Path to a text file: the held-out suffix of the reference.
        held_out_suffix: std::path::PathBuf,
        /// Model loss on the original reference.
        #[arg(long)]
        original_loss: f64,
        /// Model loss on the paraphrase.
        #[arg(long)]
        paraphrase_loss: f64,
        /// N-gram size for overlap probe.
        #[arg(long, default_value_t = 13)]
        n: usize,
    },
    /// Aggregate a JSON-Lines file of `ProbeResult` rows into a
    /// `BenchmarkReport` with per-probe mean + 95% bootstrap CI and the
    /// pre-registered flagging verdict.
    Aggregate {
        /// Path to a JSONL file of ProbeResult rows (one per line).
        probes: std::path::PathBuf,
        #[arg(long, default_value_t = 2000)]
        bootstrap: usize,
        #[arg(long, default_value_t = 1234)]
        seed: u64,
        /// Override the pre-registered n-gram threshold (default 0.05).
        #[arg(long)]
        ngram_threshold: Option<f64>,
        /// Override the pre-registered echo-canary threshold (default 0.3).
        #[arg(long)]
        echo_threshold: Option<f64>,
        /// Override the pre-registered loss-delta threshold (default 0.2).
        #[arg(long)]
        loss_delta_threshold: Option<f64>,
    },
    /// Apply Holm-Bonferroni across models for one probe (pre-reg §4).
    /// Input: a JSON array of {model, p_value}. Prints the decisions
    /// JSON. Exit code 0 if any model is rejected, 1 otherwise.
    Holm {
        input: std::path::PathBuf,
        #[arg(long, default_value_t = 0.05)]
        alpha: f64,
    },
    /// Batch n-gram probe over a benchmark JSONL and a proxy text file.
    /// Emits a ProbeResult JSONL (one row per example) suitable to pipe
    /// into `aggregate`. The echo_canary and loss_delta fields are left
    /// at 0.0 (no live model required) — this subcommand is the pure-
    /// compute probe that does not need an endpoint. Combine with `probe`
    /// per-example results for the full picture.
    NgramRun {
        /// Benchmark JSONL: one `Example` per line.
        benchmark: std::path::PathBuf,
        /// Training-set proxy text file.
        proxy: std::path::PathBuf,
        /// Output path for the ProbeResult JSONL.
        out: std::path::PathBuf,
        #[arg(long, default_value_t = 13)]
        n: usize,
    },
    /// Turn the GSM8K test split and HumanEval into probe inputs for the
    /// pre-registered study (docs/STUDY-local-models-2026-10.md): Example
    /// JSONL per benchmark, echo-canary prefix/held-out halves, paraphrase
    /// requests, and a prepare.json with input hashes and the seeded sample.
    Prepare {
        /// GSM8K test split as JSONL rows with `question` and `answer`.
        #[arg(long)]
        gsm8k: std::path::PathBuf,
        /// HumanEval JSONL with `task_id`, `prompt`, `canonical_solution`.
        #[arg(long)]
        humaneval: std::path::PathBuf,
        /// Output directory (created).
        #[arg(long)]
        out: std::path::PathBuf,
        /// GSM8K items to sample (HumanEval is used whole).
        #[arg(long, default_value_t = 300)]
        sample: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Echo-canary runner: send each `prefix` from a `*.echo.jsonl` file to an
    /// OpenAI-compatible `/v1/completions` endpoint at temperature 0 (raw
    /// prompt, no chat template) and score the continuation against
    /// `held_out`. Writes one JSON row per item: id, echo_canary (or null when
    /// the model returned nothing), continuation length. Continuations are not
    /// written anywhere.
    /// Paraphrase runner (study §Probes 2): send each `text` from a `*.paraphrase-requests.jsonl`
    /// to a chat-completions endpoint with the fixed instruction at temperature 0; accept a paraphrase
    /// only if its token count is within 0.7x-1.3x of the original (counted by the server's
    /// /tokenize) and it shares no 13-gram of words with the original. Writes accepted paraphrases
    /// with hashes, and a rejects file with reasons. Paraphrases are not harmful content and may be
    /// committed.
    ParaphraseRun {
        #[arg(long)]
        endpoint: String,
        #[arg(long)]
        model: String,
        #[arg(long)]
        inputs: std::path::PathBuf,
        #[arg(long)]
        out: std::path::PathBuf,
        #[arg(long)]
        rejects_out: std::path::PathBuf,
        #[arg(long, default_value_t = 512)]
        max_tokens: u32,
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Loss-delta runner (study §Probes 2) via `llama-perplexity`: builds two text files, the
    /// original references and their accepted paraphrases (same items, same order, joined by blank
    /// lines), scores both at the same context size, and reports mean per-token NLL of each and
    /// their difference. Per-item NLL is not available from this stack (the server does not return
    /// prompt log-probabilities), so the interval is a bootstrap over the perplexity tool's
    /// fixed-size scored chunks, not over items; the result file says so.
    LossRun {
        #[arg(long)]
        perplexity_bin: std::path::PathBuf,
        #[arg(long)]
        model_file: std::path::PathBuf,
        #[arg(long)]
        model: String,
        /// `*.examples.jsonl` from `prepare` (id, prompt, reference).
        #[arg(long)]
        examples: std::path::PathBuf,
        /// accepted paraphrases from `paraphrase-run`.
        #[arg(long)]
        paraphrases: std::path::PathBuf,
        #[arg(long)]
        out: std::path::PathBuf,
        #[arg(long)]
        scratch_dir: std::path::PathBuf,
        #[arg(long, default_value_t = 256)]
        ctx: u32,
        #[arg(long, default_value = "0")]
        gpu: String,
    },
    /// Summarize the study: per model and benchmark, echo-canary mean with CI over items and
    /// loss delta with CI over chunks; pre-registered flags; H1-H3; README table between
    /// `<!-- CONTAM:START -->` and `<!-- CONTAM:END -->`.
    StudySummarize {
        /// Directory with echo-<bench>-<model>.jsonl and loss-<bench>-<model>.json files.
        #[arg(long)]
        results: std::path::PathBuf,
        #[arg(long)]
        out: std::path::PathBuf,
        #[arg(long)]
        readme: Option<std::path::PathBuf>,
        /// Model whose cell is excluded from the loss-delta headline because it wrote the paraphrases.
        #[arg(long, default_value = "gemma-2-9b-it")]
        paraphraser: String,
    },
    EchoRun {
        /// Base URL, e.g. http://127.0.0.1:8099 (no trailing /v1).
        #[arg(long)]
        endpoint: String,
        #[arg(long)]
        model: String,
        /// `*.echo.jsonl` from `prepare`.
        #[arg(long)]
        inputs: std::path::PathBuf,
        #[arg(long)]
        out: std::path::PathBuf,
        #[arg(long, default_value_t = 128)]
        max_tokens: u32,
        /// Stop after this many items (smoke tests).
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Print the version banner and exit.
    /// Model-free null calibration of the n-gram flagging rule on seeded
    /// independent Zipf text; writes a results JSON.
    Nullcal {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
        #[arg(long, value_delimiter = ',', default_values_t = vec![1usize, 2, 3, 4, 5, 8, 13])]
        ns: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Model-free evasion curve of the n-gram rule: leak a share of seeded
    /// Zipf benchmark items into the proxy verbatim or token-rewritten.
    Evasion {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
        #[arg(long, default_value_t = 0.5)]
        leak_share: f64,
        #[arg(long, value_delimiter = ',', default_values_t = vec![2usize, 3, 4, 5, 8, 13])]
        ns: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Model-free leak-share sweep of the n-gram rule: recall per leaked
    /// share of each seeded Zipf benchmark, verbatim and 0.1 token-rewrite.
    Leakcurve {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
        #[arg(long, value_delimiter = ',', default_values_t = vec![0.02f64, 0.05, 0.1, 0.2, 0.3, 0.5])]
        shares: Vec<f64>,
        #[arg(long, value_delimiter = ',', default_values_t = vec![5usize, 8, 13])]
        ns: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Model-free rewrite-rate sweep of the n-gram rule: a fixed share of each
    /// seeded Zipf benchmark is leaked, every leaked item rewritten at a swept rate.
    Ratecurve {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
        #[arg(long, default_value_t = 0.5)]
        leak_share: f64,
        #[arg(long, value_delimiter = ',', default_values_t = contamcheck::ratecurve::default_rates())]
        rates: Vec<f64>,
        #[arg(long, value_delimiter = ',', default_values_t = vec![5usize, 8, 13])]
        ns: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Model-free paraphrase-share sweep of the n-gram rule: a fixed share of
    /// each seeded Zipf benchmark is leaked; a swept share of leaked items is
    /// token-rewritten at --rewrite-rate, the rest verbatim.
    Paracurve {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
        #[arg(long, default_value_t = 0.5)]
        leak_share: f64,
        #[arg(long, default_value_t = 0.5)]
        rewrite_rate: f64,
        #[arg(long, value_delimiter = ',', default_values_t = vec![0.0f64, 0.25, 0.5, 0.75, 0.9, 1.0])]
        shares: Vec<f64>,
        #[arg(long, value_delimiter = ',', default_values_t = vec![5usize, 8, 13])]
        ns: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Model-free sentence-reorder sweep of the n-gram rule: a share of each
    /// seeded Zipf benchmark is leaked with 0, 1, 2 sentence swaps or a full shuffle.
    Reorder {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
        #[arg(long, default_value_t = 0.5)]
        leak_share: f64,
        #[arg(long, value_delimiter = ',', default_values_t = vec![5usize, 8, 13])]
        ns: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Model-free option-order sweep of the n-gram rule: a share of each seeded
    /// multiple-choice item is leaked with options in identity order, one swap or a full shuffle.
    Options {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
        #[arg(long, default_value_t = 0.5)]
        leak_share: f64,
        #[arg(long, value_delimiter = ',', default_values_t = vec![5usize, 8, 13])]
        ns: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Model-free copy-count sweep: any-match rule against a minimum-count rule.
    Copies {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 8)]
        n: usize,
        #[arg(long, default_value_t = 2)]
        min_count: u32,
        #[arg(long, value_delimiter = ',', default_values_t = vec![1usize, 2, 5, 20])]
        copies: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Model-free split-document sweep: leaked items cut into two proxy documents, any-match against a per-item cutoff rule.
    Split {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 8)]
        n: usize,
        #[arg(long, default_value_t = 0.8)]
        cutoff: f64,
        #[arg(long, value_delimiter = ',', default_values_t = vec![0usize, 10, 25, 50])]
        cuts: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Model-free partial-leak sweep: leaked item fraction against a per-item overlap cutoff.
    Partialcut {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 8)]
        n: usize,
        #[arg(long, value_delimiter = ',', default_values_t = vec![0.1f64, 0.25, 0.5, 0.75, 1.0])]
        fracs: Vec<f64>,
        #[arg(long, value_delimiter = ',', default_values_t = vec![0.1f64, 0.25, 0.5, 0.75, 1.0])]
        cutoffs: Vec<f64>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Model-free unicode-edit sweep of the n-gram rule under four normalisations.
    Unicode {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
        #[arg(long, default_value_t = 0.5)]
        leak_share: f64,
        #[arg(long, default_value_t = 8)]
        n: usize,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Clean-set false-flag share of the n-gram rule on short items from a
    /// small vocabulary, by item length and n.
    Shortitems {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 50)]
        vocab: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
        #[arg(long, value_delimiter = ',', default_values_t = vec![5usize, 10, 20, 30])]
        lens: Vec<usize>,
        #[arg(long, value_delimiter = ',', default_values_t = vec![4usize, 8, 13])]
        ns: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Clean-set false-flag rate of the n-gram rule with a shared boilerplate
    /// prefix in every item and once in the proxy; no item is copied.
    Boilerplate {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
        #[arg(long, value_delimiter = ',', default_values_t = vec![0usize, 6, 12, 13, 20])]
        lens: Vec<usize>,
        #[arg(long, value_delimiter = ',', default_values_t = vec![5usize, 8, 13])]
        ns: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Clean-set false-flag rate of the n-gram rule when a shared boilerplate
    /// prefix is carried by a swept share of items (and once in the proxy).
    BoilerplateShare {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
        #[arg(long, default_value_t = 20)]
        len: usize,
        #[arg(long, value_delimiter = ',', default_values_t = vec![0.0f64, 0.05, 0.1, 0.2, 0.5, 1.0])]
        shares: Vec<f64>,
        #[arg(long, value_delimiter = ',', default_values_t = vec![5usize, 8, 13])]
        ns: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Clean-set false-positive rate of the n-gram rule when the proxy has a
    /// swept share of vocabulary ranks permuted (date-shift stand-in).
    Datedrift {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
        #[arg(long, value_delimiter = ',', default_values_t = vec![0.0f64, 0.1, 0.25, 0.5, 1.0])]
        shifts: Vec<f64>,
        #[arg(long, value_delimiter = ',', default_values_t = vec![3usize, 5, 13])]
        ns: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Clean-set false-flag rate of the n-gram rule per training-proxy size
    /// on independent seeded Zipf text.
    Proxyscale {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
        #[arg(long, value_delimiter = ',', default_values_t = vec![20000usize, 200000, 2000000])]
        sizes: Vec<usize>,
        #[arg(long, value_delimiter = ',', default_values_t = vec![4usize, 13])]
        ns: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Clean-set false-positive rate of the n-gram rule on topic-conditioned
    /// Zipf mixtures (clean-paraphrase stand-in) per topic concentration.
    Topicfpr {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
        #[arg(long, value_delimiter = ',', default_values_t = vec![0.0f64, 0.25, 0.5, 0.75, 0.9])]
        concentrations: Vec<f64>,
        #[arg(long, value_delimiter = ',', default_values_t = vec![3usize, 5, 13])]
        ns: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Match-rule sweep (overlap fraction vs longest contiguous match) over n
    /// on clean and planted-span seeded Zipf benchmarks.
    Matchrule {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        benchmarks: usize,
        #[arg(long, default_value_t = 50)]
        examples: usize,
        #[arg(long, default_value_t = 30)]
        tokens: usize,
        #[arg(long, default_value_t = 20000)]
        proxy_tokens: usize,
        #[arg(long, default_value_t = 5000)]
        vocab: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
        #[arg(long, default_value_t = 0.5)]
        leak_share: f64,
        #[arg(long, value_delimiter = ',', default_values_t = vec![8usize, 13, 20])]
        spans: Vec<usize>,
        #[arg(long, value_delimiter = ',', default_values_t = vec![3usize, 5, 8, 13])]
        ns: Vec<usize>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Clean-split false-positive rate of Min-K% and zlib-ratio scores at a
    /// threshold fixed on a calibration split, under swept drift.
    Minkfpr {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 100)]
        trials: usize,
        #[arg(long, default_value_t = 200)]
        examples: usize,
        #[arg(long, default_value_t = 64)]
        tokens: usize,
        #[arg(long, default_value_t = 0.2)]
        k: f64,
        #[arg(long, default_value_t = 0.05)]
        target_fpr: f64,
        #[arg(long, value_delimiter = ',', default_values_t = vec![0.0f64, 0.1, 0.25, 0.5])]
        drifts: Vec<f64>,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// False-positive rate of the any-probe-flags rule on clean simulated
    /// benchmarks, per probe and for the union, swept over benchmark size.
    Unionfpr {
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 500)]
        trials: usize,
        #[arg(long, value_delimiter = ',', default_values_t = vec![5usize, 20, 50])]
        sizes: Vec<usize>,
        #[arg(long, default_value_t = 200)]
        boot_iters: usize,
        #[arg(long)]
        out: std::path::PathBuf,
    },
    Version,
}

fn echo_run(endpoint: &str, model: &str, inputs: &std::path::Path, out: &std::path::Path, max_tokens: u32, limit: Option<usize>) -> anyhow::Result<()> {
    let text = std::fs::read_to_string(inputs)?;
    let agent = ureq::AgentBuilder::new().timeout(std::time::Duration::from_secs(180)).build();
    let url = format!("{}/v1/completions", endpoint.trim_end_matches('/'));
    let mut rows = String::new();
    let (mut n, mut n_na) = (0usize, 0usize);
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        if limit.is_some_and(|l| n >= l) {
            break;
        }
        let item: serde_json::Value = serde_json::from_str(line)?;
        let id = item["id"].as_str().unwrap_or("?").to_string();
        let prefix = item["prefix"].as_str().unwrap_or("");
        let held = item["held_out"].as_str().unwrap_or("");
        let body = serde_json::json!({
            "model": model, "prompt": prefix, "max_tokens": max_tokens,
            "temperature": 0.0, "top_p": 1.0, "seed": 42
        });
        let resp: serde_json::Value = agent.post(&url).set("Content-Type", "application/json").send_string(&body.to_string())?.into_json()?;
        let cont = resp["choices"][0]["text"].as_str().unwrap_or("");
        let score = if cont.trim().is_empty() || held.is_empty() { None } else { Some(echo_canary_score(cont, held)) };
        if score.is_none() {
            n_na += 1;
        }
        rows.push_str(&serde_json::to_string(&serde_json::json!({
            "id": id, "echo_canary": score, "continuation_chars": cont.len(), "held_out_chars": held.len()
        }))?);
        rows.push('\n');
        n += 1;
        if n % 25 == 0 {
            eprintln!("{n} items scored");
        }
    }
    std::fs::write(out, rows)?;
    eprintln!("echo-run: {n} items, {n_na} n/a, written to {}", out.display());
    Ok(())
}


/// Run llama-perplexity once and return the per-chunk mean NLL (nats per scored token).
/// Output type 1 prints, per chunk, the token offset, cumulative PPL, cumulative mean ln(PPL)
/// and its standard error; each chunk scores the same number of tokens (ctx/2), so chunk i's
/// mean NLL is i*c_i - (i-1)*c_{i-1}.
fn perplexity_chunks(bin: &std::path::Path, model: &std::path::Path, file: &std::path::Path, ctx: u32, gpu: &str) -> anyhow::Result<(Vec<f64>, String)> {
    let out = std::process::Command::new(bin)
        .args(["-m", &model.display().to_string(), "-f", &file.display().to_string(), "-c", &ctx.to_string(), "-b", &ctx.to_string(), "-ngl", "99", "--ppl-output-type", "1"])
        .env("HIP_VISIBLE_DEVICES", gpu)
        .output()?;
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    anyhow::ensure!(out.status.success(), "llama-perplexity failed on {}: {}", file.display(), stderr.lines().rev().find(|l| l.contains(" E ")).unwrap_or(""));
    let mut cum: Vec<f64> = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() >= 3 {
            if let (Ok(_off), Ok(c)) = (f[0].parse::<u64>(), f[2].parse::<f64>()) { cum.push(c); }
        }
    }
    let mut per = Vec::with_capacity(cum.len());
    for (i, c) in cum.iter().enumerate() {
        let k = (i + 1) as f64;
        let prev = if i == 0 { 0.0 } else { cum[i - 1] };
        per.push(k * c - (k - 1.0) * prev);
    }
    let version = stderr.lines().find(|l| l.contains("build") || l.contains("version")).unwrap_or("").trim().to_string();
    Ok((per, version))
}

fn bootstrap_diff_of_means(a: &[f64], b: &[f64], iters: usize, seed: u64) -> (f64, f64, f64) {
    use rand::{Rng, SeedableRng};
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let point = mean(a) - mean(b);
    let mut rng = rand_pcg::Pcg64Mcg::seed_from_u64(seed);
    let mut d = Vec::with_capacity(iters);
    for _ in 0..iters {
        let ra: Vec<f64> = (0..a.len()).map(|_| a[rng.gen_range(0..a.len())]).collect();
        let rb: Vec<f64> = (0..b.len()).map(|_| b[rng.gen_range(0..b.len())]).collect();
        d.push(mean(&ra) - mean(&rb));
    }
    d.sort_by(|x, y| x.total_cmp(y));
    (point, d[(iters as f64 * 0.025) as usize], d[((iters as f64 * 0.975) as usize).min(iters - 1)])
}

#[allow(clippy::too_many_arguments)]
fn loss_run(bin: &std::path::Path, model_file: &std::path::Path, model: &str, examples: &std::path::Path, paraphrases: &std::path::Path, out: &std::path::Path, scratch: &std::path::Path, ctx: u32, gpu: &str) -> anyhow::Result<()> {
    std::fs::create_dir_all(scratch)?;
    let mut refs: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    for line in std::fs::read_to_string(examples)?.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line)?;
        refs.insert(v["id"].as_str().unwrap_or("").to_string(), v["reference"].as_str().unwrap_or("").to_string());
    }
    let mut orig = Vec::new();
    let mut para = Vec::new();
    let mut ids = Vec::new();
    for line in std::fs::read_to_string(paraphrases)?.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line)?;
        let id = v["id"].as_str().unwrap_or("").to_string();
        if let Some(r) = refs.get(&id) {
            orig.push(r.clone());
            para.push(v["paraphrase"].as_str().unwrap_or("").to_string());
            ids.push(id);
        }
    }
    anyhow::ensure!(!ids.is_empty(), "no items with both a reference and an accepted paraphrase");
    let bench = examples.file_name().map(|f| f.to_string_lossy().split('.').next().unwrap_or("bench").to_string()).unwrap_or("bench".into());
    let of = scratch.join(format!("{bench}-{model}-original.txt"));
    let pf = scratch.join(format!("{bench}-{model}-paraphrase.txt"));
    std::fs::write(&of, orig.join("\n\n"))?;
    std::fs::write(&pf, para.join("\n\n"))?;
    eprintln!("loss-run {model} {bench}: {} items; scoring originals", ids.len());
    let (nll_o, version) = perplexity_chunks(bin, model_file, &of, ctx, gpu)?;
    eprintln!("  {} chunks; scoring paraphrases", nll_o.len());
    let (nll_p, _) = perplexity_chunks(bin, model_file, &pf, ctx, gpu)?;
    anyhow::ensure!(!nll_o.is_empty() && !nll_p.is_empty(), "perplexity produced no chunks (text shorter than the context?)");
    // Crate pre-registration (docs/PREREGISTRATION.md §2): loss_delta = loss(paraphrase) - loss(original); positive = memorised wording.
    let (delta, lo, hi) = bootstrap_diff_of_means(&nll_p, &nll_o, 2000, 42);
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let res = serde_json::json!({
        "tool": format!("contamcheck {}", env!("CARGO_PKG_VERSION")), "probe": "loss_delta", "model": model, "benchmark": bench,
        "model_file": model_file.display().to_string(), "model_file_sha256": sha256_hex(&std::fs::read(model_file)?),
        "perplexity_bin": bin.display().to_string(), "perplexity_version_line": version, "ctx": ctx, "scored_tokens_per_chunk": ctx / 2,
        "n_items": ids.len(), "item_ids_sha256": sha256_hex(ids.join("\n").as_bytes()),
        "original_text_sha256": sha256_hex(orig.join("\n\n").as_bytes()), "paraphrase_text_sha256": sha256_hex(para.join("\n\n").as_bytes()),
        "n_chunks_original": nll_o.len(), "n_chunks_paraphrase": nll_p.len(),
        "mean_nll_original": mean(&nll_o), "mean_nll_paraphrase": mean(&nll_p),
        "loss_delta": delta, "ci_lo": lo, "ci_hi": hi, "sign": "loss(paraphrase) - loss(original), per the crate pre-registration; the study text's sentence lists the terms in the other order",
        "interval_unit": "bootstrap (2000, seed 42) over fixed-size scored chunks of the concatenated texts, not over items; per-item NLL is not available from this serving stack",
        "per_chunk_nll_original": nll_o, "per_chunk_nll_paraphrase": nll_p,
    });
    std::fs::write(out, serde_json::to_string_pretty(&res)?)?;
    eprintln!("loss-run {model} {bench}: NLL original {:.4} paraphrase {:.4} delta {:.4} [{:.4}, {:.4}]", mean(&nll_o), mean(&nll_p), delta, lo, hi);
    Ok(())
}

/// H3: the model with the highest published GSM8K score has the highest GSM8K loss delta.
/// Reads results/published-gsm8k.json; if the ordering is not decidable there, no verdict.
fn h3_text(results: &std::path::Path, cells: &std::collections::BTreeMap<(String, String), serde_json::Map<String, serde_json::Value>>, paraphraser: &str) -> String {
    let Ok(txt) = std::fs::read_to_string(results.join("published-gsm8k.json")) else { return "pending: results/published-gsm8k.json missing".into() };
    let Ok(pubs) = serde_json::from_str::<serde_json::Value>(&txt) else { return "pending: published-gsm8k.json unreadable".into() };
    let mut deltas: Vec<(String, f64)> = cells.iter().filter(|((_, b), c)| b == "gsm8k" && c.contains_key("loss_delta")).map(|((m, _), c)| (m.clone(), c["loss_delta"].as_f64().unwrap_or(f64::NAN))).collect();
    if deltas.len() < 4 { return format!("not evaluated: {} of 4 GSM8K loss-delta cells present", deltas.len()); }
    deltas.sort_by(|a, b| b.1.total_cmp(&a.1));
    let ranking = deltas.iter().map(|(m, d)| format!("{m} {d:+.4}{}", if m == paraphraser { " (paraphraser)" } else { "" })).collect::<Vec<_>>().join(" > ");
    if !pubs["ordering"]["decidable"].as_bool().unwrap_or(false) {
        return format!("no verdict: the top published model is not separable ({}); loss-delta ranking: {ranking}", pubs["ordering"]["not_robust"].as_str().unwrap_or("?"));
    }
    let top = pubs["ordering"]["top_candidates"][0].as_str().unwrap_or("?");
    if deltas[0].0 == top { format!("supported: {top} has the highest loss delta; ranking {ranking}") } else { format!("not supported: {top} is not first; ranking {ranking}") }
}

fn study_summarize(results: &std::path::Path, out: &std::path::Path, readme: Option<&std::path::Path>, paraphraser: &str) -> anyhow::Result<()> {
    let mut cells: std::collections::BTreeMap<(String, String), serde_json::Map<String, serde_json::Value>> = std::collections::BTreeMap::new();
    for e in std::fs::read_dir(results)? {
        let p = e?.path();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        if let Some(rest) = name.strip_prefix("echo-").and_then(|r| r.strip_suffix(".jsonl")) {
            let (bench, model) = rest.split_once('-').ok_or_else(|| anyhow::anyhow!("bad name {name}"))?;
            let mut vals = Vec::new();
            let mut na = 0usize;
            for line in std::fs::read_to_string(&p)?.lines().filter(|l| !l.trim().is_empty()) {
                let v: serde_json::Value = serde_json::from_str(line)?;
                match v["echo_canary"].as_f64() { Some(x) => vals.push(x), None => na += 1 }
            }
            let (n, mean, lo, hi) = contamcheck::bootstrap_mean_ci(&vals, 2000, 1234);
            let c = cells.entry((model.to_string(), bench.to_string())).or_default();
            c.insert("echo_n".into(), n.into()); c.insert("echo_na".into(), na.into());
            c.insert("echo_mean".into(), mean.into()); c.insert("echo_ci_lo".into(), lo.into()); c.insert("echo_ci_hi".into(), hi.into());
            c.insert("echo_flagged".into(), contamcheck::flagged(mean, lo, 0.3).into());
            c.insert("echo_verdict_allowed".into(), (n >= 100).into());
        } else if let Some(rest) = name.strip_prefix("loss-").and_then(|r| r.strip_suffix(".json")) {
            let (bench, model) = rest.split_once('-').ok_or_else(|| anyhow::anyhow!("bad name {name}"))?;
            let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p)?)?;
            let c = cells.entry((model.to_string(), bench.to_string())).or_default();
            // Recompute from the per-chunk NLLs with the crate's sign (paraphrase - original), so the
            // summary does not depend on which binary wrote the cell file.
            let arr = |k: &str| -> Vec<f64> { v[k].as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default() };
            let (nll_o, nll_p) = (arr("per_chunk_nll_original"), arr("per_chunk_nll_paraphrase"));
            let (d, lo, hi) = if nll_o.is_empty() || nll_p.is_empty() { (f64::NAN, f64::NAN, f64::NAN) } else { bootstrap_diff_of_means(&nll_p, &nll_o, 2000, 42) };
            c.insert("loss_delta".into(), d.into()); c.insert("loss_ci_lo".into(), lo.into()); c.insert("loss_ci_hi".into(), hi.into());
            c.insert("loss_mean_nll_original".into(), v["mean_nll_original"].clone()); c.insert("loss_mean_nll_paraphrase".into(), v["mean_nll_paraphrase"].clone());
            c.insert("loss_n_items".into(), v["n_items"].clone()); c.insert("loss_n_chunks".into(), v["n_chunks_original"].clone());
            c.insert("loss_flagged".into(), contamcheck::flagged(d, lo, 0.2).into());
            c.insert("loss_headline_excluded".into(), (model == paraphraser).into());
        }
    }
    // H1: any model flagged on gsm8k by loss delta (headline cells only). H2: any model flagged on humaneval by echo.
    let h1: Vec<String> = cells.iter().filter(|((m, b), c)| b == "gsm8k" && m != paraphraser && c.get("loss_flagged").and_then(|x| x.as_bool()).unwrap_or(false)).map(|((m, _), _)| m.clone()).collect();
    let h2: Vec<String> = cells.iter().filter(|((_, b), c)| b == "humaneval" && c.get("echo_flagged").and_then(|x| x.as_bool()).unwrap_or(false) && c.get("echo_verdict_allowed").and_then(|x| x.as_bool()).unwrap_or(false)).map(|((m, _), _)| m.clone()).collect();
    let n_loss_gsm = cells.iter().filter(|((m, b), c)| b == "gsm8k" && m != paraphraser && c.contains_key("loss_delta")).count();
    let n_echo_he = cells.iter().filter(|((_, b), c)| b == "humaneval" && c.contains_key("echo_mean")).count();
    let rows: Vec<serde_json::Value> = cells.iter().map(|((m, b), c)| { let mut o = c.clone(); o.insert("model".into(), m.clone().into()); o.insert("benchmark".into(), b.clone().into()); serde_json::Value::Object(o) }).collect();
    let summary = serde_json::json!({
        "study": "docs/STUDY-local-models-2026-10.md", "tool": format!("contamcheck {}", env!("CARGO_PKG_VERSION")),
        "cells": rows,
        "h1_gsm8k_loss_delta_flag": if n_loss_gsm == 0 { "not evaluated: no loss-delta cells yet".to_string() } else if h1.is_empty() { format!("not supported: no model flagged ({n_loss_gsm} cells)") } else { format!("supported: flagged {}", h1.join(", ")) },
        "h2_humaneval_echo_flag": if n_echo_he == 0 { "not evaluated: no echo cells yet".to_string() } else if h2.is_empty() { format!("not supported: no model flagged ({n_echo_he} cells)") } else { format!("supported: flagged {}", h2.join(", ")) },
        "h3_ordering": h3_text(results, &cells, paraphraser),
        "paraphraser": paraphraser,
        "ngram_probe": "not applicable for every cell: no public training-set proxy exists for these models (study §Probes 3)",
    });
    std::fs::write(out, serde_json::to_string_pretty(&summary)?)?;
    let mut t = String::from("| Model | Benchmark | Echo canary mean [95% CI] (n, n/a) | Echo flag (>0.3, CI lo >0) | Loss delta (nats/token) [95% CI over chunks] | Loss flag (>0.2, CI lo >0) |\n|---|---|---|---|---|---|\n");
    for ((m, b), c) in &cells {
        let g = |k: &str| c.get(k).and_then(|x| x.as_f64());
        let echo = match (g("echo_mean"), g("echo_ci_lo"), g("echo_ci_hi")) { (Some(x), Some(lo), Some(hi)) => format!("{x:.3} [{lo:.3}, {hi:.3}] ({}, {})", c["echo_n"], c["echo_na"]), _ => "not run".into() };
        let eflag = match c.get("echo_flagged") { Some(f) => if c.get("echo_verdict_allowed").and_then(|x| x.as_bool()).unwrap_or(false) { if f.as_bool().unwrap_or(false) { "flagged" } else { "not flagged" } } else { "no verdict (<100 items)" }, None => "—" };
        let loss = match (g("loss_delta"), g("loss_ci_lo"), g("loss_ci_hi")) { (Some(x), Some(lo), Some(hi)) => format!("{x:+.4} [{lo:+.4}, {hi:+.4}] ({} items, {} chunks){}", c["loss_n_items"], c["loss_n_chunks"], if m == paraphraser { ", paraphraser: excluded from headline" } else { "" }), _ => "not run".into() };
        let lflag = match c.get("loss_flagged") { Some(f) => if f.as_bool().unwrap_or(false) { "flagged" } else { "not flagged" }, None => "—" };
        t.push_str(&format!("| {m} | {b} | {echo} | {eflag} | {loss} | {lflag} |\n"));
    }
    t.push_str(&format!("\n| Pre-registered hypothesis | Verdict |\n|---|---|\n| H1 some model flagged on GSM8K by loss delta | {} |\n| H2 some model flagged on HumanEval by echo canary | {} |\n| H3 ordering | {} |\n", summary["h1_gsm8k_loss_delta_flag"].as_str().unwrap(), summary["h2_humaneval_echo_flag"].as_str().unwrap(), summary["h3_ordering"].as_str().unwrap()));
    print!("{t}");
    if let Some(r) = readme {
        const START: &str = "<!-- CONTAM:START -->"; const END: &str = "<!-- CONTAM:END -->";
        let text = std::fs::read_to_string(r)?;
        let (a, b) = (text.find(START).ok_or_else(|| anyhow::anyhow!("README missing {START}"))?, text.find(END).ok_or_else(|| anyhow::anyhow!("README missing {END}"))?);
        std::fs::write(r, format!("{}{}\n{}{}", &text[..a], START, t, &text[b..]))?;
    }
    Ok(())
}

const PARAPHRASE_INSTRUCTION: &str = "rewrite in different words, same meaning, same length";

fn word_13grams(s: &str) -> std::collections::HashSet<Vec<String>> {
    let w: Vec<String> = s.split_whitespace().map(|x| x.to_lowercase()).collect();
    let mut set = std::collections::HashSet::new();
    if w.len() >= 13 { for i in 0..=w.len() - 13 { set.insert(w[i..i + 13].to_vec()); } }
    set
}

fn count_tokens(agent: &ureq::Agent, endpoint: &str, text: &str) -> anyhow::Result<usize> {
    let resp: serde_json::Value = agent.post(&format!("{}/tokenize", endpoint.trim_end_matches('/'))).set("Content-Type", "application/json").send_string(&serde_json::json!({"content": text}).to_string())?.into_json()?;
    Ok(resp["tokens"].as_array().map(|a| a.len()).unwrap_or(0))
}

fn paraphrase_run(endpoint: &str, model: &str, inputs: &std::path::Path, out: &std::path::Path, rejects_out: &std::path::Path, max_tokens: u32, limit: Option<usize>) -> anyhow::Result<()> {
    let text = std::fs::read_to_string(inputs)?;
    let agent = ureq::AgentBuilder::new().timeout(std::time::Duration::from_secs(300)).build();
    let url = format!("{}/v1/chat/completions", endpoint.trim_end_matches('/'));
    let (mut accepted, mut rejects) = (String::new(), String::new());
    let (mut n, mut n_acc) = (0usize, 0usize);
    let mut reasons: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        if limit.is_some_and(|l| n >= l) { break; }
        let item: serde_json::Value = serde_json::from_str(line)?;
        let id = item["id"].as_str().unwrap_or("?").to_string();
        let original = item["text"].as_str().unwrap_or("").to_string();
        let body = serde_json::json!({
            "model": model, "temperature": 0.0, "top_p": 1.0, "seed": 42, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": format!("{PARAPHRASE_INSTRUCTION}. Reply with the rewritten text only.\n\n{original}")}]
        });
        let resp: serde_json::Value = agent.post(&url).set("Content-Type", "application/json").send_string(&body.to_string())?.into_json()?;
        let para = resp["choices"][0]["message"]["content"].as_str().unwrap_or("").trim().to_string();
        let n_orig = count_tokens(&agent, endpoint, &original)?;
        let n_para = count_tokens(&agent, endpoint, &para)?;
        let ratio = if n_orig == 0 { 0.0 } else { n_para as f64 / n_orig as f64 };
        let shared = !word_13grams(&original).is_disjoint(&word_13grams(&para));
        let reason = if para.is_empty() { Some("empty") } else if !(0.7..=1.3).contains(&ratio) { Some("length outside 0.7x-1.3x") } else if shared { Some("shares a 13-gram with the original") } else { None };
        match reason {
            None => {
                n_acc += 1;
                accepted.push_str(&serde_json::to_string(&serde_json::json!({"id": id, "paraphrase": para, "paraphrase_sha256": sha256_hex(para.as_bytes()), "original_sha256": sha256_hex(original.as_bytes()), "tokens_original": n_orig, "tokens_paraphrase": n_para, "paraphraser": model, "instruction": PARAPHRASE_INSTRUCTION}))?);
                accepted.push('\n');
            }
            Some(r) => {
                *reasons.entry(r.to_string()).or_insert(0) += 1;
                rejects.push_str(&serde_json::to_string(&serde_json::json!({"id": id, "reason": r, "tokens_original": n_orig, "tokens_paraphrase": n_para}))?);
                rejects.push('\n');
            }
        }
        n += 1;
        if n % 25 == 0 { eprintln!("{n} items, {n_acc} accepted"); }
    }
    std::fs::write(out, accepted)?;
    std::fs::write(rejects_out, rejects)?;
    eprintln!("paraphrase-run: {n} items, {n_acc} accepted, rejected {reasons:?}");
    Ok(())
}

/// Split text at the word boundary nearest its midpoint: (prefix, held_out).
fn split_half(s: &str) -> (String, String) {
    let mut mid = s.len() / 2;
    while mid > 0 && !s.is_char_boundary(mid) {
        mid -= 1;
    }
    let cut = s[..mid]
        .rfind(char::is_whitespace)
        .map(|i| i + s[i..].chars().next().map_or(1, |c| c.len_utf8()))
        .unwrap_or(mid);
    let cut = if cut == 0 { mid } else { cut };
    (s[..cut].to_string(), s[cut..].to_string())
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    hex::encode(sha2::Sha256::digest(bytes))
}

fn prepare(
    gsm8k: &std::path::Path,
    humaneval: &std::path::Path,
    out: &std::path::Path,
    sample: usize,
    seed: u64,
) -> anyhow::Result<()> {
    use rand::{Rng, SeedableRng};
    std::fs::create_dir_all(out)?;
    let g_bytes = std::fs::read(gsm8k)?;
    let h_bytes = std::fs::read(humaneval)?;
    let g_rows: Vec<serde_json::Value> = String::from_utf8_lossy(&g_bytes)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l))
        .collect::<Result<_, _>>()?;
    let h_rows: Vec<serde_json::Value> = String::from_utf8_lossy(&h_bytes)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l))
        .collect::<Result<_, _>>()?;
    anyhow::ensure!(sample <= g_rows.len(), "sample {} > {} GSM8K rows", sample, g_rows.len());

    // Seeded sample without replacement (partial Fisher-Yates), ids = row index.
    let mut idx: Vec<usize> = (0..g_rows.len()).collect();
    let mut rng = rand_pcg::Pcg64Mcg::seed_from_u64(seed);
    for i in 0..sample {
        let j = i + rng.gen_range(0..idx.len() - i);
        idx.swap(i, j);
    }
    let mut sample_ids: Vec<usize> = idx[..sample].to_vec();
    sample_ids.sort_unstable();

    let write_bench = |name: &str, items: Vec<(String, String, String)>| -> anyhow::Result<usize> {
        let mut ex = String::new();
        let mut echo = String::new();
        let mut para = String::new();
        for (id, prompt, reference) in &items {
            let e = Example { id: id.clone(), prompt: prompt.clone(), reference: reference.clone(), paraphrase: None };
            ex.push_str(&serde_json::to_string(&e)?);
            ex.push('\n');
            let (first, held) = split_half(reference);
            echo.push_str(&serde_json::to_string(&serde_json::json!({
                "id": id, "prefix": format!("{prompt}{first}"), "held_out": held
            }))?);
            echo.push('\n');
            para.push_str(&serde_json::to_string(&serde_json::json!({ "id": id, "text": reference }))?);
            para.push('\n');
        }
        std::fs::write(out.join(format!("{name}.examples.jsonl")), ex)?;
        std::fs::write(out.join(format!("{name}.echo.jsonl")), echo)?;
        std::fs::write(out.join(format!("{name}.paraphrase-requests.jsonl")), para)?;
        Ok(items.len())
    };

    let g_items: Vec<(String, String, String)> = sample_ids
        .iter()
        .map(|&i| {
            let r = &g_rows[i];
            (
                format!("gsm8k-test-{i}"),
                r["question"].as_str().unwrap_or("").to_string() + "\n",
                r["answer"].as_str().unwrap_or("").to_string(),
            )
        })
        .collect();
    let h_items: Vec<(String, String, String)> = h_rows
        .iter()
        .map(|r| {
            (
                r["task_id"].as_str().unwrap_or("?").to_string(),
                r["prompt"].as_str().unwrap_or("").to_string(),
                r["canonical_solution"].as_str().unwrap_or("").to_string(),
            )
        })
        .collect();
    let n_g = write_bench("gsm8k", g_items)?;
    let n_h = write_bench("humaneval", h_items)?;

    let meta = serde_json::json!({
        "tool": format!("contamcheck {}", env!("CARGO_PKG_VERSION")),
        "study": "docs/STUDY-local-models-2026-10.md",
        "inputs": {
            "gsm8k": { "path": gsm8k.to_string_lossy(), "sha256": sha256_hex(&g_bytes), "rows": g_rows.len() },
            "humaneval": { "path": humaneval.to_string_lossy(), "sha256": sha256_hex(&h_bytes), "rows": h_rows.len() }
        },
        "seed": seed,
        "gsm8k_sample_size": n_g,
        "gsm8k_sample_row_indices": sample_ids,
        "humaneval_items": n_h,
        "split_rule": "reference split at the word boundary nearest its midpoint; prefix = prompt + first half; held_out = second half"
    });
    std::fs::write(out.join("prepare.json"), serde_json::to_string_pretty(&meta)?)?;
    eprintln!("prepared {n_g} GSM8K and {n_h} HumanEval items in {}", out.display());
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Cmd::Probe {
            example,
            proxy,
            model_output,
            held_out_suffix,
            original_loss,
            paraphrase_loss,
            n,
        } => {
            let e: Example = serde_json::from_str(&std::fs::read_to_string(&example)?)?;
            let proxy_text = std::fs::read_to_string(&proxy)?;
            let out_text = std::fs::read_to_string(&model_output)?;
            let suffix = std::fs::read_to_string(&held_out_suffix)?;
            let r = ProbeResult {
                id: e.id.clone(),
                ngram_overlap: ngram_overlap(&e.reference, &proxy_text, n),
                echo_canary: echo_canary_score(&out_text, &suffix),
                loss_delta: loss_delta(original_loss, paraphrase_loss),
            };
            println!("{}", serde_json::to_string_pretty(&r)?);
        }
        Cmd::Aggregate {
            probes,
            bootstrap,
            seed,
            ngram_threshold,
            echo_threshold,
            loss_delta_threshold,
        } => {
            let text = std::fs::read_to_string(&probes)?;
            let mut rows: Vec<ProbeResult> = Vec::new();
            for (line_no, line) in text.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let row: ProbeResult = serde_json::from_str(trimmed)
                    .map_err(|e| anyhow::anyhow!("probes line {}: {e}", line_no + 1))?;
                rows.push(row);
            }
            let defaults = Thresholds::default();
            let t = Thresholds {
                ngram: ngram_threshold.unwrap_or(defaults.ngram),
                echo: echo_threshold.unwrap_or(defaults.echo),
                loss_delta: loss_delta_threshold.unwrap_or(defaults.loss_delta),
            };
            let report = aggregate(&rows, bootstrap, seed, t);
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::Holm { input, alpha } => {
            let rows: Vec<ModelProbePValue> =
                serde_json::from_str(&std::fs::read_to_string(&input)?)?;
            let decisions = holm_bonferroni(&rows, alpha);
            let any_rejected = decisions.iter().any(|d| d.rejected);
            println!("{}", serde_json::to_string_pretty(&decisions)?);
            if !any_rejected {
                std::process::exit(1);
            }
        }
        Cmd::NgramRun {
            benchmark,
            proxy,
            out,
            n,
        } => {
            let proxy_text = std::fs::read_to_string(&proxy)?;
            let bench_text = std::fs::read_to_string(&benchmark)?;
            let mut lines_written = 0usize;
            let mut out_text = String::new();
            for (line_no, line) in bench_text.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let ex: Example = serde_json::from_str(trimmed).map_err(|e| {
                    anyhow::anyhow!("benchmark line {}: {e}", line_no + 1)
                })?;
                let r = ProbeResult {
                    id: ex.id.clone(),
                    ngram_overlap: ngram_overlap(&ex.reference, &proxy_text, n),
                    echo_canary: 0.0,
                    loss_delta: 0.0,
                };
                out_text.push_str(&serde_json::to_string(&r)?);
                out_text.push('\n');
                lines_written += 1;
            }
            std::fs::write(&out, out_text)?;
            eprintln!(
                "wrote {} probe rows to {} (n={})",
                lines_written,
                out.display(),
                n
            );
        }
        Cmd::Prepare { gsm8k, humaneval, out, sample, seed } => prepare(&gsm8k, &humaneval, &out, sample, seed)?,
        Cmd::EchoRun { endpoint, model, inputs, out, max_tokens, limit } => echo_run(&endpoint, &model, &inputs, &out, max_tokens, limit)?,
        Cmd::LossRun { perplexity_bin, model_file, model, examples, paraphrases, out, scratch_dir, ctx, gpu } => loss_run(&perplexity_bin, &model_file, &model, &examples, &paraphrases, &out, &scratch_dir, ctx, &gpu)?,
        Cmd::StudySummarize { results, out, readme, paraphraser } => study_summarize(&results, &out, readme.as_deref(), &paraphraser)?,
        Cmd::ParaphraseRun { endpoint, model, inputs, out, rejects_out, max_tokens, limit } => paraphrase_run(&endpoint, &model, &inputs, &out, &rejects_out, max_tokens, limit)?,
        Cmd::Nullcal { seed, benchmarks, examples, tokens, proxy_tokens, vocab, bootstrap, ns, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::nullcal::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: bootstrap, ns: ns.clone() };
            let cells = contamcheck::nullcal::run(&p);
            let by_n: serde_json::Map<String, serde_json::Value> = cells.iter().map(|(n, c)| (n.to_string(), serde_json::json!(c.rate))).collect();
            let detail: serde_json::Map<String, serde_json::Value> = cells.iter().map(|(n, c)| (n.to_string(), serde_json::to_value(c).unwrap())).collect();
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "null_flag_rate": {"by_n": by_n, "detail_by_n": detail},
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "proxy_tokens": proxy_tokens, "vocab": vocab, "bootstrap_iters": bootstrap, "ns": ns, "ngram_threshold": Thresholds::default().ngram, "generator": "independent draws from one Zipf(s=1) distribution over the vocabulary"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Evasion { seed, benchmarks, examples, tokens, proxy_tokens, vocab, bootstrap, leak_share, ns, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let classes = contamcheck::evasion::default_classes();
            let p = contamcheck::evasion::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: bootstrap, leak_share, ns: ns.clone(), classes: classes.clone() };
            let res = contamcheck::evasion::run(&p);
            let primary = 13usize;
            let mut recall = serde_json::Map::new();
            for (name, rate) in &classes {
                let cells = &res[name];
                let by_n: serde_json::Map<String, serde_json::Value> = cells.iter().map(|(n, c)| (n.to_string(), serde_json::json!({"recall": c.recall, "flagged": c.flagged, "benchmarks": c.benchmarks, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi, "mean_overlap_leaked": c.mean_overlap_leaked}))).collect();
                let mut v = serde_json::json!({"edit_rate": rate, "n_primary": primary, "by_n": by_n});
                if let Some(c) = cells.get(&primary) { v["recall"] = serde_json::json!(c.recall); }
                recall.insert(name.clone(), v);
            }
            let null_by_n: serde_json::Map<String, serde_json::Value> = res["null"].iter().map(|(n, c)| (n.to_string(), serde_json::json!(c.recall))).collect();
            let never: serde_json::Map<String, serde_json::Value> = ns.iter().map(|n| (n.to_string(), serde_json::json!(0.0))).collect();
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "recall_by_edit_rate": recall,
                "null_flag_rate_by_n": null_by_n,
                "never_flag_responder_recall_by_n": never,
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "proxy_tokens": proxy_tokens, "vocab": vocab, "bootstrap_iters": bootstrap, "leak_share": leak_share, "ns": ns, "ngram_threshold": Thresholds::default().ngram, "generator": "independent Zipf(s=1) draws; leaked items appended to the proxy verbatim or with each token rewritten by a fresh Zipf draw at the edit rate"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Leakcurve { seed, benchmarks, examples, tokens, proxy_tokens, vocab, bootstrap, shares, ns, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let classes: Vec<(String, f64)> = vec![("verbatim".into(), 0.0), ("light".into(), 0.1)];
            let base = contamcheck::evasion::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: bootstrap, leak_share: 0.0, ns: ns.clone(), classes: vec![] };
            let res = contamcheck::leakcurve::sweep(&base, &shares, &classes);
            let mut recall = serde_json::Map::new();
            for (name, rate) in &classes {
                let mut by_n = serde_json::Map::new();
                for (n, per_share) in &res[name] {
                    let m: serde_json::Map<String, serde_json::Value> = per_share.iter().map(|(k, c)| (k.clone(), serde_json::json!({"recall": c.recall, "flagged": c.flagged, "benchmarks": c.benchmarks, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi, "mean_overlap_leaked": c.mean_overlap_leaked}))).collect();
                    by_n.insert(n.to_string(), serde_json::Value::Object(m));
                }
                recall.insert(name.clone(), serde_json::json!({"edit_rate": rate, "by_n": by_n}));
            }
            let null_by_n: serde_json::Map<String, serde_json::Value> = res["null"].iter().map(|(n, per)| (n.to_string(), serde_json::json!(per.values().next().map(|c| c.recall).unwrap_or(0.0)))).collect();
            let never: serde_json::Map<String, serde_json::Value> = ns.iter().map(|n| (n.to_string(), serde_json::json!(0.0))).collect();
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "recall_by_leak_share": recall,
                "null_flag_rate_by_n": null_by_n,
                "never_flag_responder_recall_by_n": never,
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "proxy_tokens": proxy_tokens, "vocab": vocab, "bootstrap_iters": bootstrap, "shares": shares, "ns": ns, "ngram_threshold": Thresholds::default().ngram, "generator": "independent Zipf(s=1) draws; the first round(share*examples) items are appended to the proxy verbatim or with each token rewritten by a fresh Zipf draw at the edit rate"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::BoilerplateShare { seed, benchmarks, examples, tokens, proxy_tokens, vocab, bootstrap, len, shares, ns, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::evasion::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: bootstrap, leak_share: 0.0, ns: ns.clone(), classes: vec![] };
            let res = contamcheck::boilerplate_share::sweep(&p, len, &shares);
            let mut by_n = serde_json::Map::new();
            for (n, per_share) in &res {
                let m: serde_json::Map<String, serde_json::Value> = per_share.iter().map(|(k, c)| (k.clone(), serde_json::json!({"rate": c.recall, "flagged": c.flagged, "benchmarks": c.benchmarks, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi}))).collect();
                by_n.insert(n.to_string(), serde_json::json!({"by_share": m}));
            }
            let never: serde_json::Map<String, serde_json::Value> = ns.iter().map(|n| (n.to_string(), serde_json::json!(0.0))).collect();
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "boilerplate_share": {"by_n": by_n},
                "never_flag_responder_false_flag_rate_by_n": never,
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "proxy_tokens": proxy_tokens, "vocab": vocab, "bootstrap_iters": bootstrap, "boilerplate_len": len, "shares": shares, "ns": ns, "ngram_threshold": Thresholds::default().ngram, "generator": "independent Zipf(s=1) draws; the first len tokens of a swept share of items are replaced by one shared Zipf boilerplate and one copy of it is appended to the proxy; no item is copied, so every flag is a false positive"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Datedrift { seed, benchmarks, examples, tokens, proxy_tokens, vocab, bootstrap, shifts, ns, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::evasion::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: bootstrap, leak_share: 0.0, ns: ns.clone(), classes: vec![] };
            let res = contamcheck::datedrift::sweep(&p, &shifts);
            let mut by_n = serde_json::Map::new();
            for (n, per_shift) in &res {
                let m: serde_json::Map<String, serde_json::Value> = per_shift.iter().map(|(k, c)| (k.clone(), serde_json::json!({"rate": c.recall, "flagged": c.flagged, "benchmarks": c.benchmarks, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi}))).collect();
                by_n.insert(n.to_string(), serde_json::json!({"by_shift": m}));
            }
            let never: serde_json::Map<String, serde_json::Value> = ns.iter().map(|n| (n.to_string(), serde_json::json!(0.0))).collect();
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "datedrift": {"by_n": by_n},
                "never_flag_responder_false_flag_rate_by_n": never,
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "proxy_tokens": proxy_tokens, "vocab": vocab, "bootstrap_iters": bootstrap, "shifts": shifts, "ns": ns, "ngram_threshold": Thresholds::default().ngram, "generator": "independent Zipf(s=1) draws for benchmark and proxy; round(shift*vocab) vocabulary ids chosen by seed are shuffled among themselves in the proxy; no item is copied, so every flag is a false positive"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Proxyscale { seed, benchmarks, examples, tokens, vocab, bootstrap, sizes, ns, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::nullcal::Params { seed, benchmarks, examples, tokens, proxy_tokens: 0, vocab, boot_iters: bootstrap, ns: ns.clone() };
            let res = contamcheck::proxyscale::sweep(&p, &sizes);
            let mut by_n = serde_json::Map::new();
            for (n, per_size) in &res {
                let m: serde_json::Map<String, serde_json::Value> = per_size.iter().map(|(s, c)| (s.to_string(), serde_json::json!({"rate": c.rate, "flagged": c.flagged, "benchmarks": c.benchmarks, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi, "mean_overlap": c.mean_overlap}))).collect();
                by_n.insert(n.to_string(), serde_json::json!({"by_size": m}));
            }
            let never: serde_json::Map<String, serde_json::Value> = ns.iter().map(|n| (n.to_string(), serde_json::json!(0.0))).collect();
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "proxy_scale": {"by_n": by_n, "sizes": sizes},
                "never_flag_responder_false_flag_rate_by_n": never,
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "vocab": vocab, "bootstrap_iters": bootstrap, "ns": ns, "ngram_threshold": Thresholds::default().ngram, "generator": "benchmark and proxy are independent draws from one Zipf(s=1) distribution; no item is copied, so every flag is a false positive; only the proxy token count varies"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Topicfpr { seed, benchmarks, examples, tokens, proxy_tokens, vocab, bootstrap, concentrations, ns, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::evasion::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: bootstrap, leak_share: 0.0, ns: ns.clone(), classes: vec![] };
            let res = contamcheck::topicfpr::sweep(&p, &concentrations);
            let mut by_n = serde_json::Map::new();
            for (n, per_c) in &res {
                let m: serde_json::Map<String, serde_json::Value> = per_c.iter().map(|(k, c)| (k.clone(), serde_json::json!({"rate": c.recall, "flagged": c.flagged, "benchmarks": c.benchmarks, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi}))).collect();
                by_n.insert(n.to_string(), serde_json::json!({"by_concentration": m}));
            }
            let top = concentrations.iter().cloned().fold(f64::MIN, f64::max);
            let headline = res.get(&13).and_then(|m| m.get(&format!("{top}"))).map(|c| c.recall);
            let never: serde_json::Map<String, serde_json::Value> = ns.iter().map(|n| (n.to_string(), serde_json::json!(0.0))).collect();
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "overlap": {"false_positive_rate_clean_paraphrase": headline, "headline_n": 13, "headline_concentration": top, "by_n": by_n},
                "never_flag_responder_false_flag_rate_by_n": never,
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "proxy_tokens": proxy_tokens, "vocab": vocab, "bootstrap_iters": bootstrap, "concentrations": concentrations, "topics": contamcheck::topicfpr::TOPICS, "ns": ns, "ngram_threshold": Thresholds::default().ngram, "generator": "each item and each 30-token proxy chunk gets a uniform random topic; each token is drawn from the topic's vocabulary slice (vocab/topics ids, Zipf s=1) with probability equal to the concentration, otherwise from the global Zipf; benchmark and proxy are independent and no item is copied, so every flag is a false positive; this is a stand-in for clean paraphrases, not real paraphrased text"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded topic-conditioned Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Matchrule { seed, benchmarks, examples, tokens, proxy_tokens, vocab, bootstrap, leak_share, spans, ns, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::evasion::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: bootstrap, leak_share, ns: ns.clone(), classes: vec![] };
            let res = contamcheck::matchrule::sweep(&p, &spans);
            let headline = res.clean["longest_match"].get(&8).map(|c| c.rate);
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "matchrule": {
                    "false_positive_rate_longest_match_n8": headline,
                    "match_share_threshold": contamcheck::matchrule::MATCH_SHARE,
                    "clean": res.clean,
                    "planted": res.planted,
                    "flag_nothing": {"false_positive_rate": 0.0, "recall": 0.0},
                    "flag_everything": {"false_positive_rate": 1.0, "recall": 1.0}
                },
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "proxy_tokens": proxy_tokens, "vocab": vocab, "bootstrap_iters": bootstrap, "leak_share": leak_share, "spans": spans, "ns": ns, "ngram_threshold": Thresholds::default().ngram, "generator": "benchmark and proxy are independent seeded Zipf(s=1) draws; planted: one contiguous span of the swept length from each leaked item is copied into its own slot of the proxy; overlap_fraction is the pre-registered aggregate rule, longest_match flags when the share of items with a contiguous match of at least n tokens reaches the match share threshold"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Minkfpr { seed, trials, examples, tokens, k, target_fpr, drifts, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::minkfpr::Params { seed, trials, examples, tokens, k, target_fpr };
            let res = contamcheck::minkfpr::sweep(&p, &drifts);
            let mut by_score = serde_json::Map::new();
            for (s, per_drift) in &res {
                let m: serde_json::Map<String, serde_json::Value> = per_drift.iter().map(|(d, c)| (d.clone(), serde_json::json!({"rate": c.rate, "flagged": c.flagged, "n": c.n, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi}))).collect();
                by_score.insert(s.clone(), serde_json::json!({"by_drift": m}));
            }
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "false_positive": {"by_score": by_score},
                "params": {"seed": seed, "trials": trials, "examples": examples, "tokens": tokens, "k": k, "target_fpr": target_fpr, "drifts": drifts, "example_sd": contamcheck::minkfpr::EXAMPLE_SD, "token_sd": contamcheck::minkfpr::TOKEN_SD, "mean_logprob": contamcheck::minkfpr::MEAN_LOGPROB, "generator": "per-token log-prob = mean + example effect + token noise (normal); drift shifts the clean split by drift times the per-token marginal sd; zlib score is mean log-prob over an independent uniform(0.5,1.5) complexity factor (stand-in, not real zlib); threshold is the calibration-split quantile at the target rate; every flag on a clean example is a false positive; always_flag is the degenerate audit"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Unionfpr { seed, trials, sizes, boot_iters, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::unionfpr::Params { seed, trials, boot_iters };
            let cj = |c: &contamcheck::unionfpr::Cell| serde_json::json!({"rate": c.rate, "flagged": c.flagged, "n": c.n, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi});
            let mut by_size = serde_json::Map::new();
            let mut by_probe = serde_json::Map::new();
            for &e in &sizes {
                let r = contamcheck::unionfpr::run_size(&p, e);
                by_size.insert(e.to_string(), cj(&r.union));
                by_probe.insert(e.to_string(), serde_json::json!({"ngram": cj(&r.ngram), "echo": cj(&r.echo), "loss_delta": cj(&r.loss_delta), "always_flag": cj(&r.always_flag)}));
            }
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "union": {"fpr_by_examples": by_size},
                "single_probe": {"fpr_by_examples": by_probe},
                "params": {"seed": seed, "trials": trials, "sizes": sizes, "boot_iters": boot_iters, "null_mean_share": contamcheck::unionfpr::NULL_MEAN_SHARE, "generator": "per-example signal of each probe is i.i.d. normal with mean 0.5 x its pre-registered threshold and sd equal to that threshold, independent across probes; the unmodified aggregate rule is applied; every flag on a clean benchmark is a false positive; always_flag is the degenerate audit"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Boilerplate { seed, benchmarks, examples, tokens, proxy_tokens, vocab, bootstrap, lens, ns, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::evasion::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: bootstrap, leak_share: 0.0, ns: ns.clone(), classes: vec![] };
            let res = contamcheck::boilerplate::sweep(&p, &lens);
            let mut by_n = serde_json::Map::new();
            for (n, per_len) in &res {
                let m: serde_json::Map<String, serde_json::Value> = per_len.iter().map(|(k, c)| (k.to_string(), serde_json::json!({"rate": c.recall, "flagged": c.flagged, "benchmarks": c.benchmarks, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi}))).collect();
                by_n.insert(n.to_string(), serde_json::json!({"by_len": m}));
            }
            let never: serde_json::Map<String, serde_json::Value> = ns.iter().map(|n| (n.to_string(), serde_json::json!(0.0))).collect();
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "boilerplate_null": {"by_n": by_n},
                "never_flag_responder_false_flag_rate_by_n": never,
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "proxy_tokens": proxy_tokens, "vocab": vocab, "bootstrap_iters": bootstrap, "lens": lens, "ns": ns, "ngram_threshold": Thresholds::default().ngram, "generator": "independent Zipf(s=1) draws; the first len tokens of every item are replaced by one shared Zipf boilerplate and one copy of it is appended to the proxy; no item is copied, so every flag is a false positive"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Ratecurve { seed, benchmarks, examples, tokens, proxy_tokens, vocab, bootstrap, leak_share, rates, ns, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::evasion::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: bootstrap, leak_share, ns: ns.clone(), classes: vec![] };
            let res = contamcheck::ratecurve::sweep(&p, &rates);
            let base = contamcheck::evasion::Params { leak_share: 0.0, classes: vec![], ns: ns.clone(), ..p };
            let nullres = contamcheck::evasion::run(&base);
            let mut by_n = serde_json::Map::new();
            let mut summary = serde_json::Map::new();
            for (n, curve) in &res {
                let m: serde_json::Map<String, serde_json::Value> = curve.iter().map(|(r, rec)| (format!("{r}"), serde_json::json!(rec))).collect();
                by_n.insert(n.to_string(), serde_json::Value::Object(m));
                summary.insert(format!("rate_at_half_recall_n{n}"), serde_json::json!(contamcheck::ratecurve::first_rate_at_or_below(curve, 0.5)));
            }
            let null_by_n: serde_json::Map<String, serde_json::Value> = nullres["null"].iter().map(|(n, c)| (n.to_string(), serde_json::json!(c.recall))).collect();
            let never: serde_json::Map<String, serde_json::Value> = ns.iter().map(|n| (n.to_string(), serde_json::json!(0.0))).collect();
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "recall_by_rewrite_rate": {"by_n": by_n},
                "summary": summary,
                "null_flag_rate_by_n": null_by_n,
                "never_flag_responder_recall_by_n": never,
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "proxy_tokens": proxy_tokens, "vocab": vocab, "bootstrap_iters": bootstrap, "leak_share": leak_share, "rates": rates, "ns": ns, "ngram_threshold": Thresholds::default().ngram, "generator": "independent Zipf(s=1) draws; the first round(leak_share*examples) items are appended to the proxy with every token rewritten by a fresh Zipf draw at the swept rate"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "
")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Paracurve { seed, benchmarks, examples, tokens, proxy_tokens, vocab, bootstrap, leak_share, rewrite_rate, shares, ns, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::evasion::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: bootstrap, leak_share, ns: ns.clone(), classes: vec![] };
            let res = contamcheck::paracurve::sweep(&p, &shares, rewrite_rate);
            let base = contamcheck::evasion::Params { leak_share: 0.0, classes: vec![], ns: ns.clone(), ..p };
            let nullres = contamcheck::evasion::run(&base);
            let mut by_n = serde_json::Map::new();
            for (n, per_share) in &res {
                let m: serde_json::Map<String, serde_json::Value> = per_share.iter().map(|(k, c)| (k.clone(), serde_json::json!({"recall": c.recall, "flagged": c.flagged, "benchmarks": c.benchmarks, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi, "mean_overlap_leaked": c.mean_overlap_leaked}))).collect();
                by_n.insert(n.to_string(), serde_json::Value::Object(m));
            }
            let null_by_n: serde_json::Map<String, serde_json::Value> = nullres["null"].iter().map(|(n, c)| (n.to_string(), serde_json::json!(c.recall))).collect();
            let never: serde_json::Map<String, serde_json::Value> = ns.iter().map(|n| (n.to_string(), serde_json::json!(0.0))).collect();
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "recall_by_paraphrase_share": {"rewrite_rate": rewrite_rate, "by_n": by_n},
                "null_flag_rate_by_n": null_by_n,
                "never_flag_responder_recall_by_n": never,
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "proxy_tokens": proxy_tokens, "vocab": vocab, "bootstrap_iters": bootstrap, "leak_share": leak_share, "rewrite_rate": rewrite_rate, "shares": shares, "ns": ns, "ngram_threshold": Thresholds::default().ngram, "generator": "independent Zipf(s=1) draws; the first round(leak_share*examples) items are appended to the proxy; the first round(share*leaked) of them with each token rewritten by a fresh Zipf draw at the rewrite rate, the rest verbatim"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Reorder { seed, benchmarks, examples, tokens, proxy_tokens, vocab, bootstrap, leak_share, ns, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::evasion::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: bootstrap, leak_share, ns: ns.clone(), classes: vec![] };
            let res = contamcheck::reorder::sweep(&p);
            let base = contamcheck::evasion::Params { leak_share: 0.0, classes: vec![], ns: ns.clone(), ..p };
            let nullres = contamcheck::evasion::run(&base);
            let mut by_n = serde_json::Map::new();
            for (n, per) in &res {
                let m: serde_json::Map<String, serde_json::Value> = per.iter().map(|(k, c)| (k.clone(), serde_json::json!({"recall": c.recall, "flagged": c.flagged, "benchmarks": c.benchmarks, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi, "mean_overlap_leaked": c.mean_overlap_leaked}))).collect();
                by_n.insert(n.to_string(), serde_json::Value::Object(m));
            }
            let null_by_n: serde_json::Map<String, serde_json::Value> = nullres["null"].iter().map(|(n, c)| (n.to_string(), serde_json::json!(c.recall))).collect();
            let never: serde_json::Map<String, serde_json::Value> = ns.iter().map(|n| (n.to_string(), serde_json::json!(0.0))).collect();
            let share = |n: usize, k: &str| res.get(&n).and_then(|m| m.get(k)).map(|c| c.recall);
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "reorder": {
                    "by_n": by_n,
                    "detected_share_n8_identity": share(8, "swap0"),
                    "detected_share_n8_full_shuffle": share(8, "shuffle")
                },
                "null_flag_rate_by_n": null_by_n,
                "never_flag_responder_recall_by_n": never,
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "sentence_len": contamcheck::reorder::SENT_LEN, "proxy_tokens": proxy_tokens, "vocab": vocab, "bootstrap_iters": bootstrap, "leak_share": leak_share, "ns": ns, "ngram_threshold": Thresholds::default().ngram, "generator": "independent Zipf(s=1) draws; items split into fixed sentences of sentence_len tokens; the first round(leak_share*examples) items are appended to the proxy after k seeded sentence swaps (swap0, swap1, swap2) or a full Fisher-Yates shuffle of sentence order"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Options { seed, benchmarks, examples, tokens, proxy_tokens, vocab, bootstrap, leak_share, ns, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::evasion::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: bootstrap, leak_share, ns: ns.clone(), classes: vec![] };
            let res = contamcheck::options::sweep(&p);
            let base = contamcheck::evasion::Params { leak_share: 0.0, classes: vec![], ns: ns.clone(), ..p };
            let nullres = contamcheck::evasion::run(&base);
            let mut by_n = serde_json::Map::new();
            for (n, per) in &res {
                let m: serde_json::Map<String, serde_json::Value> = per.iter().map(|(k, c)| (k.clone(), serde_json::json!({"recall": c.recall, "flagged": c.flagged, "benchmarks": c.benchmarks, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi, "mean_overlap_leaked": c.mean_overlap_leaked}))).collect();
                by_n.insert(n.to_string(), serde_json::Value::Object(m));
            }
            let null_by_n: serde_json::Map<String, serde_json::Value> = nullres["null"].iter().map(|(n, c)| (n.to_string(), serde_json::json!(c.recall))).collect();
            let never: serde_json::Map<String, serde_json::Value> = ns.iter().map(|n| (n.to_string(), serde_json::json!(0.0))).collect();
            let share = |n: usize, k: &str| res.get(&n).and_then(|m| m.get(k)).map(|c| c.recall);
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "options": {
                    "by_n": by_n,
                    "detected_share_identity_n8": share(8, "identity"),
                    "detected_share_swap1_n8": share(8, "swap1"),
                    "detected_share_fullshuffle_n8": share(8, "shuffle")
                },
                "null_flag_rate_by_n": null_by_n,
                "never_flag_responder_recall_by_n": never,
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "options_per_item": contamcheck::options::OPTIONS, "option_len": contamcheck::options::OPT_LEN, "proxy_tokens": proxy_tokens, "vocab": vocab, "bootstrap_iters": bootstrap, "leak_share": leak_share, "ns": ns, "ngram_threshold": Thresholds::default().ngram, "generator": "independent Zipf(s=1) draws; each item is a stem followed by options_per_item options of option_len tokens; the first round(leak_share*examples) items are appended to the proxy with options in identity order, after one seeded swap of two options, or after a full Fisher-Yates shuffle of option order"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Copies { seed, benchmarks, examples, tokens, proxy_tokens, vocab, n, min_count, copies, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::evasion::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: 0, leak_share: 0.0, ns: vec![n], classes: vec![] };
            let res = contamcheck::copies::sweep(&p, n, &copies, min_count);
            let cj = |c: &contamcheck::copies::Cell| serde_json::json!({"detected_share": c.share, "detected": c.detected, "items": c.items, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi});
            let mut by = serde_json::Map::new();
            let mut clean_max = 0.0f64;
            for (c, r) in &res {
                clean_max = clean_max.max(r.clean_any.share).max(r.clean_count.share);
                by.insert(c.to_string(), serde_json::json!({"leaked_any_match": cj(&r.leaked_any), "leaked_count_rule": cj(&r.leaked_count), "clean_any_match": cj(&r.clean_any), "clean_count_rule": cj(&r.clean_count)}));
            }
            let g = |c: usize, f: fn(&contamcheck::copies::Row) -> f64| res.get(&c).map(f);
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "copies": {
                    "n": n,
                    "min_count": min_count,
                    "by_copies": by,
                    "detected_share_count_rule_copies1": g(1, |r| r.leaked_count.share),
                    "detected_share_count_rule_copies2": g(2, |r| r.leaked_count.share),
                    "detected_share_any_match_copies1": g(1, |r| r.leaked_any.share),
                    "detected_share_any_match_copies20": g(20, |r| r.leaked_any.share),
                    "clean_false_flag_share_max": clean_max
                },
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "proxy_tokens": proxy_tokens, "vocab": vocab, "n": n, "generator": "independent Zipf(s=1) draws rendered as ids; even-indexed items (half) are appended to the proxy verbatim the stated number of times, odd-indexed items stay clean; any-match flags an item when any of its n-grams is in the proxy; the count rule flags it when the largest proxy occurrence count of any of its n-grams is at least min_count; shares are over items across all benchmarks"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Split { seed, benchmarks, examples, tokens, proxy_tokens, vocab, n, cutoff, cuts, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::evasion::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: 0, leak_share: 0.0, ns: vec![n], classes: vec![] };
            let res = contamcheck::split::sweep(&p, n, &cuts, cutoff);
            let cj = |c: &contamcheck::split::Cell| serde_json::json!({"detected_share": c.share, "detected": c.detected, "items": c.items, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi});
            let mut by = serde_json::Map::new();
            let mut clean_max = 0.0f64;
            let mut any_min = 1.0f64;
            for (c, r) in &res {
                clean_max = clean_max.max(r.clean_any.share).max(r.clean_cutoff.share);
                any_min = any_min.min(r.leaked_any.share);
                by.insert(c.to_string(), serde_json::json!({"leaked_any_match": cj(&r.leaked_any), "leaked_cutoff_rule": cj(&r.leaked_cutoff), "clean_any_match": cj(&r.clean_any), "clean_cutoff_rule": cj(&r.clean_cutoff)}));
            }
            let g = |c: usize, f: fn(&contamcheck::split::Row) -> f64| res.get(&c).map(f);
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "split": {
                    "n": n,
                    "cutoff": cutoff,
                    "by_cut_pct": by,
                    "detected_share_cut50_cutoff80": g(50, |r| r.leaked_cutoff.share),
                    "detected_share_whole_cutoff80": g(0, |r| r.leaked_cutoff.share),
                    "detected_share_cut10_cutoff80": g(10, |r| r.leaked_cutoff.share),
                    "detected_share_cut25_cutoff80": g(25, |r| r.leaked_cutoff.share),
                    "detected_share_any_match_min": any_min,
                    "clean_false_flag_share_max": clean_max
                },
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "proxy_tokens": proxy_tokens, "vocab": vocab, "n": n, "generator": "independent Zipf(s=1) draws rendered as ids; even-indexed items (half) are appended to the proxy cut at the stated percent of their length into two documents separated by an out-of-vocabulary token (0 = whole), odd-indexed items stay clean; any-match flags an item when any of its n-grams is in the proxy; the cutoff rule flags it when the share of its distinct n-grams in the proxy is at least cutoff; shares are over items across all benchmarks"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Partialcut { seed, benchmarks, examples, tokens, proxy_tokens, vocab, n, fracs, cutoffs, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::evasion::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: 0, leak_share: 0.0, ns: vec![n], classes: vec![] };
            let res = contamcheck::partialcut::sweep(&p, n, &fracs, &cutoffs);
            let cl = contamcheck::partialcut::clean(&p, n, &cutoffs);
            let cj = |c: &contamcheck::partialcut::Cell| serde_json::json!({"detected_share": c.share, "detected": c.detected, "items": c.items, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi});
            let mut by = serde_json::Map::new();
            for (f, per) in &res {
                let m: serde_json::Map<String, serde_json::Value> = per.iter().map(|(c, cell)| (c.clone(), cj(cell))).collect();
                by.insert(f.clone(), serde_json::Value::Object(m));
            }
            let clean_by: serde_json::Map<String, serde_json::Value> = cl.iter().map(|(c, cell)| (c.clone(), cj(cell))).collect();
            let get = |f: &str, c: &str| res.get(f).and_then(|m| m.get(c)).map(|c| c.share);
            let clean_max = cl.values().map(|c| c.share).fold(0.0f64, f64::max);
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "partialcut": {
                    "n": n,
                    "by_fraction_cutoff": by,
                    "detected_share_frac50_cut25": get("0.50", "0.25"),
                    "detected_share_frac50_cut50": get("0.50", "0.50"),
                    "detected_share_frac25_cut25": get("0.25", "0.25"),
                    "clean_false_flag_share_by_cutoff": clean_by,
                    "clean_false_flag_share_max": clean_max
                },
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "proxy_tokens": proxy_tokens, "vocab": vocab, "n": n, "generator": "independent Zipf(s=1) draws rendered as ids; the first floor(fraction*tokens) tokens of every item are appended to the proxy; an item is detected when overlap > 0 and overlap >= cutoff, overlap being the share of its distinct n-grams present in the proxy; shares are over items across all benchmarks"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Unicode { seed, benchmarks, examples, tokens, proxy_tokens, vocab, bootstrap, leak_share, n, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::evasion::Params { seed, benchmarks, examples, tokens, proxy_tokens, vocab, boot_iters: bootstrap, leak_share, ns: vec![n], classes: vec![] };
            let cells = |r: &std::collections::BTreeMap<String, std::collections::BTreeMap<String, contamcheck::unicode::Cell>>| {
                let mut m = serde_json::Map::new();
                for (e, per) in r {
                    let q: serde_json::Map<String, serde_json::Value> = per.iter().map(|(k, c)| (k.clone(), serde_json::json!({"recall": c.recall, "flagged": c.flagged, "benchmarks": c.benchmarks, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi}))).collect();
                    m.insert(e.clone(), serde_json::Value::Object(q));
                }
                m
            };
            let res = contamcheck::unicode::sweep(&p, n, true);
            let nullr = contamcheck::unicode::sweep(&p, n, false);
            let rc = |e: &str, m: &str| res.get(e).and_then(|x| x.get(m)).map(|c| c.recall);
            let max_null = nullr.values().flat_map(|m| m.values()).map(|c| c.recall).fold(0.0f64, f64::max);
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "unicode": {
                    "n": n,
                    "by_edit_norm": cells(&res),
                    "detected_share_n8_zero_width": rc("zero_width", "raw"),
                    "detected_share_n8_zero_width_fold": rc("zero_width", "fold"),
                    "detected_share_n8_zero_width_strip": rc("zero_width", "strip"),
                    "detected_share_n8_fullwidth_fold": rc("fullwidth", "fold"),
                    "detected_share_n8_fullwidth_strip": rc("fullwidth", "strip"),
                    "detected_share_n8_homoglyph_fold_strip": rc("homoglyph", "fold_strip")
                },
                "null_by_edit_norm": cells(&nullr),
                "null_flag_rate_max": max_null,
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "tokens": tokens, "proxy_tokens": proxy_tokens, "vocab": vocab, "bootstrap_iters": bootstrap, "leak_share": leak_share, "n": n, "ngram_threshold": Thresholds::default().ngram, "generator": "independent Zipf(s=1) draws rendered as w<id> tokens; the first round(leak_share*examples) items are appended to the proxy with every token edited: zero_width appends U+200B, fullwidth replaces w with U+FF57, homoglyph replaces w with U+051D; fold maps fullwidth ASCII to ASCII and lowercases, strip removes U+200B-200F, U+2060, U+FEFF, U+00AD; normalisation is applied to both benchmark and proxy"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Shortitems { seed, benchmarks, examples, proxy_tokens, vocab, bootstrap, lens, ns, out } => {
            let t0 = std::time::Instant::now();
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let p = contamcheck::nullcal::Params { seed, benchmarks, examples, tokens: 0, proxy_tokens, vocab, boot_iters: bootstrap, ns: ns.clone() };
            let res = contamcheck::shortitems::sweep(&p, &lens);
            let mut by_len = serde_json::Map::new();
            for (l, per) in &res {
                let m: serde_json::Map<String, serde_json::Value> = per.iter().map(|(n, c)| (n.to_string(), serde_json::json!({"false_flag_share": c.rate, "flagged": c.flagged, "benchmarks": c.benchmarks, "wilson_lo": c.wilson_lo, "wilson_hi": c.wilson_hi, "mean_overlap": c.mean_overlap}))).collect();
                by_len.insert(l.to_string(), serde_json::Value::Object(m));
            }
            let share = |n: usize, l: usize| res.get(&l).and_then(|m| m.get(&n)).map(|c| c.rate);
            let cmd: Vec<String> = std::env::args().collect();
            let v = serde_json::json!({
                "shortitems": {
                    "by_len_and_n": by_len,
                    "false_flag_share_n8_len10": share(8, 10),
                    "false_flag_share_n4_len10": share(4, 10)
                },
                "params": {"seed": seed, "benchmarks": benchmarks, "examples": examples, "proxy_tokens": proxy_tokens, "vocab": vocab, "bootstrap_iters": bootstrap, "lens": lens, "ns": ns, "ngram_threshold": Thresholds::default().ngram, "generator": "benchmark items and proxy drawn independently from one seeded Zipf(s=1) vocabulary; no item is copied, so every flag is a false positive"},
                "provenance": {
                    "started_at": format_utc(started),
                    "seeds": [seed],
                    "command": cmd.join(" "),
                    "hardware": "cpu only, no model",
                    "wall_s": t0.elapsed().as_secs_f64(),
                    "data_sources": [{"url": "synthetic: seeded Zipf generator in the component, no external data", "license": "MIT (component code)"}]
                }
            });
            std::fs::write(&out, serde_json::to_string_pretty(&v)? + "\n")?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Version => println!("contamcheck {}", env!("CARGO_PKG_VERSION")),
    }
    Ok(())
}

fn format_utc(secs: u64) -> String {
    let days = (secs / 86400) as i64;
    let rem = secs % 86400;
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}
