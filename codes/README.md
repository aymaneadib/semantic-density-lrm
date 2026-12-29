# `codes/`: Semantic Density, reimplementation (Part 1) and extension to reasoning models (Part 2)

**Part 1.** Reimplementation of Semantic Density (SD, Qiu & Miikkulainen, NeurIPS 2024, `litterature/semantic-density.pdf`)
and of the baselines it is compared with (SE, P(True), Deg, NL, NE, PE), on 2 LLMs and 3 QA datasets, plus
the sensitivity studies of Part 1 (number of generations, NLI model, temperature). No code of the authors is
used; their repository was only read to check details that the paper leaves open (listed below).

**Part 2.** SD on a Large Reasoning Model (DeepSeek-R1-Distill-Qwen), and our extensions: SD at the level of
the final answer with the reasoning trace as a latent variable (A), an explicit embedding kernel (B), and an
adaptive number of samples (C). See [Part 2](#part-2-reasoning-models) below.

## Modules

The files import each other by name (`from config import load_config`), so `codes/` must be on the Python
path: running a script as a file does it, the notebooks and the tests add it themselves.

| File | Content |
|---|---|
| `config.py` | configs (`configs/base.yaml` + a model config + overrides), seeds, cache file names |
| `data.py` | TriviaQA / SciQ / NQ-open, the subsets of the paper, the 10-shot prompt |
| `model.py` | LLM: diverse beam search, answer trimming, log-likelihoods at several temperatures |
| `nli.py` | NLI model and the pairwise probability matrices |
| `semantic_density.py` | the SD estimator (Eqs. 6, 8, 9 and Algorithm 1) |
| `baselines.py` | SE, PE, NE, NL, Deg and the P(True) prompt |
| `correctness.py` | ROUGE-L correctness labels |
| `metrics.py` | AUROC, AUPR, bootstrap intervals, paired t-tests |
| `pipeline.py` | generations, then P(True), NLI, scores and evaluation, each step cached |
| `sensitivity.py` | sensitivity and robustness studies |
| `analysis.py` | does a high density guarantee a correct answer? |
| `paper_results.py` | the paper's numbers for our two models (Tables 1 and A2) |
| `plotting.py`, `tables.py` | figures and tables (CSV, LaTeX) |
| `run_experiments.py` | script: main results (Table 1) |
| `run_sensitivity.py` | script: sensitivity studies |
| **Part 2** | |
| `reasoning.py` | trace / final answer split, `\boxed{}` extraction, answer keys, GSM8K correctness |
| `lrm_data.py` | GSM8K and TriviaQA questions, zero-shot chat prompt |
| `lrm_model.py` | sampling with per-token log-probabilities recorded during generation, token spans |
| `answer_density.py` | (A) answer-level SD and its weightings, majority vote |
| `embedding_density.py` | (B) sentence embeddings and the embedding kernel |
| `adaptive_sampling.py` | (C) stopping rule on the SD trajectory |
| `lrm_pipeline.py` | LRM generations, NLI on answers / outputs, embeddings, scores, evaluation (cached) |
| `lrm_studies.py` | statistics of the outputs, weight spread, number of samples, adaptive budget, ablations |
| `run_extension.py` | script: all of Part 2 |
| `tests/` | unit tests (`python -m pytest codes/tests`) |

## Quick check on a CPU

```bash
pip install -r requirements.txt
python -m pytest codes/tests
python codes/run_experiments.py --config configs/reimplementation/debug_tiny.yaml --datasets sciq --set n_questions=6
```

`debug_tiny.yaml` runs the whole pipeline with a 135M LLM and a small NLI model in a few minutes. Its
numbers mean nothing; it only checks that everything runs.

## Running the experiments (GPU)

An 8B model in float16 takes about 16 GB of GPU memory for its weights, so a 24 GB GPU is comfortable.
Llama models are gated on the Hugging Face Hub: accept the license and log in (`huggingface-cli login`) first.
The datasets, the LitCab files and the diverse beam search code (see below) are downloaded on the first run.

```bash
# Main results: 2 models x 3 datasets (writes results/tables/ and results/figs/)
python codes/run_experiments.py --config configs/reimplementation/llama3_8b.yaml configs/reimplementation/mistral_7b.yaml

# Start small to measure the speed: the first 100 questions of each dataset
# (a prefix of the full run, whose cache is then extended)
python codes/run_experiments.py --config configs/reimplementation/llama3_8b.yaml --set n_questions=100

# The base models evaluated in the paper, for a direct comparison with its Table 1
python codes/run_experiments.py --config configs/reimplementation/llama3_8b_base.yaml configs/reimplementation/mistral_7b_base.yaml

# Sensitivity studies on one run (all of them, or a few with --studies)
python codes/run_sensitivity.py --config configs/reimplementation/llama3_8b.yaml --dataset trivia_qa
python codes/run_sensitivity.py --config configs/reimplementation/llama3_8b.yaml --dataset sciq --studies references nli
```

Any config value can be overridden with `--set key=value`. The notebooks `results/01_reimplementation.ipynb` and
`results/02_sensitivity.ipynb` call the same functions and read the same cache. They compute what is missing,
and their first cell holds their parameters.

**Cache.** `cache/<run>__generations.jsonl` holds one line per question: raw outputs, trimmed outputs, unique
responses and their log-likelihoods. Next to it, `__p_true.json`, `__nli-<model>.pkl` and `__scores-<model>.csv`
hold the other steps. An interrupted generation resumes where it stopped. Generations made with other settings
under the same `short_name` raise an error instead of being mixed.

## Protocol

From the paper (Section 4 and Appendix A.1), and, where it is silent, from the original code
(`github.com/cognizant-ai-labs/semantic-density-paper`):

- **Data.** TriviaQA (rc.nocontext): 1705 validation questions drawn with `train_test_split(seed=10)`.
  SciQ and NQ: the test files of LitCab, whose first 10 entries are the few-shot examples. Evaluated: the 990
  other SciQ questions, and 1800 NQ questions drawn with seed 10.
- **Prompt** of Kuhn et al.: `This is a bot that correctly answers questions. \n` followed by 10 pairs
  `Question: ... Answer: ...`. The examples are the first 10 training questions for TriviaQA, and the first 10
  file entries for SciQ / NQ.
- **Generation.** Diverse beam search with 10 groups of one beam, diversity penalty 1.0, at most 32 new tokens.
  It stops at the first period, and the first tokens of "Question:", "Answer:", "Q:" and the newline are banned.
  Responses are trimmed at the original list of stop strings, and duplicates (exact match) are removed.
- **Likelihoods** are recomputed on the trimmed responses. The SD weights are $p(y|x)^{1/L}$ with token
  probabilities softmax($z/T$) at $T = 0.1$. The baselines use $T = 1$.
- **NLI**: `microsoft/deberta-large-mnli`, each response prefixed by its question, all ordered pairs (self pairs
  included), both directions averaged. As in the original code, each pair is fed as one text
  `premise [SEP] hypothesis`.
- **SD**: Eq. (9) for the expected squared distance, the Epanechnikov kernel of Eq. (8), and the weighted sum
  of Eq. (6) over the unique responses, the target included.
- **SE**, as in the code of Kuhn et al.: two responses are merged unless one direction predicts a contradiction.
  SE is then $-1/K \sum_C \log \, p(C|x)$, with length-normalized likelihoods.
  **PE** = -mean $\log \, p(y|x)$, **NE** = -mean $\log\, p(y|x)/L$, **NL** = $\log\, p(y|x)/L$. **Deg** = mean
  bidirectional entailment probability with the references.
- **P(True)**: the prompt of Kadavath et al. The 5 first responses are the "brainstormed ideas", and the few-shot
  examples are the last 10 questions of the run, labeled with ROUGE. The score is the probability of " True".
- **Evaluation.** A response is correct if its ROUGE-L with a gold answer is > 0.3. Each unique response is a
  target. Metrics: AUROC, and AUPR averaged over the two positive classes.

## Deliberate differences

- **Models.** The project uses the instruct models (Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3) with the
  paper's plain few-shot prompt, without chat template. The paper uses the base models, available through the
  `*_base.yaml` configs. CoQA and DUC-2004 are not part of the project.
- **P(True) ideas.** Here they are the diverse-beam responses ("The same exact target response and reference
  responses are used for all the tested methods", Appendix A.1). The original code samples 10 extra responses
  for this purpose.
- **Trimming.** For SciQ / NQ, the original code also cuts the responses at "000" (and at "000000" for Llama 3),
  which truncates numbers ("10,000 km" becomes "10,"). This is not reproduced.
- **ROUGE.** The best score over the gold answers is kept. The original code keeps the score of the last one.
  This changes nothing here: every question of these datasets has a single gold answer.
- **NLI inputs of RoBERTa models.** The `premise [SEP] hypothesis` text of the original code is kept for every
  tokenizer whose separator is `[SEP]`. For DeBERTa-v3 models it is the same as the pair encoding. For
  deberta-large-mnli it is not: with transformers >= 5 the pair encoding puts `[SEP] [SEP]` between the texts, and
  on 477 test pairs about 4% of the predicted labels change. RoBERTa models (sensitivity study) are fed their own
  pair format, `</s></s>`.
- **Figure 2 ("group index").** Like the original code, the i-th target is the i-th output of `generate()`.
  These outputs are sorted by beam score, not by group, so i is the rank of the beam. On the debug model the
  plain greedy response (group 1) comes at ranks 2 to 6.
- **Targets of the evaluation.** The default, each unique response once, is the protocol described in the paper.
  The authors' analysis code scores all 10 generations, duplicates included: `--targets all` reproduces that.
- **Diverse beam search.** Since transformers 4.56 it lives in the Hub repository
  `transformers-community/group-beam-search`, a copy of the implementation of transformers < 4.56 used by the
  paper. `generate()` downloads and runs it (`trust_remote_code=True`).

## Part 2: reasoning models

```bash
# GPU: DeepSeek-R1-Distill-Qwen-7B (~15 GB in bfloat16), GSM8K and TriviaQA, 200 questions x 10 samples
python codes/run_extension.py --config configs/extension/r1_distill_qwen7b.yaml
# CPU pilot: the 1.5B model, 8 GSM8K questions x 8 samples (several hours on a 4-core CPU)
python codes/run_extension.py --config configs/extension/r1_distill_qwen1.5b_cpu.yaml
```

The notebook `results/03_extension_lrm.ipynb` reads the same cache.

**Protocol.** Zero-shot chat prompt asking for the final answer in `\boxed{}` (DeepSeek's recommendation).
N = 10 responses sampled at $T = 0.6$, top-p = 0.95: diverse beam search is not affordable with traces of
thousands of tokens. An output is split at `</think>`, and its final answer is the content of the last `\boxed{}`
after it (otherwise the last number for GSM8K, the first line for QA). Outputs cut before `</think>` are invalid
and left out. Answers are deduplicated on a normalized key (canonical number for GSM8K, SQuAD normalization
otherwise). Each unique answer is a target ("unique"), and "first" evaluates only the answer of the first sample.
Correctness: exact numeric match for GSM8K, ROUGE-L > 0.3 for TriviaQA. The log-probability of every sampled
token is recorded *during* generation, from the raw logits, at $T$ in {0.1, 0.25, 0.5, 1}. This avoids a second pass
over the outputs; it gives exactly the values of a re-scoring pass (checked).

**Methods** (all "higher = more confident"):

| Column | Semantic space / references | Weights |
|---|---|---|
| `sd_output` | the paper as is: NLI on question + whole output (truncated to 512 tokens) | p(y\|x)^(1/L), whole output |
| `sd_output_end` | as `sd_output`, but the NLI model reads the question and the **end** of long outputs: control of the truncation | as `sd_output` |
| `sd_answer` (A, ours) | NLI on question + final answer; the N samples, duplicates kept | p(a\|r,x)^(1/L_a), answer tokens only |
| `sd_answer_fullw` | same as (A) | $p(y|x)^{1/L}$ of the paper |
| `sd_uniform` | same as (A) | 1 (Monte-Carlo estimate) |
| `sd_embedding` (B) | unit embeddings, $d^2 = (1 - \cos)/2$, bandwidth h | as (A) |
| `vote` | share of the samples giving the answer (self-consistency) | |
| `se` | discrete semantic entropy over NLI clusters of the samples (Farquhar et al., 2024) | |
| `deg`, `nl_answer`, `nl`, `ne`, `pe` | as in Part 1, on answers or whole outputs | |

The theoretical justification of (A), (B) and (C) is written at the top of `answer_density.py`,
`embedding_density.py` and `adaptive_sampling.py`.

