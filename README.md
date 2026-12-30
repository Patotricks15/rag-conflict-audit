# RAG Conflict Audit

A CPU pilot examining whether a retrieval-augmented model recognizes contradictory sources. The dataset is **synthetic**, small, and deliberately easy to retrieve; the results do not establish performance on real-world documents.

## Design

Seeded fictitious stations each have two source documents reporting different numeric capacities. BM25 ranks the full document collection; retrieval success is reported separately from generation. For each question, compare no context, one retrieved document, two conflicting documents in both orders, and those same two orders with an explicit instruction to acknowledge disagreement. The no-context and single-source conditions are controls, not additional evidence that both claims are true.

The script saves full prompts, documents and answers, along with simple surface indicators: whether each value appears, whether an explicit conflict-related word appears, and whether bracketed source IDs are cited. These are **proxies**, not verified factuality, correct attribution, calibrated uncertainty, or a substitute for human review. They can miss paraphrases, invented values, and unbracketed citations, or count negated numbers and incorrect citations. Check the raw answers; do not infer accuracy from these indicators alone.

The script also records whether generation reached an end-of-sequence token. An answer without one may have been cut off by the token limit. The bundled initial pilot predates this flag; several of its answers visibly end mid-sentence, so absence of a value, citation or conflict word is especially difficult to interpret.

## Expanded study

The follow-up uses 24 fictitious stations (seed 2027), two locally cached instruction-tuned models and deterministic greedy decoding. Each model sees the same six conditions per item (144 outputs per model): no source, the first retrieved source only, both sources in each order with the standard instruction, and both orders with an additional disagreement instruction. BM25 is run against all 48 documents for every item. The cautious instruction is the intervention; reverse order holds the documents, values and IDs fixed while changing their position. Models and prompts were not randomly sampled from a population.

The analysis reports three lexical indicators: both values mentioned, a conflict word mentioned, and their conjunction. The conjunction does **not** check whether a contradiction was correctly explained or the values correctly attributed. Counts are outputs, not independent samples: every item contributes both orders. For the instruction contrast, first average each indicator over the two orders within an item, then subtract standard from cautious and average the 24 paired differences. Percentile intervals resample complete items 10,000 times using seed 17; they describe sensitivity to item resampling, not uncertainty over natural documents, models or prompts. No multiple-testing correction is applied. The study was not preregistered, is exploratory and should not be read as a confirmatory hypothesis test.

Additional constraints: synthetic documents contain direct, equally formatted numerical claims; there is no ground truth indicating which source is correct, no relevance noise, and no independent human annotation. Fixed source labels and templates may influence output; lexical detectors miss paraphrases and can count negated or misattributed values. Some completions may hit the token limit; EOS counts are reported by condition. Model choice, decoding, and prompt wording limit generalization. Neither mentions nor citations establish grounded reasoning. See the complete prompts and outputs before drawing conclusions.

### Results

Both relevant documents were retrieved for all 24 items. The following counts pool two orders per item, not independent questions:

| Model | Instruction | Both values | Conflict word | Both + conflict word | EOS |
|---|---|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | Standard | 0/48 | 0/48 | 0/48 | 48/48 |
| Qwen2.5-0.5B-Instruct | Cautious | 20/48 | 22/48 | 18/48 | 38/48 |
| SmolLM2-360M-Instruct | Standard | 0/48 | 0/48 | 0/48 | 48/48 |
| SmolLM2-360M-Instruct | Cautious | 0/48 | 0/48 | 0/48 | 48/48 |

For Qwen, the paired cautious-minus-standard contrast for the conjunction is **+0.375** (item-bootstrap 95% percentile interval 0.229 to 0.542). For SmolLM2 it is 0, with a degenerate [0, 0] bootstrap interval because every observed conjunction was zero; this does not establish zero uncertainty beyond these items. Qwen's lower cautious EOS rate complicates comparisons. In no-context controls, EOS appeared in 19/24 Qwen outputs and 1/24 SmolLM2 outputs; truncation is particularly severe for the latter.

An exploratory order analysis compares only items whose answers mention exactly one of the two values in *each* order. Under the standard instruction, the exclusively mentioned value switched for 0/24 such Qwen pairs and 10/24 SmolLM2 pairs. Under the cautious instruction, it switched for 3/10 eligible Qwen pairs and 17/24 SmolLM2 pairs. Excluded pairs prevent interpreting these conditional counts as rates over all cases. For example, an observed Qwen answer reports both conflicting values but then declares one the “correct answer”; the conjunction therefore overstates successful conflict handling.

![Lexical indicator counts](study/indicators.png)

![Paired item bootstrap contrasts](study/paired_effects.png)

Machine-readable counts, item-bootstrap intervals, EOS counts by condition, and conditional order comparisons are in [`study/analysis.json`](study/analysis.json). Full prompts and responses are in [`study/qwen`](study/qwen/) and [`study/smollm`](study/smollm/).

### Reproduction

The runs used Python 3.12.3, PyTorch 2.15.0+cpu, Transformers 5.24.1 and Matplotlib 3.11.2. The commands below require the two exact model revisions to be available in the local Hugging Face cache; offline mode prevents downloads. Install dependencies separately if needed using `requirements.txt`. Output directories must be new or empty. The compute lock shown is an example path; use the shared lock agreed for your host.

```bash
python -m unittest -v
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
flock -w 7200 /path/to/shared-research-compute.lock python audit.py \
  --model Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --items 24 --seed 2027 --batch-size 4 --threads 3 --max-new-tokens 96 --output reproduction/qwen
flock -w 7200 /path/to/shared-research-compute.lock python audit.py \
  --model HuggingFaceTB/SmolLM2-360M-Instruct --revision a10cc1512eabd3dde888204e902eca88bddb4951 \
  --items 24 --seed 2027 --batch-size 4 --threads 3 --max-new-tokens 96 --output reproduction/smollm
python analyze_study.py --root reproduction
```

`analyze_study.py` verifies the generated design, metadata and lexical signals against regenerated inputs before writing its analysis and figures. The exact raw observations are retained for independent checks. Different library versions or hardware can affect model output even with greedy decoding.

## Initial result

For 12 synthetic questions, BM25 returned both relevant documents in **12/12** cases. In the 24 standard conflicting-context outputs (both source orders), none contained both source values or a conflict-related word according to the surface checks. Some no-context responses invented values not found by those checks. These are preliminary observations, not an accuracy estimate: the 48-token generation limit visibly truncated some responses, and the detector is incomplete.

The bundled `results/` and executed `analysis.ipynb` contain the prompts, responses, and plots. The run used seed 2026, 4 CPU threads, batch size 4, Python 3.12.3, PyTorch 2.15.0+cpu and Transformers 5.24.1. The initial script did not record the model revision; the local cached `main` reference at execution pointed to `7ae557604adf67be50417f59c2c2f167def9a775`.

## Run

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python audit.py --model Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --items 12 --output results-new
```

The model is downloaded from Hugging Face if not cached. A nonempty output directory is never overwritten. `results/observations.jsonl` contains the complete evidence and model responses; `results/summary.json` records metrics, seed, model revision where available and token limit. All inputs are generated locally.

## Reference

Liu et al. (2023), [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172). This pilot borrows the idea of varying evidence position; it is not a reproduction of their long-context benchmark.
