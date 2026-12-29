# RAG Conflict Audit

A CPU pilot examining whether a retrieval-augmented model recognizes contradictory sources. The dataset is **synthetic**, small, and deliberately easy to retrieve; the results do not establish performance on real-world documents.

## Design

Seeded fictitious stations each have two source documents reporting different numeric capacities. BM25 ranks the full document collection; retrieval success is reported separately from generation. For each question, compare no context, one retrieved document, two conflicting documents in both orders, and those same two orders with an explicit instruction to acknowledge disagreement. The no-context and single-source conditions are controls, not additional evidence that both claims are true.

The script saves full prompts, documents and answers, along with simple surface indicators: whether each value appears, whether an explicit conflict-related word appears, and whether bracketed source IDs are cited. These are **proxies**, not verified factuality, correct attribution, calibrated uncertainty, or a substitute for human review. They can miss paraphrases, invented values, and unbracketed citations, or count negated numbers and incorrect citations. Check the raw answers; do not infer accuracy from these indicators alone.

The script also records whether generation reached an end-of-sequence token. An answer without one may have been cut off by the token limit. The bundled initial pilot predates this flag; several of its answers visibly end mid-sentence, so absence of a value, citation or conflict word is especially difficult to interpret.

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
