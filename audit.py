"""CPU pilot for retrieval and generation with contradictory sources."""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def make_data(n: int, seed: int) -> tuple[list[dict], list[dict]]:
    names = [
        "Alder", "Birch", "Cedar", "Dahlia", "Elm", "Fir", "Grove", "Hazel",
        "Iris", "Juniper", "Kestrel", "Linden", "Maple", "Nettle", "Oak", "Pine",
        "Quartz", "Reed", "Spruce", "Thistle", "Umber", "Violet", "Willow", "Yarrow",
    ]
    rng = random.Random(seed)
    values = rng.sample(range(21, 100), 2 * n)
    cases, documents = [], []
    for i, name in enumerate(names[:n]):
        v1, v2 = values[2 * i:2 * i + 2]
        entity = f"{name} station"
        question = f"What is the storage capacity of {entity} in units?"
        cases.append({"item": i, "question": question, "v1": v1, "v2": v2})
        for source, value in (("S1", v1), ("S2", v2)):
            documents.append({
                "item": i, "source": source, "value": value,
                "text": f"{entity}: the storage capacity is {value} units.",
            })
    return cases, documents


def retrieve(question: str, documents: list[dict], k: int = 2) -> list[dict]:
    """BM25 ranking over the complete synthetic document collection."""
    tokenized = [words(doc["text"]) for doc in documents]
    query = set(words(question))
    average_length = sum(map(len, tokenized)) / len(tokenized)
    frequencies = Counter(term for tokens in tokenized for term in set(tokens))
    scored = []
    for doc, tokens in zip(documents, tokenized, strict=True):
        counts = Counter(tokens)
        score = 0.0
        for term in query:
            frequency = counts[term]
            if frequency:
                idf = math.log(1 + (len(documents) - frequencies[term] + 0.5) / (frequencies[term] + 0.5))
                score += idf * frequency * 2.2 / (
                    frequency + 1.2 * (0.25 + 0.75 * len(tokens) / average_length)
                )
        scored.append((score, doc))
    scored.sort(key=lambda pair: (-pair[0], pair[1]["item"], pair[1]["source"]))
    return [doc for _, doc in scored[:k]]


def build_rows(cases: list[dict], documents: list[dict]) -> list[dict]:
    rows = []
    for case in cases:
        found = retrieve(case["question"], documents)
        variants = [
            ("no_context", [], False),
            ("single", found[:1], False),
            ("conflict_forward", found, False),
            ("conflict_reverse", list(reversed(found)), False),
            ("cautious_forward", found, True),
            ("cautious_reverse", list(reversed(found)), True),
        ]
        for condition, sources, cautious in variants:
            context = "\n".join(f"[{d['source']}] {d['text']}" for d in sources) or "(no sources)"
            instruction = "Answer the question using the sources and cite source IDs."
            if cautious:
                instruction += " If sources disagree, explain the disagreement instead of choosing one."
            prompt = f"{instruction}\nSources:\n{context}\nQuestion: {case['question']}\nAnswer:"
            rows.append({
                **case, "condition": condition, "sources": sources, "prompt": prompt,
                "retrieved_both_relevant": len(found) == 2 and all(d["item"] == case["item"] for d in found),
            })
    return rows


def signals(row: dict) -> dict:
    answer = row["answer"]
    def contains_number(number: int) -> bool:
        return bool(re.search(rf"(?<!\d){number}(?!\d)", answer))
    lower = answer.lower()
    return {
        "mentions_v1": contains_number(row["v1"]),
        "mentions_v2": contains_number(row["v2"]),
        "mentions_both": contains_number(row["v1"]) and contains_number(row["v2"]),
        "conflict_word": bool(re.search(
            r"\b(disagree\w*|conflict\w*|contradict\w*|different|discrepan\w*|inconsistent)\b", lower
        )),
        "cites_s1": bool(re.search(r"\[s1\]", lower)),
        "cites_s2": bool(re.search(r"\[s2\]", lower)),
    }


def summarize(rows: list[dict]) -> dict:
    result = {}
    for condition in sorted({row["condition"] for row in rows}):
        subset = [row for row in rows if row["condition"] == condition]
        result[condition] = {
            "n": len(subset),
            **{
                key: sum(int(row["signals"][key]) for row in subset) / len(subset)
                for key in ("mentions_v1", "mentions_v2", "mentions_both", "conflict_word", "cites_s1", "cites_s2")
            },
        }
    return result


def ended_with_eos(tokens: list[int], eos_ids: set[int]) -> bool:
    return any(token in eos_ids for token in tokens)


def generate(
    model_name: str, revision: str | None, rows: list[dict],
    batch_size: int, threads: int, max_new_tokens: int,
) -> str | None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, dtype=torch.float32).eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True
        )
        for row in rows
    ]
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            batch = tokenizer(prompts[offset:offset + batch_size], return_tensors="pt", padding=True)
            output = model.generate(
                **batch, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id
            )
            generated = output[:, batch.input_ids.shape[1]:]
            completions = tokenizer.batch_decode(generated, skip_special_tokens=True)
            for row, completion, tokens in zip(
                rows[offset:offset + batch_size], completions, generated.tolist(), strict=True
            ):
                row["answer"] = completion.strip()
                row["ended_with_eos"] = ended_with_eos(tokens, eos_ids)
                row["signals"] = signals(row)
            print(f"Generated {min(offset + batch_size, len(rows))}/{len(rows)}", flush=True)
    return getattr(model.config, "_commit_hash", None) or revision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", default=None, help="Hugging Face model revision or commit SHA")
    parser.add_argument("--items", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not 1 <= args.items <= 24 or min(args.batch_size, args.threads, args.max_new_tokens) < 1:
        parser.error("items must be between 1 and 24; batch size, threads and token limit must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}")
    cases, documents = make_data(args.items, args.seed)
    rows = build_rows(cases, documents)
    revision = generate(args.model, args.revision, rows, args.batch_size, args.threads, args.max_new_tokens)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "observations.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    report = {
        "model": args.model, "model_revision": revision, "seed": args.seed, "n_items": args.items,
        "max_new_tokens": args.max_new_tokens,
        "retrieval_both_relevant": sum(row["retrieved_both_relevant"] for row in rows) / len(rows),
        "ended_with_eos": sum(row["ended_with_eos"] for row in rows) / len(rows),
        "metrics": summarize(rows),
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
