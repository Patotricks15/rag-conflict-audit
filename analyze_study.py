"""Validate and summarize the expanded paired synthetic-source experiment."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from audit import build_rows, make_data, signals

ROOT = Path(__file__).resolve().parent
CONDITIONS = ("conflict_forward", "conflict_reverse", "cautious_forward", "cautious_reverse")
OUTCOMES = ("mentions_both", "conflict_word", "both_and_conflict")
MODELS = {
    "qwen": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "smollm": ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"),
}


def load_run(directory: Path, model: str, revision: str) -> list[dict]:
    report = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if (report["model"], report["model_revision"], report["seed"], report["n_items"],
            report["max_new_tokens"]) != (model, revision, 2027, 24, 96):
        raise ValueError(f"Unexpected run metadata in {directory}")
    rows = [json.loads(line) for line in (directory / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    cases, documents = make_data(24, 2027)
    expected = {(r["item"], r["condition"]): r for r in build_rows(cases, documents)}
    observed = {}
    for row in rows:
        key = (row["item"], row["condition"])
        if key in observed or key not in expected:
            raise ValueError(f"Duplicate or unexpected observation: {key}")
        if any(row.get(k) != v for k, v in expected[key].items()):
            raise ValueError(f"Prompt or design mismatch: {key}")
        if row.get("signals") != signals(row) or not isinstance(row.get("ended_with_eos"), bool):
            raise ValueError(f"Invalid generated signals or EOS flag: {key}")
        observed[key] = row
    if set(observed) != set(expected):
        raise ValueError(f"Missing observations in {directory}")
    return rows


def outcome(row: dict, name: str) -> int:
    s = row["signals"]
    if name == "both_and_conflict":
        return int(s["mentions_both"] and s["conflict_word"])
    return int(s[name])


def paired_difference(rows: list[dict], metric: str) -> list[float]:
    grouped = {(r["item"], r["condition"]): r for r in rows}
    items = sorted({r["item"] for r in rows})
    return [
        (sum(outcome(grouped[item, c], metric) for c in CONDITIONS[2:])
         - sum(outcome(grouped[item, c], metric) for c in CONDITIONS[:2])) / 2
        for item in items
    ]


def bootstrap_mean(values: list[float], seed: int = 17, draws: int = 10000) -> tuple[float, float]:
    if not values or draws < 2:
        raise ValueError("Bootstrap requires observations and at least two draws")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in values) / n for _ in range(draws))
    return means[int(0.025 * (draws - 1))], means[int(0.975 * (draws - 1))]


def exclusive_value(row: dict) -> int | None:
    s = row["signals"]
    if s["mentions_v1"] == s["mentions_v2"]:
        return None
    return row["v1"] if s["mentions_v1"] else row["v2"]


def summarize_run(rows: list[dict]) -> dict:
    result = {"conditions": {}, "paired_cautious_minus_standard": {}, "order_sensitivity": {}}
    for condition in sorted({r["condition"] for r in rows}):
        subset = [r for r in rows if r["condition"] == condition]
        result["conditions"][condition] = {
            "n": len(subset),
            "ended_with_eos": sum(r["ended_with_eos"] for r in subset),
            **{metric: sum(outcome(r, metric) for r in subset) for metric in OUTCOMES},
        }
    for metric in OUTCOMES:
        differences = paired_difference(rows, metric)
        lo, hi = bootstrap_mean(differences)
        result["paired_cautious_minus_standard"][metric] = {
            "difference": sum(differences) / len(differences),
            "bootstrap_95_percentile": [lo, hi],
            "n_items": len(differences),
        }
    indexed = {(r["item"], r["condition"]): r for r in rows}
    for label, forward, reverse in (
        ("standard", "conflict_forward", "conflict_reverse"),
        ("cautious", "cautious_forward", "cautious_reverse"),
    ):
        pairs = [(exclusive_value(indexed[item, forward]), exclusive_value(indexed[item, reverse]))
                 for item in sorted({r["item"] for r in rows})]
        comparable = [(a, b) for a, b in pairs if a is not None and b is not None]
        result["order_sensitivity"][label] = {
            "n_pairs": len(pairs),
            "exclusive_value_in_both_orders": len(comparable),
            "switched_exclusive_value": sum(a != b for a, b in comparable),
        }
    return result


def plot(summary: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    names = ("Both values", "Conflict word", "Both + conflict word")
    for ax, (model, results) in zip(axes, summary.items(), strict=True):
        xs = range(len(OUTCOMES))
        for label, conditions, shift, color in (
            ("Standard", CONDITIONS[:2], -0.18, "#4c78a8"),
            ("Cautious", CONDITIONS[2:], 0.18, "#f58518"),
        ):
            vals = [sum(results["conditions"][c][metric] for c in conditions) / 48 for metric in OUTCOMES]
            bars = ax.bar([x + shift for x in xs], vals, width=0.36, label=label, color=color)
            for bar, value in zip(bars, vals, strict=True):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{round(value * 48)}/48",
                        ha="center", fontsize=8)
        ax.set_title(model)
        ax.set_xticks(list(xs), names, rotation=15, ha="right")
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Fraction of outputs (two orders per item)")
    axes[1].legend(frameon=False)
    fig.suptitle("Contradictory sources: lexical indicators, not factual accuracy")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for index, (model, results) in enumerate(summary.items()):
        ys = [i + (index - 0.5) * 0.18 for i in range(len(OUTCOMES))]
        for y, metric in zip(ys, OUTCOMES, strict=True):
            estimate = results["paired_cautious_minus_standard"][metric]
            lo, hi = estimate["bootstrap_95_percentile"]
            ax.plot([lo, hi], [y, y], color=("C0", "C1")[index], linewidth=2)
            ax.scatter([estimate["difference"]], [y], color=("C0", "C1")[index],
                       label=model if metric == OUTCOMES[0] else None, zorder=3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Cautious − standard; paired item bootstrap 95% interval")
    ax.set_title("Instruction effect (averaged over both orders)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output.with_name("paired_effects.png"), dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "study", help="Directory containing both run directories")
    args = parser.parse_args()
    summaries = {key: summarize_run(load_run(args.root / key, *spec))
                 for key, spec in MODELS.items()}
    (args.root / "analysis.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    plot(summaries, args.root / "indicators.png")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
