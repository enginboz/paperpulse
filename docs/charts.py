"""
Render the evaluation charts used in the README and in posts, straight from a
saved result file, so every number in a picture traces back to a measurement.

    uv run --group docs python docs/charts.py [evaluation/results/<file>.json]

Writes docs/img/stages.png and docs/img/models.png. Without an argument the
newest result file is used.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"

# Dark surface of the project's social preview. Colors validated with the
# dataviz palette checker: the accent passes every check on this surface, the
# neutral context gray clears 3:1, both text inks clear 4.5:1.
SURFACE = "#0e1117"
ACCENT = "#0aac23"
CONTEXT = "#6b7280"
TEXT = "#e6edf3"
TEXT_2 = "#8b98a8"
GRID = "#232a33"
BACKING = {"facecolor": SURFACE, "edgecolor": "none", "pad": 2}

# Model names as people know them, with size and where the model ran.
MODEL_LABELS = {
    "qwen3:4b-instruct": "Qwen3 4B · local GPU",
    "qwen3:8b@nothink": "Qwen3 8B · local GPU",
    "qwen3:8b@think": "Qwen3 8B thinking · local GPU",
    "mistral": "Mistral 7B · local GPU",
    "llama3.1:8b": "Llama 3.1 8B · local GPU",
    "gemma3:4b": "Gemma 3 4B · local GPU",
    "openai/gpt-oss-120b": "gpt-oss 120B · Groq cloud",
    "llama3.2": "Llama 3.2 3B · laptop CPU",
    "llama3.2:3b": "Llama 3.2 3B · local 4 GB GPU",
    "phi4-mini:latest": "Phi-4-mini 3.8B · local 4 GB GPU",
}


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else newest_result()
    record = json.loads(path.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})
    subtitle = describe(record)
    stages(record, subtitle, OUT / "stages.png")
    models(record, subtitle, OUT / "models.png")
    print(f"Charts from {path} written to {OUT}/")


def newest_result() -> Path:
    return sorted((ROOT / "evaluation" / "results").glob("*.json"))[-1]


def describe(record: dict) -> str:
    windows = record["windows"]
    labels = record["labels"]
    return (
        f"{len(windows)} weeks of PubMed papers, {windows[0]['start']} to {windows[-1]['end']} · "
        f"{labels['total']} papers judged by hand from title and abstract"
    )


def pooled_hits(record: dict, variant: str) -> tuple[int, int]:
    """Relevant picks and picks shown, summed over weeks."""
    hits = shown = 0
    for w in record["windows"]:
        v = w["variants"].get(variant)
        if v and v["precision"] is not None:
            hits += round(v["precision"] * v["returned"])
            shown += v["returned"]
    return hits, shown


def stages(record: dict, subtitle: str, out: Path) -> None:
    llm_variants = [n for n in record["summary"] if n.startswith("hybrid+")]
    # The configured model: the first one the evaluation was run with.
    llm = llm_variants[0] if llm_variants else None
    rows = [("Embeddings only", "dense"), ("+ keyword search (BM25)", "hybrid")]
    if llm:
        model = llm.removeprefix("hybrid+")
        rows.append((f"+ LLM judges each paper\n({MODEL_LABELS.get(model, model)})", llm))

    fig, ax = canvas()
    values = []
    for i, (label, variant) in enumerate(rows):
        hits, shown = pooled_hits(record, variant)
        values.append(hits / shown)
        y = len(rows) - 1 - i
        bar(ax, y, hits / shown, ACCENT if i == len(rows) - 1 else CONTEXT)
        ax.text(-0.02, y, label, ha="right", va="center", fontsize=15, color=TEXT)
        ax.text(
            hits / shown + 0.015,
            y,
            f"{hits} of {shown}",
            va="center",
            fontsize=15,
            color=TEXT,
            fontweight="bold",
            bbox=BACKING,
        )
    finish(
        ax,
        fig,
        len(rows),
        "How many of the papers shown were worth reading?",
        "Top 3 picks per week, judged against my labels · " + subtitle,
        out,
    )


def models(record: dict, subtitle: str, out: Path) -> None:
    llm_variants = [n for n in record["summary"] if n.startswith("hybrid+")]
    if not llm_variants:
        return
    # The configured model is the first one the evaluation was run with.
    configured = llm_variants[0]
    baseline_hits, baseline_shown = pooled_hits(record, "hybrid")
    baseline = baseline_hits / baseline_shown
    filters = {n: record["summary"][n].get("filter") for n in llm_variants}
    full = max(f["papers"] for f in filters.values() if f)

    rows = []
    for name in llm_variants:
        hits, shown = pooled_hits(record, name)
        model = name.removeprefix("hybrid+")
        label = MODEL_LABELS.get(model, model)
        f = filters[name]
        # A model that gave no valid answer for some papers is marked.
        if f and f["papers"] < full:
            label = label.replace(" · ", "* · ", 1)
        rows.append((label, hits, shown, name, f))
    rows.sort(key=lambda r: (r[1] / r[2], r[3] == configured))

    fig, ax = canvas(height=1.0 + 0.9 * len(rows))
    for y, (label, hits, shown, name, f) in enumerate(rows):
        share = hits / shown
        bar(ax, y, share, ACCENT if name == configured else CONTEXT)
        ax.text(-0.02, y, label, ha="right", va="center", fontsize=15, color=TEXT)
        ax.text(
            share + 0.015,
            y + 0.12,
            f"{hits} of {shown}",
            va="center",
            fontsize=15,
            color=TEXT,
            fontweight="bold",
            bbox=BACKING,
        )
        if f:
            ax.text(
                share + 0.015,
                y - 0.2,
                f"keeps {f['passed']} of {f['papers']} · recall {f['recall']:.0%}",
                va="center",
                fontsize=11,
                color=TEXT_2,
                bbox=BACKING,
            )
    ax.axvline(baseline, color=TEXT_2, lw=1.5, ls=(0, (4, 4)), zorder=1)
    ax.text(
        baseline,
        len(rows) - 0.35,
        f"without an LLM: {baseline:.0%}",
        ha="center",
        va="bottom",
        fontsize=11,
        color=TEXT_2,
        bbox=BACKING,
    )
    if any("*" in r[0] for r in rows):
        fig.text(
            0.02,
            0.03,
            "* gave no valid answer for some papers; those are left out",
            fontsize=11,
            color=TEXT_2,
        )
    finish(
        ax,
        fig,
        len(rows),
        "Does a bigger LLM pick better papers?",
        "Top 3 picks per week worth reading, by the model that judged the shortlist\n" + subtitle,
        out,
    )


def canvas(height: float = 4.2):
    fig, ax = plt.subplots(figsize=(16, height + 2.2), dpi=100)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    return fig, ax


def bar(ax, y: float, value: float, color: str) -> None:
    ax.barh(y, value, height=0.5, color=color, zorder=2)


def finish(ax, fig, n: int, title: str, subtitle: str, out: Path) -> None:
    ax.set_xlim(0, 1.18)
    ax.set_ylim(-0.7, n - 0.3)
    for x in (0.25, 0.5, 0.75, 1.0):
        ax.axvline(x, color=GRID, lw=1, zorder=0)
        ax.text(x, -0.75, f"{x:.0%}", ha="center", va="top", fontsize=11, color=TEXT_2)
    ax.axis("off")
    fig.text(0.02, 0.95, title, fontsize=24, fontweight="bold", color=TEXT, va="top")
    fig.text(0.02, 0.87, subtitle, fontsize=12, color=TEXT_2, va="top")
    fig.text(0.98, 0.03, "github.com/enginboz/paperpulse", fontsize=11, color=TEXT_2, ha="right")
    fig.subplots_adjust(left=0.30, right=0.97, top=0.78, bottom=0.12)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
