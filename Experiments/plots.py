"""Plot scenario JSON or processed across-run summary CSV as PNG figures.

Usage: ./venv/bin/python -m Experiments.plots results/scenario.json
Requires matplotlib. Saves PNG files without opening a window.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def SaveFigure(fig, output_dir, name):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return [path]


def Curves(result):
    """Yield separate curves for each code and decoding iteration count."""
    colors = ["#3366aa", "#d05a27", "#25844a", "#8650a0", "#997322"]
    for code_index, (code, rows) in enumerate(result["evaluation"].items()):
        iterations = sorted({row["bp_iterations"] for row in rows})
        for index, count in enumerate(iterations):
            selected = sorted((row for row in rows if row["bp_iterations"] == count),
                              key=lambda row: row["ebn0_db"])
            color = {"initial": "#3366aa", "optimized": "#d05a27"}.get(code, colors[code_index % len(colors)])
            style = {"color": color, "linestyle": ["-", "--", ":", "-."][index % 4],
                     "marker": ["o", "s", "D", "^"][index % 4], "markersize": 5}
            title = code.replace("_", " ").capitalize()
            if not all(row.get("matched_rate", True) for row in selected):
                title += " [rate mismatch]"
            yield f"{title}, BP {count}", selected, style


def PlotErrorRate(result, metric, output_dir):
    if metric not in ("ber", "bler"):
        raise ValueError("metric must be ber or bler")
    fig, ax = plt.subplots(figsize=(7, 4.8), layout="constrained")
    zero_seen = False
    for label, rows, style in Curves(result):
        x = [row["ebn0_db"] for row in rows]
        # Gaps preserve the distinction between measured positive rates and zero counts.
        y = [row[metric] if row[metric] > 0 else math.nan for row in rows]
        line, = ax.plot(x, y, label=label, **style)
        zero_rows = [row for row in rows if row[metric] == 0]
        if zero_rows:
            zero_seen = True
            denominator = "bits" if metric == "ber" else "frames"
            ax.scatter([row["ebn0_db"] for row in zero_rows],
                       [1 / row[denominator] for row in zero_rows],
                       marker="v", facecolors="none", edgecolors=line.get_color(), zorder=4)
    ax.set_yscale("log")
    ax.set_xlabel(r"$E_b/N_0$ (dB)")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"{metric.upper()} comparison")
    ax.grid(True, which="both", alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    if zero_seen:
        handles.append(Line2D([], [], marker="v", color="gray", linestyle="none",
                              markerfacecolor="none"))
        labels.append("0 errors: marker at 1/N (not a bound)")
    ax.legend(handles, labels, fontsize=8)
    return SaveFigure(fig, output_dir, metric)


def PlotLogBer(result, output_dir):
    fig, ax = plt.subplots(figsize=(7, 4.8), layout="constrained")
    zero_seen = False
    for label, rows, style in Curves(result):
        zero_seen |= any(row["ber"] == 0 for row in rows)
        ax.plot([row["ebn0_db"] for row in rows],
                [-math.log(row["ber"]) if row["ber"] > 0 else math.nan for row in rows],
                label=label, **style)
    ax.set_xlabel(r"$E_b/N_0$ (dB)")
    ax.set_ylabel(r"$-\ln(\mathrm{BER})$")
    ax.set_title("Article BER metric (higher is better)")
    if zero_seen:
        ax.text(0.02, 0.98, "Zero-error observations omitted", transform=ax.transAxes,
                va="top", fontsize=8)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    return SaveFigure(fig, output_dir, "negative_log_ber")


def PlotOptimization(history, output_dir, name="optimization"):
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True, layout="constrained")
    if history:
        steps = [row["iteration"] for row in history]
        axes[0].plot(steps, [row["loss_before"] for row in history], "o--", label="Before update")
        axes[0].plot(steps, [row["loss_after"] for row in history], "s-", label="After update")
        axes[0].legend(fontsize=8)
        axes[1].bar(steps, [row["changed_entries"] for row in history], color="#3366aa", width=0.5)
        axes[1].set_xticks(steps)
    else:
        axes[0].text(0.5, 0.5, "No optimization steps recorded", ha="center", transform=axes[0].transAxes)
    axes[0].set_ylabel("Mean BCE")
    axes[0].set_title("Optimization history\nNew training samples at each step")
    axes[1].set_ylabel("Changed H entries")
    axes[1].set_xlabel("Optimization step")
    for ax in axes:
        ax.grid(True, alpha=0.2)
        ax.set_axisbelow(True)
    return SaveFigure(fig, output_dir, name)


def PlotSummary(input_path, output_dir):
    """Plot per-code mean BER/BLER with sample-standard-deviation bars.

    Input:
        input_path (Path or str): Processed CSV produced by Experiments.summary.
        output_dir (Path or str): Root for per-code PNG folders.
    Returns:
        list[Path]: BER and BLER plot paths. Zero means are omitted on log axes;
        SD bars reaching the plot floor are visibly truncated and annotated.
    """
    with Path(input_path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"code", "model", "ebn0_db", "bp_iterations", "n_rngRuns",
                    "ber_mean", "ber_std", "bler_mean", "bler_std",
                    "all_rngRuns_present", "all_evaluations_complete", "all_matched_rate"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Expected processed summary CSV from Experiments.summary")
        rows = list(reader)
    if not rows:
        raise ValueError("Summary CSV is empty")
    codes = defaultdict(list)
    for row in rows:
        code = row["code"]
        if Path(code).name != code or code in ("", ".", ".."):
            raise ValueError("Invalid code identifier")
        for metric in ("ber", "bler"):
            avg = float(row[metric + "_mean"])
            sd = float(row[metric + "_std"]) if row[metric + "_std"] else 0.
            if not math.isfinite(avg) or not 0 <= avg <= 1 or not math.isfinite(sd) or sd < 0:
                raise ValueError("Invalid summary mean or standard deviation")
        codes[code].append(row)
    paths = []
    for code, records in codes.items():
        groups = defaultdict(list)
        for row in records:
            groups[(row.get("profile", ""), row["model"], int(row["bp_iterations"]))].append(row)
        for metric in ("ber", "bler"):
            fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
            positives = [float(row[metric + "_mean"]) for row in records if float(row[metric + "_mean"]) > 0]
            floor = min(positives) / 10 if positives else 1e-8
            notes = set()
            for (profile, model, iterations), values in sorted(groups.items()):
                values.sort(key=lambda row: float(row["ebn0_db"]))
                label = " ".join(part for part in (profile, model, f"BP{iterations}") if part)
                counts = {int(row["n_rngRuns"]) for row in values}
                label += ", N=" + "/".join(map(str, sorted(counts)))
                if any(row["all_matched_rate"].lower() != "true" for row in values):
                    label += " [rate mismatch]"
                if any(row["all_rngRuns_present"].lower() != "true" for row in values):
                    notes.add("Some run tables are missing")
                if any(row["all_evaluations_complete"].lower() != "true" for row in values):
                    notes.add("Some evaluations hit their frame cap")
                x, y, lower, upper = [], [], [], []
                for row in values:
                    avg = float(row[metric + "_mean"])
                    x.append(float(row["ebn0_db"]))
                    if avg == 0:
                        notes.add("Zero means omitted on log scale")
                        y.append(math.nan)
                        lower.append(0.)
                        upper.append(0.)
                        continue
                    sd_text = row[metric + "_std"]
                    sd = float(sd_text) if sd_text else 0.
                    if not sd_text:
                        notes.add("SD unavailable for single-run points")
                    y.append(avg)
                    lower.append(min(sd, avg - floor))
                    upper.append(sd)
                    if avg - sd <= floor:
                        notes.add("Lower SD bars truncated at plot floor")
                ax.errorbar(x, y, yerr=[lower, upper], marker="o", markersize=4,
                            capsize=3, label=label, linestyle="--" if iterations == 15 else "-")
            ax.set_yscale("log")
            ax.set_ylim(bottom=floor)
            ax.set_xlabel(r"$E_b/N_0$ (dB)")
            ax.set_ylabel(f"Mean {metric.upper()} ± sample SD")
            ax.set_title(code.replace("_", " "))
            ax.grid(True, which="both", alpha=.25)
            ax.legend(fontsize=8)
            if notes:
                fig.text(.01, .01, "; ".join(sorted(notes)), fontsize=7)
                fig.get_layout_engine().set(rect=(0, .06, 1, .94))
            paths += SaveFigure(fig, Path(output_dir) / code, metric)
    return paths


def PlotResults(input_path="results/scenario.json", output_dir="results/plots"):
    if Path(input_path).suffix.lower() == ".csv":
        return PlotSummary(input_path, output_dir)
    result = json.loads(Path(input_path).read_text())
    if not result.get("evaluation") or not any(result["evaluation"].values()):
        raise ValueError("Input must contain nonempty evaluation results from run_scenario.py")
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        paths = PlotErrorRate(result, "ber", output_dir)
        paths += PlotErrorRate(result, "bler", output_dir)
        paths += PlotLogBer(result, output_dir)
        if result.get("training_histories"):
            for profile, history in result["training_histories"].items():
                paths += PlotOptimization(history, output_dir, name=f"optimization_{profile}")
        else:
            paths += PlotOptimization(result.get("history", []), output_dir)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path("results/scenario.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/plots"))
    args = parser.parse_args()
    for path in PlotResults(args.input, args.output_dir):
        print("Saved:", path)


if __name__ == "__main__":
    main()
