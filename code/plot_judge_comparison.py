import argparse
from math import comb
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


KEY = ["judge_model", "evaluated_model", "requirement_number"]
MODEL, REQ = KEY[1:]
SELECTED = "median_selected_run"
DIMENSIONS = {
    "D1_visual_organization_mean": "D1 · Visual organization",
    "D2_content_fidelity_mean": "D2 · Content fidelity",
    "D3_visual_language_quality_mean": "D3 · Visual language quality",
    "D4_component_recognizability_mean": "D4 · Component recognizability",
    "D5_information_clarity_mean": "D5 · Information clarity",
}
METRICS = {**DIMENSIONS, "overall_mean": "Overall score"}
SHORT_LABELS = ["D1", "D2", "D3", "D4", "D5", "Overall"]


def read_export(path, required, sheet):
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding="utf-8-sig")
    else:
        with pd.ExcelFile(path, engine="openpyxl") as workbook:
            tabs = [tab for tab in workbook.sheet_names
                    if required <= set(workbook.parse(tab, nrows=0).columns)]
            expected = [tab for tab in tabs if tab.lower().replace("-", "_") == sheet]
            if len(expected) == 1:
                tabs = expected
            if len(tabs) != 1:
                raise ValueError(f"{path.name}: Expected one matching worksheet. Available sheets: {workbook.sheet_names}")
            df = workbook.parse(tabs[0])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path.name}: Missing columns: {missing}")
    for column in KEY[:2]:
        df[column] = df[column].astype("string").str.strip()
        if df[column].isna().any() or df[column].eq("").any():
            raise ValueError(f"{path.name}: {column} contains empty values")
    return df


def validate_numeric(df, columns, lower, upper=None, integer=False, allow_missing=False):
    for column in columns:
        values = pd.to_numeric(df[column], errors="coerce")
        valid = np.isfinite(values) & values.ge(lower)
        if upper is not None:
            valid &= values.le(upper)
        if integer:
            valid &= values.mod(1).eq(0)
        if allow_missing:
            valid |= df[column].isna()
        if not valid.all():
            context = list(dict.fromkeys([*KEY, column]))
            sample = df.loc[~valid, context].head(3).to_string(index=False)
            raise ValueError(f"{column} contains missing or out-of-range values. Examples:\n{sample}")
        dtype = "Int64" if integer and allow_missing else int if integer else float
        df[column] = values.astype(dtype)


def load_scores(all_path, final_path, judge, models):
    runs = read_export(all_path, set(KEY + ["run", *METRICS]), "judge_all_runs")
    final = read_export(final_path, set(KEY + ["final_score"]), "judge_final")
    judges = sorted(final["judge_model"].unique())
    if judge is None:
        if len(judges) != 1:
            raise ValueError(f"Select a judge with --judge. Available judges: {judges}")
        judge = judges[0]
    if judge not in judges:
        raise ValueError(f"Judge {judge} not found in judge-final. Available judges: {judges}")
    final = final.loc[final["judge_model"].eq(judge)].copy()
    runs = runs.loc[runs["judge_model"].eq(judge)].copy()
    if models:
        available = set(final[MODEL])
        missing = set(models) - available
        if missing:
            raise ValueError(f"Models not found: {sorted(missing)}. Available models: {sorted(available)}")
        final = final.loc[final[MODEL].isin(models)].copy()
        runs = runs.loc[runs[MODEL].isin(models)].copy()

    validate_numeric(final, [REQ], 1, integer=True)
    validate_numeric(runs, [REQ], 1, integer=True)
    if final.duplicated(KEY).any():
        raise ValueError("Duplicate judge, model and requirement combinations in judge-final.")
    linked = runs.merge(final[KEY], on=KEY, how="inner", validate="many_to_one")
    extra = len(runs) - len(linked)
    if extra:
        print(f"Skipped {extra} raw ratings without matching final results.")
    validate_numeric(linked, ["run"], 1, 3, integer=True)
    validate_numeric(linked, METRICS, 1, 5, allow_missing=True)
    validate_numeric(final, ["final_score"], 1, 5)
    if linked.duplicated(KEY + ["run"]).any():
        raise ValueError("Duplicate ratings for the same page and round in judge-all-runs.")

    grouped = linked.groupby(KEY, sort=False, observed=True)
    summary = grouped["overall_mean"].agg(run_count="size", scored_runs="count", median_total="median").reset_index()
    final = final.merge(summary, on=KEY, how="left", validate="one_to_one")
    bad = final.loc[final["run_count"].ne(3), KEY]
    if not bad.empty:
        raise ValueError("Some final results lack three complete rounds. Check that both files came from the same export.\n"
                         + bad.head(8).to_string(index=False))
    median_matches = np.isclose(final["median_total"], final["final_score"], rtol=0, atol=1e-8)
    bad = final.loc[final["scored_runs"].eq(3) & ~median_matches, KEY]
    if not bad.empty:
        raise ValueError("Final scores differ from the median of three rounds. Examples:\n" + bad.head(8).to_string(index=False))

    if SELECTED not in final:
        final[SELECTED] = pd.NA
    validate_numeric(final, [SELECTED], 1, 3, integer=True, allow_missing=True)
    verified = final.loc[final["scored_runs"].eq(3), KEY + ["final_score"]]
    candidates = linked.merge(verified, on=KEY, validate="many_to_one")
    matches = candidates.loc[np.isclose(candidates["overall_mean"], candidates["final_score"],
                                       rtol=0, atol=1e-8)]
    first = matches.groupby(KEY, observed=True)["run"].min().rename("inferred_run")
    final = final.join(first, on=KEY)
    final[SELECTED] = final[SELECTED].fillna(final["inferred_run"])
    selected = final.merge(linked[KEY + ["run", *METRICS]], left_on=KEY + [SELECTED],
                           right_on=KEY + ["run"], how="left", validate="one_to_one")
    known = selected[SELECTED].notna()
    matches_total = np.isclose(selected["overall_mean"], selected["final_score"], rtol=0, atol=1e-8)
    if (known & ~matches_total).any():
        raise ValueError("The round selected in judge-final does not match the final score.")
    if (~known).any():
        print(f"Could not verify the selected round for {(~known).sum()} pages. Only overall scores are used. Dimension scores are blank.")
    selected["overall_mean"] = selected["final_score"]
    missing = selected[list(DIMENSIONS)].isna().sum()
    if missing.any():
        print("Some older records lack dimension scores. Plots use available records. Missing counts: "
              + ", ".join(f"{DIMENSIONS[key][:2]}={value}" for key, value in missing.items() if value))
    if "median_status" in selected:
        partial = selected["median_status"].astype(str).ne("COMPLETE").sum()
        if partial:
            print(f"For {partial} pages, median_status is not COMPLETE. Plots retain the exported scores.")
    if "coverage_consistent" in selected:
        inconsistent = selected["coverage_consistent"].astype(str).str.lower().isin(["false", "0"]).sum()
        if inconsistent:
            print(f"Factor coverage varied across rounds for {inconsistent} pages. Consider this when interpreting score variability.")
    return judge, selected, linked


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_requirements(scores, colors, reference, judge, out):
    ids = sorted(scores[REQ].unique())
    step = max(1, int(np.ceil((ids[-1] - ids[0] + 1) / 15)))
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    for i, (metric, title) in enumerate(METRICS.items(), 1):
        fig, ax = plt.subplots(figsize=(11.5, 5.0), layout="constrained")
        wide = scores.pivot(index=REQ, columns=MODEL, values=metric)
        wide = wide.reindex(range(ids[0], ids[-1] + 1))
        for j, (model, color) in enumerate(colors.items()):
            is_reference = model == reference
            ax.plot(wide.index, wide[model], color=color, label=f"{model} (n={wide[model].count()})",
                    lw=2.6 if is_reference else 1.2, alpha=1 if is_reference else .8,
                    linestyle="--" if is_reference else "-",
                    marker=markers[j % len(markers)], markersize=3.1,
                    zorder=4 if is_reference else 2)
        ax.set(title=f"{title}  |  Judge: {judge}", xlabel="Requirement ID", ylabel="Final score",
               ylim=(.95, 5.05), yticks=range(1, 6))
        ticks = ids[::step]
        if ids[-1] - ticks[-1] >= step:
            ticks.append(ids[-1])
        elif ticks[-1] != ids[-1] and len(ticks) > 1:
            ticks[-1] = ids[-1]
        ax.set_xticks(ticks)
        ax.grid(axis="y", alpha=.22)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncols=min(4, len(colors)), frameon=False)
        name = f"{i:02d}_" + (title[:2] if metric in DIMENSIONS else "overall") + "_by_requirement"
        wide.to_csv(out / f"{name}.csv", encoding="utf-8-sig")
        save(fig, out, name)


def sign_test(delta):
    positive = int((delta > 0).sum())
    negative = int((delta < 0).sum())
    n = positive + negative
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(positive, negative) + 1))
    return min(1.0, 2 * tail / (2 ** n))


def plot_paired_gap(scores, colors, reference, judge, out):
    models = [model for model in colors if model != reference]
    if not models:
        return
    differences = []
    common_counts = []
    for metric in METRICS:
        wide = scores.pivot(index=REQ, columns=MODEL, values=metric)
        common = wide[[reference, *models]].dropna()
        common_counts.append(len(common))
        ids = " ".join(map(str, common.index))
        for model in models:
            delta = (common[reference] - common[model]).round(10)
            differences.append({
                "reference": reference, MODEL: model, "metric": metric,
                "n_paired": len(delta), "common_requirement_ids": ids,
                "mean_ref_score": common[reference].mean(), "mean_model_score": common[model].mean(),
                "mean_ref_minus_model": delta.mean(),
                "reference_wins": int(delta.gt(0).sum()), "model_wins": int(delta.lt(0).sum()),
                "ties": int(delta.eq(0).sum()), "sign_test_p": sign_test(delta) if len(delta) else np.nan,
            })
    gap = pd.DataFrame(differences)
    valid = gap["sign_test_p"].dropna().sort_values()
    gap["holm_adjusted_p"] = np.nan
    gap.loc[valid.index, "holm_adjusted_p"] = np.minimum(
        1.0, np.maximum.accumulate(valid.to_numpy() * np.arange(len(valid), 0, -1)))
    gap.to_csv(out / "07_paired_gap_values.csv", index=False, encoding="utf-8-sig", float_format="%.8g")
    wide_gap = gap.pivot(index=MODEL, columns="metric", values="mean_ref_minus_model")
    values = wide_gap.reindex(index=models, columns=list(METRICS)).to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        print("No shared assessable requirements. Skipping the paired difference plot.")
        return
    limit = max(.1, float(np.abs(finite).max()))
    fig, ax = plt.subplots(figsize=(11, max(4.3, 2.5 + .46 * len(models))), layout="constrained")
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#e6ebef")
    heatmap = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            text = f"{value:+.2f}" if np.isfinite(value) else "—"
            color = "white" if np.isfinite(value) and abs(value) > .65 * limit else "#16283a"
            ax.text(j, i, text, ha="center", va="center", color=color,
                    fontweight="bold" if SHORT_LABELS[j] in ("D1", "D3", "Overall") else "normal")
    ax.set_xticks(range(len(METRICS)), [f"{label}\n(n={n})" for label, n in zip(SHORT_LABELS, common_counts)])
    ax.set_yticks(range(len(models)), models)
    ax.set_title(f"Mean paired score gaps  |  Judge: {judge}", pad=14)
    ax.set_xlabel("Only requirements with scores for every model in each column")
    fig.colorbar(heatmap, ax=ax, label=f"Mean score difference ({reference} − model)", shrink=.86)
    save(fig, out, "07_paired_gap")


def plot_stability(runs, judge, out):
    grouped = runs.groupby(KEY, sort=False, observed=True)[list(METRICS)]
    spread = (grouped.max() - grouped.min()).where(grouped.count().eq(3)).round(10).reset_index()
    print(f"Overall score range statistics (Judge: {judge})")
    summary = spread[list(METRICS)].agg(["count", "mean", "median"]).T
    summary.index = SHORT_LABELS
    summary["count"] = summary["count"].astype(int)
    print(summary.loc["Overall", ["mean", "median"]])
    summary.to_csv(out / "08_three_run_stability_summary.csv", index_label="metric", encoding="utf-8-sig")
    spread.rename(columns=dict(zip(METRICS, SHORT_LABELS))).to_csv(
        out / "08_three_run_stability.csv", index=False, encoding="utf-8-sig")
    plot_values = [spread[metric].dropna().to_numpy() for metric in METRICS]
    fig, ax = plt.subplots(figsize=(9.5, 4.7), layout="constrained")
    ax.boxplot(plot_values, showmeans=True, widths=.55, patch_artist=True,
               boxprops={"facecolor": "#D8EAF8", "edgecolor": "#2A5D82"},
               medianprops={"color": "#214B69"},
               meanprops={"marker": "D", "markersize": 5, "markerfacecolor": "#B65427",
                          "markeredgecolor": "#B65427"})
    ax.set_xticks(range(1, len(SHORT_LABELS) + 1),
                  [f"{label}\n(n={len(values)})" for label, values in zip(SHORT_LABELS, plot_values)])
    upper = max(.5, np.ceil(spread[list(METRICS)].max().max() * 2) / 2)
    ax.set(title=f"Variation across three runs  |  Judge: {judge}  |  n={len(spread)} GUIs",
           ylabel="Highest run score − lowest run score (points)", ylim=(-.03, upper + .04))
    ax.grid(axis="y", alpha=.22)
    ax.legend(handles=[Line2D([], [], color="#B65427", marker="D", ls="", label="Mean range")], frameon=False)
    save(fig, out, "08_three_run_stability")


def plot_case(scores, runs, req, colors, judge, out):
    case = scores.loc[scores[REQ].eq(req)].set_index(MODEL)
    models = [model for model in colors if model in case.index]
    if not models:
        raise ValueError(f"No final results for requirement {req}.")
    positions = np.arange(len(METRICS))
    offsets = np.linspace(-.32, .32, len(models)) if len(models) > 1 else [0]
    fig, ax = plt.subplots(figsize=(10.5, 5), layout="constrained")
    rows = []
    for model, offset in zip(models, offsets):
        three = runs.loc[runs[REQ].eq(req) & runs[MODEL].eq(model), list(METRICS)]
        valid = three.count().eq(3)
        low, high = three.min().where(valid), three.max().where(valid)
        rows.extend((model, label, case.at[model, key], low[key], high[key])
                    for key, label in zip(METRICS, SHORT_LABELS))
        ax.vlines(positions + offset, low, high, color=colors[model], alpha=.65, lw=2)
        ax.scatter(positions + offset, case.loc[model, list(METRICS)].astype(float),
                   color=colors[model], label=model, s=42, zorder=3)
    ax.set_xticks(positions, SHORT_LABELS)
    ax.set(title=f"Requirement {req}  |  Judge: {judge}", ylabel="Score", ylim=(.95, 5.05), yticks=range(1, 6),
           xlabel="Dots: final scores   |   Vertical lines: min–max for three valid run scores")
    ax.grid(axis="y", alpha=.22)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncols=min(4, len(models)), frameon=False)
    pd.DataFrame(rows, columns=[MODEL, "metric", "final_score", "min", "max"]).to_csv(
        out / f"09_case_{req}.csv", index=False, encoding="utf-8-sig")
    save(fig, out, f"09_case_{req}")


def plot_score_distribution(scores, colors, judge, out):
    metrics = [next(key for key in DIMENSIONS if key.startswith(prefix)) for prefix in ("D1_", "D3_")]
    metrics.append("overall_mean")
    models = list(colors)
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(14, max(4.6, 2.2 + .36 * len(models))),
                             layout="constrained")
    for ax, metric in zip(axes, metrics):
        values = [scores.loc[scores[MODEL].eq(model), metric].dropna().to_numpy() for model in models]
        artists = ax.boxplot(values, vert=False, widths=.52, patch_artist=True, whis=(0, 100),
                             medianprops={"color": "#17263B", "linewidth": 1.8})
        for i, (box, color, sample) in enumerate(zip(artists["boxes"], colors.values(), values), 1):
            box.set(facecolor=color, edgecolor=color, alpha=.48)
            ax.text(5.12, i, f"n={len(sample)}", va="center", fontsize=8, color="#43566a")
        ax.set(title=METRICS[metric], xlabel="Final score", xlim=(.95, 5.52), xticks=range(1, 6))
        ax.grid(axis="x", alpha=.22)
    axes[0].set_yticks(range(1, len(models) + 1), models)
    axes[0].invert_yaxis()
    fig.suptitle(f"Score distributions  |  Judge: {judge}  |  All available requirements")
    scores[KEY + metrics].to_csv(out / "10_score_distribution.csv", index=False, encoding="utf-8-sig")
    save(fig, out, "10_score_distribution")


def input_path(explicit, stem):
    if explicit is not None:
        return explicit
    folders = dict.fromkeys([Path.cwd(), Path(__file__).resolve().parent,
                             Path.home() / "Desktop" / "gpt_ui_judge_results_codellama_all" / "merged_judge_results_with_gpt"])
    names = [stem + ".xlsx", stem.replace("_", "-") + ".xlsx", stem + ".csv", stem.replace("_", "-") + ".csv"]
    for folder in folders:
        matches = [folder / name for name in names if (folder / name).is_file()]
        if len(matches) == 1:
            return matches[0]
        if matches:
            break
    raise ValueError(f"Could not identify a unique file for {stem}. Specify both input paths.")


def main():
    parser = argparse.ArgumentParser(description="Plot five GUI dimensions, overall scores, paired differences and variation across three rounds.")
    parser.add_argument("all_runs", type=Path, nargs="?", help="Path to judge-all-runs.xlsx")
    parser.add_argument("final", type=Path, nargs="?", help="Path to judge-final.xlsx")
    parser.add_argument("--judge", help="Judge name, required when multiple judges are present")
    parser.add_argument("--reference", help="Exact GPT reference name in the evaluated_model column")
    parser.add_argument("--models", nargs="+", help="Plot only these models. The reference is included automatically when --reference is set.")
    parser.add_argument("--case", type=int, nargs="+", default=[], help="Also plot comparisons for the specified requirement IDs")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "judge_plots", help="Plot output directory")
    args = parser.parse_args()

    final_path = input_path(args.final, "judge_final")
    all_path = input_path(args.all_runs, "judge_all_runs")
    models = args.models
    if models and args.reference:
        models = [*models, args.reference]
    judge, scores, runs = load_scores(all_path, final_path, args.judge, models)
    names = sorted(scores[MODEL].unique())
    reference = args.reference
    if reference is None:
        gpt_names = [name for name in names if name.lower().startswith("gpt")]
        if len(gpt_names) == 1 and len(names) > 1:
            reference = gpt_names[0]
        else:
            print("No unique GPT reference found. Specify one with --reference.")
    if reference is not None and reference not in names:
        raise ValueError(f"Reference {reference} not found in the final model column. Available models: {names}")
    missing_cases = set(args.case) - set(scores[REQ])
    if missing_cases:
        raise ValueError(f"No final results for these requirements: {sorted(missing_cases)}")

    palette = list(plt.get_cmap("tab20").colors)[::2] + list(plt.get_cmap("tab20").colors)[1::2]
    colors = {model: palette[i % len(palette)] for i, model in enumerate(names)}
    if reference is not None:
        colors[reference] = "#17263B"
    args.out.mkdir(parents=True, exist_ok=True)
    plot_requirements(scores, colors, reference, judge, args.out)
    if reference is not None:
        plot_paired_gap(scores, colors, reference, judge, args.out)
    plot_stability(runs, judge, args.out)
    plot_score_distribution(scores, colors, judge, args.out)
    for req in args.case:
        plot_case(scores, runs, req, colors, judge, args.out)
    print(f"Judge: {judge}. Models: {len(names)}. Pages: {len(scores)}.")
    print(f"Plots saved to {args.out.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
