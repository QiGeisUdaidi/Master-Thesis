from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DESKTOP = Path.home() / "Desktop"
MODELS = [
    "gemma3_4b", "gemma3_12b", "gemma-4-31b-it", "gpt-5.6",
    "llama3.1_8b", "llama3.2_3b", "qwen2.5-coder_3b",
    "qwen2.5-coder_7b", "qwen2.5-coder_14b", "qwen3-30b-a3b-instruct-2507",
]
JUDGES = ["GPT", "Gemini", "Claude"]
SCORES = ["D1", "D2", "D3", "D4", "D5", "Overall"]
FIELDS = ["layout", "requirement_coverage", "visual_design", "function", "usability"]
KEYS = ["slm_model", "requirement_id", "generation_id"]
RUN_COLUMNS = ["D1_visual_organization_mean", "D2_content_fidelity_mean",
               "D3_visual_language_quality_mean", "D4_component_recognizability_mean",
               "D5_information_clarity_mean"]
COLORS = {"Human": "#4B5563", "GPT": "#4C78A8", "Gemini": "#F2A541", "Claude": "#72B7B2"}
SEED = 20261117


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def finite_score(value):
    value = pd.to_numeric(value, errors="coerce")
    return float(value) if pd.notna(value) and 1 <= value <= 5 else np.nan


def make_row(judge, model, number, scores, fingerprint, judge_model, path, status):
    digest = fingerprint.get("screenshot_sha256", "")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest.lower()):
        raise ValueError(f"Missing/invalid screenshot hash: {path}, requirement {number}")
    return {
        "judge": judge, "judge_model": judge_model, "slm_model": model,
        "requirement_id": str(int(number)), "generation_id": "sha256:" + digest,
        **dict(zip(SCORES, map(finite_score, scores))),
        "evaluation_status": status, "source_file": str(path),
        "prompt_version": fingerprint.get("prompt_version", ""),
        "prompt_sha256": fingerprint.get("prompt_sha256", ""),
        "schema_sha256": fingerprint.get("schema_sha256", ""),
    }


def first_file(folder, names):
    return next((folder / name for name in names if (folder / name).is_file()), None)


def read_judge(judge, root, audit):
    rows = []
    checkpoint_index = None
    canonical_version = None
    for model in MODELS:
        folder = root / model
        path = folder / "judge_results_complete.json"
        if path.is_file():
            data = read_json(path)
            fingerprints = {}
            for item in data["experiment"]["input_manifest"]:
                if canonical_version is None:
                    canonical_version = item.get("prompt_version")
                key = (item["model_folder"], str(int(item["requirement_number"])))
                if key in fingerprints:
                    raise ValueError(f"Ambiguous input manifest: {path}, {key}")
                fingerprints[key] = item
            for record in data["final_median_results"]:
                if record["model_folder"] != model:
                    raise ValueError(f"Folder/model mismatch in {path}")
                scores = [record[f"median_run_{field}_score"] for field in FIELDS]
                scores.append(record["median_overall_score"])
                number = str(int(record["requirement_number"]))
                rows.append(make_row(judge, model, number, scores,
                                     fingerprints[(model, number)], record["judge_model"],
                                     path, record.get("median_status", "")))
            continue
        final_path = first_file(folder, ["judge_final.xlsx", "judge-final.xlsx"])
        runs_path = first_file(folder, ["judge_all_runs.xlsx", "judge-all-runs.xlsx"])
        if not final_path or not runs_path:
            audit.append({"judge": judge, "slm_model": model,
                          "issue": "No completed JSON or final/all-run Excel pair"})
            continue
        if checkpoint_index is None:
            checkpoint_index = {}
            for checkpoint in (root / "checkpoints").rglob("requirement_*_run_*.json"):
                item = read_json(checkpoint)
                key = (item.get("model_folder"), str(item.get("requirement_number")), item.get("run"))
                checkpoint_index.setdefault(key, []).append(item)
        final = pd.read_excel(final_path)
        runs = pd.read_excel(runs_path)
        config_path = folder / "experiment_config.json"
        expected_version = (read_json(config_path).get("prompt_version")
                            if config_path.is_file() else canonical_version)
        if final.duplicated(["evaluated_model", "requirement_number"]).any():
            raise ValueError(f"Duplicate final GUI rows: {final_path}")
        for _, record in final.iterrows():
            if record.evaluated_model != model:
                raise ValueError(f"Folder/model mismatch in {final_path}")
            number, selected = str(int(record.requirement_number)), int(record.median_selected_run)
            selected_rows = runs.loc[(runs.evaluated_model == model)
                                     & (runs.requirement_number == int(number)) & (runs.run == selected)]
            if len(selected_rows) != 1:
                raise ValueError(f"Missing/duplicate selected run: {runs_path}, {number}")
            selected_row = selected_rows.iloc[0]
            scores = [selected_row[column] for column in RUN_COLUMNS] + [record.final_score]
            if not np.isclose(float(selected_row.overall_mean), float(record.final_score), atol=1e-9, rtol=0):
                raise ValueError(f"Final score/selected run mismatch: {final_path}, {number}")
            matches = []
            for candidate in checkpoint_index.get((model, number, selected), []):
                candidate_scores = [candidate.get(field + "_score") for field in FIELDS]
                candidate_scores.append(candidate.get("overall_score"))
                if (candidate.get("judge_model") == record.judge_model
                        and candidate.get("prompt_version") == expected_version
                        and np.allclose(np.array(candidate_scores, dtype=float),
                                        np.array(scores, dtype=float), atol=1e-9, rtol=0, equal_nan=True)):
                    matches.append(candidate)
            identities = {json.dumps(c.get("input_fingerprint"), sort_keys=True) for c in matches}
            if len(identities) != 1:
                audit.append({"judge": judge, "slm_model": model, "requirement_id": number,
                              "issue": "Excel GUI excluded: no unambiguous matching checkpoint identity"})
                continue
            rows.append(make_row(judge, model, number, scores, matches[0]["input_fingerprint"],
                                 record.judge_model, final_path, record.get("median_status", "")))
    if not rows:
        raise ValueError(f"No usable scores for {judge}: {root}")
    frame = pd.DataFrame(rows)
    if frame.duplicated(KEYS).any():
        raise ValueError(f"Duplicate GUI identities for {judge}; historical snapshots are not pooled")
    if frame.judge_model.nunique() != 1:
        raise ValueError(f"Mixed judge models in {root}: {frame.judge_model.unique().tolist()}")
    print(f"{judge}: {len(frame)} GUIs; {frame.judge_model.iloc[0]}", flush=True)
    return frame


def read_human(directory, retained_path):
    human = pd.read_csv(retained_path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    required = ["gui_code", *KEYS, *["human_" + score for score in SCORES]]
    if set(required) - set(human):
        raise ValueError(f"Missing retained human columns: {retained_path}")
    human = human[required].copy()
    if human.duplicated(KEYS).any() or human.gui_code.duplicated().any():
        raise ValueError("Duplicate retained human GUI identities")
    mapping_path = directory / "Manual_Evolution_GUI_mapping.csv"
    if not mapping_path.exists():
        mapping_path, = directory.glob("Manual_Evolution_GUI???.csv")
    mapping = pd.read_csv(mapping_path, dtype=str,
                          encoding="utf-8-sig", keep_default_na=False)
    mapping = mapping.rename(columns={"gui_id": "gui_code", "model_folder": "slm_model"})
    identifiers = ["gui_code", "slm_model", "requirement_id"]
    verified = human[identifiers].merge(mapping[identifiers], how="outer", on=identifiers,
                                        indicator=True, validate="one_to_one")
    if not verified._merge.eq("both").all():
        raise ValueError("Raw human mapping differs from the retained consensus identities")
    rating_files = sorted(directory.glob("Manual_Evolution_rating_summary_*.csv"))
    if not rating_files:
        rating_files = sorted(directory.glob("Manual_Evolution_????_*.csv"))
    if len(rating_files) != 1:
        raise ValueError("Expected exactly one dated raw human rating summary")
    ratings = pd.read_csv(rating_files[0], dtype=str, encoding="utf-8-sig", keep_default_na=False)
    if ratings.duplicated(["evaluator_id", "gui_id"]).any():
        raise ValueError("Repeated evaluator/GUI ratings")
    raw = pd.to_numeric(ratings.overall_score, errors="coerce")
    ratings["score"] = raw.where(ratings.overall_status.eq("complete") & raw.between(1, 5))
    totals = ratings.groupby("gui_id").score.agg(["size", "count", "median"])
    consensus = totals["median"].where(totals["size"].eq(3) & totals["count"].eq(3))
    if not np.allclose(pd.to_numeric(human.human_Overall, errors="coerce"),
                       human.gui_code.map(consensus), equal_nan=True, rtol=0, atol=1e-9):
        raise ValueError("Raw human totals have changed; regenerate the retained human consensus first")
    for score in SCORES:
        human["Human_" + score] = human.pop("human_" + score).map(finite_score)
    print(f"Human: {len(human)} GUIs; D1-D5 from retained consensus; raw totals and mapping verified", flush=True)
    return human


def icc_a1(x, y):
    z = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    n, k = z.shape
    if n < 3 or not np.isfinite(z).all():
        return np.nan
    mean, rows, cols = z.mean(), z.mean(axis=1), z.mean(axis=0)
    msr = k * np.sum((rows - mean) ** 2) / (n - 1)
    msc = n * np.sum((cols - mean) ** 2) / (k - 1)
    mse = np.sum((z - rows[:, None] - cols[None, :] + mean) ** 2) / ((n - 1) * (k - 1))
    denominator = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / denominator) if denominator > 1e-12 else np.nan


def rho(x, y):
    if len(x) < 3 or len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return np.nan
    return float(spearmanr(x, y).statistic)


def pair_metrics(frame, reference, compared, dimension, bootstrap, seed):
    x = frame[reference + "_" + dimension].to_numpy(float)
    y = frame[compared + "_" + dimension].to_numpy(float)
    result = {"reference": reference, "compared": compared, "Dimension": dimension,
              "N_GUI": len(x), "N_Requirements": frame.requirement_id.nunique(),
              "ICC_A1": icc_a1(x, y), "Spearman_rho": rho(x, y),
              "MAE": float(np.mean(abs(y - x))) if len(x) else np.nan,
              "RMSE": float(np.sqrt(np.mean((y - x) ** 2))) if len(x) else np.nan,
              "Bias_compared_minus_reference": float(np.mean(y - x)) if len(x) else np.nan}
    groups = list(frame.groupby("requirement_id", sort=True).indices.values())
    estimates = {"ICC_A1": [], "Spearman_rho": []}
    rng = np.random.default_rng(seed)
    if len(groups) >= 2:
        for _ in range(bootstrap):
            indices = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
            a, b = x[indices], y[indices]
            for key, function in [("ICC_A1", icc_a1), ("Spearman_rho", rho)]:
                if np.isfinite(result[key]):
                    estimate = function(a, b)
                    if np.isfinite(estimate):
                        estimates[key].append(estimate)
    for key, values in estimates.items():
        low, high = np.percentile(values, [2.5, 97.5]) if len(values) > 20 else [np.nan, np.nan]
        result.update({key + "_CI_low": low, key + "_CI_high": high,
                       key + "_bootstrap_valid": len(values)})
    result["Bootstrap_requested"] = bootstrap
    result["Bootstrap_seed"] = seed
    return result


def common_valid(frame, sources, dimension):
    return frame.dropna(subset=[source + "_" + dimension for source in sources]).reset_index(drop=True)


def dimension_means(frame, sources):
    rows = []
    for score in SCORES:
        valid = common_valid(frame, sources, score)
        for source in sources:
            rows.append({"source": source, "Dimension": score, "N_GUI": len(valid),
                         "Mean": valid[source + "_" + score].mean()})
    return pd.DataFrame(rows)


def balanced_model_scores(frame, sources):
    valid = common_valid(frame, sources, "Overall")
    counts = valid.groupby(["requirement_id", "slm_model"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=MODELS, fill_value=0)
    common = list(counts.index[counts.eq(1).all(axis=1)])
    panel = valid.loc[valid.requirement_id.isin(common)]
    result = pd.DataFrame({"slm_model": MODELS})
    result["N_Common_Requirements"] = len(common)
    for source in sources:
        means = panel.groupby("slm_model")[source + "_Overall"].mean()
        result[source + "_Mean"] = result.slm_model.map(means)
        result[source + "_Rank"] = result[source + "_Mean"].rank(ascending=False, method="average")
    return result, common


def save_figure(fig, output, filename):
    fig.savefig(output / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_means(table, sources, output, filename, title):
    fig, ax = plt.subplots(figsize=(9, 5))
    width = .8 / len(sources)
    x = np.arange(len(SCORES))
    for i, source in enumerate(sources):
        rows = table.loc[table.source == source].set_index("Dimension").reindex(SCORES)
        ax.bar(x + (i - (len(sources) - 1) / 2) * width, rows.Mean,
               width=width, color=COLORS[source], label=source)
    ax.set(xticks=x, xticklabels=SCORES, ylim=(0, 5.2), ylabel="Mean UI score", title=title)
    ax.legend(frameon=False, ncol=len(sources))
    save_figure(fig, output, filename)


def plot_scatters(frame, pairs, output, filename, title):
    fig, axes = plt.subplots(1, len(pairs), figsize=(15, 5), squeeze=False)
    for ax, (reference, compared) in zip(axes.flat, pairs):
        x, y = frame[reference + "_Overall"], frame[compared + "_Overall"]
        ax.scatter(x, y, s=15, alpha=.55, color=COLORS[compared], edgecolors="none")
        ax.plot([1, 5], [1, 5], "--", color="gray", lw=1)
        ax.set(xlim=(.95, 5.05), ylim=(.95, 5.05), xlabel=reference, ylabel=compared)
        ax.set_aspect("equal", adjustable="box")
        mae = float(np.mean(abs(y - x))) if len(x) else np.nan
        ax.set_title(f"N={len(x)} | rho={rho(x, y):.3f} | MAE={mae:.3f}", fontsize=10)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .93))
    save_figure(fig, output, filename)


def plot_model_means(table, sources, output, filename, title):
    fig, ax = plt.subplots(figsize=(12, 7))
    width = .8 / len(sources)
    y = np.arange(len(table))
    for i, source in enumerate(sources):
        ax.barh(y + (i - (len(sources) - 1) / 2) * width, table[source + "_Mean"],
                height=width, color=COLORS[source], label=source)
    ax.set(yticks=y, yticklabels=table.slm_model, xlim=(0, 5.2), xlabel="Mean Overall UI score",
           title=title + f"\nBalanced panel: {int(table.N_Common_Requirements.iloc[0])} common requirements")
    ax.invert_yaxis()
    ax.legend(frameon=False, ncol=len(sources), loc="lower right")
    fig.tight_layout()
    save_figure(fig, output, filename)


def plot_human_metrics(metrics, output):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    x, width = np.arange(len(SCORES)), .24
    for ax, key, title in zip(axes.flat, ["ICC_A1", "Spearman_rho", "MAE", "RMSE"],
                              ["Absolute agreement ICC(A,1)", "Spearman rank association", "MAE", "RMSE"]):
        for i, source in enumerate(JUDGES):
            data = metrics.loc[metrics.compared == source].set_index("Dimension").reindex(SCORES)
            pos = x + (i - 1) * width
            ax.bar(pos, data[key], width=width, label=source, color=COLORS[source])
            if key in ("ICC_A1", "Spearman_rho"):
                for p, lo, hi in zip(pos, data[key + "_CI_low"], data[key + "_CI_high"]):
                    if np.isfinite(lo) and np.isfinite(hi):
                        ax.plot([p, p], [lo, hi], color="#222222", lw=1)
                        ax.plot([p, p], [lo, hi], "_", color="#222222", ms=5)
        ax.set(xticks=x, xticklabels=SCORES, title=title)
        ax.axhline(0, color="gray", lw=.6)
        if key == "Spearman_rho":
            ax.set_ylim(-1.05, 1.05)
    axes[0, 0].legend(frameon=False, ncol=3, fontsize=9)
    fig.suptitle("Three LLM judges vs. Human | Same valid GUIs within each dimension\n"
                 "Whiskers: 95% requirement-cluster bootstrap intervals", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .92))
    save_figure(fig, output, "human_llm_agreement_metrics.png")


def plot_ranks(table, sources, output):
    fig, ax = plt.subplots(figsize=(14, 7))
    palette = plt.cm.tab10(np.arange(len(table)))
    for i, row in table.iterrows():
        ax.plot(range(len(sources)), [row[source + "_Rank"] for source in sources],
                marker="o", lw=1.5, color=palette[i], label=row.slm_model)
    ax.set(xticks=range(len(sources)), xticklabels=sources,
           yticks=range(1, len(MODELS) + 1), ylim=(len(MODELS) + .5, .5),
           ylabel="Rank (1 is best)", title="Human and three LLM judges: ranking the evaluated models\n"
           f"Balanced panel: {int(table.N_Common_Requirements.iloc[0])} common requirements")
    ax.grid(axis="y", color="#E5E8EB")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    save_figure(fig, output, "human_three_llm_model_ranks.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpt-dir", type=Path, default=DESKTOP / "gpt_ui_judge_results_codellama_all")
    parser.add_argument("--gemini-dir", type=Path, default=DESKTOP / "gemini-ui-judge")
    parser.add_argument("--claude-dir", type=Path, default=DESKTOP / "claud-ui-judge")
    human_dir = DESKTOP / "human_ratings"
    if not human_dir.exists():
        matches = list(DESKTOP.glob("Manual_Evolution_GUI.csv"))
        if len(matches) == 1:
            human_dir = matches[0].parent
    parser.add_argument("--human-dir", type=Path, default=human_dir)
    parser.add_argument("--human-summary", type=Path,
                        default=DESKTOP / "gpt_human_llm_agreement_analysis" / "paired_scores.csv")
    parser.add_argument("--output-dir", type=Path, default=DESKTOP / "Three_models_analysis")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap < 0:
        raise ValueError("--bootstrap must be nonnegative")
    roots = dict(zip(JUDGES, [args.gpt_dir, args.gemini_dir, args.claude_dir]))
    for source in [*roots.values(), args.human_dir]:
        if args.output_dir.resolve() == source.resolve():
            raise ValueError("Choose an output directory separate from the source data")
    audit = []
    scores = pd.concat([read_judge(judge, root, audit) for judge, root in roots.items()], ignore_index=True)
    human = read_human(args.human_dir, args.human_summary)
    wide = None
    for judge in JUDGES:
        part = scores.loc[scores.judge == judge, KEYS + SCORES].rename(
            columns={score: judge + "_" + score for score in SCORES})
        wide = part if wide is None else wide.merge(part, on=KEYS, how="outer", validate="one_to_one")
    present = wide[[judge + "_Overall" for judge in JUDGES]].notna().all(axis=1)
    for _, row in wide.loc[~present, KEYS].iterrows():
        audit.append({**row.to_dict(), "issue": "Not a shared valid Overall GUI across all three judges"})
    common = scores.loc[scores.judge == JUDGES[0], KEYS].copy()
    for judge in JUDGES[1:]:
        common = common.merge(scores.loc[scores.judge == judge, KEYS], on=KEYS, validate="one_to_one")
    llm = common.merge(wide, on=KEYS, validate="one_to_one")
    joint = human.merge(llm, on=KEYS, how="inner", validate="one_to_one")
    missing_human = human.merge(common, on=KEYS, how="left", indicator=True)
    for _, row in missing_human.loc[missing_human._merge == "left_only", ["gui_code", *KEYS]].iterrows():
        audit.append({**row.to_dict(), "issue": "Human GUI has no identity match across all three judges"})
    if llm.empty or joint.empty:
        raise ValueError("No common identities; inspect source screenshot hashes and human mapping")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    save_csv = lambda table, name: table.to_csv(output / name, index=False, encoding="utf-8-sig")
    save_csv(scores, "all_judge_scores.csv")
    save_csv(llm, "three_llm_matched_scores.csv")
    save_csv(joint, "human_three_llm_matched_scores.csv")
    save_csv(pd.DataFrame(audit, columns=["judge", *KEYS, "gui_code", "issue"]), "data_audit.csv")
    coverage = scores.groupby(["judge", "judge_model", "slm_model"]).size().rename("N_GUI").reset_index()
    save_csv(coverage, "source_coverage.csv")
    metrics, human_metrics = [], []
    all_sources = ["Human", *JUDGES]
    for d, dimension in enumerate(SCORES):
        valid = common_valid(llm, JUDGES, dimension)
        for pair_index, (a, b) in enumerate(combinations(JUDGES, 2)):
            metrics.append(pair_metrics(valid, a, b, dimension, args.bootstrap, SEED + d * 10 + pair_index))
        valid = common_valid(joint, all_sources, dimension)
        for i, judge in enumerate(JUDGES):
            human_metrics.append(pair_metrics(valid, "Human", judge, dimension,
                                               args.bootstrap, SEED + 100 + d * 10 + i))
    metrics, human_metrics = pd.DataFrame(metrics), pd.DataFrame(human_metrics)
    save_csv(metrics, "llm_pairwise_metrics.csv")
    save_csv(human_metrics, "human_llm_agreement_metrics.csv")
    means, human_means = dimension_means(llm, JUDGES), dimension_means(joint, all_sources)
    save_csv(means, "llm_dimension_means.csv")
    save_csv(human_means, "human_llm_dimension_means.csv")
    model_means, llm_requirements = balanced_model_scores(llm, JUDGES)
    joint_means, human_requirements = balanced_model_scores(joint, all_sources)
    save_csv(model_means, "llm_evaluated_model_scores.csv")
    save_csv(joint_means, "human_llm_evaluated_model_scores.csv")
    valid_llm = common_valid(llm, JUDGES, "Overall")
    valid_human = common_valid(joint, all_sources, "Overall")
    fig, ax = plt.subplots(figsize=(7, 5))
    boxes = ax.boxplot([valid_llm[judge + "_Overall"] for judge in JUDGES],
                       tick_labels=JUDGES, patch_artist=True)
    for patch, judge in zip(boxes["boxes"], JUDGES):
        patch.set_facecolor(COLORS[judge])
        patch.set_alpha(.7)
    ax.set(ylabel="Overall UI score", ylim=(.8, 5.2),
           title=f"Three LLM judges: score distributions | Same {len(valid_llm)} GUIs")
    save_figure(fig, output, "llm_overall_distributions.png")
    plot_means(means, JUDGES, output, "llm_dimension_means.png", "Three LLM judges: dimension means")
    plot_scatters(valid_llm, list(combinations(JUDGES, 2)), output,
                  "llm_pairwise_scatter.png", "Three LLM judges: paired Overall scores")
    plot_model_means(model_means, JUDGES, output, "llm_evaluated_model_scores.png", "Three judges: evaluated-model scores")
    plot_scatters(valid_human, [("Human", judge) for judge in JUDGES], output,
                  "human_three_llm_scatter.png", "Human vs. three LLM judges: same matched Overall sample")
    plot_human_metrics(human_metrics, output)
    plot_means(human_means, all_sources, output, "human_three_llm_dimension_means.png",
               "Human and three LLM judges: dimension means")
    plot_model_means(joint_means, all_sources, output, "human_three_llm_model_scores.png",
                     "Human and three judges: evaluated-model scores")
    plot_ranks(joint_means, all_sources, output)
    summary = {
        "judge_models": scores.groupby("judge").judge_model.unique().map(list).to_dict(),
        "source_roots": {judge: str(root) for judge, root in roots.items()},
        "human_raw_directory": str(args.human_dir), "retained_human_dimensions": str(args.human_summary),
        "shared_llm_GUI": len(llm), "valid_shared_llm_Overall_GUI": len(valid_llm),
        "matched_human_GUI": len(joint), "valid_shared_human_Overall_GUI": len(valid_human),
        "balanced_llm_requirement_ids": llm_requirements,
        "balanced_human_requirement_ids": human_requirements,
        "bootstrap_unit": "requirement_id (all models within each requirement travel together)",
        "bootstrap_replicates": args.bootstrap, "random_seed": SEED,
        "human_consensus": "Original retained D1-D5; raw total verified; missing totals remain missing",
        "rubric_hashes": {key: scores[key].unique().tolist() for key in
                           ["prompt_version", "prompt_sha256", "schema_sha256"]},
        "notes": ["Only canonical per-model results are loaded; historical experiment folders are not pooled.",
                  "Excel-only scores are linked to matching selected-run checkpoint identities.",
                  "All three judges share the same valid sample for each metric/dimension.",
                  "Between-judge scores do not establish which judge is objectively correct.",
                  "No API/model calls are made by this script."]
    }
    (output / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Shared LLM GUIs: {len(llm)}; matched human GUIs: {len(joint)}; valid Overall: {len(valid_human)}", flush=True)
    print(f"Saved 9 PNG charts, 11 CSV tables and run_summary.json to {output}", flush=True)


if __name__ == "__main__":
    main()
