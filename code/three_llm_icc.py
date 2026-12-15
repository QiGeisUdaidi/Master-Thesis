from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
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
COLORS = {"Human": "#303840", "GPT": "#3275AC", "Gemini": "#D48434", "Claude": "#38927A"}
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



def icc_a1(values):
    z = np.asarray(values, dtype=float)
    n, k = z.shape
    if n < 3 or k < 2 or not np.isfinite(z).all():
        return np.nan
    mean, rows, cols = z.mean(), z.mean(axis=1), z.mean(axis=0)
    msr = k * np.sum((rows - mean)**2) / (n - 1)
    msc = n * np.sum((cols - mean)**2) / (k - 1)
    mse = np.sum((z - rows[:, None] - cols[None, :] + mean)**2) / ((n - 1)*(k - 1))
    denominator = msr + (k - 1)*mse + k*(msc - mse)/n
    return float((msr - mse)/denominator) if denominator > 1e-12 else np.nan


def estimate(frame, judges, dimension, replicates, seed):
    values = frame[[j + '_' + dimension for j in judges]].to_numpy(float)
    point = icc_a1(values)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(frame.requirement_id.to_numpy() == r)
              for r in frame.requirement_id.unique()]
    boot = []
    for _ in range(replicates):
        sample = np.concatenate([groups[i] for i in rng.integers(0, len(groups), size=len(groups))])
        boot.append(icc_a1(values[sample]))
    finite = np.asarray(boot)[np.isfinite(boot)]
    low, high = np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)
    return {'comparison': ' / '.join(judges), 'dimension': dimension,
            'n_gui': len(frame), 'n_requirements': len(groups), 'n_judges': len(judges),
            'ICC_A1': point, 'CI95_low': low, 'CI95_high': high,
            'bootstrap_valid': len(finite)}


def draw(table, comparisons, path, title):
    fig, ax = plt.subplots(figsize=(12, 6), layout='constrained')
    width = .75 / len(comparisons)
    x = np.arange(len(SCORES))
    palette = ['#3275AC', '#D48434', '#38927A']
    for i, comparison in enumerate(comparisons):
        part = table[table.comparison.eq(comparison)].set_index('dimension').reindex(SCORES)
        pos = x + (i-(len(comparisons)-1)/2)*width
        ax.bar(pos, part.ICC_A1, width, label=comparison, color=palette[i])
        for px, (_, row) in zip(pos, part.iterrows()):
            if np.isfinite(row.CI95_low) and np.isfinite(row.CI95_high):
                ax.vlines(px, row.CI95_low, row.CI95_high, color='#222222', lw=1)
                ax.hlines([row.CI95_low, row.CI95_high], px-width*.14, px+width*.14,
                          color='#222222', lw=1)
            if np.isfinite(row.ICC_A1):
                ax.annotate(f'{row.ICC_A1:.3f}', (px, row.ICC_A1), xytext=(0, 5 if row.ICC_A1>=0 else -13),
                            textcoords='offset points', ha='center', fontsize=8)
    counts = table.groupby('dimension').n_gui.first()
    ax.set_xticks(x, [f'{d}\n(n={counts[d]})' for d in SCORES])
    finite = table[['ICC_A1','CI95_low','CI95_high']].to_numpy(float)
    lower = min(-.05, np.nanmin(finite)-.12) if np.isfinite(finite).any() else -.05
    ax.set(ylim=(lower, 1.15), ylabel='Absolute-agreement ICC(A,1)',
           title=title+'\nWhiskers: 95% requirement-cluster bootstrap intervals')
    ax.axhline(0, color='gray', lw=.8)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(loc='upper center', ncols=len(comparisons), frameon=False)
    fig.savefig(path, dpi=220, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpt-dir', type=Path, default=DESKTOP/'gpt_ui_judge_results_codellama_all')
    parser.add_argument('--gemini-dir', type=Path, default=DESKTOP/'gemini-ui-judge')
    parser.add_argument('--claude-dir', type=Path, default=DESKTOP/'claud-ui-judge')
    parser.add_argument('--output-dir', type=Path, default=DESKTOP/'three_llm_icc')
    parser.add_argument('--bootstrap', type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error('--bootstrap must be at least 100')
    roots = dict(zip(JUDGES, [args.gpt_dir, args.gemini_dir, args.claude_dir]))
    if any(args.output_dir.resolve() == r.resolve() or r.resolve() in args.output_dir.resolve().parents
           for r in roots.values()):
        parser.error('Output directory must be outside source result directories')
    audit, frames = [], []
    for judge, root in roots.items():
        frames.append(read_judge(judge, root, audit))
    scores = pd.concat(frames, ignore_index=True)
    wide = None
    for judge in JUDGES:
        part = scores[scores.judge.eq(judge)][KEYS+SCORES].rename(columns={s:judge+'_'+s for s in SCORES})
        wide = part if wide is None else wide.merge(part, on=KEYS, how='inner', validate='one_to_one')
    if wide.empty:
        raise ValueError('No shared GUI identities across the three judges')
    results = []
    comparisons = [*combinations(JUDGES, 2), tuple(JUDGES)]
    for d, dimension in enumerate(SCORES):
        valid = wide.dropna(subset=[j+'_'+dimension for j in JUDGES])
        if len(valid) < 3:
            raise ValueError(f'Insufficient shared scores: {dimension}')
        for i, judges in enumerate(comparisons):
            results.append(estimate(valid, judges, dimension, args.bootstrap, SEED+d*10+i))
    table = pd.DataFrame(results)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [('icc_values',table), ('matched_gui_scores',wide), ('source_scores',scores),
                        ('data_audit',pd.DataFrame(audit,columns=['judge',*KEYS,'issue']))]:
        data.to_csv(out/(name+'.csv'), index=False, encoding='utf-8-sig')
    draw(table, [' / '.join(p) for p in comparisons[:3]], out/'pairwise_llm_icc.png',
         'Direct pairwise agreement between GPT, Gemini and Claude')
    draw(table, [' / '.join(JUDGES)], out/'joint_three_llm_icc.png',
         'Joint agreement across all three LLM judges (single-rating ICC)')
    metadata = {'judge_models':scores.groupby('judge').judge_model.first().to_dict(),
        'source_roots':{j:str(r) for j,r in roots.items()}, 'shared_gui':len(wide),
        'ICC':'Two-way absolute-agreement, single-rating ICC(A,1); k=2 pairwise, k=3 joint',
        'bootstrap_replicates':args.bootstrap,'seed':SEED,
        'bootstrap_unit':'Requirement ID; all evaluated models within each requirement sampled together',
        'matching':'Evaluated model + requirement ID + saved screenshot SHA256',
        'missing_policy':'Same three-judge complete cases within each dimension; no imputation',
        'notes':['Saved final selected-run dimensions and final total; no reaggregation of raw runs.',
                 'No human scores or API calls. ICC measures agreement, not correctness.',
                 'Joint ICC is computed directly from the n-by-3 score matrix, not mean pairwise ICC.']}
    (out/'run_summary.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print(table[['comparison','dimension','n_gui','ICC_A1']].to_string(index=False))
    print(f'Saved 2 PNG, 4 CSV and run_summary.json to {out}',flush=True)


if __name__ == '__main__':
    main()
