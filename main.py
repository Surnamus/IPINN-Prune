import os
import re
import csv
import glob
import torch
import torch.nn as nn
from cfdsolver import generategrid

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False


class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
        nn.Linear(2, 20), nn.Tanh(),
        nn.Linear(20, 20), nn.Tanh(),
        nn.Linear(20, 20), nn.Tanh(),
        nn.Linear(20, 20), nn.Tanh(),
        nn.Linear(20, 20), nn.Tanh(),
        nn.Linear(20, 20), nn.Tanh(),
        nn.Linear(20, 20), nn.Tanh(),
        nn.Linear(20, 20), nn.Tanh(),
        nn.Linear(20, 1)
        )

    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        return self.net(inputs)


IPINN = PINN  # the inverse models use the exact same architecture

CHECKPOINT_DIR = "checkpoints"
CSV_DIR = "results_csv"

# Known ground-truth viscosity for this Burgers benchmark.
NU_TRUE = 0.01 / torch.pi


def load_checkpoint(path, model, device):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Run the corresponding training script first."
        )
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint


X_RANGE = (-1.0, 1.0)
T_RANGE = (0.0, 3.0 / torch.pi)


def sample_random_points(n_points, device, x_range=X_RANGE, t_range=T_RANGE):
    x_lo, x_hi = x_range
    t_lo, t_hi = t_range
    rand_x = x_lo + (x_hi - x_lo) * torch.rand(n_points, 1, device=device)
    rand_t = t_lo + (t_hi - t_lo) * torch.rand(n_points, 1, device=device)
    return rand_x, rand_t


def evaluate_model(model, x, t, label):
    with torch.no_grad():
        u_pred = model(x, t)
    print(f"  {label}: shape={tuple(u_pred.shape)}, "
          f"min={u_pred.min().item():.4f}, max={u_pred.max().item():.4f}, mean={u_pred.mean().item():.4f}")
    return u_pred


def find_finished_variants(pattern):
    """Glob checkpoints matching `pattern` under CHECKPOINT_DIR, keeping only
    the FINISHED, non-intermediate saves (per-step checkpoints have '_step'
    in the filename and are skipped)."""
    paths = glob.glob(os.path.join(CHECKPOINT_DIR, pattern))
    return sorted(p for p in paths if "_step" not in os.path.basename(p))


def parse_model1_name(path):
    m = re.search(r"sparsity([0-9.]+)_angle([0-9.]+)", os.path.basename(path))
    if not m:
        return None
    return {"sparsity": float(m.group(1).rstrip('.')), "angle": float(m.group(2).rstrip('.'))}


def parse_model2_name(path):
    m = re.search(r"sparsity([0-9.]+)", os.path.basename(path))
    if not m:
        return None
    return {"sparsity": float(m.group(1).rstrip('.'))}


def mse(a, b):
    return torch.mean((a - b) ** 2).item()


# ---------------------------------------------------------------------------
# Ground-truth error metrics — standard, named quantities only.
#   Absolute Error      AE  = |nu - nu_ref|
#   Relative Error (%)  RE% = AE / nu_ref * 100
# ---------------------------------------------------------------------------
def compute_metrics(nu_pred, nu_ref=NU_TRUE):
    abs_err = abs(nu_pred - nu_ref)
    rel_err_pct = abs_err / nu_ref * 100.0
    return {"abs_err": abs_err, "rel_err_pct": rel_err_pct}


def print_table(headers, rows, title=None):
    if title:
        print(f"\n{title}")
    if not rows:
        print("  (no entries)")
        return
    if HAS_TABULATE:
        print(tabulate(rows, headers=headers, floatfmt=".6f", tablefmt="github"))
        return
    def cell(v):
        return f"{v:.6f}" if isinstance(v, float) else str(v)
    widths = [
        max(len(str(h)), max((len(cell(r[i])) for r in rows), default=0))
        for i, h in enumerate(headers)
    ]
    def fmt_row(row):
        return "  ".join(f"{cell(v):<{w}}" for v, w in zip(row, widths))
    print(fmt_row(headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(fmt_row(row))


def write_csv(filename, headers, rows):
    os.makedirs(CSV_DIR, exist_ok=True)
    path = os.path.join(CSV_DIR, filename)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"  [csv] wrote {path}")


# Experiment orchestration and statistics live here; optimizer loops do not.
import argparse
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy import stats
from run_config import ROOT, common_parser, normalize, protocol


def write_records(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cases(args):
    for model in args.models:
        for seed in args.seeds:
            for s in ([0.] if model == 'dense' else args.sparsities):
                for angle in (args.angles if model == 'model1' else [None]):
                    arm = f'th{angle:g}' if model == 'model1' else ('m2' if model == 'model2' else model)
                    folder = args.output/f'seed{seed}'/f'{arm}_s{s:g}'
                    stem = ('model1' if model == 'model1' else 'modelbase' if model == 'dense' else 'model2')
                    suffix = '' if model == 'dense' else f'_sparsity{s}'
                    if angle is not None:
                        suffix += f'_angle{angle}'
                    yield dict(model=model, seed=seed, sparsity=s, angle=angle,
                               arm=arm, folder=folder, stem=stem, suffix=suffix)


def common_command(args, case):
    cmd = ['--seed', str(case['seed']), '--run-dir', str(case['folder']),
           '--dataset', str(args.dataset), '--device', args.device, '--arm', case['arm']]
    for name in ('steps', 'pruning_steps', 'delta', 'batch_size', 'lbfgs_iter', 'lbfgs_points'):
        cmd += ['--'+name.replace('_', '-'), str(getattr(args, name))]
    if case['model'] == 'random':
        cmd += ['--static-mask']
    if case['model'] != 'dense':
        cmd += ['--sparsity', str(case['sparsity'])]
    if case['angle'] is not None:
        cmd += ['--angle', str(case['angle'])]
    return cmd


def checkpoint_for(case, stage):
    tag = 'checkpoint' if stage == 'adam' else 'lbfgs'
    return case['folder']/'checkpoints'/f"{case['stem']}_{tag}{case['suffix']}.pt"


def validate_checkpoint(path, args, case):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if (ck.get('seed') != case['seed'] or ck.get('arm') != case['arm']
            or ck.get('protocol') != args.protocol):
        raise ValueError(f'Existing checkpoint belongs to another protocol: {path}; use a fresh --output')
    if 'model_state_dict' not in ck or not math.isfinite(float(ck['nu'])):
        raise ValueError(f'Invalid checkpoint: {path}')
    return ck


def train(args):
    for case in cases(args):
        case['folder'].mkdir(parents=True, exist_ok=True)
        # Each case and each seed has an independent path. Completed stages are reused.
        for stage in ('adam', 'lbfgs'):
            path = checkpoint_for(case, stage)
            if path.exists():
                validate_checkpoint(path, args, case)
                continue
            script = case['stem']+'.py' if stage == 'adam' else (
                'postlbfgsbase.py' if case['model'] == 'dense' else case['stem']+'lbfgs.py')
            cmd = [sys.executable, str(ROOT/script), *common_command(args, case)]
            print(f"{stage}: seed={case['seed']} {case['arm']} s={case['sparsity']}", flush=True)
            with (case['folder']/f'{stage}.log').open('a') as log:
                subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            validate_checkpoint(path, args, case)


# Previous analysis functions; signed_p uses exact DP, and aliases preserve original analysis names.
import pandas as pd
import time

SEEDS = tuple(range(2022, 2034))
SPARSITIES = tuple([i/10 for i in range(1, 10)]+[.95])
ANGLE_ARMS = ('th0', 'th45', 'th90', 'th135')
ARMS = (*ANGLE_ARMS, 'm2', 'random')

# Verbatim from experiment_config.py: result_paths
def result_paths(output):
    output = Path(output)
    if output.name == 'results_v2':
        folders = [output]
    else:
        folders = [d for d in [output/'results_v2', *output.glob('seed*/results_v2')] if d.is_dir()]
        if not folders:
            folders = [output]  # explicit legacy result folder or synthetic test data
    return sorted(p for folder in folders for p in folder.glob('*.json'))

# Verbatim from experiment_config.py: run_id
def run_id(arm, seed, sparsity):
    return f'{arm}_seed{seed}_sparsity{sparsity:g}'

# Verbatim from stats_analysis.py: holm
def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1., np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return adjusted

# Verbatim from stats_analysis.py: load_all
def load_all(directory):
    paths = result_paths(directory)
    if not paths:
        raise ValueError(f'No results in {directory}; run the experiment sweep first')
    rows = []
    for p in paths:
        row = json.loads(p.read_text())
        folder = p.parent.parent.name
        if folder.startswith('seed') and folder[4:].isdigit() and row.get('seed') != int(folder[4:]):
            raise ValueError(f'Seed metadata/directory mismatch: {p}')
        rows.append(row)
    df = pd.DataFrame(rows)
    required = {'arm', 'seed', 'sparsity', 'abs_err_lbfgs', 'stage', 'protocol'}
    if not required <= set(df):
        raise ValueError(f'Missing fields: {required-set(df)}')
    if df.duplicated(['arm', 'seed', 'sparsity']).any():
        raise ValueError('Duplicate (arm, seed, sparsity) results')
    if not df.stage.eq('lbfgs').all():
        raise ValueError('Statistics require completed LBFGS runs; smoke/train-only results are excluded')
    protocols = {json.dumps(v, sort_keys=True) for v in df.protocol}
    if len(protocols) != 1:
        raise ValueError('Cannot pool different budgets/datasets/implementations')
    if not set(df.arm) <= set((*ARMS, 'dense')) or not set(df.seed) <= set(SEEDS):
        raise ValueError('Unexpected arms/seeds')
    sparse = df[df.arm != 'dense'].copy()
    if not sparse.sparsity.isin(SPARSITIES).all():
        raise ValueError('Unexpected sparsity levels')
    errors = pd.to_numeric(sparse.abs_err_lbfgs, errors='raise')
    if not (np.isfinite(errors) & (errors >= 0)).all():
        raise ValueError('Errors must be finite and nonnegative')
    sparse['zero_error'] = errors.eq(0)
    sparse['y'] = np.log10(errors.clip(lower=np.finfo(float).tiny))
    return sparse, df

# Verbatim from stats_analysis.py: paired_wide
def paired_wide(df, arms):
    # No pivot_table averaging: duplicates are a design error.
    return df.pivot(index=['seed', 'sparsity'], columns='arm', values='y').reindex(columns=arms).dropna()

# Verbatim from stats_analysis.py: friedman
def friedman(wide):
    n, k = wide.shape
    if n < 3 or k < 3:
        return dict(n_blocks=n, n_arms=k, status='insufficient', statistic=None, p=None, kendall_W=None)
    values = wide.to_numpy()
    if np.all(values == values[:, :1]):
        statistic, p = 0., 1.
    else:
        result = stats.friedmanchisquare(*[wide[c].to_numpy() for c in wide])
        statistic, p = float(result.statistic), float(result.pvalue)
    return dict(n_blocks=n, n_arms=k, status='ok', statistic=statistic, p=p,
                kendall_W=statistic/(n*(k-1)))

# Verbatim from stats_analysis.py: contrasts
def contrasts(wide, pairs, family, omnibus=None):
    rows = []
    for a, b in pairs:
        d = (wide[a]-wide[b]).to_numpy()
        if len(d) < 3:
            continue
        nonzero = d[d != 0]
        p = 1. if not len(nonzero) else float(stats.wilcoxon(d, zero_method='wilcox', alternative='two-sided').pvalue)
        ranks = stats.rankdata(np.abs(nonzero))
        effect = 0. if not len(nonzero) else float((ranks[nonzero > 0].sum()-ranks[nonzero < 0].sum())/ranks.sum())
        rows.append(dict(family=family, a=a, b=b, n_blocks=len(d), p=p,
                         mean_diff_log10=float(d.mean()), median_diff_log10=float(np.median(d)),
                         rank_biserial=effect))
    table = pd.DataFrame(rows)
    if len(table):
        table['p_holm'] = holm(table.p)
        table['reject_h0'] = (table.p_holm < .05) & (omnibus is None or (omnibus.get('p') is not None and omnibus['p'] < .05))
        table['omnibus_gate'] = omnibus is not None
    return table

# Verbatim from stats_analysis.py: seed_bootstrap_ci
def seed_bootstrap_ci(group, n_boot=10000):
    # Resample complete seeds (all sparsities), preserving within-seed dependence.
    by_seed = [g.y.to_numpy() for _, g in group.groupby('seed')]
    if len(by_seed) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(2022)
    medians = [np.median(np.concatenate([by_seed[i] for i in rng.integers(len(by_seed), size=len(by_seed))]))
               for _ in range(n_boot)]
    return tuple(np.quantile(medians, [.025, .975]))

# Verbatim from stats_analysis.py: analyze
def analyze(directory=ROOT, output=ROOT/'statistics'):
    df, all_rows = load_all(directory)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    expected = pd.MultiIndex.from_product([SEEDS, SPARSITIES], names=['seed', 'sparsity'])
    coverage = df.pivot(index=['seed', 'sparsity'], columns='arm', values='y').reindex(index=expected, columns=ARMS)
    coverage.notna().to_csv(output/'coverage.csv')
    missing = int(coverage.isna().sum().sum())
    print(f'Complete angle blocks: {len(paired_wide(df, ANGLE_ARMS))}/{len(SEEDS)*len(SPARSITIES)}; missing arm/block cells: {missing}')
    omnis, tables = [], []
    # Four angles, all six pairwise comparisons with one Holm family.
    angle_wide = paired_wide(df, ANGLE_ARMS)
    omni = friedman(angle_wide)
    omnis.append(dict(family='angle_four', **omni))
    tables.append(contrasts(angle_wide, list(itertools.combinations(ANGLE_ARMS, 2)), 'angle_four', omni))
    # All planned ablation contrasts share a single Holm family.
    ablation_arms = (*ANGLE_ARMS, 'm2', 'random')
    w = paired_wide(df, ablation_arms)
    pairs = [('th45', 'th0'), ('th45', 'th90'), ('th45', 'th135'), ('th45', 'm2')]
    pairs += [(a, 'random') for a in (*ANGLE_ARMS, 'm2')]
    tables.append(contrasts(w, pairs, 'ablation'))
    # Sensitivity: average over sparsities, then pair the independent seeds.
    seed_means = df.groupby(['seed', 'arm']).agg(y=('y', 'mean'), n_s=('sparsity', 'nunique')).reset_index()
    seed_means = seed_means[seed_means.n_s == len(SPARSITIES)]
    independent = ANGLE_ARMS
    sw = seed_means.pivot(index='seed', columns='arm', values='y').reindex(columns=independent).dropna()
    omni = friedman(sw)
    omnis.append(dict(family='angle_seed_sensitivity', **omni))
    tables.append(contrasts(sw, list(itertools.combinations(independent, 2)), 'angle_seed_sensitivity', omni))
    pd.DataFrame(omnis).to_csv(output/'friedman.csv', index=False)
    usable = [t for t in tables if len(t)]
    (pd.concat(usable, ignore_index=True) if usable else pd.DataFrame()).to_csv(output/'wilcoxon_holm.csv', index=False)
    summaries = []
    for (arm, sparsity), g in df.groupby(['arm', 'sparsity']):
        lo, hi = seed_bootstrap_ci(g)
        summaries.append(dict(arm=arm, sparsity=sparsity, n_seeds=g.seed.nunique(),
                              median_log10_abs_err=g.y.median(), ci_lo=lo, ci_hi=hi))
    pd.DataFrame(summaries).to_csv(output/'summary_by_sparsity.csv', index=False)
    cols = [c for c in ('nnz', 'real_sparsity', 'dense_B', 'ideal_B', 'csr_B', 'mask_B',
                        'model_and_masks_B', 'checkpoint_B', 'gpu_peak_allocated_B',
                        'gpu_peak_reserved_B', 'training_seconds') if c in all_rows]
    if cols:
        all_rows.groupby(['arm', 'sparsity'])[cols].mean().to_csv(output/'footprint.csv')
    diagnostics = [c for c in ('arm', 'seed', 'sparsity', 'turnover', 'growth_events',
                                'pruned_max_abs_after_lbfgs', 'reused_from') if c in df]
    df[diagnostics].to_csv(output/'mask_diagnostics.csv', index=False)
    report = dict(missing_cells=missing, zero_errors=int(df.zero_error.sum()),
                  interpretation='Failure to reject H0 is not proof of no angle effect. Blocks sharing a seed may be dependent; consult seed sensitivity. Friedman p uses an asymptotic approximation.',
                  omnibus=omnis)
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(pd.DataFrame(omnis).to_string(index=False))
    return report

previous_block_analysis = analyze

# Exact signed-rank implementation: same conditional sign-enumeration test, efficient rank-sum dynamic programming
def signed_p(values, alternative='two-sided'):
    """Exact sign-enumeration p-value using rank-sum counts instead of 2**n rows.

    Zeros are discarded, absolute ties use average ranks, and inclusive tails
    match the previous exhaustive test. Doubled ranks are integral, so Python
    integer subset counts preserve the exact conditional null distribution.
    """
    if alternative not in ('two-sided', 'less', 'greater'):
        raise ValueError('Invalid alternative')
    values = np.asarray(values, float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError('Require a finite one-dimensional paired difference vector')
    values = values[values != 0]
    if not len(values):
        return 1.
    ranks2 = np.rint(2 * stats.rankdata(np.abs(values))).astype(int)
    counts = [1]
    for rank in ranks2:
        rank = int(rank)
        counts.extend([0] * rank)
        for total in range(len(counts) - 1, rank - 1, -1):
            counts[total] += counts[total - rank]
    observed = int(ranks2[values > 0].sum())
    denominator = 1 << len(values)
    lower = sum(counts[:observed + 1]) / denominator
    upper = sum(counts[observed:]) / denominator
    return lower if alternative == 'less' else upper if alternative == 'greater' else min(1., 2 * min(lower, upper))

# Verbatim from final_analysis.py: paired_summary
def paired_summary(values):
    rng = np.random.default_rng(2022)
    draws = rng.choice(values, size=(20000, len(values)), replace=True)
    lo, hi = np.quantile(np.median(draws, axis=1), [.025, .975])
    nonzero = values[values != 0]
    ranks = stats.rankdata(np.abs(nonzero))
    effect = 0. if not len(nonzero) else float((ranks[nonzero > 0].sum()-ranks[nonzero < 0].sum())/ranks.sum())
    return dict(n_seeds=len(values), median_log10_ratio=float(np.median(values)),
                median_error_ratio=float(10**np.median(values)), ratio_ci95_lo=float(10**lo),
                ratio_ci95_hi=float(10**hi), rank_biserial=effect)

# Verbatim from final_analysis.py: finalize
def finalize(results, criteria_path, pilot_source, analysis_output=None, skip_power=False):
    criteria = json.loads(criteria_path.read_text())
    out = analysis_output or results/'final_statistics';out.mkdir(parents=True,exist_ok=True)
    (out/'criteria.json').write_text(json.dumps(criteria, indent=2))
    df, all_rows = load_all(results)
    expected = {(a, seed, s) for a in ARMS for seed in SEEDS for s in SPARSITIES}
    actual = set(zip(df.arm, df.seed, df.sparsity))
    if actual != expected:
        raise ValueError(f'Incomplete design: missing {len(expected-actual)}, unexpected {len(actual-expected)}')
    sizes = pd.read_csv(results/'results_csv'/'final_model_sizes.csv')
    merged = all_rows.merge(sizes[['arm', 'seed', 'sparsity', 'dense_file_B', 'csr_file_B',
                                  'saving_pct', 'prediction_max_abs_diff', 'tensors_exact']],
                            on=['arm', 'seed', 'sparsity'], validate='one_to_one', how='left')
    if merged.dense_file_B.isna().any():
        raise ValueError('Missing model exports')
    merged['nu_relative_error_pct'] = 100*merged.abs_err_lbfgs/(.01/math.pi)
    merged['accuracy_pass'] = merged.nu_relative_error_pct <= criteria['nu_relative_error_pct_max']
    merged['storage_pass'] = (merged.saving_pct > criteria['compressed_file_saving_pct_min']) if criteria.get('storage_strict_greater', False) else (merged.saving_pct >= criteria['compressed_file_saving_pct_min'])
    merged['export_pass'] = merged.tensors_exact.eq(True) & merged.prediction_max_abs_diff.eq(0)
    merged['joint_pass'] = merged.accuracy_pass & merged.storage_pass & merged.export_pass
    columns = ['arm', 'seed', 'sparsity', 'nu_relative_error_pct', 'dense_file_B', 'csr_file_B',
               'saving_pct', 'accuracy_pass', 'storage_pass', 'export_pass', 'joint_pass']
    merged[columns].to_csv(out/'criteria_per_run.csv', index=False)
    candidates = merged[merged.arm.ne('dense')]
    summary = candidates.groupby(['arm', 'sparsity']).agg(
        n_seeds=('seed', 'nunique'), n_joint_pass=('joint_pass', 'sum'),
        all_observed_seeds_pass=('joint_pass', 'all'),
        median_error_pct=('nu_relative_error_pct', 'median'), median_saving_pct=('saving_pct', 'median')).reset_index()
    summary.to_csv(out/'criteria_by_sparsity.csv', index=False)
    baseline = candidates[candidates.arm.eq('m2')][['seed', 'sparsity', 'nu_relative_error_pct']].rename(columns={'nu_relative_error_pct': 'm2_error_pct'})
    benefit = candidates[candidates.arm.isin(ANGLE_ARMS)][['arm','seed','sparsity','nu_relative_error_pct']].merge(baseline,on=['seed','sparsity'],validate='many_to_one')
    benefit['reduction_pct'] = np.where(benefit.m2_error_pct.gt(0), 100*(1-benefit.nu_relative_error_pct/benefit.m2_error_pct), np.nan)
    benefit['practical_benefit_pass'] = benefit.reduction_pct >= criteria['model1_relative_error_reduction_vs_model2_pct_min']
    benefit.to_csv(out/'model1_benefit_per_run.csv', index=False)
    benefit.groupby(['arm','sparsity']).agg(n_seeds=('seed','nunique'),n_pass=('practical_benefit_pass','sum'),all_seeds_pass=('practical_benefit_pass','all'),median_reduction_pct=('reduction_pct','median')).to_csv(out/'model1_benefit_summary.csv')
    if df.zero_error.any():
        raise ValueError('Zero errors need a separate ratio analysis; thresholds exported, inference not silently floored')
    wide = df.groupby(['seed','arm']).y.mean().unstack('arm').reindex(index=SEEDS,columns=ARMS)
    if wide.isna().any().any():
        raise ValueError('Missing seed aggregate')
    wide.to_csv(out/'seed_aggregate_log_errors.csv')
    omnibus = friedman(wide[list(ANGLE_ARMS)])
    families = {
        'angles_seed': list(itertools.combinations(ANGLE_ARMS,2)),
        'ablations_seed': [('th45','th0'),('th45','th90'),('th45','th135'),('th45','m2')]+[(a,'random') for a in (*ANGLE_ARMS,'m2')]
    }
    tables = []
    for family,pairs in families.items():
        rows = []
        for a,b in pairs:
            d=(wide[a]-wide[b]).to_numpy()
            rows.append(dict(family=family,a=a,b=b,p=signed_p(d),**paired_summary(d)))
        table=pd.DataFrame(rows);table['p_holm']=holm(table.p)
        table['reject_equal_errors']=table.p_holm.lt(criteria['alpha'])
        if family=='angles_seed':
            table['reject_equal_errors'] &= omnibus['p'] < criteria['alpha']
        tables.append(table)
    pd.concat(tables).to_csv(out/'seed_wilcoxon_holm.csv',index=False)
    margin = criteria['angle_equivalence_margin']; eq=[]
    for a,b in families['angles_seed']:
        d=(wide[a]-wide[b]).to_numpy()
        lower=signed_p(d-margin['log10_ratio_lower'],'greater')
        upper=signed_p(d-margin['log10_ratio_upper'],'less')
        eq.append(dict(a=a,b=b,p_lower=lower,p_upper=upper,p_tost=max(lower,upper),**paired_summary(d)))
    eq=pd.DataFrame(eq);eq['p_tost_holm']=holm(eq.p_tost)
    eq['equivalence_confirmed']=eq.p_tost_holm.lt(criteria['alpha'])
    eq.to_csv(out/'angle_equivalence_seed.csv',index=False)
    superiority=[]; boundary=math.log10(1-criteria['model1_relative_error_reduction_vs_model2_pct_min']/100)
    for a in ANGLE_ARMS:
        d=(wide[a]-wide['m2']).to_numpy()
        superiority.append(dict(a=a,b='m2',p_above_10pct_benefit=signed_p(d-boundary,'less'),**paired_summary(d)))
    superiority=pd.DataFrame(superiority);superiority['p_holm']=holm(superiority.p_above_10pct_benefit)
    superiority['benefit_above_10pct_confirmed']=superiority.p_holm.lt(criteria['alpha'])
    superiority.to_csv(out/'model1_10pct_superiority_seed.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5))
    for arm,g in summary.groupby('arm'):
        g=g.sort_values('sparsity');ax.plot(g.sparsity,100*g.n_joint_pass/g.n_seeds,marker='o',label=arm)
    ax.set(xlabel='Target sparsity',ylabel='Observed seeds passing accuracy and storage criteria (%)',ylim=(-5,105))
    ax.legend();fig.tight_layout();fig.savefig(out/'joint_criteria_pass_rates.png',dpi=220);plt.close(fig)
    for reduction in ([] if skip_power else [10,20,30]):
        subprocess.run([sys.executable,str(Path(__file__).with_name('power_pilot.py')),
                        '--results',str(pilot_source),'--output',str(out/f'power_{reduction}pct'),
                        '--simulations','4000','--target-reduction-pct',str(reduction)],check=True)
    report=dict(n_seeds=len(SEEDS),sparse_runs=len(df),dense_baselines=int(all_rows.arm.eq('dense').sum()),
                n_joint_pass=int(candidates.joint_pass.sum()), angle_seed_friedman=omnibus,
                all_angle_pairs_equivalent=bool(eq.equivalence_confirmed.all()),
                criteria_definition='Exploratory, after initial results; not preregistered',
                limitations=[
                    'Seed-level inference averages log-errors equally over ten sparsities; it does not establish equivalence at every sparsity.',
                    'Exact signed-rank inference assumes independent symmetric seed-level differences; small n limits power.',
                    '95% bootstrap intervals are descriptive and pointwise, not simultaneous inference intervals.',
                    'Equivalence uses two one-sided exact signed-rank tests and Holm across six pairs; nonsignificance of difference is not equivalence.',
                    'Superiority tests evidence beyond the 10% boundary; power scenarios instead assess detecting a 10%, 20%, or 30% effect against zero difference.',
                    'All observed seeds passing is not a guarantee for unseen seeds.',
                    'Compressed file savings do not establish training or inference GPU memory savings.',
                    'No claim of achieved 80% power is made.'])
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    return report

# Verbatim from angle_analysis.py: permutation_profile
def permutation_profile(y, permutations=100000, seed=20221007):
    n,s,k=y.shape
    ranks=stats.rankdata(y,axis=2)
    tie_sum=np.zeros(s)
    for i in range(n):
        for j in range(s):
            counts=np.unique(y[i,j],return_counts=True)[1]
            tie_sum[j]+=np.sum(counts**3-counts)
    correction=1-tie_sum/(n*(k**3-k))
    def statistic(r):
        sums=r.sum(axis=-3)
        value=12/(n*k*(k+1))*(sums**2).sum(axis=-1)-3*n*(k+1)
        return np.where(correction>0,value/np.where(correction>0,correction,1),0)
    observed=statistic(ranks)
    choices=np.array(list(itertools.permutations(range(k))))
    rng=np.random.default_rng(seed);local=np.zeros(s,dtype=int);global_count=0
    for start in range(0,permutations,1000):
        batch=min(1000,permutations-start)
        order=choices[rng.integers(len(choices),size=(batch,n))]
        permuted=np.take_along_axis(ranks[None,:,:,:],order[:,:,None,:],axis=-1)
        simulated=statistic(permuted)
        local+=(simulated>=observed[None,:]-1e-12).sum(axis=0)
        global_count+=int((simulated.sum(axis=1)>=observed.sum()-1e-12).sum())
    return observed,(local+1)/(permutations+1),(global_count+1)/(permutations+1)

# Verbatim from angle_analysis.py: analyze
def analyze(results,criteria,permutations=100000):
    output=results/'angle_analysis';output.mkdir(exist_ok=True)
    df,_=load_all(results)
    frame=df[df.arm.isin(ANGLE_ARMS)]
    y=np.empty((len(SEEDS),len(SPARSITIES),len(ANGLE_ARMS)))
    for i,seed in enumerate(SEEDS):
        for j,s in enumerate(SPARSITIES):
            for a,arm in enumerate(ANGLE_ARMS):
                values=frame[(frame.seed==seed)&(frame.sparsity==s)&(frame.arm==arm)].y
                if len(values)!=1:raise ValueError('Missing or duplicate angle cell')
                y[i,j,a]=values.iloc[0]
    observed,p,global_p=permutation_profile(y,permutations)
    local=pd.DataFrame(dict(sparsity=SPARSITIES,n_seeds=len(SEEDS),friedman_statistic=observed,
                            permutation_p=p,kendall_W=observed/(len(SEEDS)*3)))
    local['p_holm_10_sparsities']=holm(p)
    local['angle_difference_detected']=local.p_holm_10_sparsities.lt(criteria['alpha'])
    local.to_csv(output/'friedman_permutation_by_sparsity.csv',index=False)
    rows=[];margin=criteria['angle_equivalence_margin']
    for j,s in enumerate(SPARSITIES):
        for a,b in itertools.combinations(range(4),2):
            d=y[:,j,a]-y[:,j,b]
            rows.append(dict(sparsity=s,a=ANGLE_ARMS[a],b=ANGLE_ARMS[b],
                p_difference=signed_p(d),
                p_equivalence=max(signed_p(d-margin['log10_ratio_lower'],'greater'),
                                  signed_p(d-margin['log10_ratio_upper'],'less')),
                **paired_summary(d)))
    contrasts=pd.DataFrame(rows)
    contrasts['p_difference_holm_60']=holm(contrasts.p_difference)
    contrasts['difference_detected']=contrasts.p_difference_holm_60.lt(criteria['alpha'])
    contrasts['p_equivalence_holm_60']=holm(contrasts.p_equivalence)
    contrasts['equivalence_confirmed']=contrasts.p_equivalence_holm_60.lt(criteria['alpha'])
    contrasts.to_csv(output/'paired_angle_contrasts_by_sparsity.csv',index=False)
    summary=[];rng=np.random.default_rng(2022)
    for j,s in enumerate(SPARSITIES):
        for a,arm in enumerate(ANGLE_ARMS):
            values=y[:,j,a]
            samples=rng.choice(values,size=(20000,len(SEEDS)),replace=True)
            lo,hi=np.quantile(np.median(samples,axis=1),[.025,.975])
            summary.append(dict(arm=arm,sparsity=s,median_log10_abs_error=np.median(values),ci95_lo=lo,ci95_hi=hi))
    summary=pd.DataFrame(summary);summary.to_csv(output/'angle_profiles_seed_intervals.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5))
    for arm,g in summary.groupby('arm'):
        g=g.sort_values('sparsity');ax.plot(g.sparsity,g.median_log10_abs_error,marker='o',label=arm)
        ax.fill_between(g.sparsity,g.ci95_lo,g.ci95_hi,alpha=.12)
    ax.set(xlabel='Target sparsity',ylabel='Median log10 absolute viscosity error',
           title='Angle profiles; pointwise 95% paired-seed bootstrap intervals')
    ax.legend();fig.tight_layout();fig.savefig(output/'angle_profiles.png',dpi=220);plt.close(fig)
    report=dict(n_seeds=len(SEEDS),n_sparsities=len(SPARSITIES),permutations=permutations,
        global_sum_friedman_statistic=float(observed.sum()),global_angle_profile_p=float(global_p),
        global_angle_effect_detected=bool(global_p<criteria['alpha']),
        n_sparsities_detected=int(local.angle_difference_detected.sum()),
        n_pairwise_differences_detected=int(contrasts.difference_detected.sum()),
        n_equivalences_confirmed=int(contrasts.equivalence_confirmed.sum()),
        limits=[
            'Angle labels are permuted once per seed and that permutation is shared over all ten sparsities; within-seed dependence is retained.',
            'Global statistic tests angle profile differences, not a separate pure angle-by-sparsity interaction null.',
            'Local omnibus tests use Holm over ten sparsities; pairwise difference and equivalence tests each use Holm over sixty contrasts.',
            'Eight independent seeds cannot attain Holm significance in the family of sixty exact pairwise tests, even in the most extreme case.',
            'Bootstrap intervals are descriptive pointwise intervals, not simultaneous intervals.',
            'These exploratory analyses were specified after initial results; no claim of absence of effect follows from nonsignificance.'])
    (output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    return report

previous_angle_analysis = analyze

# Verbatim from export_model.py: save_model
def save_model(path, state, raw_nu, compressed):
    arrays, entries = {}, []
    for i, (name, tensor) in enumerate([*state.items(), ('raw_nu', raw_nu)]):
        a = tensor.detach().cpu().numpy().copy()
        entry = dict(name=name, shape=list(a.shape), key=f'a{i}', storage='dense')
        if compressed and a.ndim == 2:
            row, col = np.nonzero(a)
            values = a[row, col]
            columns = col.astype(np.int32)
            pointers = np.concatenate(([0], np.cumsum(np.bincount(row, minlength=a.shape[0])))).astype(np.int32)
            if values.nbytes + columns.nbytes + pointers.nbytes < a.nbytes:
                entry['storage'] = 'csr'
                arrays[f'a{i}_values'] = values
                arrays[f'a{i}_columns'] = columns
                arrays[f'a{i}_pointers'] = pointers
            else:
                arrays[f'a{i}'] = a
        else:
            arrays[f'a{i}'] = a
        entries.append(entry)
    payload = sum(a.nbytes for a in arrays.values())
    metadata = dict(version=1, architecture='IPINN_2_20x8_1_tanh', entries=entries)
    arrays['metadata'] = np.frombuffer(json.dumps(metadata, separators=(',', ':')).encode(), dtype=np.uint8)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)
    return payload

# Verbatim from export_model.py: load_model
def load_model(path):
    state = {}
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata'].tobytes())
        if metadata['version'] != 1:
            raise ValueError('Unsupported export version')
        for e in metadata['entries']:
            key = e['key']
            if e['storage'] == 'dense':
                a = archive[key].copy()
            else:
                values, columns, pointers = (archive[key+s] for s in ('_values', '_columns', '_pointers'))
                a = np.zeros(e['shape'], dtype=values.dtype)
                for row in range(a.shape[0]):
                    start, stop = pointers[row:row+2]
                    a[row, columns[start:stop]] = values[start:stop]
            state[e['name']] = torch.from_numpy(a)
    raw_nu = state.pop('raw_nu')
    model = IPINN()
    model.load_state_dict(state)
    return model.eval(), raw_nu

# Verbatim from export_model.py: export_all
def export_all(results, export_root=None, limit=None):
    torch.set_num_threads(1)
    output = Path(export_root or results)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    x, t = torch.meshgrid(torch.linspace(-1, 1, 257), torch.linspace(0, 1, 101), indexing='ij')
    x, t = x.reshape(-1, 1), t.reshape(-1, 1)
    paths = result_paths(results)
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise ValueError('No final results found')
    for path in paths:
        row = json.loads(path.read_text())
        if row['stage'] != 'lbfgs':
            raise ValueError(f'Not a final model: {path}')
        ck = torch.load(row['checkpoint'], map_location='cpu', weights_only=False)
        original = IPINN().eval()
        original.load_state_dict(ck['model_state_dict'])
        folder = output/f"seed{row['seed']}"/'exported_models'
        folder.mkdir(parents=True, exist_ok=True)
        ident = run_id(row['arm'], row['seed'], row['sparsity'])
        dense, sparse = folder/f'{ident}_dense.npz', folder/f'{ident}_csr.npz'
        dense_payload = save_model(dense, original.state_dict(), ck['raw_nu'], False)
        csr_payload = save_model(sparse, original.state_dict(), ck['raw_nu'], True)
        loaded, nu = load_model(sparse)
        if not torch.equal(nu, ck['raw_nu'].cpu()) or any(
                not torch.equal(v, loaded.state_dict()[k]) for k, v in original.state_dict().items()):
            raise ValueError(f'Export changed model tensors: {ident}')
        max_error = 0.
        with torch.no_grad():
            for start in range(0, len(x), 8192):
                end = start+8192
                max_error = max(max_error, float((original(x[start:end], t[start:end])-loaded(x[start:end], t[start:end])).abs().max()))
        if max_error != 0:
            raise ValueError(f'Export changed predictions: {ident}')
        dense_bytes, csr_bytes = dense.stat().st_size, sparse.stat().st_size
        rows.append(dict(arm=row['arm'], seed=row['seed'], sparsity=row['sparsity'],
                         nu=float(nu.exp()), dense_payload_B=dense_payload, csr_payload_B=csr_payload,
                         dense_file_B=dense_bytes, csr_file_B=csr_bytes,
                         saving_pct=100*(1-csr_bytes/dense_bytes),
                         prediction_max_abs_diff=max_error, tensors_exact=True,
                         dense_file=str(dense), csr_file=str(sparse)))
    target = output/'results_csv'/'final_model_sizes.csv'
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    for arm in sorted({r['arm'] for r in rows}):
        group = [r for r in rows if r['arm'] == arm]
        levels = sorted({r['sparsity'] for r in group})
        ax.plot(levels, [np.median([r['saving_pct'] for r in group if r['sparsity'] == s]) for s in levels], marker='o', label=arm)
    ax.axhline(0, color='gray', linewidth=.7)
    ax.set(xlabel='Target sparsity', ylabel='Median file size saving (%)',
           title='Final models: hybrid CSR versus dense NPZ (including indices and metadata)')
    ax.legend(); fig.tight_layout()
    (output/'plots').mkdir(exist_ok=True)
    fig.savefig(output/'plots'/'final_model_storage_savings.png', dpi=220)
    plt.close(fig)
    print(f'Exported and verified {len(rows)} final models: {target}', flush=True)
    return rows

def analyze(args):
    rows, missing = [], []
    for case in cases(args):
        path = checkpoint_for(case, 'lbfgs')
        if not path.exists():
            missing.append(str(path))
            continue
        ck = validate_checkpoint(path, args, case)
        nu = float(ck['nu'])
        error = abs(nu-float(NU_TRUE))
        rows.append(dict(seed=case['seed'], arm=case['arm'], sparsity=case['sparsity'],
                         angle=case['angle'], nu=nu, abs_err=error,
                         rel_err_pct=100*error/float(NU_TRUE),
                         checkpoint=str(path), checkpoint_bytes=path.stat().st_size))
    out = args.output/'statistics'
    out.mkdir(parents=True, exist_ok=True)
    write_records(out/'all_results.csv', rows)
    # Original per-seed CSV names and columns, with seed/arm retained explicitly.
    for seed in args.seeds:
        for name, prefix, filename in [('model1', 'th', 'table3_model1_detail.csv'),
                                        ('model2', 'm2', 'table4_model2_detail.csv')]:
            group = sorted((r for r in rows if r['seed'] == seed and r['arm'].startswith(prefix)),
                           key=lambda r: r['abs_err'])
            details = [dict(Rank=i+1, Sparsity=r['sparsity'], Angle=r['angle'], Stage='lbfgs',
                            nu=r['nu'], AbsErr=r['abs_err'], **{'RelErr_%': r['rel_err_pct']},
                            Seed=seed, Arm=r['arm']) for i, r in enumerate(group)]
            write_records(args.output/f'seed{seed}'/'results_csv'/filename, details)
    return analyze_collected(args, rows, missing)


# Adapters below change data layout/dispatch only, not the copied analyses.
def configure_previous_analysis(seeds, sparsities):
    global SEEDS, SPARSITIES, ANGLE_ARMS, ARMS
    SEEDS = tuple(seeds)
    SPARSITIES = tuple(sparsities)
    ANGLE_ARMS = ('th0', 'th45', 'th90', 'th135')
    ARMS = (*ANGLE_ARMS, 'm2', 'random')


def prepare_continuity_input(args, records, sizes=None):
    """Dedicated analysis copy: never edit historical source results/checkpoints."""
    stage = args.output/'continuity_input'
    marker = stage/'.created_by_main.json'
    if stage.exists() and not marker.exists():
        raise ValueError(f'Refusing to replace an unrecognized analysis directory: {stage}')
    stage.mkdir(parents=True, exist_ok=True)
    for old in stage.glob('seed*/results_v2/*.json'):
        old.unlink()
    for row in records:
        path = stage/f"seed{row['seed']}"/'results_v2'/f"{run_id(row['arm'],row['seed'],row['sparsity'])}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise ValueError('Duplicate arm/seed/sparsity in analysis inputs')
        path.write_text(json.dumps(row, indent=2, allow_nan=False)+'\n')
    target = stage/'results_csv'/'final_model_sizes.csv'
    target.unlink(missing_ok=True)
    if sizes is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        sizes.to_csv(target, index=False)
    marker.write_text(json.dumps(dict(seeds=list(SEEDS),sparsities=list(SPARSITIES),
                                     records=len(records),analysis_sources='analysis_sources.json'),indent=2)+'\n')
    return stage


def clear_previous_inference(output):
    # Only generated analysis products; never training checkpoints or source results.
    for folder in (output/'statistics'/'final_statistics', output/'statistics'/'block_statistics',
                   output/'continuity_input'/'angle_analysis'):
        if folder.exists():
            import shutil
            shutil.rmtree(folder)
    for name in ('seed_wilcoxon_holm.csv','friedman_by_sparsity.csv',
                 'seed_aggregate_log_errors.csv','model1_10pct_superiority.csv'):
        (output/'statistics'/name).unlink(missing_ok=True)


def run_previous_analyses(args, records, missing, sizes=None, historical=False):
    configure_previous_analysis(args.seeds,args.sparsities)
    out = args.output/'statistics'
    out.mkdir(parents=True, exist_ok=True)
    clear_previous_inference(args.output)
    (out/'report.json').unlink(missing_ok=True)
    expected={(a,seed,s) for a in ARMS for seed in SEEDS for s in SPARSITIES}
    actual={(r['arm'],r['seed'],r['sparsity']) for r in records if r['arm']!='dense'}
    report=dict(complete=not missing,completed=len(records),missing=missing,alpha=.05,
                independent_unit='seed',analysis_implementation='previous analysis functions with exact DP signed-rank extension',
                actual_design=dict(seeds=list(SEEDS),sparsities=list(SPARSITIES),arms=list(ARMS)),
                power_simulation_run=False,
                note='Legacy function report wording and column names may say ten/sixty/eight; actual design counts are recorded here.')
    if missing or actual != expected:
        report['complete']=False
        report['statistics_status']='incomplete: descriptive CSVs only'
        report['missing_sparse_cells']=len(expected-actual)
        report['unexpected_sparse_cells']=len(actual-expected)
    elif len(SEEDS)<3:
        report['statistics_status']='too few seeds for the configured inferential analysis'
    elif any(r['abs_err_lbfgs']<=0 for r in records if r['arm']!='dense'):
        report['statistics_status']='zero/nonpositive error: previous log-ratio inference requires separate treatment'
    elif set(args.angles)!={0.,45.,90.,135.}:
        report['statistics_status']='previous analysis requires the four original angles'
    else:
        criteria=json.loads(args.criteria.read_text())
        stage=prepare_continuity_input(args,records,sizes)
        # Earlier analysis functions use the exact DP signed-rank helper; training is unchanged.
        previous_block_analysis(stage,out/'block_statistics')
        if not (stage/'results_csv'/'final_model_sizes.csv').is_file():
            if historical:
                raise FileNotFoundError('Historical results lack final_model_sizes.csv; provide verified exports, not checkpoint file sizes')
            export_all(stage)  # Previous verified dense/CSR export functions, also unchanged.
        final_report=finalize(stage,args.criteria,stage,out/'final_statistics',skip_power=True)
        angle_report=previous_angle_analysis(stage,criteria,args.permutations)
        report.update(statistics_status='complete',angle_seed_friedman=final_report['angle_seed_friedman'],
                      global_angle_profile_p=angle_report['global_angle_profile_p'],
                      final_statistics=str(out/'final_statistics'),
                      block_statistics=str(out/'block_statistics'),
                      angle_statistics=str(stage/'angle_analysis'))
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    return report


def analyze_collected(args, rows, missing):
    records=[dict(arm=r['arm'],seed=r['seed'],sparsity=r['sparsity'],angle=r['angle'],
                  nu=r['nu'],abs_err_lbfgs=r['abs_err'],stage='lbfgs',protocol=args.protocol,
                  checkpoint=r['checkpoint']) for r in rows]
    return run_previous_analyses(args,records,missing)


def analyze_legacy(args):
    source=args.legacy_results.expanduser().resolve()
    if args.output==source or source in args.output.parents:
        raise ValueError('Historical source is read-only; choose --output outside that source directory')
    configure_previous_analysis(args.seeds,args.sparsities)
    records=[]
    for path in result_paths(source):
        row=json.loads(path.read_text())
        if row.get('seed') in SEEDS and (row.get('arm')=='dense' or row.get('sparsity') in SPARSITIES):
            records.append(row)  # Preserve original errors/protocols; do not recompute from rounded CSVs.
    if not records:
        raise ValueError(f'No matching historical result records in {source}')
    sizes_path=source/'results_csv'/'final_model_sizes.csv'
    sizes=pd.read_csv(sizes_path) if sizes_path.is_file() else None
    if sizes is not None:
        sizes=sizes[sizes.seed.isin(SEEDS)&(sizes.arm.eq('dense')|sizes.sparsity.isin(SPARSITIES))]
    args.output.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (args.output/'.controller.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return run_previous_analyses(args,records,[],sizes,historical=True)


def main():
    p = argparse.ArgumentParser(parents=[common_parser()], description='Original Adam/L-BFGS scripts + seed-paired statistics')
    p.add_argument('--train', action='store_true', help='Run missing stages, then export CSVs and statistics')
    p.add_argument('--stats', action='store_true', help='Export CSVs/statistics only (also the default without --train)')
    p.add_argument('--legacy-results', type=Path, help='Read old results_v2 JSONs; write analyses to a separate --output')
    p.add_argument('--criteria', type=Path, default=ROOT/'analysis_criteria.json')
    p.add_argument('--permutations', type=int, default=100000)
    p.add_argument('--output', type=Path, default=ROOT/'runs_original_loops')
    p.add_argument('--seeds', nargs='+', type=int, default=list(range(2022, 2034)))
    p.add_argument('--sparsities', nargs='+', type=float, default=[i/10 for i in range(1, 10)]+[.95])
    p.add_argument('--angles', nargs='+', type=float, default=[0.,45.,90.,135.])
    p.add_argument('--models', nargs='+', choices=('model1','model2','random','dense'),
                   default=['model1','model2','random','dense'])
    args = p.parse_args()
    if args.legacy_results is not None:
        if args.train:
            p.error('--legacy-results is analysis-only')
        if args.permutations < 1 or len(set(args.seeds)) != len(args.seeds) or len(set(args.sparsities)) != len(args.sparsities):
            p.error('Require positive permutation count and unique seeds/sparsities')
        args.output = args.output.expanduser().resolve()
        analyze_legacy(args)
        return
    args = normalize(args)
    args.output = args.output.expanduser().resolve()
    for name in ('seeds','sparsities','angles','models'):
        items = getattr(args, name)
        if len(set(items)) != len(items):
            p.error(f'Duplicate {name} would reuse output paths')
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        p.error('Seeds must be integers between 0 and 2**32-1')
    if any(not 0 < s < 1 for s in args.sparsities) or any(not math.isfinite(a) for a in args.angles):
        p.error('Require 0 < sparsity < 1 and finite angles')
    paths = [str(c['folder']) for c in cases(args)]
    if len(set(paths)) != len(paths):
        p.error('Values map to overlapping run directory names')
    if args.permutations < 1:
        p.error('Require a positive permutation count')
    args.protocol = protocol(args)
    args.output.mkdir(parents=True, exist_ok=True)
    # One controller per output root; independent seed directories remain safe.
    import fcntl
    with (args.output/'.controller.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('Another controller is using this output directory')
        plan = dict(protocol=args.protocol, seeds=args.seeds, sparsities=args.sparsities,
                    angles=args.angles, models=args.models)
        plan_path = args.output/'plan.json'
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            p.error('Output contains a different plan; use a separate --output')
        plan_path.write_text(json.dumps(plan, indent=2)+'\n')
        if args.train:
            train(args)
        analyze(args)


if __name__ == '__main__':
    main()
