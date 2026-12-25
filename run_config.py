"""Small configuration/checkpoint helpers; training stays in the original scripts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
TRAINING_FILES = ('run_config.py', 'pruningalg.py', 'cfdsolver.py', 'model1.py',
                  'model2.py', 'modelbase.py', 'model1lbfgs.py', 'model2lbfgs.py',
                  'postlbfgsbase.py')


def common_parser():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--seed', type=int, default=2022)
    p.add_argument('--steps', type=int, default=150000)
    p.add_argument('--pruning-steps', type=int, default=None)
    p.add_argument('--delta', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=6000)
    p.add_argument('--lbfgs-iter', type=int, default=5000)
    p.add_argument('--lbfgs-points', type=int, default=5000)
    p.add_argument('--dataset', type=Path, default=ROOT/'datasets/static_dataset.pt')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--arm', default=None)
    p.add_argument('--static-mask', action='store_true')
    return p


def normalize(args):
    if args.delta != 100 or args.batch_size != 6000 or args.lbfgs_points != 5000:
        raise ValueError('OG loops retain delta=100, batch_size=6000 and lbfgs_points=5000')
    if args.pruning_steps is None:
        args.pruning_steps = int(.75 * args.steps)
    if (args.steps < 1 or not 0 <= args.pruning_steps <= args.steps or args.delta < 2
            or args.batch_size < 1 or args.lbfgs_iter < 1 or args.lbfgs_points < 1):
        raise ValueError('Invalid budget: positive counts, delta >= 2, and 0 <= pruning_steps <= steps required')
    args.dataset = args.dataset.expanduser().resolve()
    if not args.dataset.is_file():
        raise FileNotFoundError(f'Provide your existing dataset with --dataset: {args.dataset}')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA/ROCm device unavailable')
    return args


def protocol(args):
    keys = ('steps', 'pruning_steps', 'delta', 'batch_size', 'lbfgs_iter', 'lbfgs_points')
    return {**{k: getattr(args, k) for k in keys},
            'implementation': 'og-loops-candidate-fix-seeded-v3',
            'dataset_sha256': hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
            'training_sha256': {n: hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in TRAINING_FILES}}


def setup(seed_rng=True):
    global cfg
    if '-h' in sys.argv or '--help' in sys.argv:
        p = argparse.ArgumentParser(parents=[common_parser()])
        if 'model1' in Path(sys.argv[0]).stem:
            p.add_argument('--angle', type=float, required=True)
        if Path(sys.argv[0]).stem in ('model1', 'model2', 'model1lbfgs', 'model2lbfgs'):
            p.add_argument('--sparsity', type=float, required=True)
        p.parse_args()
    cfg = normalize(common_parser().parse_known_args()[0])
    cfg.run_dir = (cfg.run_dir or ROOT/'runs'/f'seed{cfg.seed}'/('random' if cfg.static_mask else 'original')).resolve()
    (cfg.run_dir/'checkpoints').mkdir(parents=True, exist_ok=True)
    cfg.protocol = protocol(cfg)
    if seed_rng:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)  # Before initialization of weights and masks.
        if cfg.device == 'cuda':
            torch.cuda.manual_seed_all(cfg.seed)
    return (cfg, torch.Generator(device=cfg.device).manual_seed(cfg.seed+100000),
            torch.Generator(device=cfg.device).manual_seed(cfg.seed+200000))


def checkpoint_path(name):
    return cfg.run_dir/'checkpoints'/name


def save_checkpoint(checkpoint, path):
    checkpoint = {**checkpoint, 'seed': cfg.seed,
                  'arm': cfg.arm, 'protocol': cfg.protocol,
                  'stage': 'lbfgs' if 'lbfgs' in Path(path).name else 'adam'}
    temp = Path(path).with_suffix('.tmp')
    torch.save(checkpoint, temp)
    temp.replace(path)


def load_checkpoint(path, map_location):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    if ck.get('seed') != cfg.seed or ck.get('protocol') != cfg.protocol:
        raise ValueError(f'Checkpoint seed/budget/dataset/code differs: {path}; use a separate output')
    return ck


def checkpoint_masks(ck, model):
    masks = ck.get('masks', ck.get('pruner_state_dict', {}).get('backward_masks'))
    weights = [p for p in model.parameters() if p.dim() == 2]
    if masks is None:
        if 'sparsity' in ck and ck['sparsity'] > 0:
            raise ValueError('Sparse checkpoint lacks actual masks; do not infer topology from nonzero weights')
        return [torch.ones_like(p, dtype=torch.bool) for p in weights]
    if len(masks) != len(weights):
        raise ValueError('Checkpoint mask count differs from architecture')
    return [torch.ones_like(p, dtype=torch.bool) if m is None else m.to(p.device).bool()
            for m, p in zip(masks, weights)]
