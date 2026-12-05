"""Evaluation on the test biases: one forecast of N_FORECAST samples from the first N_IN samples.

    python evaluate.py --checkpoint runs/single_llg/best.pt --data_dir DATA --out results/single_llg
    python evaluate.py --checkpoint runs/multi_llg/best.pt --data_dir DATA --out results/multi_llg

Single-probe checkpoints are evaluated at probe (60, 125), multi-probe checkpoints at all 25 probes.
Writes <out>.npz (forecasts and references in A/m) and <out>.json (metrics).
"""
import argparse
import json
import os

import numpy as np
import torch

import config
from data import MinMax, load_trajectories
from esprit import esprit
from network import LEM

HORIZONS = list(range(100, config.N_FORECAST, 100)) + [config.N_FORECAST]
ESPRIT_ORDER = 950


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = LEM(2, ckpt['n_hidden'], 2, ckpt['delta']).to(device).double()
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, MinMax(ckpt['norm']['lo'], ckpt['norm']['hi']), ckpt


def forecast(model, norm, m, device):
    """m: [n_traj, TRACE_LEN, 2] in A/m. Returns the forecast of samples N_IN ... TRACE_LEN-1 in A/m."""
    q = torch.tensor(norm.forward(m), dtype=torch.float64, device=device)
    with torch.no_grad():
        _, out = model(q[:, :config.N_IN], config.N_FORECAST)
    return norm.inverse(out).cpu().numpy()


def modes(trace, bias):
    n = 2 if bias in config.TWO_MODE_BIASES else 1
    return esprit(trace, n, ESPRIT_ORDER, config.DT_DATA)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data_dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--test_biases', type=int, nargs='+', default=config.TEST_BIASES)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    device = torch.device(args.device)

    model, norm, ckpt = load_model(args.checkpoint, device)
    probes = config.SINGLE_PROBE if ckpt['setup'] == 'single' else config.PROBES
    trajs = load_trajectories(args.data_dir, args.test_biases, probes)
    m = np.stack([t['m'] for t in trajs])
    pred = forecast(model, norm, m, device)
    truth = m[:, config.N_IN:]
    err = pred - truth

    metrics = {
        'checkpoint': os.path.abspath(args.checkpoint),
        'epoch': ckpt['epoch'],
        'test_biases': args.test_biases,
        'train_biases': ckpt.get('train_biases'),
        'rmse': float(np.sqrt(np.mean(err ** 2))),
        'relative_l2': float(np.linalg.norm(err) / np.linalg.norm(truth)),
        'rmse_vs_horizon': {h: float(np.sqrt(np.mean(err[:, :h] ** 2))) for h in HORIZONS},
        'trajectories': [],
    }
    for t, p_k, y_k in zip(trajs, pred, truth):
        entry = {'bias': t['bias'], 'probe': list(t['probe'])}
        for c, name in enumerate(['Mx', 'Mz']):
            mp, mt = modes(p_k[:, c], t['bias']), modes(y_k[:, c], t['bias'])
            entry[name] = {'f_pred': mp[:, 0].tolist(), 'f_true': mt[:, 0].tolist(),
                           'q_pred': mp[:, 1].tolist(), 'q_true': mt[:, 1].tolist(),
                           'f_rel_err': (np.abs(mp[:, 0] - mt[:, 0]) / mt[:, 0]).tolist()}
        metrics['trajectories'].append(entry)

    # mean relative error of each resonance frequency (Mx) per probe, over the test biases
    per_probe = {}
    for entry in metrics['trajectories']:
        key = '{}_{}'.format(*entry['probe'])
        for k, e in enumerate(entry['Mx']['f_rel_err']):
            per_probe.setdefault(key, [[], []])[k].append(e)
    metrics['f_rel_err_per_probe'] = {key: [float(np.nanmean(v)) if v else None for v in errs]
                                      for key, errs in per_probe.items()}
    means = [e for errs in metrics['f_rel_err_per_probe'].values() for e in errs if e is not None]
    metrics['f_rel_err_max_probe_mean'] = float(np.max(means))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out + '.npz', pred=pred, truth=truth, history=m[:, :config.N_IN],
             biases=[t['bias'] for t in trajs], probes=[t['probe'] for t in trajs])
    with open(args.out + '.json', 'w') as f:
        json.dump(metrics, f, indent=1)
    print(f"RMSE {metrics['rmse']:.3e} A/m, relative L2 {metrics['relative_l2']:.4f}, "
          f"max per-probe mean frequency error {100 * metrics['f_rel_err_max_probe_mean']:.2f}%")


if __name__ == '__main__':
    main()
