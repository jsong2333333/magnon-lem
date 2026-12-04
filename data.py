"""Probe trajectories: loading, preprocessing, normalization and training windows.

Layout of --data_dir (ARTEMIS output):
    <data_dir>/<H0>_H0/FieldInTime_spatialM/<ix>_<iy>_{Mx,Mz,Hx,Hz}.txt
Each file holds one row per output step; the last column is the value.
"""
import os

import numpy as np
import torch

from config import OE_TO_A_PER_M, RAMP, RAW_STRIDE, TRACE_LEN


def load_trace(data_dir, bias, probe, field):
    ix, iy = probe
    fname = os.path.join(data_dir, f'{bias}_H0', 'FieldInTime_spatialM', f'{ix}_{iy}_{field}.txt')
    raw = np.loadtxt(fname, skiprows=1, ndmin=2)[:, -1]
    trace = raw[::RAW_STRIDE][RAMP:]
    if len(trace) != TRACE_LEN:
        raise ValueError(f'{fname}: {len(trace)} retained samples, expected {TRACE_LEN}')
    return trace


def load_trajectories(data_dir, biases, probes):
    """List of dicts with m = (Mx, Mz) and h = (Hx, Hz) in A/m, [TRACE_LEN, 2], and h0 in A/m."""
    trajs = []
    for bias in biases:
        for probe in probes:
            m = np.stack([load_trace(data_dir, bias, probe, f) for f in ('Mx', 'Mz')], -1)
            h = np.stack([load_trace(data_dir, bias, probe, f) for f in ('Hx', 'Hz')], -1)
            trajs.append({'bias': bias, 'probe': probe, 'm': m, 'h': h, 'h0': bias * OE_TO_A_PER_M})
    return trajs


class MinMax:
    """Per-component min-max normalization fitted on training trajectories only."""

    def __init__(self, lo, hi):
        self.lo = np.asarray(lo, dtype=float)
        self.hi = np.asarray(hi, dtype=float)

    @classmethod
    def fit(cls, trajs):
        m = np.concatenate([t['m'] for t in trajs])
        return cls(m.min(0), m.max(0))

    def forward(self, m):
        return (m - self._like(self.lo, m)) / self._like(self.hi - self.lo, m)

    def inverse(self, q):
        return q * self._like(self.hi - self.lo, q) + self._like(self.lo, q)

    @staticmethod
    def _like(a, x):
        return torch.as_tensor(a, dtype=x.dtype, device=x.device) if torch.is_tensor(x) else a

    def state_dict(self):
        return {'lo': self.lo.tolist(), 'hi': self.hi.tolist()}


class WindowSampler:
    """Draws (history, target) windows from all start positions of all trajectories.

    The trajectories are kept on `device`; batches are gathered by index, so windows of any length
    can be drawn without materializing them.
    """

    def __init__(self, trajs, norm, device, dtype=torch.float64):
        self.q = torch.tensor(np.stack([norm.forward(t['m']) for t in trajs]), dtype=dtype, device=device)
        self.h = torch.tensor(np.stack([t['h'] for t in trajs]), dtype=dtype, device=device)
        self.h0 = torch.tensor([t['h0'] for t in trajs], dtype=dtype, device=device)
        self.device = device

    def epoch(self, n_in, n_pred, batch, generator):
        """Yields index batches covering every window once, in random order (last partial batch dropped)."""
        n_traj, length = self.q.shape[:2]
        n_start = length - n_in - n_pred + 1
        perm = torch.randperm(n_traj * n_start, generator=generator).to(self.device)
        for i in range(len(perm) // batch):
            yield perm[i * batch:(i + 1) * batch]

    def gather(self, idx, n_in, n_pred):
        """Returns x [B, n_in, 2], y [B, n_pred, 2], hx, hz [B, n_pred], h0 [B] for window indices idx."""
        n_start = self.q.shape[1] - n_in - n_pred + 1
        traj, start = idx // n_start, idx % n_start
        t_in = start[:, None] + torch.arange(n_in, device=self.device)
        t_out = start[:, None] + n_in + torch.arange(n_pred, device=self.device)
        x = self.q[traj[:, None], t_in]
        y = self.q[traj[:, None], t_out]
        h = self.h[traj[:, None], t_out]
        return x, y, h[..., 0], h[..., 1], self.h0[traj]
