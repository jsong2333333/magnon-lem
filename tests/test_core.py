import os
import sys

import numpy as np
import pytest
import torch
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from data import load_trajectories  # noqa: E402
from esprit import esprit  # noqa: E402
from llg import llg_loss, llg_residual  # noqa: E402
from network import LEM  # noqa: E402

torch.set_default_dtype(torch.float64)


def precession(bias_oe, n, m0=1.5e-4, dt=config.DT_DATA):
    """Small-signal LLG solution about y for a thin film (Hz = -Mz, Hx = 0); returns m [n, 2], h [n, 2]."""
    h0 = bias_oe * config.OE_TO_A_PER_M
    mg = config.MU0 * config.GAMMA
    a0 = np.array([[0, -mg * (h0 + config.MS)], [mg * h0, 0]])
    a = np.linalg.solve(np.eye(2) - config.ALPHA * np.array([[0, 1], [-1, 0]]), a0)
    step, m, out = expm(a * dt), np.array([m0, 0.0]), []
    for _ in range(n):
        out.append(m)
        m = step @ m
    m = np.array(out)
    return m, np.stack([np.zeros(n), -m[:, 1]], 1), a


def write_dataset(root, biases, probes):
    for bias in biases:
        d = os.path.join(root, f'{bias}_H0', 'FieldInTime_spatialM')
        os.makedirs(d, exist_ok=True)
        n_raw = config.RAW_STRIDE * (config.TRACE_LEN + config.RAMP)
        m, h, _ = precession(bias, n_raw, dt=config.DT_DATA / config.RAW_STRIDE)
        for ix, iy in probes:
            for name, col in [('Mx', m[:, 0]), ('Mz', m[:, 1]), ('Hx', h[:, 0]), ('Hz', h[:, 1])]:
                rows = np.c_[np.full(n_raw + 1, ix), np.full(n_raw + 1, iy), np.r_[0.0, col]]
                np.savetxt(os.path.join(d, f'{ix}_{iy}_{name}.txt'), rows)


def test_decoder_updates_both_second_layer_states():
    model = LEM(2, 8, 2)
    seen = []
    original = model.decoder2.forward

    def record(u, h, c):
        seen.append(c.detach().clone())
        return original(u, h, c)

    model.decoder2.forward = record
    model(torch.rand(3, 5, 2), 4)
    # the c-state passed to the second decoder layer changes from step to step
    assert all(not torch.allclose(a, b) for a, b in zip(seen[:-1], seen[1:]))


def test_bias_converted_once(tmp_path):
    write_dataset(tmp_path, [2050], [(60, 125)])
    (traj,) = load_trajectories(tmp_path, [2050], [(60, 125)])
    assert traj['h0'] == pytest.approx(2050 * 1e3 / (4 * np.pi))
    assert traj['m'].shape == (config.TRACE_LEN, 2)


def test_llg_residual_vanishes_at_equilibrium_and_for_llg_dynamics():
    zeros = torch.zeros(2, 50, 2)
    h0 = torch.full((2,), 2050 * config.OE_TO_A_PER_M)
    assert torch.allclose(llg_residual(zeros, zeros[..., 0], zeros[..., 1], h0), torch.zeros(2, 48, 2))

    m, h, _ = precession(2050, 400)
    m, h = torch.tensor(m)[None], torch.tensor(h)[None]
    r_true = llg_loss(m, h[..., 0], h[..., 1], h0[:1])
    r_reversed = llg_loss(m.flip(1), h.flip(1)[..., 0], h.flip(1)[..., 1], h0[:1])
    assert r_true < 1e-3 * r_reversed


def test_llg_loss_uses_every_interior_sample():
    m = torch.zeros(1, 60, 2, requires_grad=True)
    zeros = torch.zeros(1, 60)
    llg_loss(m + torch.rand(1, 60, 2) * 1e-4, zeros, zeros, torch.full((1,), 1e5)).backward()
    assert (m.grad.abs().sum(-1) > 0).all()


def test_bias_splits_are_disjoint():
    train, val, test = map(set, (config.TRAIN_BIASES, config.VAL_BIASES, config.TEST_BIASES))
    assert not (train & val or train & test or val & test)
    assert train | val | test == set(config.ALL_BIASES)
    assert len(config.TRAIN_PROBES) == 9 and set(config.TRAIN_PROBES) <= set(config.PROBES)


def test_esprit_frequency_and_quality_factor():
    m, _, a = precession(2050, 1420)
    lam = np.linalg.eigvals(a)[0]
    f_true, q_true = abs(lam.imag) / (2 * np.pi), abs(lam.imag) / (2 * abs(lam.real))
    (f, q), = esprit(m[:, 0], 1, 950, config.DT_DATA)
    assert f == pytest.approx(f_true, rel=1e-4)
    assert q == pytest.approx(q_true, rel=1e-3)
