"""Curriculum training of the LEM surrogate with the LLG regularizer.

    python train.py --setup single --data_dir DATA --out_dir runs/single_llg
    python train.py --setup single --no_llg --data_dir DATA --out_dir runs/single_nollg
    python train.py --setup multi --data_dir DATA --out_dir runs/multi_llg

The checkpoint with the lowest validation error is written to best.pt; without validation biases,
best.pt is the final-epoch model. Rerunning the same command resumes from last.pt.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch

import config
from data import MinMax, WindowSampler, load_trajectories
from llg import llg_loss
from network import LEM


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--setup', choices=['single', 'multi'], required=True,
                   help='single: probe (60, 125); multi: the nine training probes')
    p.add_argument('--data_dir', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--no_llg', action='store_true', help='disable the LLG loss')
    p.add_argument('--val_every', type=int, default=10, help='epochs between validation forecasts')
    p.add_argument('--train_biases', type=int, nargs='+', default=config.TRAIN_BIASES)
    p.add_argument('--val_biases', type=int, nargs='*', default=config.VAL_BIASES,
                   help='empty: no validation; best.pt is then the final-epoch model')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


class Trainer:
    """Runs training steps; on CUDA each curriculum stage's step is captured once as a CUDA graph."""

    def __init__(self, model, norm, sampler, device):
        self.model = model
        self.sampler = sampler
        self.lo = torch.tensor(norm.lo, dtype=torch.float64, device=device)
        self.scale = torch.tensor(norm.hi - norm.lo, dtype=torch.float64, device=device)
        self.use_graph = device.type == 'cuda'
        self.device = device
        self.opt = None
        self.graph = None
        self.stage = None

    def losses(self, x, y, hx, hz, h0, n_pred, lmbda):
        encoded, forecast = self.model(x, n_pred)
        l_enc = (encoded[:, :-1] - x[:, 1:]).pow(2).sum(-1).mean()       # Eq. (13), first term
        l_pred = (forecast - y).pow(2).sum(-1).mean()                     # Eq. (13), second term
        l_phy = llg_loss(forecast * self.scale + self.lo, hx, hz, h0) if lmbda > 0 else torch.zeros_like(l_pred)
        return torch.stack((l_enc, l_pred, l_phy)), l_enc + l_pred + lmbda * l_phy   # Eq. (14)

    def step(self, batch, n_pred, lmbda):
        self.opt.zero_grad(set_to_none=False)
        parts, total = self.losses(*batch, n_pred, lmbda)
        total.backward()
        self.opt.step()
        return parts

    def set_stage(self, stage, opt_state=None):
        lr, n_pred, batch, n_in, lmbda = stage
        self.stage = stage
        if self.opt is None:
            self.opt = torch.optim.Adam(self.model.parameters(), lr=lr, capturable=self.use_graph)
            if opt_state is not None:
                self.opt.load_state_dict(opt_state)
        for group in self.opt.param_groups:
            group['lr'] = lr
        self.graph = None
        if not self.use_graph:
            return
        self.static_batch = self.sampler.gather(torch.arange(batch, device=self.device), n_in, n_pred)
        # warm-up steps let autograd and Adam allocate their buffers before capture; the model and
        # optimizer state are restored afterwards so that the warm-up does not change training
        params = [p.detach().clone() for p in self.model.parameters()]
        saved_state = [{k: v.clone() for k, v in st.items()} for st in self.opt.state.values()]
        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.step(self.static_batch, n_pred, lmbda)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_out = self.step(self.static_batch, n_pred, lmbda)
        with torch.no_grad():
            for p, saved in zip(self.model.parameters(), params):
                p.copy_(saved)
            for st, saved in zip(self.opt.state.values(), saved_state or [{}] * len(self.opt.state)):
                for k, v in st.items():
                    if k in saved:
                        v.copy_(saved[k])
                    else:
                        v.zero_()

    def train_batch(self, idx):
        """One optimizer step on the windows idx; returns (loss_enc, loss_pred, loss_llg)."""
        lr, n_pred, batch, n_in, lmbda = self.stage
        batch = self.sampler.gather(idx, n_in, n_pred)
        if self.graph is None:
            return self.step(batch, n_pred, lmbda).detach()
        for buf, new in zip(self.static_batch, batch):
            buf.copy_(new)
        self.graph.replay()
        return self.static_out.detach().clone()


def validation_rmse(model, val, norm, device):
    """RMSE (A/m) of the forecast of N_FORECAST samples from the first N_IN samples."""
    q = torch.tensor(np.stack([norm.forward(t['m']) for t in val]), dtype=torch.float64, device=device)
    with torch.no_grad():
        _, forecast = model(q[:, :config.N_IN], config.N_FORECAST)
    err = norm.inverse(forecast) - norm.inverse(q[:, config.N_IN:])
    return err.pow(2).mean().sqrt().item()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_default_dtype(torch.float64)
    device = torch.device(args.device)
    probes = config.SINGLE_PROBE if args.setup == 'single' else config.TRAIN_PROBES
    schedule = config.SCHEDULES[args.setup]

    train = load_trajectories(args.data_dir, args.train_biases, probes)
    val = load_trajectories(args.data_dir, args.val_biases, probes) if args.val_biases else []
    norm = MinMax.fit(train)
    sampler = WindowSampler(train, norm, device)

    model = LEM(2, config.N_HIDDEN, 2, config.DELTA_LEM).to(device)
    trainer = Trainer(model, norm, sampler, device)
    generator = torch.Generator().manual_seed(args.seed)

    start_epoch, best_val, opt_state = 0, float('inf'), None
    last_path = os.path.join(args.out_dir, 'last.pt')
    if os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        opt_state, start_epoch, best_val = ckpt['optimizer'], ckpt['epoch'] + 1, ckpt['best_val']
        generator.set_state(ckpt['generator'].cpu())
        print(f'resuming at epoch {start_epoch}')

    meta = {'setup': args.setup, 'probes': probes, 'no_llg': args.no_llg, 'norm': norm.state_dict(),
            'train_biases': args.train_biases, 'val_biases': args.val_biases,
            'selection': 'validation' if val else 'final_epoch',
            'n_hidden': config.N_HIDDEN, 'delta': config.DELTA_LEM}
    log_path = os.path.join(args.out_dir, 'log.csv')
    new_log = not os.path.exists(log_path)
    with open(log_path, 'a', newline='') as f:
        log = csv.writer(f)
        if new_log:
            log.writerow(['epoch', 'lr', 'n_pred', 'batch', 'n_in', 'lambda',
                          'loss_enc', 'loss_pred', 'loss_llg', 'val_rmse', 'seconds'])
        for epoch in range(start_epoch, schedule['epochs']):
            stage = list(config.stage_at(args.setup, epoch))
            if args.no_llg:
                stage[-1] = 0.0
            if tuple(stage) != trainer.stage:
                trainer.set_stage(tuple(stage), opt_state)
                opt_state = None
            lr, n_pred, batch, n_in, lmbda = stage

            model.train()
            t0 = time.time()
            sums, n = torch.zeros(3, device=device), 0
            for idx in sampler.epoch(n_in, n_pred, batch, generator):
                sums += trainer.train_batch(idx)
                n += 1
            sums = (sums / max(n, 1)).tolist()

            val_rmse = ''
            if not val:
                if epoch + 1 == schedule['epochs']:
                    torch.save({**meta, 'model': model.state_dict(), 'epoch': epoch, 'val_rmse': None},
                               os.path.join(args.out_dir, 'best.pt'))
            elif (epoch + 1) % args.val_every == 0 or epoch + 1 == schedule['epochs']:
                model.eval()
                val_rmse = validation_rmse(model, val, norm, device)
                if val_rmse < best_val:
                    best_val = val_rmse
                    torch.save({**meta, 'model': model.state_dict(), 'epoch': epoch, 'val_rmse': val_rmse},
                               os.path.join(args.out_dir, 'best.pt'))
            log.writerow([epoch, lr, n_pred, batch, n_in, lmbda, *sums, val_rmse, round(time.time() - t0, 1)])
            f.flush()
            torch.save({**meta, 'model': model.state_dict(), 'optimizer': trainer.opt.state_dict(), 'epoch': epoch,
                        'best_val': best_val, 'generator': generator.get_state()}, last_path)


if __name__ == '__main__':
    main()
