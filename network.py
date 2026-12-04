"""Two-layer LEM encoder-decoder for probe magnetization forecasting."""
import math

import torch
import torch.nn as nn


class LEMCell(nn.Module):
    """Long Expressive Memory cell, Eq. (12): updates c first, then h from the updated c."""

    def __init__(self, ninp, nhid, delta):
        super().__init__()
        self.nhid = nhid
        self.delta = delta
        self.inp2hid = nn.Linear(ninp, 4 * nhid)
        self.hid2hid = nn.Linear(nhid, 3 * nhid)
        self.transform_c = nn.Linear(nhid, nhid)
        std = 1.0 / math.sqrt(nhid)
        for w in self.parameters():
            nn.init.uniform_(w, -std, std)

    def forward(self, u, h, c):
        i_h, i_c, i_hc, i_cc = self.inp2hid(u).chunk(4, 1)
        w_h, w_c, w_cc = self.hid2hid(h).chunk(3, 1)
        delta_h = self.delta * torch.sigmoid(i_h + w_h)
        delta_c = self.delta * torch.sigmoid(i_c + w_c)
        c = (1 - delta_c) * c + delta_c * torch.tanh(w_cc + i_cc)
        h = (1 - delta_h) * h + delta_h * torch.tanh(self.transform_c(c) + i_hc)
        return h, c


class LEM(nn.Module):
    """Encoder and decoder each stack two LEM cells; the encoder's final states initialize the decoder.

    The first decoder input is zero; afterwards the previous prediction is fed back.
    """

    def __init__(self, ninp, nhid, nout, delta=1.0):
        super().__init__()
        self.nhid = nhid
        self.nout = nout
        self.encoder1 = LEMCell(ninp, nhid, delta)
        self.encoder2 = LEMCell(nhid, nhid, delta)
        self.decoder1 = LEMCell(nout, nhid, delta)
        self.decoder2 = LEMCell(nhid, nhid, delta)
        self.readout = nn.Linear(nhid, nout)

    def forward(self, x, n_pred):
        """x: observed history [batch, N_in, ninp]. Returns the one-step encoder readouts
        [batch, N_in, nout] and the forecast [batch, n_pred, nout]."""
        batch = x.shape[0]
        h1, c1, h2, c2 = (x.new_zeros(batch, self.nhid) for _ in range(4))

        encoded = []
        for k in range(x.shape[1]):
            h1, c1 = self.encoder1(x[:, k], h1, c1)
            h2, c2 = self.encoder2(h1, h2, c2)
            encoded.append(torch.tanh(self.readout(h2)))

        forecast = []
        q = x.new_zeros(batch, self.nout)
        for _ in range(n_pred):
            h1, c1 = self.decoder1(q, h1, c1)
            h2, c2 = self.decoder2(h1, h2, c2)
            q = torch.tanh(self.readout(h2))
            forecast.append(q)

        return torch.stack(encoded, 1), torch.stack(forecast, 1)
