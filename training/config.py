"""Physical constants, data layout, data splits and training schedules."""
import numpy as np

# Physical constants (SI)
MU0 = 4e-7 * np.pi
GAMMA = -1.759e11                      # signed gyromagnetic ratio, rad s^-1 T^-1
MS = 1.2e4 * 1e3 / (4 * np.pi)         # 4 pi Ms = 1.2e4 G, in A/m
ALPHA = 0.003                          # Gilbert damping
OE_TO_A_PER_M = 1e3 / (4 * np.pi)

# Temporal sampling
DT_SIM = 2.93986593e-15                # ARTEMIS time step, s
DT_DATA = 1000 * DT_SIM                # retained-sample interval, 2.94 ps
RAW_STRIDE = 2                         # the probe files are written every 500 solver steps
RAMP = 80                              # retained samples removed at the start (excitation ramp)
TRACE_LEN = 1620                       # retained samples per trajectory
N_IN = 200                             # observed history used for evaluation (0.59 ns)
N_FORECAST = TRACE_LEN - N_IN          # evaluated continuation (4.17 ns)

# Magnetic bias trajectories (Oe)
ALL_BIASES = list(range(1500, 2601, 50))
TEST_BIASES = list(range(1550, 2551, 100))
VAL_BIASES = [1700, 2200]
TRAIN_BIASES = [b for b in ALL_BIASES if b not in TEST_BIASES + VAL_BIASES]
# biases at which both hybrid modes are fitted (one mode elsewhere)
TWO_MODE_BIASES = [b for b in ALL_BIASES if 1800 <= b <= 2300]

# Probes (ix, iy) at iz = 505, mid-thickness of the film
PROBES = [(ix, iy) for ix in (58, 59, 60, 61, 62) for iy in (55, 90, 125, 160, 195)]
SINGLE_PROBE = [(60, 125)]
TRAIN_PROBES = [(ix, iy) for ix in (58, 60, 62) for iy in (55, 125, 195)]

# Model
N_HIDDEN = 64
DELTA_LEM = 1.0

# Curriculum: (first epoch, learning rate, N_pred, batch size, N_in, lambda)
SCHEDULES = {
    'single': {
        'epochs': 1250,
        'stages': [
            (0, 1e-3, 50, 64, 200, 0.0),
            (50, 1e-3, 75, 64, 200, 0.0),
            (100, 1e-3, 100, 64, 200, 0.0),
            (150, 1e-3, 125, 64, 100, 0.0),
            (200, 1e-3, 150, 64, 100, 1.5e6),
            (250, 1e-3, 175, 64, 200, 1.5e6),
            (350, 5e-4, 200, 128, 200, 2e6),
            (450, 5e-4, 225, 128, 100, 2e6),
            (550, 5e-4, 250, 128, 100, 2.25e6),
            (650, 5e-4, 275, 128, 200, 2.25e6),
            (750, 2.5e-4, 300, 256, 200, 2.25e6),
            (850, 2.5e-4, 325, 256, 100, 2.25e6),
            (950, 2.5e-4, 350, 256, 100, 2.5e6),
            (1050, 2.5e-4, 375, 256, 200, 2.5e6),
            (1150, 1.25e-4, 400, 512, 200, 2.5e6),
        ],
    },
    'multi': {
        'epochs': 1450,
        'stages': [
            (0, 1e-3, 50, 64, 200, 0.0),
            (100, 1e-3, 75, 64, 200, 0.0),
            (200, 1e-3, 100, 64, 200, 0.0),
            (300, 1e-3, 125, 64, 100, 0.0),
            (400, 1e-3, 150, 64, 100, 1.5e6),
            (450, 1e-3, 175, 64, 200, 1.5e6),
            (500, 5e-4, 200, 128, 200, 2e6),
            (550, 5e-4, 225, 128, 100, 2e6),
            (600, 5e-4, 250, 128, 100, 2.25e6),
            (650, 5e-4, 275, 128, 200, 2.25e6),
            (700, 2.5e-4, 300, 256, 200, 2.25e6),
            (800, 2.5e-4, 325, 256, 100, 2.25e6),
            (900, 2.5e-4, 350, 256, 100, 2.5e6),
            (1000, 2.5e-4, 375, 256, 200, 2.5e6),
            (1100, 1.25e-4, 400, 512, 200, 2.5e6),
            (1200, 1.25e-4, 425, 512, 100, 2.5e6),
            (1250, 1.25e-4, 450, 512, 100, 2.5e6),
            (1300, 1.25e-4, 475, 512, 200, 2.5e6),
            (1350, 1.25e-4, 500, 512, 200, 2.5e6),
        ],
    },
}


def stage_at(schedule, epoch):
    """Curriculum stage (lr, n_pred, batch, n_in, lambda) in effect at `epoch`."""
    stages = SCHEDULES[schedule]['stages']
    return [s for s in stages if s[0] <= epoch][-1][1:]
