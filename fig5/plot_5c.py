import numpy as np
import matplotlib.pyplot as plt
import re

with open('../data/fig5/qfactor_long.log', 'r') as file:
    esprit_result = file.readlines()

f1_pred, f1_truth = {}, {}
f2_pred, f2_truth = {}, {}
for line in esprit_result:
    if 'Mzfield' in line:
        continue
    
    match = re.search(r'trajectory\s+(\d+)', line)
    if not match:
        continue
    traj = int(match.group(1))

    f1_match = re.search(r'f1\s*-\s*([\d.]+)', line)
    f2_match = re.search(r'f2\s*-\s*([\d.]+)', line)

    f1_pred.setdefault(traj, [])
    f2_pred.setdefault(traj, [])
    f1_truth.setdefault(traj, [])
    f2_truth.setdefault(traj, [])

    if 'truth' in line:
        if f1_match:
            f1_truth[traj].append(float(f1_match.group(1)))
        if f2_match:
            f2_truth[traj].append(float(f2_match.group(1)))
    if 'output' in line:
        if f1_match:
            f1_pred[traj].append(float(f1_match.group(1)))
        if f2_match:
            f2_pred[traj].append(float(f2_match.group(1)))

from itertools import product
TRAIN_LOCS = [f'{a}_{b}' for a, b in product([58, 60, 62], [55, 125, 195])]
TEST_LOCS  = [f'{a}_{b}' for a, b in product([58, 59, 60, 61, 62], [125, 195, 160, 55, 90]) if f'{a}_{b}' not in TRAIN_LOCS]
TEST_DATA_IDX = list(range(1550, 2601, 100))
TRAIN_DATA_IDX = [idx for idx in range(1500, 2601, 50) if idx not in TEST_DATA_IDX]

train_fps = [f'{idx}_{train_loc}' for idx in TRAIN_DATA_IDX for train_loc in TRAIN_LOCS]
test_fps  = [f'{idx}_{test_loc}' for idx in TRAIN_DATA_IDX+TEST_DATA_IDX for test_loc in TRAIN_LOCS+TEST_LOCS \
                if f'{idx}_{test_loc}' not in train_fps]

f1_locations, f2_locations = {}, {}
for loc in test_fps:
    h0, xpos, ypos = loc.split('_')
    h0 = int(h0)
    
    f1_locations.setdefault(h0, [])

    f1_locations[h0].append(f'{xpos}_{ypos}')
    if h0 >= 1800 and h0 <= 2300:
        f2_locations.setdefault(h0, [])
        f2_locations[h0].append(f'{xpos}_{ypos}')

f1_pos_val, f2_pos_val = {}, {}
for h0, locs in f1_locations.items():
    if h0 not in f1_pred or h0 not in f1_truth:
        continue
    f1_p, f1_t = f1_pred[h0], f1_truth[h0]
    assert len(f1_p) == len(f1_t) == len(locs)
    for p, t, loc in zip(f1_p, f1_t, locs):
        f1_pos_val.setdefault(loc, {'p':[], 't':[]})
        f1_pos_val[loc]['p'].append(p)
        f1_pos_val[loc]['t'].append(t)

for h0, locs in f2_locations.items():
    if h0 not in f2_pred or h0 not in f2_truth:
        continue
    f2_p, f2_t = f2_pred[h0], f2_truth[h0]
    assert len(f2_p) == len(f2_t) == len(locs)
    for p, t, loc in zip(f2_p, f2_t, locs):
        f2_pos_val.setdefault(loc, {'p':[], 't':[]})
        f2_pos_val[loc]['p'].append(p)
        f2_pos_val[loc]['t'].append(t)

print(f1_pos_val)
print(f2_pos_val)