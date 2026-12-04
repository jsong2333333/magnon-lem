# LEM surrogate for probe magnetization in a magnon–photon circuit

Long Expressive Memory (LEM) encoder–decoder that forecasts the transverse magnetization (Mx, Mz) at
a probe from a short observed history, trained with an optional LLG residual loss.

## Install

```
pip install -r requirements.txt
```

## Data

`--data_dir` points to the ARTEMIS probe output:

```
<data_dir>/<H0>_H0/FieldInTime_spatialM/<ix>_<iy>_{Mx,Mz,Hx,Hz}.txt
```

H0 is the bias in Oe, and (ix, iy) is the probe index.

## Train

```
python train.py --setup single --data_dir DATA --out_dir runs/single_llg
python train.py --setup single --data_dir DATA --out_dir runs/single_nollg --no_llg
python train.py --setup multi  --data_dir DATA --out_dir runs/multi_llg
```

| Option | Default | Description |
| --- | --- | --- |
| `--setup` | required | `single`: probe (60, 125); `multi`: nine training probes |
| `--data_dir` | required | data directory |
| `--out_dir` | required | output directory for `best.pt`, `last.pt` and `log.csv` |
| `--no_llg` | off | disable the LLG loss |
| `--train_biases` | `config.TRAIN_BIASES` | training biases (Oe) |
| `--val_biases` | `config.VAL_BIASES` | validation biases (Oe); pass with no values to train without validation, in which case `best.pt` is the final-epoch model |
| `--val_every` | 10 | epochs between validation forecasts |
| `--seed` | 1 | random seed |
| `--device` | `cuda` if available | device |

Rerunning a command with the same `--out_dir` resumes from `last.pt`. The training schedule is set in
`config.SCHEDULES`.

## Evaluate

```
python evaluate.py --checkpoint runs/single_llg/best.pt --data_dir DATA --out results/single_llg
```

| Option | Default | Description |
| --- | --- | --- |
| `--checkpoint` | required | checkpoint to evaluate |
| `--data_dir` | required | data directory |
| `--out` | required | output prefix; writes `<out>.npz` (forecasts and references) and `<out>.json` (metrics) |
| `--test_biases` | `config.TEST_BIASES` | test biases (Oe) |
| `--device` | `cuda` if available | device |

## Tests

```
pytest tests
```
