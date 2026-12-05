# LEM surrogate for probe magnetization in a magnon–photon circuit

Long Expressive Memory (LEM) encoder–decoder that forecasts the transverse magnetization (Mx, Mz) at
a probe from a short observed history, trained with an optional LLG residual loss.

## Setup

```
pip install -r requirements.txt
```

Download `magnon_lem_data.zip` from https://doi.org/10.5281/zenodo.24869562 and unzip it in the repository root. This fills `data/`.

## Train

```
cd training
python train.py --setup single --data_dir ../data/probes --out_dir runs/single_llg
python train.py --setup single --data_dir ../data/probes --out_dir runs/single_nollg --no_llg
python train.py --setup multi  --data_dir ../data/probes --out_dir runs/multi_llg
```

| Option | Default | Description |
| --- | --- | --- |
| `--setup` | required | `single`: probe (60, 125); `multi`: nine training probes |
| `--data_dir` | required | probe data directory |
| `--out_dir` | required | output directory for `best.pt`, `last.pt` and `log.csv` |
| `--no_llg` | off | disable the LLG loss |
| `--train_biases` | `config.TRAIN_BIASES` | training biases (Oe) |
| `--val_biases` | `config.VAL_BIASES` | validation biases (Oe); pass with no values to train without validation |
| `--val_every` | 10 | epochs between validation forecasts |
| `--seed` | 1 | random seed |
| `--device` | `cuda` if available | device |

Rerunning with the same `--out_dir` resumes from `last.pt`. The schedule is set in `config.SCHEDULES`.

## Evaluate

```
cd training
python evaluate.py --checkpoint runs/single_llg/best.pt --data_dir ../data/probes --out results/single_llg
```

| Option | Default | Description |
| --- | --- | --- |
| `--checkpoint` | required | checkpoint to evaluate |
| `--data_dir` | required | probe data directory |
| `--out` | required | output prefix; writes `<out>.npz` and `<out>.json` |
| `--test_biases` | `config.TEST_BIASES` | test biases (Oe) |
| `--device` | `cuda` if available | device |

## Figures

Run from inside each folder.

| Folder | Run | Figure |
| --- | --- | --- |
| `fig2/` | `python fig2.py` | Fig. 2(b)–(e) |
| `fig4/` | `plot_4*.ipynb` | Fig. 4 |
| `fig5/` | `plot_5*.ipynb` | Fig. 5 |
| `fig6/` | `plot_6.ipynb` | Fig. 6 |
| `fig7/` | `python fig7.py` | Extended Data Fig. 7 |
| `fig8/` | `python fig8.py` | Extended Data Fig. 8 |

## Tests

```
cd training
pytest tests
```
