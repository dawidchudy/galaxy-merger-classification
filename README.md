# galaxy-merger-classification

Master's thesis project: can a CNN tell merging galaxies apart from
non-mergers, and which part of the image does it actually use? Three identical
networks are trained on the same mock galaxies, seen three ways:

- **CNN1** - the image as observed (`raw`)
- **CNN2** - the fitted Sérsic model (`mod`), i.e. the smooth light of the galaxies
- **CNN3** - the residual left after subtracting the model (`res`), i.e. the faint disturbed structure

![raw, Sérsic model and residual](figures/representation-triplet.png)

## Results

Test split: ~51k galaxies from merger sequences held out entirely.

| | sees | accuracy | F1 | AUC |
|---|---|---|---|---|
| CNN1 | raw image | 73.9% | 73.9% | 0.811 |
| CNN2 | Sérsic model | 70.4% | 70.4% | 0.769 |
| CNN3 | residual | 68.2% | 68.3% | 0.740 |

![ROC and metrics for the three networks](figures/three-way-comparison.png)

Both halves work on their own, but they are useful at different times:
the Sérsic model wins before coalescence, the residual after it.

| fraction correct | pre-merger | ongoing | post-merger |
|---|---|---|---|
| CNN1 (raw) | **79.5%** | **65.9%** | 57.8% |
| CNN2 (Sérsic) | 76.5% | 59.1% | 54.6% |
| CNN3 (residual) | 72.6% | 62.8% | **55.3%** |

![Accuracy against redshift and against time from coalescence](figures/performance-by-stage.png)

Accuracy also falls with redshift, as the galaxies get smaller on the detector.

The epoch to keep is picked on the validation split, never on the test one. The
residual network is much the noisiest to train, which is its own result: a
network fed only the faint disturbed structure has less to hold on to.

![Validation accuracy at every checkpoint](figures/epoch-selection.png)

## Data

IllustrisTNG mock images mimicking Hyper Suprime-Cam observations, from the
[galaxy merger challenge](https://doi.org/10.1051/0004-6361/202347775)
(Margalef-Bentabol et al. 2024), of which I am a co-author.

**These cutouts are not a public dataset.** They were produced for the challenge
and shared among its participants; the paper carries no data-availability
statement and no public archive holds them. Ask the challenge authors. The
~528 GB of images are not included here, and nothing in this repository
redistributes them - only the code that reads them.

The pipeline in [`tng-hsc-mocks`](https://github.com/dawidchudy/tng-hsc-mocks) builds equivalent mocks
from sources anyone can obtain, if you want to reproduce the idea rather than
the exact numbers.

Expected layout under `data/tng/`:

```
data/tng/
├── catalog_with_splits.csv      # merger trees + labels
└── snapnum_50_57/ ... snapnum_78_91/
    ├── raw/objID_<id>.fits
    ├── mod/objID_<id>.fits
    └── res/objID_<id>.fits
```

## Usage

```bash
pip install -r requirements.txt

python train.py --representation raw     # repeat with mod / res
python evaluate.py --representation raw --checkpoint runs/raw/model_14.pth
python plots.py                          # every figure above, into figures/
```

`notebooks/merger_cnn.ipynb` walks through the catalogue, draws the
representation triplet above and runs a short sanity-check training.

## Files

| file | what it does |
|---|---|
| `data.py` | catalogue loading, merger-phase flags, splits by sequence, FITS loading |
| `model.py` | the CNN (3 conv blocks + 2 dense layers) |
| `train.py` | training loop, saves per-epoch checkpoints + history |
| `evaluate.py` | scores the test split, metrics table, accuracy per merger stage |
| `plots.py` | epoch selection, ROC and metrics, performance by redshift and stage |

## References

- B. Margalef-Bentabol et al. (2024), *Galaxy merger challenge*, A&A 687, A24 - data and architecture
- Sérsic fits done with [statmorph](https://github.com/vrodgom/statmorph) over [SEP](https://github.com/kbarbary/sep) segmentation maps

## A guided tour of the code

[`docs/walkthrough.md`](docs/walkthrough.md) explains the whole repository line by
line, assuming no prior programming experience.
