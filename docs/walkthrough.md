# A guided tour of `galaxy-merger-classification`

This document explains, in plain language, how the code in this repository
works. It assumes you are **new to programming**: every concept is explained
the first time it appears.

## Before you start: Python concepts you will meet

**Modules and imports.** Every `.py` file is a *module*. Code from other files
is pulled in at the top of the file:

```python
import numpy as np              # whole numpy library, nicknamed "np"
from data import load_catalog   # one function from our own data.py
```

**Functions.** Reusable recipes. They take inputs (*arguments*) and hand back
a result:

```python
def normalise(image):
    """Squeeze pixel values into the range 0..1."""
    low, high = image.min(), image.max()
    return (image - low) / (high - low)
```

The triple-quoted string is a *docstring* - a note saying what the function
does. Every function in these projects has one; when opening an unfamiliar
file, read the docstrings first and you already understand 80% of it.

**Classes.** A way to bundle data together with the functions that operate on
it. Two examples you will meet:

- `ClassMap` (building-segmentation): stores class names and their colours,
  and knows how to translate between "colour picture" and "number picture".
- `MergerCNN` (galaxy-merger-classification): a neural network. Its two special
  functions are `__init__` ("build me") and `forward` ("run this input through").

**Command-line options (`argparse`).** Scripts accept settings without editing
code:

```bash
python train.py --epochs 50 --representation raw
```

Look for `parser.add_argument(...)` lines near the bottom of each script -
that is just a menu of options with sensible defaults.

**`if __name__ == "__main__":`.** Found at the bottom of most files. It means
"run this only when the file itself is executed" - so the same file works both
as a library others import from, and as a program you can run directly.

### The libraries used everywhere

| library | what it is |
|---|---|
| **NumPy** (`numpy`) | fast arrays of numbers. An **image is a NumPy array**: a grid of pixel values. `image[10:20, 30:40]` grabs a rectangle of pixels. |
| **pandas** (`pandas`) | tables with named columns, like a programmable spreadsheet. Galaxy catalogues live in these ("DataFrames"). |
| **PyTorch** (`torch`) | builds and trains neural networks. Wraps arrays in *tensors* that GPUs can process. |
| **matplotlib** | draws figures. **astropy** reads astronomy files. **PIL** reads normal images. **scikit-learn** provides ready-made quality metrics. |

### Words from machine learning

- **model / network** - a mathematical function with millions of adjustable
  numbers (*weights*). Adjusting those weights is *training*.
- **training loop** - show examples → measure how wrong the guesses are
  (the *loss*) → nudge weights to be less wrong → repeat thousands of times.
- **epoch** - one full pass through all training images.
- **batch** - images processed together in one go (e.g. 256).
- **train/validation/test split** - three disjoint piles: learn from the first,
  tune choices on the second, touch the third only once for the honest final
  score. Keeping data aside prevents *overfitting* (memorising instead of
  learning).


## How the code works

*Files: `data.py`, `model.py`,
`train.py`, `evaluate.py`, `plots.py`, notebook*

### The problem

When two galaxies collide, tidal forces tear faint streams and tails out of
them. Can a small neural network look at **one image** and answer "merging or
not?" - and which part of the image does it actually use? Three *identical*
networks are trained on three versions of the same pictures:

| name | sees | result (test) |
|---|---|---|
| CNN1 (`raw`) | the image as observed | 73.9% accuracy, AUC 0.811 |
| CNN2 (`mod`) | a smooth fitted model of the two galaxies | 70.4%, 0.769 |
| CNN3 (`res`) | what remains after subtracting the model: the disturbed parts | 68.2%, 0.740 |

Both halves carry information - and they take turns leading depending on the
merger stage.

### data.py - labels and images

A catalogue (a big CSV table via pandas) lists ~500k simulated galaxies with
their file locations and merger timings. Two jobs happen here.

**Physics → labels.** The table stores `time_before_merger` /
`time_after_merger`; `-999.0` is the code for "no such event". `load_catalog`
turns those numbers into simple yes/no columns:

```python
ongoing = has_after & (after >= ONGOING_WINDOW[0]) & (after <= ONGOING_WINDOW[1])
post    = has_after & (after > POST_WINDOW[0]) & (after <= POST_WINDOW[1])
pre     = has_before & ... & ~ongoing
df["label"] = (pre | ongoing | post).astype(int)      # 1 = merger, 0 = not
```

The `&` / `|` operators work on whole columns at once - no for-loops; this is
the standard NumPy/pandas idiom called *vectorisation*.

**Images.** `load_cutout` reads one FITS file, crops/pads it to 128x128 pixels
(`centre_crop`) and squeezes values into 0..1 (`normalise`) so the network
always sees consistent input.

**The split - the most important idea in this project.** Each simulated merger
appears in many snapshots (frames of the same event evolving in time). If rows
were split randomly, nearly identical frames would land in both train and test
and the final score would be cheating. `group_split` therefore assigns whole
*sequences* (`sequence_ID`) to a pile at once:

```python
unique = np.unique(groups)                                     # all sequence ids
order = np.random.default_rng(seed).permutation(len(unique))   # shuffled order
targets = np.floor(np.cumsum(fractions) * len(df)).astype(int) # 75/15/10 quotas
# then walk sequences in shuffled order, filling train -> val -> test
```

### model.py - the network

```python
class MergerCNN(nn.Module):
    def __init__(self, ...):
        self.features   = nn.Sequential(*layers)   # image-processing half
        self.classifier = nn.Sequential(*head)     # decision-making half
    def forward(self, x):
        return self.classifier(self.features(x))
```

A **CNN** (convolutional neural network) slides small windows across the image
to detect local patterns - edges first, then curves, then whole shapes. One
block here = Conv2d (detect) → ReLU (keep positive signals) → BatchNorm (keep
numbers nicely scaled) → MaxPool (shrink by keeping summaries) → Dropout
(temporarily silence random neurons so the net cannot over-rely on any one).
This exact architecture comes from the published galaxy-merger-challenge paper,
so numbers are comparable. The output is a single number between 0 and 1:
the score for "merging".

### train.py - the learning loop

```python
out = model(images)              # 1. guess
loss = criterion(out, target)    # 2. measure wrongness (BCE loss)
optimizer.zero_grad()
loss.backward()                  # 3. work out which weights caused the error
optimizer.step()                 # 4. nudge those weights to reduce it
```

These five lines are the heart of every deep-learning program ever written;
everything else is bookkeeping. After each epoch the model is saved
(`model_<epoch>.pth`) and the losses appended to `history.csv`, so plots can
later show when longer training stops helping (that is when you pick an epoch).

`balanced_threshold` chooses where "score counts as merger" instead of lazily
using 0.5: sort all scores best-first, count true/false positives at every
possible cut-off (`np.cumsum`), keep the cut where false positives equal false
negatives.

### evaluate.py + plots.py - the report card

`evaluate.py` loads one saved checkpoint, scores the split you name (`--split`,
the untouched test set by default) and prints metrics from scikit-learn:

- **precision** of guessed mergers, how many really were; **recall**, how many
  real mergers were found; **F1**, their balance; **ROC AUC** - the probability
  that a random merger gets a higher score than a random non-merger
  (0.5 = coin flip, 1.0 = perfect ranking).
- `recall_by_phase` repeats the scoring separately for pre-/ongoing/post-merger
  galaxies - this is where CNN1/2/3 swap places.

Scores are written to `results/scores_raw_test.csv` etc., and `plots.py` draws
the README's three figures from them: which epoch was kept, ROC and metrics for
the three networks, and how accuracy varies with redshift and merger stage. Full
run order:

```bash
python train.py --representation raw        # repeat for mod and res
python evaluate.py --representation raw --checkpoint runs/raw/model_14.pth
python plots.py
```

