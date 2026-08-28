"""Catalogue handling and image loading for the merger classification project."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_ROOT = Path("data/tng")
CATALOG = Path("data/tng/catalog_with_splits.csv")
IMAGE_SIZE = 128
REPRESENTATIONS = ("raw", "mod", "res")

MISSING_TIME = -999.0
PRE_WINDOW = (-0.8, -0.1)
ONGOING_WINDOW = (-0.1, 0.1)
POST_WINDOW = (0.1, 0.3)
#: Bin edges the mocks were cut at; plots.py scores accuracy inside each.
REDSHIFT_BINS = (0.1, 0.31, 0.52, 0.76, 1.0)

OBJ_ID = re.compile(r"objID_(\d+)\.fits$", re.IGNORECASE)


def load_catalog(path=CATALOG):
    """Read the catalogue and add the derived label / phase / bin columns."""
    df = pd.read_csv(path, low_memory=False)
    before = df["time_before_merger"].to_numpy(dtype=float)
    after = df["time_after_merger"].to_numpy(dtype=float)

    has_before = before != MISSING_TIME
    has_after = after != MISSING_TIME
    ongoing = has_after & (after >= ONGOING_WINDOW[0]) & (after <= ONGOING_WINDOW[1])
    post = has_after & (after > POST_WINDOW[0]) & (after <= POST_WINDOW[1])
    pre = has_before & (before > PRE_WINDOW[0]) & (before <= PRE_WINDOW[1]) & ~ongoing

    df["is_pre"] = pre
    df["is_ongoing"] = ongoing
    df["is_post"] = post
    df["label"] = (pre | ongoing | post).astype(int)
    return df


def phase_of(row):
    """One of 'pre', 'ongoing', 'post' or 'none' for a single catalogue row."""
    if row["is_ongoing"]:
        return "ongoing"
    if row["is_pre"] and row["is_post"]:
        return "pre" if abs(row["time_before_merger"]) < abs(row["time_after_merger"]) else "post"
    if row["is_pre"]:
        return "pre"
    if row["is_post"]:
        return "post"
    return "none"


def snapshot_group(snapnum):
    """Directory name the cutout of this snapshot lives in."""
    for name, low, high in (
        ("snapnum_50_57", 50, 57),
        ("snapnum_58_66", 58, 66),
        ("snapnum_67_77", 67, 77),
        ("snapnum_78_91", 78, 91),
    ):
        if low <= snapnum <= high:
            return name
    raise ValueError(f"snapnum {snapnum} is outside the sample")


def attach_paths(df, root=DATA_ROOT, representation="raw"):
    """Add the path of each cutout, dropping rows whose file is missing."""
    if representation not in REPRESENTATIONS:
        raise ValueError(f"unknown representation {representation!r}")
    paths = []
    keep = []
    for row in df.itertuples():
        path = Path(root) / snapshot_group(row.snapnum) / representation / f"objID_{row.ID}.fits"
        paths.append(str(path))
        keep.append(path.exists())
    out = df.loc[keep].copy()
    out["path"] = [p for p, k in zip(paths, keep) if k]
    print(f"{representation}: {len(out)}/{len(df)} cutouts found on disk")
    return out.reset_index(drop=True)


def group_split(df, fractions=(0.75, 0.15, 0.10), seed=0):
    """Split into train/valid/test without breaking merger sequences apart."""
    if "set" in df.columns:
        return tuple(df[df["set"] == name] for name in ("train", "val", "test"))

    groups = df["sequence_ID"].to_numpy()
    unique = np.unique(groups)
    order = np.random.default_rng(seed).permutation(len(unique))
    targets = np.floor(np.cumsum(fractions) * len(df)).astype(int)
    targets[-1] = len(df)

    assignment = np.full(len(unique), len(fractions) - 1, dtype=int)
    filled, part = 0, 0
    for i in order:
        while part < len(fractions) - 1 and filled >= targets[part]:
            part += 1
        assignment[i] = part
        filled += (groups == unique[i]).sum()

    part_of_row = assignment[np.searchsorted(unique, groups)]
    return tuple(df[part_of_row == part] for part in range(len(fractions)))


def centre_crop(image, size=IMAGE_SIZE):
    """Centre crop to size x size, zero-padding anything smaller."""
    h, w = image.shape[-2:]
    if h < size or w < size:
        padded = np.zeros((size, size), dtype=image.dtype)
        padded[:h, :w] = image[:size, :size]
        return padded
    top, left = (h - size) // 2, (w - size) // 2
    return image[top:top + size, left:left + size]


def normalise(image):
    """Rescale one image to 0..1, so the network always sees the same range."""
    image = np.nan_to_num(np.asarray(image, dtype=np.float32))
    low, high = image.min(), image.max()
    if high <= low:
        return np.zeros_like(image)
    return (image - low) / (high - low)


def load_cutout(path, size=IMAGE_SIZE):
    """One FITS cutout, cropped and normalised, ready for the network."""
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdul:
        image = np.asarray(hdul[0].data, dtype=np.float32)
    return normalise(centre_crop(image, size))
