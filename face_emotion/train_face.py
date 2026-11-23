"""Train the face emotion CNN.

CURRENT DATASET (user decision, 2026-11-18): RAF-DB.
The user first chose FERPlus, then rejected it because its
photos are still the 2013 FER2013 photos (only the labels
were new). RAF-DB is fully new: new photos AND new labels.

RAF-DB facts (checked):
  - Real-world Affective Faces Database, Li & Deng, 2017.
  - ~30,000 internet face photos in total; the basic
    single-label part used here has 15,339 images:
    12,271 train + 3,068 test.
  - Photos are colour, 100x100. Each was labelled by
    about 40 annotators.
  - Kaggle (free account needed):
    https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset

RAF-DB label coding (checked, DIFFERENT from FER2013 -
this is the most common source of mistakes):
    1 surprise, 2 fear, 3 disgust, 4 happiness,
    5 sadness, 6 anger, 7 neutral
Project label order (unchanged everywhere in this app):
    0 angry, 1 disgust, 2 fear, 3 happy, 4 sad,
    5 surprise, 6 neutral

The Kaggle download comes as folders: a train folder and a
test folder, each with one subfolder per emotion. Subfolder
names differ between mirrors - they can be the emotion name
(happy, angry, ...) or the RAF-DB number (1..7). The loader
below accepts BOTH, decides the label from the subfolder
name, and prints the per-class counts so a wrong mapping
is visible immediately. Known RAF-DB totals to compare:
    surprise 1619, fear 355, disgust 877, happiness 5957,
    sadness 2460, anger 867, neutral 3204  (total 15,339)

Photos are converted to 48x48 grayscale on load, so the
trained model matches the app exactly: at prediction time
the face crop is also 48x48 grayscale (see detect.py).

Usage (RAF-DB, default):
    python -m face_emotion.train_face --data-root path/to/rafdb --epochs 25
    python -m face_emotion.train_face --data-root path/to/rafdb --epochs 2 --sample 2000
        (quick smoke test only, NOT a final model)

The FERPlus loader from the previous version is kept as an
option (--dataset ferplus, needs fer2013.csv +
fer2013new.csv) but it is NOT the current dataset.

Output:
    face_emotion_model.keras  +  face_metrics.json
"""

import argparse
import json
import os

import numpy as np

# ------------------------------------------------------------------
# RAF-DB
# ------------------------------------------------------------------

# RAF-DB numeric code -> project label index.
RAFDB_CODE_TO_LABEL = {1: 5, 2: 2, 3: 1, 4: 3, 5: 4, 6: 0, 7: 6}

# Emotion folder name (lowercase) -> project label index.
NAME_TO_LABEL = {
    "angry": 0, "anger": 0,
    "disgust": 1, "disgusted": 1,
    "fear": 2, "fearful": 2,
    "happy": 3, "happiness": 3,
    "sad": 4, "sadness": 4,
    "surprise": 5, "surprised": 5,
    "neutral": 6,
}

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
TRAIN_PARTS = {"train", "training"}
TEST_PARTS = {"test", "testing", "valid", "validation", "val"}


def _label_from_folder(folder_name):
    """Project label for an emotion subfolder name, or None."""
    name = folder_name.strip().lower()
    if name in NAME_TO_LABEL:
        return NAME_TO_LABEL[name]
    if name.isdigit() and int(name) in RAFDB_CODE_TO_LABEL:
        return RAFDB_CODE_TO_LABEL[int(name)]
    return None


def find_rafdb_images(root):
    """Walk a RAF-DB folder and return (train_list, test_list).

    Each item is (image_path, project_label). The split comes
    from a train/test folder anywhere in the path. Images
    whose path has no split folder are returned in a third
    list (unsplit) so the caller can decide what to do.
    """
    train, test, unsplit = [], [], []
    for dirpath, _dirnames, filenames in os.walk(root):
        label = _label_from_folder(os.path.basename(dirpath))
        if label is None:
            continue
        parts = {p.lower() for p in dirpath.split(os.sep)}
        if parts & TRAIN_PARTS:
            target = train
        elif parts & TEST_PARTS:
            target = test
        else:
            target = unsplit
        for fn in filenames:
            if fn.lower().endswith(IMAGE_EXTENSIONS):
                target.append((os.path.join(dirpath, fn), label))
    return train, test, unsplit


def _load_image_list(items):
    """Read images as 48x48 grayscale float arrays in 0-1."""
    import cv2

    images, labels = [], []
    for path, label in items:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (48, 48))
        images.append(img)
        labels.append(label)
    X = np.array(images, dtype=np.float32).reshape(-1, 48, 48, 1) / 255.0
    y = np.array(labels, dtype=np.int64)
    return X, y


def load_rafdb(root, sample=None):
    """Load RAF-DB folders into (X_train, y_train, X_test, y_test, info)."""
    train_items, test_items, unsplit_items = find_rafdb_images(root)
    split_method = "dataset train/test folders"
    if not train_items and not test_items and unsplit_items:
        # No split folders anywhere: fall back to a fixed
        # stratified 80/20 split and SAY SO in the info.
        rng = np.random.RandomState(42)
        by_label = {}
        for item in unsplit_items:
            by_label.setdefault(item[1], []).append(item)
        train_items, test_items = [], []
        for _label, items in sorted(by_label.items()):
            idx = rng.permutation(len(items))
            cut = int(0.8 * len(items))
            train_items += [items[i] for i in idx[:cut]]
            test_items += [items[i] for i in idx[cut:]]
        split_method = "fallback stratified 80/20 (no train/test folders found)"
    if not train_items or not test_items:
        raise AssertionError(
            f"RAF-DB images not found under {root}. Found "
            f"train={len(train_items)}, test={len(test_items)}, "
            f"unsplit={len(unsplit_items)}. Expected a train folder "
            "and a test folder, each with one subfolder per emotion "
            "(emotion name or RAF-DB number 1-7)."
        )
    if sample is not None:
        rng = np.random.RandomState(42)
        if len(train_items) > sample:
            idx = rng.choice(len(train_items), size=sample, replace=False)
            train_items = [train_items[i] for i in idx]
    X_train, y_train = _load_image_list(train_items)
    X_test, y_test = _load_image_list(test_items)
    info = {
        "dataset": "RAF-DB (Real-world Affective Faces Database, 2017, Kaggle shuvoalok/raf-db-dataset)",
        "split": split_method,
        "train_counts_by_label": np.bincount(y_train, minlength=7).tolist(),
        "test_counts_by_label": np.bincount(y_test, minlength=7).tolist(),
    }
    return X_train, y_train, X_test, y_test, info


# ------------------------------------------------------------------
# FERPlus (kept as an option, NOT the current dataset)
# ------------------------------------------------------------------

FERPLUS_VOTE_COLUMNS = [
    "neutral", "happiness", "surprise", "sadness", "anger",
    "disgust", "fear", "contempt", "unknown", "NF",
]
FERPLUS_TO_LABEL = {
    "anger": 0, "disgust": 1, "fear": 2, "happiness": 3,
    "sadness": 4, "surprise": 5, "neutral": 6,
}
DROP_REASONS = ["contempt", "unknown", "NF"]


def load_ferplus(csv_path, labels_path, sample=None):
    """FERPlus: FER2013 images + Microsoft majority-vote labels.

    Rows whose majority is contempt/unknown/NF are dropped
    and counted. Both CSVs must line up row by row.
    """
    import pandas as pd

    df = pd.read_csv(csv_path)
    labels_df = pd.read_csv(labels_path)
    if len(df) != len(labels_df):
        raise AssertionError(
            f"Row count mismatch: fer2013.csv {len(df)} rows, "
            f"fer2013new.csv {len(labels_df)} rows."
        )
    if not (df["Usage"].to_numpy() == labels_df["Usage"].to_numpy()).all():
        raise AssertionError(
            "Usage columns do not line up row by row - the label "
            "file does not match this image file."
        )
    missing = [c for c in FERPLUS_VOTE_COLUMNS if c not in labels_df.columns]
    if missing:
        raise ValueError(f"fer2013new.csv is missing vote columns: {missing}")
    votes = labels_df[FERPLUS_VOTE_COLUMNS].to_numpy(dtype=np.int64)
    winners = np.array(FERPLUS_VOTE_COLUMNS, dtype=object)[votes.argmax(axis=1)]
    y_all = np.array([FERPLUS_TO_LABEL.get(w, -1) for w in winners], dtype=np.int64)
    dropped = {r: int((winners == r).sum()) for r in DROP_REASONS}
    keep = y_all >= 0
    original = df["emotion"].to_numpy(dtype=np.int64)
    changed = int((original[keep] != y_all[keep]).sum())
    info = {
        "dataset": "FERPlus (FER2013 images, Microsoft 2016 crowd-sourced labels)",
        "rows_total": int(len(df)),
        "rows_kept": int(keep.sum()),
        "rows_dropped": dropped,
        "labels_changed_vs_fer2013": changed,
    }
    df = df[keep]
    labels = y_all[keep]
    usage = df["Usage"].to_numpy()
    if sample is not None:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(df), size=min(sample, len(df)), replace=False)
        df = df.iloc[idx]
        labels = labels[idx]
        usage = usage[idx]
    pixels = np.array(
        [np.fromstring(p, sep=" ", dtype=np.uint8) for p in df["pixels"]],
        dtype=np.uint8,
    )
    assert pixels.shape[1] == 48 * 48, f"Expected 2304 pixels, got {pixels.shape[1]}"
    images = pixels.reshape(-1, 48, 48, 1).astype("float32") / 255.0
    train_mask = usage == "Training"
    return images[train_mask], labels[train_mask], images[~train_mask], labels[~train_mask], info


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["rafdb", "ferplus"], default="rafdb")
    parser.add_argument("--data-root", default="rafdb",
                        help="RAF-DB folder containing train/ and test/")
    parser.add_argument("--csv", default="fer2013.csv")
    parser.add_argument("--labels", default="fer2013new.csv")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--output", default="face_emotion_model.keras")
    args = parser.parse_args()

    from face_emotion.emotion_cnn import EMOTION_LABELS, build_cnn

    if args.dataset == "rafdb":
        print(f"Loading RAF-DB from {args.data_root} ...")
        X_train, y_train, X_test, y_test, info = load_rafdb(
            args.data_root, sample=args.sample
        )
        model_name = "RAF-DB CNN, middle level, 4 blocks"
    else:
        print(f"Loading FERPlus from {args.csv} + {args.labels} ...")
        X_train, y_train, X_test, y_test, info = load_ferplus(
            args.csv, args.labels, sample=args.sample
        )
        model_name = "FERPlus CNN, middle level, 4 blocks"

    print(f"Dataset info: {info}")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Train label counts: {np.bincount(y_train, minlength=7)}")

    model = build_cnn()
    model.summary()
    model.fit(
        X_train, y_train,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_data=(X_test, y_test),
        verbose=1,
    )
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {accuracy:.4f}")
    model.save(args.output)
    with open("face_metrics.json", "w") as f:
        json.dump({
            "model": model_name,
            "labels": EMOTION_LABELS,
            "epochs": args.epochs,
            "sample": args.sample,
            "test_accuracy": float(accuracy),
            "test_loss": float(loss),
            "train_samples": int(len(y_train)),
            "test_samples": int(len(y_test)),
            **info,
        }, f, indent=2)
    print(f"Saved {args.output} and face_metrics.json")


if __name__ == "__main__":
    main()
