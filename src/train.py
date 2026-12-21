"""Rice variety classification - reproducible training script.

Uses the 80/10/10 split already in train/, val/ and test/:
- train/ to fit the model
- val/   for early stopping and learning-rate scheduling
- test/  touched exactly once, for the final score

    python src/train.py                 # 64x64 input (best result)
    python src/train.py --size 28       # same input size as the notebook

Writes results/metrics.json, results/confusion_matrix.png, results/training_curves.png and
models/rice_cnn.keras.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
SEED = 101


def load(split: str, size: int, batch: int, shuffle: bool) -> tf.data.Dataset:
    return tf.keras.utils.image_dataset_from_directory(
        ROOT / split, image_size=(size, size), batch_size=batch, label_mode="categorical",
        shuffle=shuffle, seed=SEED,
    )


def build_model(size: int, n_classes: int) -> tf.keras.Model:
    """The notebook's CNN, plus input rescaling (pixels 0-255 -> 0-1) and dropout."""
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(size, size, 3)),
        tf.keras.layers.Rescaling(1.0 / 255),
        tf.keras.layers.Conv2D(16, 3, activation="relu"),
        tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64, help="input image size in pixels (the notebook used 28)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    train = load("train", args.size, args.batch, shuffle=True)
    classes = train.class_names
    val = load("val", args.size, args.batch, shuffle=False)
    test = load("test", args.size, args.batch, shuffle=False)
    autotune = tf.data.AUTOTUNE
    train, val, test = (d.cache().prefetch(autotune) for d in (train, val, test))

    model = build_model(args.size, len(classes))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(
        train, validation_data=val, epochs=args.epochs, verbose=2,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2),
        ],
    )

    # Final, single evaluation on the untouched test split
    y_true = np.concatenate([np.argmax(y, axis=1) for _, y in test])
    y_pred = np.argmax(model.predict(test, verbose=0), axis=1)
    test_acc = float((y_true == y_pred).mean())
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True, digits=4)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    model.save(ROOT / "models" / "rice_cnn.keras")

    metrics = {
        "input_size": args.size,
        "epochs_trained": len(history.history["loss"]),
        "images": {"train": int(sum(len(list((ROOT / "train" / c).glob("*"))) for c in classes)),
                   "val": int(sum(len(list((ROOT / "val" / c).glob("*"))) for c in classes)),
                   "test": int(len(y_true))},
        "test_accuracy": round(test_acc, 4),
        "per_class_f1": {c: round(report[c]["f1-score"], 4) for c in classes},
        "parameters": int(model.count_params()),
    }
    (out / f"metrics_{args.size}px.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=classes).plot(
        cmap="Blues", colorbar=False, ax=ax, xticks_rotation=30)
    ax.set_title(f"Test set ({len(y_true)} images) - accuracy {test_acc:.1%}")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, key, label in [(axes[0], "loss", "Loss"), (axes[1], "accuracy", "Accuracy")]:
        ax.plot(history.history[key], label="train")
        ax.plot(history.history[f"val_{key}"], label="validation")
        ax.set_xlabel("Epoch")
        ax.set_title(label)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
