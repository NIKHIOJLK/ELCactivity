"""Train the mask / no-mask classifier with transfer learning on MobileNetV2.

Dataset layout (for example the Kaggle "Face Mask Dataset" by omkargurav):

    data/
      with_mask/      face images wearing a mask
      without_mask/   face images without a mask

Usage:

    python train.py --data data --epochs 5

This writes mask_detector.keras, which mask_detector.py loads.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import keras
from keras import layers

IMG_SIZE = (224, 224)
CLASSES = ["with_mask", "without_mask"]  # label 0 = mask, label 1 = no mask


def build_model(pretrained: bool = True) -> keras.Model:
    """MobileNetV2 feature extractor (frozen) plus a small classification head.

    Pixel scaling lives inside the model, so callers pass raw RGB values (0-255)
    both when training and when predicting.
    """
    base = keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet" if pretrained else None,
    )
    base.trainable = False  # only the new head learns; the ImageNet features stay fixed

    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = layers.RandomFlip("horizontal")(inputs)  # augmentation: active only while training
    x = layers.RandomRotation(0.1)(x)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)  # MobileNetV2 expects pixels in [-1, 1]
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)  # probability of "without_mask"

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data", help="folder with with_mask/ and without_mask/")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", default="mask_detector.keras")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="start from random weights (offline smoke test only; accuracy will be poor)",
    )
    args = parser.parse_args()

    data = Path(args.data)
    missing = [c for c in CLASSES if not (data / c).is_dir()]
    if missing:
        raise SystemExit(f"{data} needs sub-folders {CLASSES}; missing: {missing}")

    common = dict(
        validation_split=0.2,
        seed=42,
        image_size=IMG_SIZE,
        batch_size=args.batch_size,
        label_mode="binary",
        class_names=CLASSES,
    )
    train_ds = keras.utils.image_dataset_from_directory(data, subset="training", **common)
    val_ds = keras.utils.image_dataset_from_directory(data, subset="validation", **common)

    model = build_model(pretrained=not args.no_pretrained)
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)

    _, accuracy = model.evaluate(val_ds, verbose=0)
    print(f"validation accuracy: {accuracy:.3f}")
    model.save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
