# Face Mask Detection

Real-time face mask detection from a webcam. OpenCV finds faces in every frame, and a
**MobileNetV2** classifier, trained with transfer learning, labels each face **Mask** or
**No Mask** with a confidence score.

**Stack:** Python · TensorFlow / Keras · MobileNetV2 (ImageNet weights) · OpenCV

## How it works

1. **Find faces.** OpenCV's Haar cascade (`haarcascade_frontalface_default.xml`, bundled
   with OpenCV) returns a box for each face in the frame.
2. **Classify each face.** The face is cropped, converted to RGB and resized to 224×224.
   All faces in the frame go through the model in one batch.
3. **The model.** MobileNetV2 pre-trained on ImageNet extracts features; its weights stay
   frozen. A small head (global average pooling → dropout → one sigmoid unit) learns
   mask vs no mask. Random flips and rotations add variety during training, and pixel
   scaling is built into the model, so training and live detection can't disagree on
   preprocessing.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**1. Get the data.** Download the [Face Mask Dataset](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset)
from Kaggle and arrange it as:

```text
data/
  with_mask/
  without_mask/
```

**2. Train.** On a CPU this takes a while; GPU or Google Colab is faster.

```bash
python train.py --data data --epochs 5
```

This prints the validation accuracy and saves `mask_detector.keras`.

**3. Detect:**

```bash
python mask_detector.py                    # webcam, press q to quit
python mask_detector.py --image photo.jpg  # one photo, writes photo_result.jpg
```

## Files

| File | What it does |
|---|---|
| `train.py` | Builds the MobileNetV2 model, trains it on `data/`, saves `mask_detector.keras` |
| `mask_detector.py` | Webcam or single-image detection using the trained model |
| `requirements.txt` | TensorFlow, OpenCV 4.x, NumPy |

The trained model and the dataset are not in the repository because they are large
files. To share a ready-to-run model, attach `mask_detector.keras` to a GitHub Release.

## Limitations

- The Haar cascade is fast but can miss faces in profile, or faces where a mask
  covers much of the face. A DNN face detector, such as OpenCV's YuNet, would be more
  robust.
- Accuracy depends on the dataset. Real webcam lighting differs from the training
  photos, so test on your own camera.
