# Leaf Disease Classification (CNN)

A TensorFlow/Keras CNN that classifies leaf images as **Healthy**, **Powdery**
mildew, or **Rust**, plus a small Flask web app for uploading a leaf image and
getting a prediction.

## Files

```
Leaf_Disease_Classification_CNN.ipynb   # training + evaluation + sample predictions
app.py                                  # Flask app for inference
templates/index.html                    # upload/preview UI used by app.py
requirements.txt
```

## Dataset

[Plant Disease Recognition Dataset](https://www.kaggle.com/datasets/rashikrahmanpritom/plant-disease-recognition-dataset)
on Kaggle — 3 classes (`Healthy`, `Powdery`, `Rust`), with 1,322 training,
60 validation, and 150 test images.

The notebook downloads the dataset with `kagglehub.dataset_download(...)` and
builds the train/validation/test paths from the returned directory, so there
are no hard-coded Kaggle input paths. If KaggleHub asks for credentials, log in
with your Kaggle API token or download the dataset manually and set `path` to
its local folder.

## Pipeline

- Loads images with OpenCV, resizes to **224×224**, converts BGR→RGB, and
  encodes labels with `LabelEncoder`.
- CNN: four `Conv2D` blocks (32 → 64 → 128 → 256 filters) with batch
  normalization, ReLU, and max pooling; then `Flatten → Dense(256, ReLU) →
  Dropout(0.5) → Dense(3, softmax)`.
- Adam (lr `0.001`), sparse categorical cross-entropy, accuracy metric, and
  `EarlyStopping` (`patience=25`, restore best weights).
- Plots training/validation loss and accuracy, evaluates on the test set,
  visualizes sample predictions, and saves the model as `model.h5`.

**Saved run result:** test accuracy **91.33%**, test loss **0.6737**. The
notebook's saved outputs were cleared because they contained local Windows
paths and training logs; these numbers come from that original run.

## Run the notebook

```bash
pip install -r requirements.txt
jupyter lab
```

Open `Leaf_Disease_Classification_CNN.ipynb` and run the cells in order.

## Run the Flask app

The app loads `model.h5` from the project directory by default:

```bash
python app.py
# open http://127.0.0.1:5000
```

You can point it at a different weights file with an environment variable:

```bash
# Windows PowerShell
$env:MODEL_PATH = "path\to\model.h5"; python app.py
# bash
MODEL_PATH=path/to/model.h5 python app.py
```

> **Weights are not committed.** `model.h5` is ~118 MB, which exceeds GitHub's
> 100 MB per-file limit. Train it with the notebook (or place your own file next
> to `app.py` / set `MODEL_PATH`).

## Notes

- `app.py` resizes inputs to **224×224** to match the training input shape
  (the earlier version used 225×225) and supports the `MODEL_PATH` override.
- Not included: `model.h5`, the dataset archive, `uploads/`, virtual
  environments, and scratch notebooks.
