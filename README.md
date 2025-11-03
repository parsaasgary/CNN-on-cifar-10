# CNN Image Classifier (CIFAR-10) — TensorFlow/Keras + Keras Tuner

This project builds and evaluates a Convolutional Neural Network (CNN) on the CIFAR-10 dataset using TensorFlow/Keras, tunes hyperparameters with Keras Tuner, saves the trained model (`my_model.h5`), and demonstrates simple inference on real-world images (downloaded from the web) in a separate notebook.

---

## Repository Structure

- `CNN.ipynb` — Model development, training, and evaluation on CIFAR-10. Includes multiple architectures and Keras Tuner experiments; saves the trained model to `my_model.h5`.
- `api-test-model.ipynb` — Inference demo: downloads an image from the web using `requests`/`beautifulsoup4`, preprocesses it to 32×32, and predicts with the saved model.
- `my_model.h5` — Trained Keras model (HDF5). Loaded in `api-test-model.ipynb`.
- `my_dir/helloworld/` — Keras Tuner artifacts (e.g., `tuner0.json`, `trial_*/checkpoint.weights.h5`, `build_config.json`, `trial.json`).

---

## What the Project Does

- Trains a CNN on CIFAR-10 (10 classes, 32×32 RGB images).
- Explores several CNN variants and hyperparameters (via Keras Tuner RandomSearch).
- Evaluates with accuracy, `classification_report`, and `confusion_matrix` (seaborn heatmap).
- Saves the best-performing model to `my_model.h5`.
- Loads the saved model and runs predictions on an external image fetched from the internet.

---

## Requirements

- Python 3.9+ (Anaconda recommended on Windows)
- Key Python packages:
  - `tensorflow` (2.x)
  - `keras-tuner`
  - `numpy`, `pandas`
  - `matplotlib`, `seaborn`
  - `scikit-learn`
  - `requests`, `beautifulsoup4`, `urllib3`
  - `Pillow` (PIL)

Quick install (CPU example):

```bash
pip install tensorflow keras-tuner numpy pandas matplotlib seaborn scikit-learn requests beautifulsoup4 pillow urllib3
```

> Note: If you have a compatible NVIDIA GPU, consider installing the GPU-enabled TensorFlow following the official TensorFlow install guide.

---

## Setup (Windows PowerShell)

```powershell
# 1) Create and activate a virtual environment
py -m venv .venv
.\.venv\Scripts\Activate

# 2) Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install tensorflow keras-tuner numpy pandas matplotlib seaborn scikit-learn requests beautifulsoup4 pillow urllib3
```

---

## How to Use

### 1) Train and Evaluate (CIFAR-10)

Open `CNN.ipynb` in Jupyter (or VS Code/Colab) and run cells sequentially:

- Loads CIFAR-10 via Keras datasets.
- Splits train/validation sets (via `train_test_split`).
- Builds and trains several CNN variants (`Sequential`, `Conv2D`, `MaxPooling2D`, `BatchNormalization`, `Dropout`, `Dense`).
- Uses Keras Tuner to search selected hyperparameters (e.g., filter sizes, dense units, dropout rates, learning rate).
- Trains with Adam optimizer and sparse categorical cross-entropy; tracks accuracy.
- Evaluates the final model; plots metrics and confusion matrix.
- Saves the trained model to `my_model.h5`.

> You may see a warning that HDF5 is a legacy format. It’s safe to use here. You can also save in the new Keras format:
>
> ```python
> model.save("my_model.keras")
> ```

### 2) Predict on Real Images (Web Download)

Open `api-test-model.ipynb` and run cells:

- Installs `beautifulsoup4` and `requests` if needed.
- Downloads a random image from the web based on a chosen class/topic.
- Preprocesses the image to 32×32 (center-cropped/resized) and normalizes to `[0, 1]`.
- Loads the saved model: `tf.keras.models.load_model("my_model.h5")`.
- Runs `model.predict` and prints the predicted class.

Minimal standalone example for local images:

```python
import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("my_model.h5")

# Load and preprocess an image
img = Image.open("path/to/image.jpg").convert("RGB").resize((32, 32))
x = np.array(img).astype("float32") / 255.0
x = x[None, ...]  # add batch dimension

# Predict
probs = model.predict(x)[0]
pred_idx = int(np.argmax(probs))
print("Predicted class index:", pred_idx)
```

---

## Notes & Tips

- CIFAR-10 class names (for reference): airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.
- If `keras-tuner` isn’t found, install it with `pip install keras-tuner`.
- If `PIL` is missing, install it with `pip install pillow`.
- The Keras Tuner outputs under `my_dir/helloworld/`. You can inspect `tuner0.json` and `trial_*` folders to review trials and weights.

---




