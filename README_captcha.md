# AI-Based CAPTCHA Recognition

A deep learning project that automatically solves 5-character CAPTCHAs using a Convolutional Neural Network (CNN) built with Keras/TensorFlow. Includes a Tkinter GUI to load any CAPTCHA image and get an instant prediction with per-character confidence scores.

---

## Demo

The model takes a CAPTCHA image like this:

```
[ gcx6f.png ]  →  Predicted: gcx6f  (confidence per character displayed)
```

---

## How it works

### 1. Dataset
- ~1070 CAPTCHA images stored in `data/samples/`
- Each image is **200×50 pixels**, grayscale
- The filename is the label (e.g. `gcx6f.png` → label is `gcx6f`)
- Characters are lowercase letters + digits: `abcdefghijklmnopqrstuvwxyz0123456789` (36 classes)

### 2. Preprocessing
- Images are read in grayscale and normalized to `[0, 1]`
- Labels are **one-hot encoded** — each of the 5 character positions becomes a vector of length 36
- Data split: 970 samples for training, remaining for testing, with an additional 30% validation split from training

### 3. Model Architecture

The model treats CAPTCHA recognition as **5 simultaneous classification problems** — one per character position.

```
Input (50×200×1 grayscale image)
        │
   Conv2D(16, 3×3, relu)
   MaxPooling2D          → 25×100
        │
   Conv2D(32, 3×3, relu)
   MaxPooling2D          → 13×50
        │
   Conv2D(32, 3×3, relu)
   BatchNormalization
   MaxPooling2D          → 7×25
        │
   Flatten
        │
   ┌────┴────┬────────┬────────┬────────┐
Branch 1  Branch 2  Branch 3  Branch 4  Branch 5
Dense(64) Dense(64) Dense(64) Dense(64) Dense(64)
Dropout   Dropout   Dropout   Dropout   Dropout
Dense(36) Dense(36) Dense(36) Dense(36) Dense(36)
softmax   softmax   softmax   softmax   softmax
```

- **Loss**: categorical crossentropy (one per branch)
- **Optimizer**: Adam
- **Epochs**: 25, batch size 32

### 4. Prediction
- The trained model is saved as `captcha_model_test1.h5`
- At inference, an image is resized to 200×50, normalized, and passed through the model
- Each branch outputs a probability distribution over 36 characters — `argmax` gives the predicted character
- Final prediction = concatenation of 5 predicted characters

### 5. GUI
A Tkinter interface lets you:
- Browse and load any CAPTCHA image
- See the predicted text
- See the confidence percentage for each of the 5 characters

---

## Project structure

```
captcha_code/
├── main.ipynb                  # Full pipeline: training, evaluation, GUI
├── captcha_model_test1.h5      # Trained model weights
└── data/
    └── samples/                # CAPTCHA images (filename = label)
        ├── gcx6f.png
        ├── 2b827.png
        └── ...
```

---

## Requirements

```
Python 3.11
tensorflow / keras
opencv-python (cv2)
numpy
scikit-learn
matplotlib
Pillow
```

Install all dependencies:
```bash
pip install tensorflow opencv-python numpy scikit-learn matplotlib pillow
```

---

## Usage

### Train the model
Open `main.ipynb` in Jupyter and run all cells from top to bottom. The trained model will be saved as `captcha_model_test1.h5`.

### Run the GUI (using the pre-trained model)
Run the last cell in `main.ipynb`, or extract it into a standalone script. A window will open where you can load any CAPTCHA image and get a prediction.

> **Note**: The GUI cell expects `captcha_model.h5` in the same directory. Make sure you have saved the model under that name, or update the path in `load_model(...)`.

---

## Notes

- The model only handles **5-character** CAPTCHAs
- Characters are limited to lowercase letters and digits (no uppercase, no special characters)
- ECB-style independent branch prediction means each character is predicted independently — the model does not use sequence context between characters
