# Rice variety classification with a CNN

Classifies grain images into five rice varieties grown in Turkey (**Arborio, Basmati, Ipsala, Jasmine, Karacadag**) with a small convolutional neural network in TensorFlow/Keras.

**Test accuracy: 98.7 %** on 1,513 images the model never saw during training or tuning.

![Confusion matrix](results/confusion_matrix.png)

## Data

A 15,080-image subset (about 3,000 per variety) of the [Rice Image Dataset](https://www.muratkoklu.com/datasets/) by Koklu et al. (75,000 images in total). Images are split 80 / 10 / 10 into `train/`, `val/` and `test/` with a fixed seed. (The Ipsala folder is spelled `Ispala`.)

## Results

| Input size | Parameters | Test accuracy | Lowest per-class F1 |
|---|---|---|---|
| 28 × 28 (as in the notebook) | 65 k | 97.6 % | 0.969 (Karacadag) |
| **64 × 64** | 415 k | **98.7 %** | 0.984 (Jasmine) |

Most remaining errors are Basmati ↔ Jasmine (both long grains) and Karacadag ↔ Arborio (both short, round grains), which matches how the grains look.

![Training curves](results/training_curves.png)

## Model

Two convolution + max-pooling blocks, then dense layers of 64 and 128 units and a 5-way softmax. Trained with Adam, early stopping and learning-rate reduction on the validation loss. Architecture diagram: [`architecture.png`](architecture.png).

## How it was evaluated

The first version in `rice-classification.ipynb` used the same images for validation (early stopping) and for the final test score, which makes the score slightly optimistic. `src/train.py` keeps the three splits separate: `val/` is used for early stopping and the `test/` folder is evaluated exactly once at the end. The original 97.5 % held up (97.6 % on the clean test split at 28 × 28).

## Run it

```bash
pip install -r requirements.txt
python src/train.py            # 64 x 64 input, about 2 minutes on a laptop CPU
python src/train.py --size 28  # the notebook's input size
```

Outputs: `results/metrics_<size>px.json`, `results/confusion_matrix.png`, `results/training_curves.png` and the trained model in `models/rice_cnn.keras`.
