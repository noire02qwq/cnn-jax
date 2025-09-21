# CNN CAPTCHA Recognition (Keras + JAX)

This project implements a LeNet-style convolutional neural network for single-digit CAPTCHA recognition. The original PyTorch examples (`torch-example-codes/`) were translated to a Keras 3 + JAX backend workflow. Data loading, training, evaluation, and companion documentation are all included.

## Project Layout

```
.
├── config.json                # Global configuration for data paths, training hyperparameters, model names
├── data/                      # Training & testing images (not tracked here)
├── dataset.py                 # Keras Sequence that loads CAPTCHA images using jax.numpy
├── model.py                   # CaptchaModel definition (LeNet-like CNN with LeakyReLU activations)
├── train.py                   # Training loop in Keras using the JAX backend
├── test.py                    # Evaluation script that reports exact-match accuracy
├── model/                     # Saved model weights & checkpoints (e.g., captcha.1digit.2k.weights.h5)
├── explain-documents/         # Side-by-side explanations of the Keras code vs. the original PyTorch code
└── torch-example-codes/       # Archived PyTorch dataset/model/train/test examples
```

## Requirements

- Python 3.9+
- [Keras 3](https://keras.io) with the JAX backend (`pip install keras jax jaxlib`)
- Pillow, JAX NumPy, and any standard scientific Python dependencies already pulled in by the above

Make sure the environment variable `KERAS_BACKEND=jax` is set before running the scripts (the code also sets it automatically when imported).

## Configuration

Edit `config.json` to adjust data directories, network input sizes, batch size, learning rate, or model filenames. The defaults expect:

- Training images under `data/train-digit/`
- Testing images under `data/test-digit/`
- Final weights saved to `model/captcha.1digit.2k.weights.h5`

## Usage

### 1. Training

```bash
python train.py
```

This will:
- Load the dataset via `CaptchaSequence`
- Train for the configured number of epochs
- Save periodic checkpoints to `model/check.epochXX.weights.h5`
- Save the final weights to `model/captcha.1digit.2k.weights.h5`

### 2. Testing

```bash
python test.py
```

The script loads the weights specified in `config.json` and evaluates the model on the test set, printing the exact-match accuracy for the CAPTCHA strings.

### 3. Reference Documentation

The `explain-documents/` directory contains detailed notes comparing each Keras component to its PyTorch counterpart:

- `dataset-explain.md`
- `model-explain.md`
- `train-explain.md`
- `test-explain.md`

Refer to these when you need a conceptual mapping between the two frameworks.

## Uploading to a New GitHub Repository

1. **Initialize Git (if not already):**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   ```

2. **Create a new repository on GitHub** (via the web UI). Copy the repository URL, e.g., `https://github.com/<username>/<repo>.git`.

3. **Add the remote and push:**
   ```bash
   git remote add origin https://github.com/<username>/<repo>.git
   git branch -M main   # optional; use main as default branch
   git push -u origin main
   ```

After the first push, subsequent changes can be published with:

```bash
git add <files>
git commit -m "Describe your change"
git push
```

You now have a Keras + JAX CAPTCHA recognition project ready for version control and sharing.
