<h1 align="center">NN-framework</h1>

<p align="center">
  <strong>A small, hand-made neural network library for building, training and running dense networks.</strong><br>
  Pure NumPy — no PyTorch, no TensorFlow.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Language-Python-blue" alt="Language">
  <img src="https://img.shields.io/badge/Framework-NumPy-013243" alt="NumPy">
  <img src="https://img.shields.io/badge/GUI-PyQt5-41cd52" alt="PyQt5">
  <img src="https://img.shields.io/badge/Tests-8%20passing-brightgreen" alt="Tests">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
</p>

---

## About the project

**NN-framework** is a small, hand-made neural network library written from scratch to understand what happens inside a dense network. It implements the forward pass, backpropagation, the optimizer and the training loop directly with NumPy, then uses the same network to classify handwritten digits from MNIST and to power a small PyQt5 drawing app.

## Demo

<p align="center">
  <img src="docs/assets/demo.gif" alt="PyQt5 demo: drawing a 4 with live probability bars and a final 4 prediction at 99% confidence" width="800">
</p>
<p align="center"><em>Drawing a 4 in the PyQt5 demo; the prediction updates live and ends at 4 with 99% confidence.</em></p>

## Key features

* **NumPy core:** dense layers, activations, losses, backpropagation and vanilla SGD — no autograd.
* **Activations and losses:** ReLU, LeakyReLU, Sigmoid, Softmax, MSE and categorical cross-entropy.
* **Training utilities:** mini-batches, optional validation, loss/accuracy history, progress bars and JSON save/load.
* **MNIST example:** CSV loader, normalization, one-hot labels and a 784-64-16-10 classifier.
* **Interactive demo:** a PyQt5 canvas with live digit prediction and probability bars.

## Architecture and How It Works

<p align="center">
  <img src="docs/assets/architecture.svg" alt="NN-framework architecture" width="850">
</p>

The example is a fully connected `784 → 64 → 16 → 10` classifier trained on MNIST with categorical cross-entropy and SGD. `Network` stores the layers and loss; `Dense` implements the forward and backward passes with NumPy; `fit` handles shuffling, mini-batches, backpropagation and weight updates.

The PyQt5 app uses the network: it crops the drawing, scales it to fit in 20×20, centers it in a 28×28 image, normalizes it and calls `predict`.

## Installation

Python 3.11+ and Git LFS

```bash
git lfs install
git clone https://github.com/pauldebise/NN-framework.git
cd NN-framework
git lfs pull
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

From the repository root:

```bash
python main.py
```

This trains the network for 70 epochs (learning rate 0.05, batch size 256), saves `best_model.json`, plots the history and a few predictions, then opens the drawing app.

## Training

The example configuration and the model definition live in `main.py`. The optimizer is SGD.

## Results

<p align="center">
  <img src="docs/assets/training.png" alt="Training and validation accuracy and loss over 70 epochs" width="900">
</p>
<p align="center"><em>70 epochs on MNIST: training accuracy reaches ~99%, while validation plateaus around 97.5% — a mild overfit.</em></p>

## Tests

```bash
python -m unittest discover -s tests -v
```

The 8 tests cover the core math and run in well under a second. No MNIST data is needed.

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.
