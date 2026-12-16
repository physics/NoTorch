# NoTorch

A lightweight, pure-NumPy implementation of a feedforward neural network trained with mini-batch Stochastic Gradient Descent (SGD), Cross-Entropy loss, and L2 regularization—built from scratch without PyTorch or TensorFlow.

## Features
* **Vectorized Mini-Batch Backpropagation:** Processes entire mini-batches simultaneously using matrix operations (`np.matmul` and `np.hstack`) for fast training on CPU.
* **L2 Regularization (Weight Decay):** Prevents overfitting by scaling weights during each update step (`1 - eta * lmbda / n`).
* **Cross-Entropy Cost Optimization:** Uses simplified output error (`a[-1] - y`) paired with sigmoid activations to avoid learning slowdowns.
* **Numerical Stability:** Clips pre-activation values in `sigmoid(z)` to prevent `np.exp` overflow warnings.

## Project Structure
* `NoTorch.ipynb` — Core `NoTorch` neural network class and MNIST training loop.
* `mnist_loader.py` — Data loading and formatting utilities for the MNIST handwritten digit dataset.
* `mnist.pkl.gz` — Compressed MNIST dataset (automatically downloaded if missing).

---

## MNIST Data Loader Reference (`mnist_loader.py`)

`mnist_loader` is a utility module to load and format the MNIST image dataset. In practice, `load_data_wrapper()` is the function called by the neural network code.

### `load_data()`
Returns the MNIST data as a 3-tuple containing `(training_data, validation_data, test_data)`:
* **`training_data`:** A tuple with two entries:
  1. A NumPy `ndarray` with **50,000 entries**, where each entry is an `ndarray` of **784 values** representing the `28 x 28 = 784` normalized pixel intensities of a single MNIST image.
  2. A NumPy `ndarray` containing **50,000 entries** representing the corresponding digit labels (`0...9`).
* **`validation_data` & `test_data`:** Structured identically to `training_data`, except each contains **10,000 images** and labels.

### `load_data_wrapper()`
Returns `(training_data, validation_data, test_data)` built on top of `load_data()`, reshaped into formats convenient for neural network matrix operations:
* **`training_data`:** A list of **50,000 2-tuples `(x, y)`**:
  * `x` is a `(784, 1)` column vector (`numpy.ndarray`) containing the input image.
  * `y` is a `(10, 1)` one-hot unit vector (`numpy.ndarray`) with `1.0` at the index of the correct digit and `0.0` elsewhere.
* **`validation_data` & `test_data`:** Lists of **10,000 2-tuples `(x, y)`**:
  * `x` is a `(784, 1)` column vector (`numpy.ndarray`) containing the input image.
  * `y` is the corresponding classification integer (`0...9`), making accuracy evaluation straightforward.

### `vectorized_result(j)`
Converts a digit label `j` (`0...9`) into a 10-dimensional `(10, 1)` unit vector with `1.0` in the `j`-th position and `0.0` elsewhere.

---

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install numpy jupyter
   ```

2. **Run the notebook:**
   Open `NoTorch.ipynb` in Jupyter Notebook or VS Code and run all cells. If `mnist.pkl.gz` is not in the working directory, `mnist_loader.py` will fetch it automatically.

3. **Default Hyperparameters:**
   * **Architecture:** `[784, 100, 100, 10]` (784 inputs, two 100-node hidden layers, 10 outputs)
   * **Epochs:** `30`
   * **Learning Rate (`eta`):** `0.5`
   * **Regularization (`lmbda`):** `5.0`
   * **Mini-Batch Size:** `10`
