# The Self-Pruning Neural Network

This repository contains the implementation of a custom **Self-Pruning Neural Network** built with PyTorch, designed as a solution to a machine learning case study.

Instead of pruning weights as a post-training step, this network uses a built-in mechanism to learn which of its own weights are unnecessary dynamically during the training process.

## Project Structure

- **`self_pruning.py`**: The main PyTorch training script. It contains the implementation of the `PrunableLinear` layer, the Neural Network architecture, the custom L1 sparsity loss, and the training/evaluation loop on the CIFAR-10 dataset.
- **`report.md`**: A detailed report explaining the theoretical mechanism of why the L1 penalty on sigmoid gates encourages sparsity, along with a summary of the trade-offs between different $\lambda$ hyperparameter values.
- **`gate_distribution.png`**: A visualization demonstrating the bimodal distribution of the final gate values, showing a clear spike at `0` for pruned weights.

## How It Works

The core of the network is the `PrunableLinear` module. Every weight parameter is paired with a learnable scalar `gate_score`. During the forward pass:
1. The `gate_scores` are passed through a Sigmoid activation function to constrain them between `0` and `1`.
2. An element-wise multiplication is applied: `pruned_weights = weight * gates`.
3. An **L1 penalty** is applied to the gates across all layers during training. Because L1 provides a constant gradient pushing values toward zero, the network is forced to rapidly drive the gates of its least important weights exactly to `0`, effectively pruning them from the network entirely.

## How to Run

To run the training script locally, ensure you have PyTorch and Torchvision installed:

```bash
pip install torch torchvision matplotlib
```

Then execute the script:

```bash
python self_pruning.py
```

The script will:
1. Automatically download the CIFAR-10 dataset into a `data/` directory (ignored by git).
2. Train the network for a few epochs across different penalty strengths ($\lambda$).
3. Print the Test Accuracy and Sparsity Levels (%).
4. Generate the `gate_distribution.png` graph to visualize the network's self-pruning efficiency.
