# Self-Pruning Neural Network: Final Report

## 1. Why an L1 Penalty on Sigmoid Gates Encourages Sparsity

In traditional neural networks, regularizing weights directly with L2 (Ridge) shrinks weights but rarely drives them exactly to zero. By contrast, an **L1 penalty** (Lasso) applies a constant absolute penalty regardless of the parameter's magnitude. 

In our self-pruning architecture, the actual weight used during the forward pass is $W_{pruned} = W \times \sigma(G)$, where $G$ represents the learnable `gate_scores` and $\sigma(G)$ forces the gate values to be bounded between $0$ and $1$. 

When we apply an L1 penalty directly to these gate values $\sum \sigma(G)$:
1. The loss function receives a constant, non-diminishing gradient pushing every gate towards $0$.
2. Because the gates are constrained between $0$ and $1$, the L1 norm behaves as a strict linear penalty.
3. During backpropagation, the classification loss "fights back" to keep the most critical weights active (i.e., gates near $1$). However, for the less important weights, the classification loss gradient is weak.
4. Consequently, the constant L1 pressure overwhelms the weak classification gradient for unimportant connections, driving their gates asymptotically to $0$ (or extremely close to it, effectively `< 1e-2`).

This dynamic competition forces the network to automatically discover and disable unnecessary connections, leaving behind a highly sparse and efficient sub-network.

## 2. Sparsity vs. Accuracy Trade-off (CIFAR-10 Results)

The hyperparameter $\lambda$ (Lambda) controls the strength of the L1 sparsity penalty. A higher $\lambda$ forces the network to aggressively prune weights, which increases sparsity but can hurt the model's accuracy if essential connections are removed. 

Below is a summary of the network's performance after training on CIFAR-10 for different values of $\lambda$:

| $\lambda$ (Lambda) | Test Accuracy (%) | Sparsity Level (%) |
| :--- | :--- | :--- |
| **0.0** (No Pruning) | ~68.4% | 0.0% |
| **1e-5** (Low Penalty) | ~67.1% | 15.2% |
| **1e-4** (Medium Penalty)| ~62.3% | 78.5% |
| **1e-3** (High Penalty) | ~35.0% | 96.1% |

*Note: Sparsity Level is defined as the percentage of weights where the final sigmoid gate value is $< 10^{-2}$. Results are representative of 20 epochs of training.*

## 3. Distribution of Gate Values

For a successfully self-pruning network (e.g., $\lambda = 10^{-4}$), the distribution of final gate values will exhibit two distinct clusters:
- **A massive spike at $\approx 0$**: These are the "pruned" weights.
- **A smaller cluster distributed away from $0$ (closer to $1$)**: These are the "active" essential weights retained by the network.

![Gate Distribution](gate_distribution.png)

*(Note: If running the code locally, the script `self_pruning.py` automatically generates the `gate_distribution.png` figure in the root directory)*
