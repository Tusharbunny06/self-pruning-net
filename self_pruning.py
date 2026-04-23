import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

class PrunableLinear(nn.Module):
    """
    Custom linear layer with learnable gate parameters.
    Each weight has an associated gate_score (logit).
    sigmoid(gate_score) ∈ (0,1) scales the weight before computation.
    """
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

        # Learnable gate logits — same shape as weight
        # Initialised near 1 so gates start open (~0.73 after sigmoid)
        self.gate_scores = nn.Parameter(
            torch.ones(out_features, in_features))

        # Kaiming init for weights (good for ReLU)
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))

    def forward(self, x):
        # Step 1: map logits → gates in (0, 1)
        gates = torch.sigmoid(self.gate_scores)

        # Step 2: element-wise gating of weights
        pruned_weights = self.weight * gates

        # Step 3: standard affine transform
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self):
        """Return current gate values. Gradients MUST flow through this for sparsity loss."""
        return torch.sigmoid(self.gate_scores)

class SelfPruningNet(nn.Module):
    """
    3-layer feedforward classifier using PrunableLinear throughout.
    All weights participate in the sparsity penalty.
    """
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3 * 32 * 32, 512)  # 3072 → 512
        self.fc2 = PrunableLinear(512, 256)           # 512 → 256
        self.fc3 = PrunableLinear(256, 10)            # 256 → 10 classes

    def forward(self, x):
        x = x.view(x.size(0), -1)   # flatten spatial dims
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)           # raw logits for CrossEntropy

    def sparsity_loss(self):
        """
        L1 penalty = sum of all gate values across every PrunableLinear.
        Encourages gates to go to zero (sparse network).
        """
        total = 0.0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                total += module.get_gates().sum()
        return total

def get_cifar10_loaders(batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010))
    ])
    train_set = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform)
    test_set = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=batch_size,
                             shuffle=True, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=batch_size,
                            shuffle=False, num_workers=2)
    return train_loader, test_loader

def train(model, loader, optimizer, lam, device):
    model.train()
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(inputs)
        # --- Composite loss ---
        cls_loss = criterion(logits, labels)
        sparse_loss = model.sparsity_loss()
        loss = cls_loss + lam * sparse_loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            preds = model(inputs).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total  += labels.size(0)
    return correct / total * 100  # percentage

def compute_sparsity(model, threshold=1e-2):
    """
    Percentage of weights whose gate < threshold.
    A high value means the network has pruned itself aggressively.
    """
    pruned = total = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = module.get_gates()
            pruned += (gates < threshold).sum().item()
            total  += gates.numel()
    return pruned / total * 100

def plot_gate_distribution(model, lam, save_path=None):
    all_gates = []
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            all_gates.append(module.get_gates().detach().cpu().numpy().flatten())
    all_gates = np.concatenate(all_gates)

    plt.figure(figsize=(8, 4))
    plt.hist(all_gates, bins=100, edgecolor='black', color='steelblue')
    plt.title(f'Gate Value Distribution (lam={lam})')
    plt.xlabel('Gate Value')
    plt.ylabel('Count')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    train_loader, test_loader = get_cifar10_loaders()

    EPOCHS = 20
    lambdas = [1e-5, 1e-4, 1e-3]   # low, medium, high
    results = []

    for lam in lambdas:
        print(f'\n=== Training with lam = {lam} ===')
        model = SelfPruningNet().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        for epoch in range(1, EPOCHS + 1):
            loss = train(model, train_loader, optimizer, lam, device)
            if epoch % 5 == 0:
                acc = evaluate(model, test_loader, device)
                sp  = compute_sparsity(model)
                print(f'  Epoch {epoch:2d} | Loss {loss:.4f} | Acc {acc:.2f}% | Sparsity {sp:.2f}%')

        final_acc  = evaluate(model, test_loader, device)
        final_sp   = compute_sparsity(model)
        results.append((lam, final_acc, final_sp))
        print(f'  FINAL -> Accuracy: {final_acc:.2f}%, Sparsity: {final_sp:.2f}%')
        plot_gate_distribution(model, lam, save_path=f'gates_lambda_{lam}.png')

    # Summary table
    print('\n========== RESULTS ==========')
    print(f'{"Lambda":>10} {"Test Acc (%)":>15} {"Sparsity (%)":>15}')
    for lam, acc, sp in results:
        print(f'{lam:>10.1e} {acc:>15.2f} {sp:>15.2f}')
