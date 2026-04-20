import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import math
import matplotlib.pyplot as plt
import numpy as np

# Part 1: The "Prunable" Linear Layer
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Standard weights and biases
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
            
        # Gate scores, registered as parameters so they are updated by optimizer
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.reset_parameters()

    def reset_parameters(self):
        # Initialize weights and biases using standard Kaiming init
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.in_features
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
        
        # Initialize gate scores to be slightly positive 
        # so initial gates (sigmoid) start > 0.5
        nn.init.normal_(self.gate_scores, mean=0.5, std=0.1)

    def forward(self, input):
        # 1. Apply Sigmoid to turn gate_scores into gates between 0 and 1
        gates = torch.sigmoid(self.gate_scores)
        
        # 2. Calculate pruned weights via element-wise multiplication
        pruned_weights = self.weight * gates
        
        # 3. Perform standard linear layer operation
        return F.linear(input, pruned_weights, self.bias)

# Define the Neural Network using PrunableLinear layers
class SelfPruningNet(nn.Module):
    def __init__(self):
        super(SelfPruningNet, self).__init__()
        self.flatten = nn.Flatten()
        # CIFAR-10 images are 3x32x32 = 3072 input features
        self.fc1 = PrunableLinear(3072, 256)
        self.fc2 = PrunableLinear(256, 128)
        self.fc3 = PrunableLinear(128, 10)
        
    def forward(self, x):
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Part 2: Sparsity Regularization Loss function component
def calculate_sparsity_loss(model):
    """
    Calculates the L1 norm of all gate values across all PrunableLinear layers.
    Encourages gates to become zero.
    """
    sparsity_loss = 0.0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            # Calculate gates
            gates = torch.sigmoid(module.gate_scores)
            # Add L1 norm (sum of absolute values, though gates are already >= 0)
            sparsity_loss += torch.sum(gates)
    return sparsity_loss

def get_sparsity_level(model, threshold=1e-2):
    """
    Calculates the percentage of weights whose gate value is below the threshold.
    """
    total_weights = 0
    pruned_weights = 0
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                total_weights += gates.numel()
                pruned_weights += torch.sum(gates < threshold).item()
                
    if total_weights == 0:
        return 0.0
    return (pruned_weights / total_weights) * 100.0

def get_gate_values(model):
    """
    Collects all gate values for visualization.
    """
    all_gates = []
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                all_gates.extend(gates.view(-1).cpu().numpy())
    return all_gates

# Part 3: Training and Evaluation
def train_and_evaluate(lmbda, epochs=3):
    print(f"\n--- Training with Lambda = {lmbda} ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Standard CIFAR-10 data loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    try:
        trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                                download=True, transform=transform)
        testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                               download=True, transform=transform)
    except Exception as e:
        print(f"Failed to download CIFAR10: {e}. Using FakeData fallback for demonstration.")
        from torch.utils.data import TensorDataset
        train_x = torch.randn(1000, 3, 32, 32)
        train_y = torch.randint(0, 10, (1000,))
        trainset = TensorDataset(train_x, train_y)
        test_x = torch.randn(200, 3, 32, 32)
        test_y = torch.randint(0, 10, (200,))
        testset = TensorDataset(test_x, test_y)

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=128,
                                              shuffle=True, num_workers=0)
    testloader = torch.utils.data.DataLoader(testset, batch_size=128,
                                             shuffle=False, num_workers=0)
    
    net = SelfPruningNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    
    # Training Loop
    for epoch in range(epochs):
        net.train()
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            
            optimizer.zero_grad()
            
            outputs = net(inputs)
            
            # Standard Classification Loss
            cls_loss = criterion(outputs, labels)
            
            # Sparsity Regularization Loss
            sparsity_loss = calculate_sparsity_loss(net)
            
            # Total Loss
            loss = cls_loss + lmbda * sparsity_loss
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch {epoch+1}, Avg Loss: {running_loss / len(trainloader):.4f}")
        
    # Evaluation Loop
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            inputs, labels = data[0].to(device), data[1].to(device)
            outputs = net(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    accuracy = 100 * correct / total
    sparsity = get_sparsity_level(net)
    print(f"Test Accuracy: {accuracy:.2f}% | Sparsity Level: {sparsity:.2f}%")
    
    return net, accuracy, sparsity

if __name__ == '__main__':
    # Test different lambda values to show trade-off
    lambdas = [0.0, 1e-5, 1e-4]
    results = []
    best_net = None
    best_sparsity = -1
    
    for lmbda in lambdas:
        # Train for 5 epochs to demonstrate effect reasonably fast
        net, acc, sparsity = train_and_evaluate(lmbda, epochs=5)
        results.append({'lambda': lmbda, 'accuracy': acc, 'sparsity': sparsity})
        
        # We define the best model as the one with decent sparsity and accuracy. 
        # Here we just take the one with lambda > 0 that achieves some pruning.
        if lmbda > 0 and sparsity > best_sparsity:
            best_sparsity = sparsity
            best_net = net
            
    print("\n--- Summary of Results ---")
    print("Lambda\tTest Accuracy\tSparsity Level (%)")
    for res in results:
        print(f"{res['lambda']}\t{res['accuracy']:.2f}%\t\t{res['sparsity']:.2f}%")
        
    # Plotting gate distribution for the best model
    if best_net is not None:
        gates = get_gate_values(best_net)
        plt.figure(figsize=(8, 6))
        plt.hist(gates, bins=50, alpha=0.75, color='blue')
        plt.title(f'Distribution of Gate Values (Lambda = {results[-1]["lambda"]})')
        plt.xlabel('Gate Value (0 to 1)')
        plt.ylabel('Frequency')
        plt.yscale('log') # Log scale helps see both the spike at 0 and the rest
        plt.grid(True, alpha=0.3)
        plt.savefig('gate_distribution.png')
        print("Saved gate distribution plot to 'gate_distribution.png'")
