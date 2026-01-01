import os
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# --- 1. Configuration & Setup ---
def get_device():
    if torch.cuda.is_available():
        print("Using device: CUDA")
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        print("Using device: MPS (Apple Silicon)")
        return torch.device("mps")
    else:
        print("Using device: CPU")
        return torch.device("cpu")

# --- 2. Visualization Utilities ---
def display_image(image, label, title, num_ticks=6, show_values=True):
    """
    Displays an image with its corresponding label and title.
    """
    vmin_val, vmax_val = None, None
    image_data = None

    if isinstance(image, Image.Image):
        vmin_val, vmax_val = 0, 255
        image_data = np.array(image)
    elif isinstance(image, torch.Tensor):
        image_np = image.numpy().squeeze()
        vmin_val = image_np.min()
        vmax_val = image_np.max()
        image_data = image_np
    else:
        print("Warning: Unsupported image type.")
        return

    plt.figure(figsize=(9, 9))
    plt.imshow(image_data, cmap='gray', vmin=vmin_val, vmax=vmax_val)
    plt.title(f'{title} | Label: {label}')

    if show_values:
        threshold = (vmin_val + vmax_val) / 2.0
        height, width = image_data.shape
        for y in range(height):
            for x in range(width):
                value = image_data[y, x]
                text_color = "white" if value < threshold else "black"
                text_to_display = f"{value:.0f}" if isinstance(value, np.integer) else f"{value:.1f}"
                plt.text(x, y, text_to_display, ha="center", va="center", color=text_color, fontsize=6)

    plt.grid(True, color='red', alpha=0.3, zorder=2)
    plt.xticks(np.arange(0, 28, 4))
    plt.yticks(np.arange(0, 28, 4))
    
    cbar = plt.colorbar()
    ticks = np.linspace(vmin_val, vmax_val, num=num_ticks)
    cbar.set_ticks(ticks)
    cbar.ax.set_yticklabels([f'{t:.2f}' for t in ticks])
    plt.show()

def display_predictions(model, test_loader, device, save_path=None):
    """
    Displays (and optionally saves) a grid of predictions for one random sample from each class.
    """
    model.to(device)
    model.eval()

    class_indices = {i: [] for i in range(10)}
    for idx, (_, label) in enumerate(test_loader.dataset):
        class_indices[label].append(idx)
        
    random_indices = [random.choice(indices) for indices in class_indices.values()]
    sample_images = torch.stack([test_loader.dataset[i][0] for i in random_indices])
    sample_labels = [test_loader.dataset[i][1] for i in random_indices]

    with torch.no_grad():
        outputs = model(sample_images.to(device))
        _, predictions = torch.max(outputs, 1)

    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    fig.suptitle('Model Predictions for a Sample of Each Class', fontsize=16)

    for i, ax in enumerate(axes.flat):
        image = sample_images[i].cpu().squeeze()
        true_label = sample_labels[i]
        predicted_label = predictions[i].item()

        ax.imshow(image, cmap='gray')
        title_color = 'green' if true_label == predicted_label else 'red'
        ax.set_title(f"True: {true_label}\nPred: {predicted_label}", color=title_color)
        ax.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.subplots_adjust(hspace=0.3)
    
    if save_path:
        print(f"Saving prediction visualization to {save_path}...")
        plt.savefig(save_path)
    
    plt.show()

def plot_metrics(train_loss, test_acc, save_path=None):
    """
    Displays (and optionally saves) side-by-side plots for training loss and test accuracy.
    """
    num_epochs = len(train_loss)
    epochs = range(1, num_epochs + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1: Training Loss
    ax1.plot(epochs, train_loss, marker='o', linestyle='-', color='royalblue')
    ax1.set_title('Training Loss Over Epochs', fontsize=14)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.grid(True)
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Plot 2: Test Accuracy
    ax2.plot(epochs, test_acc, marker='o', linestyle='-', color='red')
    ax2.set_title('Test Accuracy Over Epochs', fontsize=14)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.grid(True)
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    
    if save_path:
        print(f"Saving metrics visualization to {save_path}...")
        plt.savefig(save_path)
        
    plt.show()


# --- 3. Model Definition ---
class SimpleMNISTDNN(nn.Module):
    """
    A simple deep neural network model (FNN) for the MNIST dataset.
    """
    def __init__(self):
        super(SimpleMNISTDNN, self).__init__()
        self.flatten = nn.Flatten()
        self.layers = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        x = self.layers(x)
        return x    

# --- 4. Training & Evaluation Loops ---
def train_epoch(model, loss_function, optimizer, train_loader, device):
    model = model.to(device)
    model.train()
    
    epoch_loss = 0.0
    running_loss = 0.0
    num_correct_predictions = 0
    total_predictions = 0
    total_batches = len(train_loader)

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_function(outputs, targets)
        loss.backward()
        optimizer.step()
        
        loss_value = loss.item()
        epoch_loss += loss_value
        running_loss += loss_value
        
        _, predicted_indices = outputs.max(1)
        total_predictions += targets.size(0)
        num_correct_predictions += predicted_indices.eq(targets).sum().item()

        if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == total_batches:
            avg_running_loss = running_loss / (100 if (batch_idx + 1) % 100 == 0 else (batch_idx + 1) % 100)
            accuracy = 100. * num_correct_predictions / total_predictions
            print(f'\tStep {batch_idx + 1}/{total_batches} - Loss: {avg_running_loss:.3f} | Acc: {accuracy:.2f}%')
            
            running_loss = 0.0
            num_correct_predictions = 0
            total_predictions = 0
            
    avg_epoch_loss = epoch_loss / total_batches
    return model, avg_epoch_loss

def evaluate(model, test_loader, device):
    model.eval()
    num_correct_predictions = 0
    total_predictions = 0

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted_indices = outputs.max(1)
            
            total_predictions += targets.size(0)
            num_correct_predictions += predicted_indices.eq(targets).sum().item()

    accuracy_percentage = (num_correct_predictions / total_predictions) * 100
    print((f'\tTest Accuracy - {accuracy_percentage:.2f}%'))
    return accuracy_percentage

# --- 5. Main Execution Block ---
if __name__ == "__main__":
    # Create images directory for README assets
    os.makedirs("images", exist_ok=True)

    device = get_device()
    data_path = "./data"

    # Transformations: Normalize to MNIST mean (0.1307) and std (0.3081)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Load Data
    print("Loading datasets...")
    train_dataset = torchvision.datasets.MNIST(root=data_path, train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.MNIST(root=data_path, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    # Initialize Model, Optimizer, and Loss
    model = SimpleMNISTDNN()
    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training Configuration
    num_epochs = 5
    train_loss_history = []
    test_acc_history = []

    # Training Loop
    print(f"\nStarting training for {num_epochs} epochs...")
    for epoch in range(num_epochs):
        print(f'\n[Epoch {epoch+1}/{num_epochs}]')
        
        # Train
        model, loss = train_epoch(model, loss_function, optimizer, train_loader, device)
        train_loss_history.append(loss)
        
        # Evaluate
        accuracy = evaluate(model, test_loader, device)
        test_acc_history.append(accuracy)

    print("\nTraining complete. Generating visualizations...")

    # Visualization & Saving Results
    display_predictions(model, test_loader, device, save_path="images/predictions.png")
    plot_metrics(train_loss_history, test_acc_history, save_path="images/metrics.png")
    
    print("\nDone! Visualizations saved to the 'images/' folder.")