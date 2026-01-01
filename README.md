# MNIST Digit Classification with PyTorch

A lightweight, ground-up implementation of a Feed-Forward Neural Network (FNN) to classify handwritten digits from the MNIST dataset. This project demonstrates the full PyTorch deep learning lifecycle, from data normalization to inference visualization.

![Project Banner](images/predictions.png)
*Above: Sample predictions on the test set. Green titles indicate correct classifications.*

## 🚀 Features
* **Custom Visualization:** Includes tools to inspect raw tensors and overlay pixel values for debugging.
* **Device Agnostic:** Automatically detects and utilizes `CUDA`, `MPS` (Apple Silicon), or `CPU`.
* **Live Training Metrics:** detailed epoch-by-epoch tracking of Loss and Accuracy.
* **Pure PyTorch Implementation:** Uses `torch.utils.data.DataLoader` for efficient batch processing.

## 🧠 Model Architecture
The model is a simple Deep Neural Network (DNN) optimized for the 28x28 grayscale pixel space:
1.  **Input Layer:** Flatten (28x28 $\rightarrow$ 784 features)
2.  **Hidden Layer:** Linear (784 $\rightarrow$ 128) + ReLU Activation
3.  **Output Layer:** Linear (128 $\rightarrow$ 10 classes)

**Optimizer:** Adam (`lr=0.001`)  
**Loss Function:** CrossEntropyLoss

## 📊 Results
Over 5 epochs, the model typically achieves:
* **Test Accuracy:** ~97.5%
* **Training Loss:** Converges to < 0.1

![Training Metrics](images/metrics.png)

## 🛠️ Installation & Usage

1. **Clone the repository**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/mnist-pytorch-demo.git](https://github.com/YOUR_USERNAME/mnist-pytorch-demo.git)
   cd mnist-pytorch-demo