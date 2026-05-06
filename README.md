# MNIST MLP from Scratch

A **Multilayer Perceptron (MLP)** implemented from scratch using **NumPy** with interactive **Pygame** interface for real-time digit recognition.

## Features
- **Architecture**: Fully connected (Dense) layers with ReLU activation.
- **Output**: Softmax with Cross-Entropy loss.
- **Optimizer**: Adam (implemented from scratch).
- **Regularization**: L1 and L2 support for weights and biases.
- **Preprocessing**: Automatic bounding-box cropping and centering (OpenCV).

## Installation
```bash
pip install numpy pygame opencv-python tensorflow
```

## How to Use
1. Run the application:
   ```bash
   python main.py
   ```
2. **Draw** a digit using your mouse.
3. Press **SPACE** to predict.
4. Press **C** to clear the screen.

---
*Developed as a fundamental Deep Learning project at BSU FAMCS.*
