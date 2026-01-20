# Pixel Coordinate Regression using Deep Learning

## Problem Statement
Predict the (x, y) coordinates of a single bright pixel (value = 255)
in a 50×50 grayscale image using a deep learning model. All other pixels
in the image are zero. The pixel location is randomly assigned.

---

## Approach

### 1. Dataset Generation
- Generated 10,000 synthetic grayscale images of size 50×50.
- Each image contains exactly one bright pixel (value = 255).
- Pixel positions are uniformly sampled across all coordinates.
- Images are flattened into 2500-length vectors.
- Pixel values normalized by dividing by 255.

### 2. Model Architecture
- Input layer: 2500 neurons  
- Dense layer: 512 neurons (ReLU)  
- Dense layer: 128 neurons (ReLU)  
- Output layer: 2 neurons (linear) → predicts (x, y)

### 3. Training
- Loss: Mean Squared Error (MSE)  
- Optimizer: Adam  
- Epochs: 30  
- Batch size: 64  
- Validation split: 10%

### 4. Evaluation
- Training and validation loss curves
- Ground truth vs predicted coordinate scatter plot
- Sample image predictions
- Test MSE and MAE reported

---

## Dataset Rationale

A synthetic dataset was chosen because:
- Labels (x, y) are known exactly.
- Uniform coverage of all pixel positions.
- No external data dependency.
- Full control over dataset size.
- Normalization improves training stability.
- Ensures sufficient coverage of the 50×50 grid.

---

## Dependencies

Install required packages:

```bash
pip install -r requirements.txt


Setup Instructions (macOS Apple Silicon)
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python pixel_coordinate_regression.py

How to Run
python pixel_coordinate_regression.py