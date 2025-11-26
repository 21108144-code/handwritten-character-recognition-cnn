# Handwritten Character Recognition

A Deep Learning application that recognizes handwritten digits (MNIST) and characters (EMNIST) using a Convolutional Neural Network (CNN). Built with PyTorch and Streamlit.

![Demo](https://via.placeholder.com/800x400?text=Streamlit+App+Demo+Screenshot)
*(You can replace this with a real screenshot of your app)*

## Features
- **Dual Dataset Support**: Trained on both MNIST (digits 0-9) and EMNIST (letters A-Z, a-z).
- **Interactive UI**: Draw characters directly on a canvas using the Streamlit web app.
- **Real-time Prediction**: Instant classification with confidence scores.
- **Custom CNN**: Lightweight and efficient model architecture.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/handwritten-character-recognition-cnn.git
   cd handwritten-character-recognition-cnn
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Run the Demo App
Start the web interface:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### Training
To retrain the models:

**Digits (MNIST):**
```bash
python -m src.train --dataset MNIST --epochs 5
```

**Characters (EMNIST):**
```bash
python -m src.train --dataset EMNIST --epochs 5
```

### Inference CLI
Predict a single image file:
```bash
python src/predict.py --image path/to/image.png --model checkpoints/EMNIST_best.pth --dataset EMNIST
```

## Project Structure
- `src/`: Source code for model, dataset, and training.
- `app.py`: Streamlit application entry point.
- `checkpoints/`: Saved model weights (not included in repo, generated after training).
- `data/`: Dataset storage (downloaded automatically).

## License
MIT
