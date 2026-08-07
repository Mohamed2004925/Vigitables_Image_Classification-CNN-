# Vegetable Image Classification

A Streamlit web application that classifies uploaded vegetable images with a trained EfficientNetB0 convolutional neural network. The model identifies 15 vegetable categories and shows the prediction confidence plus the top three results.

## Demo

Watch the project walkthrough on YouTube: [Vegetable Image Classification Video Walkthrough](https://youtu.be/44488HoLJq4)

## Features

- Upload JPG, JPEG, or PNG vegetable images
- Classifies images into 15 vegetable categories
- Displays the uploaded image, predicted class, confidence score, and top three predictions
- Uses a pre-trained EfficientNetB0-based model saved in the Keras `.keras` format

## Supported classes

Bean, Bitter Gourd, Bottle Gourd, Brinjal, Broccoli, Cabbage, Capsicum, Carrot, Cauliflower, Cucumber, Papaya, Potato, Pumpkin, Radish, and Tomato.

## Run locally

### Requirements

- Python 3.11
- pip

### Setup

```powershell
git clone https://github.com/Mohamed2004925/Vigitables_Image_Classification-CNN-.git
cd "Vigitables_Image_Classification-CNN-"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell prevents activation, first run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

The app opens at `http://localhost:8501`.

## Project structure

```text
├── app.py                         # Streamlit application
├── best_model.keras               # Trained EfficientNetB0 model
├── class_names.json               # Ordered class labels
├── model_metadata.json            # Model input and class metadata
├── requirements.txt               # Reproducible Python dependencies
├── vegetables-classification.ipynb # Training and evaluation notebook
├── Poster.pdf                     # Project poster
└── Vegetables Classification.pdf  # Project report
```

## Model details

- Architecture: EfficientNetB0 transfer-learning classifier
- Input size: 224 × 224 RGB
- Output: Probability distribution across 15 vegetable classes
- Framework: TensorFlow 2.18 and Keras 3.8

## License

This project is provided for educational purposes.
