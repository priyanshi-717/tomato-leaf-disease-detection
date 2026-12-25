
# 🍅 Tomato Leaf Disease Detection using Deep Learning

An AI-powered tomato leaf disease classification system using
ResNet50, Transfer Learning, Grad-CAM, FastAPI and Streamlit.

## Overview

This project identifies tomato leaf diseases from uploaded images
using a deep learning model.

It also uses Grad-CAM (Gradient-weighted Class Activation Mapping)
to visualize image regions that influence the model's predictions.

## Features

- Classification of 10 tomato leaf categories
- Custom CNN baseline
- ResNet50 transfer learning
- ResNet50 fine-tuning
- Grad-CAM explainability
- FastAPI prediction backend
- Streamlit web interface
- Top-3 predictions with confidence scores

## Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 98.79% |
| Macro Precision | 98.70% |
| Macro Recall | 98.32% |
| Macro F1-score | 98.49% |

Results are based on the held-out PlantVillage tomato test set.
Performance on real-world farm images may differ.

## Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet50
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn
- FastAPI
- Streamlit
- Grad-CAM

## Dataset

PlantVillage tomato leaf dataset containing 10 classes.

The dataset is not included in this repository.

## Project Structure

```text
plant-disease-detection/
├── backend/
├── frontend/
├── models/
├── notebooks/
├── src/
├── tests/
├── artifacts/
├── README.md
├── requirements.txt
└── .gitignore
