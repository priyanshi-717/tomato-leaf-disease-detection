
# 🍅 Tomato Leaf Disease Detection using Deep Learning

\<p align="center">   \*\*An AI-powered tomato leaf disease classification system using ResNet50, Transfer Learning, Grad-CAM, FastAPI and Streamlit.\*\* \</p>

\<p align="center">   ![Python]\([https://img.shields.io/badge/Python-3.10+-blue](https://img.shields.io/badge/Python-3.10+-blue))   ![PyTorch]\([https://img.shields.io/badge/PyTorch-Deep%20Learning-orange](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange))   ![FastAPI]\([https://img.shields.io/badge/Backend-FastAPI-green](https://img.shields.io/badge/Backend-FastAPI-green))   ![Streamlit]\([https://img.shields.io/badge/Frontend-Streamlit-red](https://img.shields.io/badge/Frontend-Streamlit-red))   ![Status]\([https://img.shields.io/badge/Status-Prototype-success](https://img.shields.io/badge/Status-Prototype-success)) \</p>

---

## 📌 Overview

Tomato Leaf Disease Detection is a deep learning project designed to classify tomato leaf images into 10 different categories using computer vision.

The project uses a fine-tuned **ResNet50** model for image classification and **Grad-CAM (Gradient-weighted Class Activation Mapping)** to visualize image regions that influence predictions.

It includes a FastAPI backend for model inference and a Streamlit frontend for an interactive user experience.

## ✨ Features

- Classification of 10 tomato leaf categories.
- Custom CNN baseline for comparison.
- ResNet50 transfer learning and fine-tuning.
- Grad-CAM-based visual explanations.
- Top-3 predicted classes with confidence scores.
- FastAPI prediction backend.
- Interactive Streamlit dashboard.
- Image upload and visualization.

## 🖥️ Application Screenshots

### Tomato Disease Detection Dashboard
<img width="1600" height="822" alt="WhatsApp Image 2026-12-25 at 23 03 39" src="https://github.com/user-attachments/assets/fb1eba65-ae84-47d7-bca8-5527cd7f603d" />



### Prediction Results
<img width="902" height="466" alt="image" src="https://github.com/user-attachments/assets/a0e6a4f9-5729-4fac-99c0-678f96214c8c" />



### Grad-CAM Visualization
<img width="1600" height="820" alt="WhatsApp Image 2026-12-25 at 23 04 04" src="https://github.com/user-attachments/assets/d16620a5-0713-4c6e-9350-a83a48e49a13" />



*Screenshots will be added to the `screenshots/` directory.*

## 🧠 Model Architecture

The project explores two approaches:

1. Custom CNN — a baseline convolutional neural network.
2. ResNet50 — ImageNet-pretrained ResNet50 with transfer learning and fine-tuning of the final residual block.

### System Architecture

```mermaid
flowchart TD
    A[User uploads tomato leaf image] --> B[Streamlit Frontend]
    B --> C[FastAPI Backend]
    C --> D[Image Preprocessing]
    D --> E[Fine-tuned ResNet50]
    E --> F[Top-3 Predictions]
    E --> G[Grad-CAM]
    F --> H[Prediction Results]
    G --> I[Heatmap Visualization]
    H --> J[Streamlit Dashboard]
    I --> J
```

## 📊 Dataset

The project uses the **PlantVillage Tomato Leaf Dataset**, containing 10 tomato leaf categories.

The dataset was cleaned and prepared through:

- Image integrity checks.
- Duplicate image detection using image hashes.
- Removal of duplicate samples across splits.
- Train, validation and test separation.
- Image resizing and normalization.

### Dataset Split

| Split      |     Images |
| ---------- | ---------: |
| Training   |     14,515 |
| Validation |      1,809 |
| Testing    |      1,822 |
| **Total**  | **18,146** |

The dataset is not included in this repository.

## 📈 Model Performance

The best fine-tuned ResNet50 model achieved the following results on the held-out test set:

| Metric          |      Score |
| --------------- | ---------: |
| Test Accuracy   | **98.79%** |
| Macro Precision |     98.70% |
| Macro Recall    |     98.32% |
| Macro F1-score  |     98.49% |

These results reflect performance on the PlantVillage test set and do not guarantee equivalent performance on real-world farm images.

## 🔍 Explainable AI — Grad-CAM

Grad-CAM is used to highlight image regions that influence the model's classification.

This helps visualize the model's attention patterns and investigate its predictions.

**Note:** Grad-CAM visualizations do not prove that the model is relying on biologically meaningful disease symptoms.

## 🛠️ Technologies Used

| Technology   | Purpose                                |
| ------------ | -------------------------------------- |
| Python       | Programming language                   |
| PyTorch      | Deep learning                          |
| Torchvision  | Image processing and pretrained models |
| ResNet50     | Image classification                   |
| OpenCV       | Computer vision                        |
| NumPy        | Numerical computation                  |
| Matplotlib   | Visualization                          |
| Scikit-learn | Evaluation metrics                     |
| FastAPI      | Backend API                            |
| Streamlit    | Web interface                          |
| Grad-CAM     | Model explainability                   |

## 📁 Project Structure

```text
tomato-leaf-disease-detection/
│
├── backend/
│   ├── main.py
│   └── model.py
│
├── frontend/
│   └── app.py
│
├── models/
│   ├── class_mapping.json
│   └── preprocessing.json
│
├── artifacts/
│   ├── cnn_baseline_results.json
│   └── final_test_results.json
│
├── notebooks/
├── src/
├── tests/
├── configs/
│
├── PROJECT_BRIEF.md
├── README.md
├── requirements.txt
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/priyanshi-717/tomato-leaf-disease-detection.git
cd tomato-leaf-disease-detection
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the trained model checkpoint

The trained `.pth` checkpoint is not included in this repository.

Obtain the trained checkpoint and place it at the location expected by `backend/model.py`:

```text
models/tomato_resnet50.pth
```

The class mapping and preprocessing configuration are already included.

### 5. Start the FastAPI backend

```bash
cd backend
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 6. Start the Streamlit frontend

Open another terminal from the project root:

```bash
streamlit run frontend/app.py
```

Open the local Streamlit URL displayed in the terminal.

## ⚠️ Limitations

- The model was trained using PlantVillage images.
- Real-world lighting, backgrounds and image quality may affect predictions.
- Grad-CAM provides visual explanations, not proof of biological reasoning.
- High model confidence does not guarantee a correct prediction.
- This project is an educational prototype, not a certified agricultural diagnostic system.

## 🚀 Future Improvements

- Evaluate on real-world tomato leaf images.
- Improve generalization to different environmental conditions.
- Investigate model attention and background dependence.
- Add multilingual support.
- Deploy the application publicly.
- Explore model optimization for mobile and edge devices.

## 👩‍💻 Author

**Priyanshi Patel**

B.Tech — Electronics and Communication Engineering
Indian Institute of Technology Roorkee

GitHub: [@priyanshi-717](https://github.com/priyanshi-717)

---

⭐ If you find this project interesting, consider giving the repository a star!

