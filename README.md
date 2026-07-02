# 🫀 Heart Disease Prediction using SVM

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.2-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📌 Overview

A machine learning system for predicting heart disease using **Support Vector Machine (SVM)** with multiple kernels, hyperparameter tuning, and comprehensive evaluation. Achieves **92% accuracy** in detecting heart disease from clinical data.

> 🎯 Built with Python, Scikit-learn, and visualized with Matplotlib/Seaborn

---

## ✨ Key Features

- ✅ **Data Processing** - Handles missing values & categorical variables
- 🔍 **Multiple Kernels** - Linear, RBF, Polynomial, Sigmoid
- 🎯 **Hyperparameter Tuning** - GridSearchCV optimization
- 📊 **Model Evaluation** - Accuracy, Confusion Matrix, ROC-AUC
- 📈 **Visualizations** - Feature importance, model comparison
- 💾 **Model Persistence** - Save/load trained models

---

## 📊 Dataset

**Source**: [Kaggle Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)  
**Records**: 1,025 patients | **Features**: 13 clinical variables + 1 target

| Feature | Description | Type |
|---------|-------------|------|
| Age | Patient age | Numeric |
| Sex | 0=Female, 1=Male | Binary |
| ChestPainType | Type of chest pain | Categorical |
| RestingBP | Resting blood pressure | Numeric |
| Cholesterol | Serum cholesterol | Numeric |
| FastingBS | Fasting blood sugar > 120 | Binary |
| RestingECG | Resting ECG results | Categorical |
| MaxHR | Maximum heart rate | Numeric |
| ExerciseAngina | Exercise-induced angina | Binary |
| Oldpeak | ST depression | Numeric |
| ST_Slope | ST segment slope | Categorical |
| MajorVessels | Number of major vessels | Numeric |
| Thalassemia | Thalassemia type | Categorical |
| **HeartDisease** | **Target (0=No, 1=Yes)** | **Binary** |

---

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/heart-disease-prediction.git
cd heart-disease-prediction

# Install dependencies
pip install -r requirements.txt

# Run the program
python main.py
