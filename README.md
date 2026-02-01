#  Fresh vs. Rotten: Automated Fruit Quality Detection
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/Framework-TensorFlow-orange)](https://www.tensorflow.org/)

An end-to-end Deep Learning solution using Convolutional Neural Networks (CNN) to automate the classification of produce freshness, helping reduce food waste in supply chains.

##  Project Overview
In the agricultural industry, manual inspection of fruit quality is slow and prone to human error. This project implements a robust CNN architecture that analyzes images of fruits and vegetables to determine if they are **Fresh** or **Rotten** with over **93% accuracy**.



##  Model Architecture
The model is built using **TensorFlow/Keras** with the following pipeline:
1. **Feature Extraction:** 3 Convolutional blocks with `BatchNormalization` for training stability.
2. **Dimensionality Reduction:** `MaxPooling2D` layers to capture essential spatial features.
3. **Regularization:** `Dropout (0.5)` to prevent overfitting on training data.
4. **Classification:** A Dense layer with `Sigmoid` activation for binary output.

##  Key Results
The model was trained for 8 epochs on the Kaggle dataset, achieving high generalization:

| Phase | Accuracy | Loss |
| :--- | :--- | :--- |
| **Training** | 94.55% | 0.125 |
| **Validation** | 93.51% | 0.150 |

###  Training Performance
*(Tip: Once you upload your project, you can place your saved accuracy/loss graph image here!)*

##  Repository Structure
```text
├── src/
│   └── classifier_model.py   # Main CNN implementation
├── docs/
│   └── Project_Report.pdf    # Comprehensive research report
├── requirements.txt          # Environment dependencies
└── .gitignore                # Files to be excluded from GitHub