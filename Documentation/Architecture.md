# System Architecture

## 1. Overview
The AI/ML-Based Phishing Detection System uses
machine learning to classify sample URLs as
Legitimate or Phishing.

## 2. Input Features
The system uses the following features:
- URL Length
- HTTPS Availability
- Presence of @ Symbol
- Number of Subdomains
- Suspicious Words

## 3. Dataset
A sample CSV dataset is used for model training
and testing.

## 4. Data Preprocessing
The dataset is loaded and divided into training
and testing sets.

## 5. Machine Learning Models
Two models are implemented:
- Decision Tree Classifier
- Random Forest Classifier

## 6. Prediction
The models classify input data into:
- Legitimate
- Phishing

## 7. Explainable AI
SHAP is used to explain feature importance
and understand model predictions.

## 8. Adversarial Demonstration
A simulated example demonstrates how changing
input features may affect model behavior.

## 9. Conclusion
The architecture combines machine learning
and explainable AI for phishing detection.