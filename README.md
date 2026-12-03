# Aerial Object Classification & Detection

## Project Overview
This project focuses on classifying aerial images into two categories: **Bird** and **Drone** using Deep Learning and Transfer Learning techniques. It helps distinguish birds from drones based on image features.

## Problem Statement
Identifying birds and drones in aerial images can be challenging because they may have similar shapes and appearances. This project aims to develop an image classification system that can automatically identify whether an uploaded aerial image contains a bird or a drone.

## Objectives
- Build an automated aerial image classification system.
- Train and evaluate a Custom CNN model.
- Implement Transfer Learning using MobileNetV2.
- Compare the performance of both models.
- Develop a user-friendly Streamlit web application.

## Dataset
The dataset contains 3,319 RGB images divided into two classes:
- Bird
- Drone

The dataset was divided into three sets:
- Training: 2,662 images
- Validation: 442 images
- Testing: 215 images

*Note: Dataset files are not included in this repository because of their large size.*

## Models Implemented

### 1. Custom CNN
A Convolutional Neural Network developed and trained for aerial image classification.

### 2. MobileNetV2
A pretrained Transfer Learning model using ImageNet weights, adapted for Bird and Drone classification.

## Model Performance

| Model | Test Accuracy |
|---|---:|
| Custom CNN | 56.74% |
| MobileNetV2 | 94.88% |

MobileNetV2 achieved better classification performance on the test dataset.

## Web Application
A Streamlit-based web application allows users to upload an aerial image and view predictions from both trained models along with their confidence scores.

## Technologies Used
- Python
- TensorFlow and Keras
- MobileNetV2
- NumPy
- Pandas
- Matplotlib
- Streamlit
- Google Colab

## Project Structure
- `app.py` – Streamlit application
- `Models/` – Trained model files
- `Outputs/` – Training graphs, confusion matrices and comparison reports

## Conclusion
The project demonstrates the use of Deep Learning and Transfer Learning for aerial image classification. Based on the experimental results, MobileNetV2 performed better than the Custom CNN. The Streamlit application provides an interactive interface for testing the trained models.

**Project Type:** Deep Learning | Image Classification
