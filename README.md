# 🏏 Indian Cricket Team Face Identification

A Machine Learning-based face identification system that recognizes selected Indian cricket players from an uploaded image.

The project uses **Histogram of Oriented Gradients (HOG)** for facial feature extraction and a **Support Vector Machine (SVM)** classifier for player identification. A **Streamlit** web application provides a simple interface where users can upload an image and receive the predicted player's name along with a confidence score.

---

## 📌 Project Overview

Identifying a person from an image is a common Computer Vision problem.

This project demonstrates a complete machine learning pipeline for face-based player identification:

1. Collect facial images of cricket players.
2. Organize images into player-specific classes.
3. Preprocess the images.
4. Extract facial features using HOG.
5. Train an SVM classifier.
6. Evaluate the trained model.
7. Save the trained model using Pickle.
8. Build a Streamlit application for image-based prediction.

The current model is trained to identify the following five players:

- Hardik Pandya
- Jasprit Bumrah
- Ravindra Jadeja
- Rohit Sharma
- Virat Kohli

---

## 🎯 Problem Statement

Develop a computer vision application that can identify a selected Indian cricket player from a facial image using machine learning techniques.

The system should:

- Accept an image as input.
- Extract useful facial features.
- Classify the image into one of the supported player classes.
- Display the predicted player.
- Display the model's prediction confidence.

---

## 🚀 Features

- 📷 Upload an image through a web interface
- 🔍 Face/image feature extraction using HOG
- 🤖 Player classification using SVM
- 📊 Model evaluation using accuracy and classification report
- 🎯 Prediction confidence score
- 🌐 Interactive Streamlit interface
- 💾 Saved trained model for future predictions

---

## 🧠 Machine Learning Approach

### 1. Image Preprocessing

The input images are processed before feature extraction.

The dataset is organized into separate folders for each player.

Example:

```text
dataset/
│
├── Hardik_Pandya/
├── Jasprit_Bumrah/
├── Ravindra_Jadeja/
├── Rohit_Sharma/
└── Virat_Kohli/