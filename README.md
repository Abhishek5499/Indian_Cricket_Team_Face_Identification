# Indian Cricket Team Member Face Identification

## 1. Project objective

This project identifies selected Indian cricket team members from an input image using computer vision and machine learning.

The pipeline is:

Input Image
    ↓
Face Detection (Haar Cascade)
    ↓
Face Preprocessing (grayscale + resize)
    ↓
LBPH Face Recognition
    ↓
Player Prediction
    ↓
Streamlit Web Application

## 2. Technologies used

- Python
- OpenCV
- Haar Cascade
- LBPH Face Recognizer
- NumPy
- Streamlit
- Pillow

## 3. Dataset structure

Create one folder for each player:

dataset/
    virat_kohli/
        01.jpg
        02.jpg
        ...
    rohit_sharma/
        01.jpg
        02.jpg
        ...
    jasprit_bumrah/
        01.jpg
        02.jpg
        ...
    hardik_pandya/
        01.jpg
        02.jpg
        ...
    ravindra_jadeja/
        01.jpg
        02.jpg
        ...

Use around 20-50 clear images per player if possible.

Images should contain:
- one main face
- different poses
- different lighting conditions
- different expressions
- front/near-front views

## 4. Installation

Open the VS Code terminal in the project folder.

Activate your virtual environment if you have one:

Windows PowerShell:
    .\venv\Scripts\Activate.ps1

Install dependencies:
    pip install -r requirements.txt

If OpenCV packages conflict, remove both OpenCV packages and reinstall only contrib:

    pip uninstall opencv-python opencv-contrib-python -y
    pip install opencv-contrib-python

The contrib package is required because LBPH is available through cv2.face.

## 5. Train the model

After putting images into the dataset folders:

    python train_model.py

Successful training creates:

models/
    face_model.yml
    labels.json

## 6. Run the application

    streamlit run app.py

The browser will open the Streamlit application.

Upload a test image of one of the trained players.

## 7. Important limitation

The LBPH distance is not a real probability. The application therefore labels its displayed value as "match quality" and uses a threshold to reject low-confidence matches.

This is an educational prototype. A production face-identification system would normally use modern face embeddings, a stronger detector, a larger balanced dataset, threshold calibration, and proper evaluation.

## 8. Suggested evaluation

Keep a few images per player OUT of the training dataset.

Example:
- 30 images/player
- 25 training images
- 5 test images

Then calculate:

Accuracy = Correct predictions / Total test images

## 9. Viva explanation

Q: Why Haar Cascade?
A: It is a lightweight classical face detector that quickly locates faces before recognition.

Q: Why LBPH?
A: LBPH (Local Binary Patterns Histograms) represents local texture patterns and is simple, fast, and suitable for a small educational face dataset.

Q: Is LBPH deep learning?
A: No. It is a traditional computer-vision/machine-learning recognition method. The project combines classical computer vision with a machine-learning recognizer.

Q: What happens during training?
A: Images are converted to grayscale, faces are detected and cropped, the face regions are resized, and LBPH learns a representation associated with each player's label.

Q: What happens during prediction?
A: The uploaded image is converted to grayscale, the face is detected, LBPH compares the face with learned classes, and the closest class is returned.

Q: What is the biggest limitation?
A: Performance depends heavily on the training dataset. Small or biased datasets can cause incorrect predictions.

## 10. Ethical note

Face identification can affect privacy and fairness. This academic prototype should be used only with appropriate consent and for educational purposes.
