import cv2
import joblib
import numpy as np
from skimage.feature import hog


# Load trained model
model = joblib.load("player_classifier.pkl")


# Ask for image path
image_path = input("Enter image path: ")


# Read image
image = cv2.imread(image_path)

if image is None:
    print("Could not read the image.")
    exit()


# Resize image
image = cv2.resize(image, (128, 128))


# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# Extract HOG features
features = hog(
    gray,
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys"
)


# Prepare features for prediction
features = np.array(features).reshape(1, -1)


# Make prediction
prediction = model.predict(features)[0]


print()
print("==============================")
print("PREDICTION")
print("==============================")
print("Predicted Player:", prediction)