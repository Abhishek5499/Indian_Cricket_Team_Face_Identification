import os
import cv2
import joblib
import numpy as np

from skimage.feature import hog

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, classification_report


# ==========================================
# 1. DATASET PATH
# ==========================================

DATASET_PATH = "dataset"


# ==========================================
# 2. IMAGE SETTINGS
# ==========================================

IMAGE_SIZE = (128, 128)


# ==========================================
# 3. HOG FEATURE EXTRACTION
# ==========================================

def extract_features(image):

    # Resize image
    image = cv2.resize(image, IMAGE_SIZE)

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

    return features


# ==========================================
# 4. LOAD ORIGINAL DATASET
# ==========================================

images = []
labels = []

print("Loading dataset...")

for player_name in os.listdir(DATASET_PATH):

    player_folder = os.path.join(
        DATASET_PATH,
        player_name
    )

    if not os.path.isdir(player_folder):
        continue

    print("Loading images of:", player_name)

    for image_name in os.listdir(player_folder):

        image_path = os.path.join(
            player_folder,
            image_name
        )

        image = cv2.imread(image_path)

        if image is None:
            continue

        images.append(image)
        labels.append(player_name)


print("\n================================")
print("ORIGINAL DATASET INFORMATION")
print("================================")

print("Total original images:", len(images))
print("Number of classes:", len(np.unique(labels)))


# ==========================================
# 5. SPLIT ORIGINAL DATA
# ==========================================

train_images, test_images, y_train, y_test = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)


print("\nTraining original images:", len(train_images))
print("Testing original images:", len(test_images))


# ==========================================
# 6. FEATURE EXTRACTION + AUGMENTATION
# ==========================================

X_train = []

augmented_labels = []

print("\nCreating training features...")


for image, label in zip(train_images, y_train):

    # -------------------------------
    # Original image
    # -------------------------------

    features = extract_features(image)

    X_train.append(features)
    augmented_labels.append(label)


    # -------------------------------
    # Horizontally flipped image
    # -------------------------------

    flipped = cv2.flip(image, 1)

    flipped_features = extract_features(flipped)

    X_train.append(flipped_features)
    augmented_labels.append(label)


# ==========================================
# 7. EXTRACT TEST FEATURES
# ==========================================

X_test = []

print("Creating testing features...")

for image in test_images:

    features = extract_features(image)

    X_test.append(features)


# Convert to NumPy arrays

X_train = np.array(X_train)
X_test = np.array(X_test)

y_train = np.array(augmented_labels)
y_test = np.array(y_test)


print("\n================================")
print("FINAL DATASET INFORMATION")
print("================================")

print("Training samples after augmentation:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 8. CREATE SVM PIPELINE
# ==========================================

pipeline = Pipeline([

    ("scaler", StandardScaler()),

    ("svm", SVC(
        kernel="rbf",
        probability=True
    ))

])


# ==========================================
# 9. PARAMETER TUNING
# ==========================================

print("\nSearching for best SVM parameters...")

parameters = {

    "svm__C": [1, 10, 100],

    "svm__gamma": [
        "scale",
        0.01,
        0.001
    ]

}


grid_search = GridSearchCV(

    pipeline,

    parameters,

    cv=5,

    scoring="accuracy",

    n_jobs=-1

)


# ==========================================
# 10. TRAIN MODEL
# ==========================================

print("\nTraining SVM model...")

grid_search.fit(
    X_train,
    y_train
)


# Get best model

model = grid_search.best_estimator_


print("\n================================")
print("BEST PARAMETERS")
print("================================")

print(grid_search.best_params_)


# ==========================================
# 11. TEST MODEL
# ==========================================

y_pred = model.predict(X_test)


accuracy = accuracy_score(
    y_test,
    y_pred
)


print("\n================================")
print("MODEL PERFORMANCE")
print("================================")

print(
    "Accuracy:",
    round(accuracy * 100, 2),
    "%"
)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ==========================================
# 12. SAVE MODEL
# ==========================================

joblib.dump(
    model,
    "player_classifier.pkl"
)


print("\n================================")
print("MODEL SAVED SUCCESSFULLY")
print("================================")

print("File created: player_classifier.pkl")