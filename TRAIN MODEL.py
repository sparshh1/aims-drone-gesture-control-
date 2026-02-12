import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import glob
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
DATASET_PATH = "my_dataset/images"

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
TASK_FILE_NAME = "hand_landmarker.task"

if not os.path.exists(TASK_FILE_NAME):
    print(f"downloading {TASK_FILE_NAME}...")
    try:
        urllib.request.urlretrieve(MODEL_URL, TASK_FILE_NAME)
        print("download complete.")
    except Exception as e:
        print(f"error downloading file: {e}")
        exit()

base_options = python.BaseOptions(model_asset_path=TASK_FILE_NAME)
options = vision.HandLandmarkerOptions(base_options=base_options,
                                       num_hands=2,
                                       min_hand_detection_confidence=0.5)
detector = vision.HandLandmarker.create_from_options(options)


data = []
labels = []
if not os.path.exists(DATASET_PATH):
    print(f" Dataset not found at: {DATASET_PATH}")
    print(" make sure 'my_dataset/images' exists inside my project folder.")
    exit()
for folder_name in os.listdir(DATASET_PATH):
    folder_path = os.path.join(DATASET_PATH, folder_name)
    if not os.path.isdir(folder_path): continue

    label = folder_name.split(' ')[-1]

    image_files = glob.glob(os.path.join(folder_path, "*.jpg"))
    if len(image_files) > 0:
        print(f" Processing {label}: {len(image_files)} images...")

    for img_file in image_files:
        cv_img = cv2.imread(img_file)
        if cv_img is None: continue

        cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv_img)

        detection_result = detector.detect(mp_image)

        if detection_result.hand_landmarks:
            left_hand = [0.0] * 63
            right_hand = [0.0] * 63


            for i, landmarks in enumerate(detection_result.hand_landmarks):

                if i < len(detection_result.handedness):

                    handedness_label = detection_result.handedness[i][0].category_name

                    pts = []
                    for lm in landmarks:
                        pts.extend([lm.x, lm.y, lm.z])

                    if handedness_label == "Left":
                        left_hand = pts
                    else:
                        right_hand = pts

            data.append(left_hand + right_hand)
            labels.append(label)

print(f" extracted {len(data)} vald samples.")

if len(data) == 0:
    print("no landmarks found. check your images path or lighting.")
    exit()

X = np.array(data)
y = np.array(labels)

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_categorical = tf.keras.utils.to_categorical(y_encoded)

np.save("classes.npy", encoder.classes_)

X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

model = models.Sequential([
    layers.Dense(256, activation='relu', input_shape=(126,)),  # Move input_shape here
    layers.BatchNormalization(),
    layers.Dropout(0.2),
    layers.Dense(128, activation='elu'),
    layers.Dropout(0.2),
    layers.Dense(64, activation='selu'),
    layers.Dense(len(encoder.classes_), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("training modal")
model.fit(X_train, y_train, epochs=50, validation_data=(X_test, y_test), batch_size=32)

model.save("drone_model.h5")
print("model saved as 'drone_model.h5'")
