import os
import numpy as np
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

print("STARTING TRAINING...")

data_dir = "dataset"

categories = [
    "abnormal_heartbeat_ecg_images",
    "myocardial_infarction_ecg_images",
    "normal_ecg_images",
    "post_mi_history_ecg_images"
]

img_size = 224
data = []

print("Loading data...")

for category in categories:
    path = os.path.join(data_dir, category)
    label = categories.index(category)

    print("Reading:", path)

    for img in os.listdir(path):
        try:
            img_path = os.path.join(path, img)
            image = cv2.imread(img_path)
            image = cv2.resize(image, (img_size, img_size))
            data.append([image, label])
        except Exception as e:
            print("Error:", e)

print("Total images loaded:", len(data))

# Shuffle data
np.random.shuffle(data)

X = []
y = []

for features, label in data:
    X.append(features)
    y.append(label)

X = np.array(X) / 255.0
y = np.array(y)

print("Building model...")

model = Sequential()

model.add(Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)))
model.add(MaxPooling2D(2,2))

model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(4, activation='softmax'))

model.compile(loss='sparse_categorical_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

print("Training model...")

model.fit(X, y, epochs=5)

model.save("model.h5")

print("Model trained and saved!")

