"""
Face Mood (Emotion) Prediction Project

Aim:
- Build end-to-end workflow: dataset collection, CNN training, evaluation, real-time webcam prediction.
- Emotions: happy, sad, angry, neutral, surprise.

Usage:
- Designed for local Jupyter/Colab.
- In Colab, install requirements and enable webcam or upload images.
- Run cells sequentially.
"""

# 1) Libraries and Setup
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print("Libraries loaded.")

# 2) Dataset Creation (Own Dataset)
base_dir = "face_mood_dataset"
emotions = ["happy", "sad", "angry", "neutral", "surprise"]
for emo in emotions:
    path = os.path.join(base_dir, emo)
    os.makedirs(path, exist_ok=True)
print("Directory structure created at", base_dir)

# auto-generate synthetic dataset if no images are present
def check_and_generate_dataset(count_per_emotion=120):
    has_images = False
    for emo in emotions:
        folder = os.path.join(base_dir, emo)
        if os.path.isdir(folder) and any(fname.lower().endswith(('.png','.jpg','.jpeg')) for fname in os.listdir(folder)):
            has_images = True
            break

    if not has_images:
        print("No existing images found in dataset folders. Generating synthetic dataset now...")
        generate_synthetic_faces(count_per_emotion)
    else:
        print("Found existing dataset images. Skipping synthetic generation.")

# 2.0 Synthetic data generation (for Colab / no webcam)
def generate_synthetic_faces(count_per_emotion=120):
    """Generate simple face-like grayscale images for each emotion class."""
    np.random.seed(42)
    os.makedirs(base_dir, exist_ok=True)

    for emo_idx, emo in enumerate(emotions):
        folder = os.path.join(base_dir, emo)
        os.makedirs(folder, exist_ok=True)
        for i in range(count_per_emotion):
            # start with random noise base and apply brightness pattern by emotion
            base = np.zeros((48, 48), dtype=np.uint8) + 50
            # face outline
            cv2.circle(base, (24, 24), 20, 200, thickness=-1)
            # eyes
            cv2.circle(base, (15, 18), 3, 0, thickness=-1)
            cv2.circle(base, (33, 18), 3, 0, thickness=-1)
            # emotion mouth shapes
            if emo == "happy":
                cv2.ellipse(base, (24, 32), (10, 6), 0, 0, 180, 0, 2)
            elif emo == "sad":
                cv2.ellipse(base, (24, 36), (10, 6), 0, 180, 360, 0, 2)
            elif emo == "angry":
                cv2.line(base, (14, 16), (18, 13), 0, 2)
                cv2.line(base, (34, 16), (30, 13), 0, 2)
                cv2.line(base, (14, 35), (34, 35), 0, 2)
            elif emo == "neutral":
                cv2.line(base, (14, 34), (34, 34), 0, 2)
            elif emo == "surprise":
                cv2.circle(base, (24, 34), 5, 0, 2)

            # add mild random noise
            noise = np.random.randint(0, 30, (48, 48), dtype=np.uint8)
            img = cv2.add(base, noise)
            cv2.imwrite(os.path.join(folder, f"{emo}_{i:03d}.png"), img)
    print(f"Generated synthetic dataset with {count_per_emotion} images per emotion.")

# Uncomment to generate synthetic images in Colab or local environment
# generate_synthetic_faces(100)

# 2.1 Capture utility (local webcam).
def capture_emotion_images(emotion, count=120):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    saved = 0

    while saved < count:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_img, (48, 48))
            save_path = os.path.join(base_dir, emotion, f"{emotion}_{saved:03d}.png")
            cv2.imwrite(save_path, face_resized)
            saved += 1
            cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)
            cv2.putText(frame, f"{emotion} {saved}/{count}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            if saved >= count:
                break

        cv2.imshow("Collecting faces", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Collected {saved} images for {emotion}")

# Example: capture_emotion_images("happy", 120)

# 3) Load and preprocess images
print("Starting data loading...")
data = []
labels = []
for idx, emo in enumerate(emotions):
    folder = os.path.join(base_dir, emo)
    if not os.path.isdir(folder):
        continue
    for fn in os.listdir(folder):
        if fn.lower().endswith((".png", ".jpg", ".jpeg")):
            path = os.path.join(folder, fn)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (48, 48))
            data.append(img)
            labels.append(idx)

if len(data) == 0:
    raise ValueError("No images found; ensure dataset is collected or uploaded.")

X = np.array(data, dtype="float32") / 255.0
X = X.reshape(-1, 48, 48, 1)
Y = np.array(labels)
print("Total samples", X.shape[0])

# 4) Train test split
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=42)
y_train_cat = to_categorical(y_train, num_classes=len(emotions))
y_test_cat = to_categorical(y_test, num_classes=len(emotions))
print("Train/Test split done.")

# 5) Data augmentation
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)
datagen.fit(X_train)

# 6) CNN model architecture
def create_model(input_shape=(48, 48, 1), num_classes=5):
    model = Sequential()
    model.add(Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.25))

    model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.25))

    model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.4))

    model.add(Flatten())
    model.add(Dense(256, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))

    model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

model = create_model(input_shape=(48,48,1), num_classes=len(emotions))
print(model.summary())

# 7) Train
epochs = 25
batch_size = 32
history = model.fit(datagen.flow(X_train, y_train_cat, batch_size=batch_size),
                    steps_per_epoch=len(X_train) // batch_size,
                    epochs=epochs,
                    validation_data=(X_test, y_test_cat))

# 8) Plot metrics
plt.figure(figsize=(14,5))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.title('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title('Loss')
plt.legend()
plt.show()

# 9) Evaluate
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test_cat, axis=1)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=emotions, yticklabels=emotions, cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()
print(classification_report(y_true, y_pred, target_names=emotions))

# 10) Save model
model.save('face_mood_model.h5')
print('Saved face_mood_model.h5')

# 11) Real-time inference (Local webcam)
def run_realtime_emotion_detection(model_path='face_mood_model.h5'):
    net = load_model(model_path)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError('Cannot open webcam')
    print('Press q to quit')

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (48,48))
            roi = roi.reshape(1,48,48,1) / 255.0
            pred = net.predict(roi)
            idx = np.argmax(pred)
            label = emotions[idx]
            conf = np.max(pred)
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, f"{label} ({conf:.2f})", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        cv2.imshow('Face Mood Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Example usage:
# run_realtime_emotion_detection()
