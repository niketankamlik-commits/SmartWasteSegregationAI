# train_model.py

from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # ✅ Handle truncated images

import os
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# -----------------------------
# 1️⃣ Dataset Path
# -----------------------------
DATA_DIR = Path(r"C:\Users\niket\OneDrive\Desktop\projects\SmartWasteSegregationAI\backend\wasteapp\ml\dataset")


# -----------------------------
# 2️⃣ Verify Dataset
# -----------------------------
# Only keep valid image files
VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png')

for category in DATA_DIR.iterdir():
    if category.is_dir():
        for img_file in list(category.iterdir()):
            if not img_file.suffix.lower() in VALID_EXTENSIONS:
                print(f"⚠️ Removing invalid file: {img_file}")
                img_file.unlink()

# Check if dataset folders exist
folders = [f.name for f in DATA_DIR.iterdir() if f.is_dir()]
print("Dataset folders found:", folders)
if 'biodegradable' not in folders or 'non_biodegradable' not in folders:
    raise ValueError("❌ Dataset folders missing! Required: 'biodegradable' & 'non-biodegradable'")

# Check if folders have images
for folder in folders:
    folder_path = DATA_DIR / folder
    imgs = [f for f in folder_path.iterdir() if f.suffix.lower() in VALID_EXTENSIONS]
    if len(imgs) == 0:
        raise ValueError(f"❌ No valid images found in folder: {folder_path}")

# -----------------------------
# 3️⃣ Data Generators
# -----------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(128, 128),
    batch_size=32,
    subset='training',
    class_mode='binary',
    shuffle=True
)

val_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(128, 128),
    batch_size=32,
    subset='validation',
    class_mode='binary',
    shuffle=False
)

# Check if generator has images
if train_generator.samples == 0 or val_generator.samples == 0:
    raise ValueError("❌ Generators found 0 images. Check dataset path, subfolders, and extensions (.jpg/.png)")

print("Training samples:", train_generator.samples)
print("Validation samples:", val_generator.samples)

# -----------------------------
# 4️⃣ CNN Model
# -----------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')  # binary output
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# 5️⃣ Train Model
# -----------------------------
try:
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=5
    )
except Exception as e:
    print("❌ Error during training:", e)
    raise

# -----------------------------
# 6️⃣ Save Model
# -----------------------------
model_save_path = Path("waste_classifier_model.h5")
model.save(model_save_path)
print(f"✅ Model trained and saved at: {model_save_path}")
