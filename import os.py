import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.utils.class_weight import compute_class_weight

# ===================== Load & Preprocess Data =====================
img_width, img_height = 224, 224
batch_size = 32
dataset_path = "dataset/train/"  # Train folder inside dataset

# Check available classes inside train/
classes = os.listdir(dataset_path)
num_classes = len(classes)
print(f"✅ Found {num_classes} classes: {classes}")

# Data Augmentation (Improved)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    validation_split=0.2  # Split 80% Training / 20% Validation
)

# Load Training Data
train_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode='categorical',
    subset="training"
)

# Load Validation Data
val_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode='categorical',
    subset="validation"
)

# ===================== Define Transfer Learning Model (InceptionV3) =====================
base_model = InceptionV3(weights="imagenet", include_top=False, input_shape=(img_width, img_height, 3))
for layer in base_model.layers:
    layer.trainable = False  # Freeze pretrained layers

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)  # Apply Dense first
x = Dropout(0.5)(x)  # Then apply Dropout
predictions = Dense(num_classes, activation='softmax')(x)  # Finally, output layer

model = Model(inputs=base_model.input, outputs=predictions)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# ===================== Compute Class Weights (For Imbalanced Dataset) =====================
y_train = train_generator.classes  # Get class labels from generator
class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_train), y=y_train)
class_weight_dict = dict(enumerate(class_weights))

# ===================== Train the Model (50 Epochs with Early Stopping) =====================
EPOCHS = 50  # Increased epochs
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

print(f"🚀 Training for {EPOCHS} epochs...")

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=[early_stop],
    class_weight=class_weight_dict  # Apply class balancing
)

print("✅ Training Completed!")

# ===================== Evaluate Model Accuracy =====================
train_acc = max(history.history['accuracy'])  # Highest Training Accuracy
val_acc = max(history.history['val_accuracy'])  # Highest Validation Accuracy

print(f"📊 Highest Training Accuracy: {train_acc * 100:.2f}%")
print(f"📊 Highest Validation Accuracy: {val_acc * 100:.2f}%")

# ===================== Plot Accuracy & Loss =====================
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy', marker='o')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', marker='o')
plt.title("Model Accuracy Over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Train Loss', marker='o')
plt.plot(history.history['val_loss'], label='Validation Loss', marker='o')
plt.title("Model Loss Over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()

# ===================== Save the Model =====================
model_json = model.to_json()
with open("diabetic_retinopathy_model.json", "w") as json_file:
    json_file.write(model_json)
model.save_weights("diabetic_retinopathy_weights.h5")

print("✅ Model retrained and saved successfully!")
