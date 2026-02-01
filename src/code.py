import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, BatchNormalization, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image

# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS
# ==========================================
# We use relative paths so the code works on any computer
TRAIN_DIR = 'data/train' 
TEST_DIR = 'data/test'
IMG_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 8

# ==========================================
# 2. DATA PREPROCESSING
# ==========================================
def load_data():
    """Applies rescaling and prepares the data generators."""
    datagen = ImageDataGenerator(rescale=1./255)

    print("--- Loading Dataset ---")
    train_generator = datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary'
    )

    test_generator = datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary'
    )
    return train_generator, test_generator

# ==========================================
# 3. MODEL ARCHITECTURE
# ==========================================
def build_cnn():
    """Defines the CNN layers as described in the project report."""
    model = Sequential([
        # Block 1
        Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        # Block 2
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        # Block 3
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        # Classifier Head
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5), # Regularization to prevent overfitting
        Dense(1, activation='sigmoid') # Binary Output (Fresh/Rotten)
    ])

    model.compile(
        optimizer='adam', 
        loss='binary_crossentropy', 
        metrics=['accuracy']
    )
    return model

# ==========================================
# 4. TRAINING & EVALUATION
# ==========================================
def train_and_plot():
    train_gen, test_gen = load_data()
    model = build_cnn()

    print("--- Starting Training ---")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=test_gen
    )

    # Save the final model
    model.save('fruit_freshness_model.h5')
    print("\nModel saved as fruit_freshness_model.h5")

    # Plot Accuracy
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Model Accuracy')
    plt.legend()

    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Model Loss')
    plt.legend()
    plt.show()

# ==========================================
# 5. SINGLE IMAGE PREDICTION (INFERENCE)
# ==========================================
def predict_single_image(img_path):
    """Utility to test the model on a single image file."""
    if not os.path.exists('fruit_freshness_model.h5'):
        print("Error: Train the model first to generate the .h5 file.")
        return

    model = tf.keras.models.load_model('fruit_freshness_model.h5')
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    
    print(f"\nPrediction for {img_path}:")
    if prediction[0][0] > 0.5:
        print(f"Result: ROTTEN ({prediction[0][0]:.4f})")
    else:
        print(f"Result: FRESH ({prediction[0][0]:.4f})")

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    # Check if dataset exists before running
    if os.path.exists(TRAIN_DIR):
        train_and_plot()
    else:
        print(f"Dataset not found at {TRAIN_DIR}.")
        print("Please download the Kaggle dataset and place it in the 'data' folder.")