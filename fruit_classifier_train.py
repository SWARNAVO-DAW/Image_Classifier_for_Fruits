import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import os

def train_fruit_classifier():
    """
    Builds, trains, and saves a CNN model for fruit classification.
    """
    print("\nBuilding and Training the CNN Model...")

    # --- Configuration ---
    base_dir = 'fruits_dataset'  # Your dataset folder within ICF project
    img_width, img_height = 150, 150
    batch_size = 16  # Reduced batch size for smaller dataset
    epochs = 20  # Increased epochs for better learning with small dataset

    if not os.path.exists(base_dir):
        print(f"Error: The directory '{base_dir}' does not exist.")
        print("Please make sure your 'fruits_dataset' folder exists in your ICF project directory.")
        return

    # List all subdirectories to see what fruit categories we have
    fruit_categories = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    print(f"Found fruit categories: {fruit_categories}")
    
    # Count images in each category
    for category in fruit_categories:
        category_path = os.path.join(base_dir, category)
        image_count = len([f for f in os.listdir(category_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        print(f"  {category}: {image_count} images")

    # --- Data Preprocessing and Augmentation ---
    # More aggressive augmentation for small dataset
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.3,
        height_shift_range=0.3,
        shear_range=0.3,
        zoom_range=0.3,
        horizontal_flip=True,
        vertical_flip=False,
        fill_mode='nearest',
        validation_split=0.3  # Use 30% for validation (about 21 images per class)
    )

    # --- Training Data Generator ---
    print("Preparing training data generator...")
    train_generator = train_datagen.flow_from_directory(
        base_dir,  # Point directly to your fruits_dataset folder
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training'
    )

    # --- Validation Data Generator ---
    print("Preparing validation data generator...")
    validation_generator = train_datagen.flow_from_directory(
        base_dir,  # Point directly to your fruits_dataset folder
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation'
    )
    
    # Get the number of classes from the generator
    num_classes = len(train_generator.class_indices)
    print(f"Found {train_generator.samples} training images belonging to {num_classes} classes.")
    print(f"Found {validation_generator.samples} validation images.")
    print("Class labels:", train_generator.class_indices)

    # Save class indices for later use in prediction
    import json
    with open('class_indices.json', 'w') as f:
        json.dump(train_generator.class_indices, f)
    print("Class indices saved to 'class_indices.json'")

    # --- Building the CNN Model ---
    print("Building the CNN model architecture...")
    model = Sequential([
        # First convolutional block
        Conv2D(32, (3, 3), activation='relu', input_shape=(img_width, img_height, 3)),
        MaxPooling2D(pool_size=(2, 2)),

        # Second convolutional block
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),

        # Third convolutional block
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),

        # Global Average Pooling instead of Flatten (better for small datasets)
        tf.keras.layers.GlobalAveragePooling2D(),

        # Dense layers for classification
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')  # Output layer (3 classes: Apples, Bananas, Oranges)
    ])

    # --- Compile the Model ---
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # --- Train the Model ---
    print("\nStarting model training...")
    
    # Calculate steps per epoch
    steps_per_epoch = max(1, train_generator.samples // batch_size)
    validation_steps = max(1, validation_generator.samples // batch_size)
    
    history = model.fit(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        validation_data=validation_generator,
        validation_steps=validation_steps,
        verbose=1
    )

    # --- Save the Model ---
    model_save_path = 'fruit_classifier_model.h5'
    print(f"\nTraining complete. Saving model to '{model_save_path}'...")
    model.save(model_save_path)
    print("Model saved successfully!")

    # --- Print Training Summary ---
    final_accuracy = history.history['accuracy'][-1]
    final_val_accuracy = history.history['val_accuracy'][-1]
    print(f"\nFinal Training Accuracy: {final_accuracy:.4f}")
    print(f"Final Validation Accuracy: {final_val_accuracy:.4f}")

    return model, history

if __name__ == '__main__':
    train_fruit_classifier()