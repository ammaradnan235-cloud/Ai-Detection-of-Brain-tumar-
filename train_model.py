import os
import kagglehub
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import shutil
import pathlib

def train_model():
    print("Downloading dataset...")
    # Download dataset
    path = kagglehub.dataset_download("navoneel/brain-mri-images-for-brain-tumor-detection")
    print(f"Dataset downloaded to: {path}")

    # The dataset structure from kagglehub usually points to the specific version folder.
    # Inside, there's usually a folder like 'brain_tumor_dataset' or 'yes'/'no' directly.
    # We need to inspect/handle it.
    
    data_dir = pathlib.Path(path)
    
    # Check if 'yes' and 'no' are in the root, or in a subdir
    # Initial scan
    subdirs = [x for x in data_dir.iterdir() if x.is_dir()]
    
    # Common Kaggle structure handling
    if len(subdirs) == 1 and subdirs[0].name != 'yes' and subdirs[0].name != 'no':
         data_dir = subdirs[0] # Go one level deeper if it's wrapped in a folder
    
    print(f"Using data directory: {data_dir}")

    # Parameters
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    EPOCHS = 10

    # Data Augmentation and split
    # Since we might not have a separate test set folder, we'll split validation from training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )

    print("Loading training data...")
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        subset='training'
    )

    print("Loading validation data...")
    validation_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        subset='validation'
    )

    # Model Building
    print("Building model...")
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=IMG_SIZE + (3,))
    
    # Freeze base model
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    model.summary()

    # Training
    print("Starting training...")
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE,
        epochs=EPOCHS
    )

    # Save Model
    save_path = 'brain_tumor_model.keras'
    model.save(save_path)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    train_model()
