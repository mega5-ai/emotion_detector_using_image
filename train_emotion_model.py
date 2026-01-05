import os
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # FIXED (missing import)

# Settings
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
NUM_CLASSES = 7  # angry, disgust, fear, happy, sad, surprise, neutral

# Paths
train_dir = r"D:\emotion-detector\train"
val_dir = r"D:\emotion-detector\test"
output_model_path = r"D:\emotion-detector\backend\models\emotion_model.h5"

# Data generators
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
)

val_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
)

val_gen = val_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
)

# Base model
base = MobileNetV2(
    weights="imagenet", include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
)

# Freeze base model layers (FIXED INDENTATION)
for layer in base.layers:
    layer.trainable = False

# Top layers
x = base.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.4)(x)
x = Dense(128, activation="relu")(x)
outputs = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base.input, outputs=outputs)

model.compile(
    optimizer=Adam(1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

# Callbacks
os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
checkpoint = ModelCheckpoint(
    output_model_path, monitor="val_accuracy", save_best_only=True, verbose=1
)
early = EarlyStopping(
    monitor="val_accuracy", patience=5, restore_best_weights=True
)

# Train model
model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    callbacks=[checkpoint, early],
)

print("Training finished. Model saved to:", output_model_path)
