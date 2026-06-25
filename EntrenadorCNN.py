import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# =========================== CONFIG ================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELOS_DIR = BASE_DIR / "modelos"
MODELOS_DIR.mkdir(parents=True, exist_ok=True)

data_dir = str(DATA_DIR)
modelo_path = MODELOS_DIR / "modelo_cnn.h5"
clases_path = MODELOS_DIR / "clases.json"

img_size = 224
batch_size = 32
epochs = 30  # antes 10, ahora mucho mejor
learning_rate = 1e-4

# ===================== DATA AUGMENTATION ============================
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,

    rotation_range=15,
    width_shift_range=0.10,
    height_shift_range=0.10,
    zoom_range=0.20,
    shear_range=0.15,

    brightness_range=[0.6, 1.3],
    horizontal_flip=True,
)

train_generator = datagen.flow_from_directory(
    data_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_generator = datagen.flow_from_directory(
    data_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

with clases_path.open("w", encoding="utf-8") as archivo_clases:
    json.dump(train_generator.class_indices, archivo_clases, ensure_ascii=False, indent=2)

print(f"Clases guardadas en {clases_path}")

# ===================== MODELO BASE ================================
base_model = MobileNetV2(input_shape=(img_size, img_size, 3),
                         include_top=False, weights='imagenet')

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.3)(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(train_generator.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(optimizer=Adam(learning_rate),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# ===================== CALLBACKS ================================
callbacks = [
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3),
    ModelCheckpoint(
    filepath=str(modelo_path), monitor="val_loss", save_best_only=True, verbose=1)
]

# ===================== ENTRENAMIENTO FASE 1 =======================
print("Entrenando capas superiores...")
model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=epochs,
    callbacks=callbacks
)

# ===================== FINE TUNING ================================
print("\n🔧 Iniciando Fine-Tuning...")

base_model.trainable = True
for layer in base_model.layers[:100]:  # congela las primeras 100 capas
    layer.trainable = False

model.compile(optimizer=Adam(1e-5),  # LR más bajo
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=10,
    callbacks=callbacks
)

# ===================== GUARDAR MODELO ================================
model.save(str(modelo_path))
print(f"\n✅ Modelo guardado en {modelo_path}")
