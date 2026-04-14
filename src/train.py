import os
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.models import Model

# -------------------------
# 1. DATA PATHS
# -------------------------
train_dir = "data/chest_xray/train"
test_dir = "data/chest_xray/test"

# -------------------------
# 2. DATA PREPROCESSING
# -------------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# -------------------------
# 3. MODEL (MobileNetV2)
# -------------------------
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

x = Flatten()(base_model.output)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
x = Dense(2, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=x)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -------------------------
# 4. TRAIN MODEL
# -------------------------
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=5
)

# -------------------------
# 5. SAVE MODEL
# -------------------------
os.makedirs("models", exist_ok=True)
model.save("models/medical_model.h5")

# -------------------------
# 6. ACCURACY GRAPH
# -------------------------
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Model Accuracy")
plt.legend()
plt.savefig("outputs/accuracy.png")
plt.show()