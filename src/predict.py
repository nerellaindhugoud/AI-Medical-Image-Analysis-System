import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("models/medical_model.h5")

# Class labels
classes = ["NORMAL", "PNEUMONIA"]

def predict_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    class_index = np.argmax(prediction)

    print("Prediction:", classes[class_index])

# -------------------------
# TEST IMAGE
# -------------------------
predict_image("data/chest_xray/test/NORMAL/IM-0001-0001.jpeg")