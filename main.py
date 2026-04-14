from src.predict import predict

img_path = "images/sample_xray.png"
result = predict(img_path)

print("Prediction:", result)