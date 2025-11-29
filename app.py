import os
import numpy as np
import cv2
import pydicom
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
import tensorflow as tf
print(tf.__version__)



app = Flask(__name__)
model = load_model(r"model\tb_model_resnet50 (2).keras")  # Make sure this file exists

IMG_SIZE = 224

def preprocess_image(file_path):
    try:
        if file_path.endswith('.dcm'):
            dicom = pydicom.dcmread(file_path)
            image = dicom.pixel_array
        else:
            image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)

        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
        image = np.stack((image,) * 3, axis=-1)
        image = image.astype(np.float32) / 255.0
        return np.expand_dims(image, axis=0)
    except Exception as e:
        print(f"Error: {e}")
        return None

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None

    if request.method == 'POST':
        file = request.files['xray']
        os.makedirs('uploads', exist_ok=True)
        file_path = os.path.join('uploads', file.filename)
        file.save(file_path)

        image = preprocess_image(file_path)
        if image is not None:
            pred = model.predict(image)[0][0]
            prediction = 'TB' if pred >= 0.5 else 'Normal'
            confidence = f"{pred:.2f}" if pred >= 0.5 else f"{1 - pred:.2f}"
        else:
            prediction = "Error in image processing."
            confidence = "-"
        os.remove(file_path)

    return render_template('index.html', prediction=prediction, confidence=confidence)

if __name__ == '__main__':
    app.run(debug=True)
