from flask import Flask, render_template, request, jsonify
import numpy as np
import cv2
import base64
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load trained model
model = load_model("emotion_model.h5")

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Face detector
face_classifier = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json['image']
        encoded_data = data.split(',')[1]

        # Decode image
        nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_classifier.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        if len(faces) == 0:
            return jsonify({
                'emotion': 'No Face Detected',
                'confidence': 0
            })

        # Use first detected face
        (x, y, w, h) = faces[0]

        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))

        roi = roi_gray.astype("float") / 255.0
        roi = np.expand_dims(roi, axis=0)
        roi = np.expand_dims(roi, axis=-1)

        prediction = model.predict(roi, verbose=0)[0]

        emotion_index = np.argmax(prediction)
        emotion = emotion_labels[emotion_index]
        confidence = round(float(np.max(prediction)) * 100, 2)

        return jsonify({
            'emotion': emotion,
            'confidence': confidence
        })

    except Exception as e:
        return jsonify({
            'emotion': 'Error',
            'confidence': 0,
            'message': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True)