import os
import cv2
import torch
import threading
import pygame
import numpy as np
from collections import deque
from flask import Flask, render_template, Response, jsonify
from torchvision import transforms
from PIL import Image
from model import CNN_LSTM_Model

# ───────────────────────────── Configuration ─────────────────────────────
SEQUENCE_LENGTH   = 10
MODEL_PATH        = "cnn_lstm_drowsiness.pth"
ALARM_PATH        = "loud_alarm_sound.wav"
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# ─────────────────────────── Model & Preprocessing ───────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = CNN_LSTM_Model().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

idx_to_label = {0: "Not Drowsy", 1: "Drowsy"}
frame_buffer = deque(maxlen=SEQUENCE_LENGTH)
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

# ───────────────────────────── Flask & Pygame Setup ──────────────────────
app = Flask(__name__)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("❌ Unable to open webcam (device 0).")

pygame.mixer.init()

drowsy = False
alarm_playing = False
alarm_lock = threading.Lock()

# ───────────────────────────── Alarm Functions ───────────────────────────
def play_alarm():
    global alarm_playing
    with alarm_lock:
        if not alarm_playing:
            try:
                pygame.mixer.music.load(ALARM_PATH)
                pygame.mixer.music.play(-1)
                alarm_playing = True
            except Exception as e:
                print("🔊 Alarm playback error:", e)

def stop_alarm():
    global alarm_playing
    with alarm_lock:
        if alarm_playing and pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()
            alarm_playing = False

# ───────────────────────────── Frame Generator ───────────────────────────
def gen_frames():
    global drowsy
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 100, 100), 2)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(rgb)
            tensor = preprocess(img_pil)
            frame_buffer.append(tensor)

            if len(frame_buffer) == SEQUENCE_LENGTH:
                with torch.no_grad():
                    seq = torch.stack(list(frame_buffer)).unsqueeze(0).to(device)
                    output = model(seq)
                    pred = torch.argmax(output, dim=1).item()

                label = idx_to_label[pred]

                if label == "Drowsy":
                    if not drowsy:
                        drowsy = True
                        threading.Thread(target=play_alarm, daemon=True).start()
                else:
                    if drowsy:
                        drowsy = False
                    stop_alarm()  # Ensure alarm is stopped immediately

                cv2.putText(frame, f"Status: {label}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Stream frame to web
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

        except Exception as e:
            print("❌ Frame error:", e)
            continue

# ───────────────────────────── Routes ─────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')  # Ensure templates/index.html exists

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def get_status():
    return jsonify({'drowsy': drowsy})

@app.route('/shutdown')
def shutdown():
    stop_alarm()
    cap.release()
    pygame.mixer.quit()
    cv2.destroyAllWindows()
    return "✅ Shutdown complete."

# ───────────────────────────── Main Entry ────────────────────────────────
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
