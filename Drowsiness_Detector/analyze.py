import cv2
import torch
import torchvision.transforms as transforms
from torchvision.models import MobileNet_V2_Weights
from model import CNN_LSTM_Model  # Ensure your model definition is in `model.py` or inline
from collections import deque
import numpy as np
import time

# -----------------------------
# Setup
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sequence_length = 10
model_path = "cnn_lstm_drowsiness.pth"

# Load model
model = CNN_LSTM_Model().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Labels
idx_to_label = {0: "Not Drowsy", 1: "Drowsy"}

# -----------------------------
# Initialize camera and buffer
# -----------------------------
cap = cv2.VideoCapture(0)
frame_buffer = deque(maxlen=sequence_length)

print("Starting live drowsiness detection...")

with torch.no_grad():
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess frame
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = transforms.ToPILImage()(img)
        img_tensor = transform(img_pil)
        frame_buffer.append(img_tensor)

        # Inference once we have enough frames
        if len(frame_buffer) == sequence_length:
            sequence_tensor = torch.stack(list(frame_buffer))  # [T, C, H, W]
            sequence_tensor = sequence_tensor.unsqueeze(0).to(device)  # [1, T, C, H, W]
            output = model(sequence_tensor)
            pred = torch.argmax(output, dim=1).item()
            label = idx_to_label[pred]

            # Overlay label
            color = (0, 255, 0) if pred == 0 else (0, 0, 255)
            cv2.putText(frame, label, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        # Show the frame
        cv2.imshow("Drowsiness Detection", frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Cleanup
cap.release()
cv2.destroyAllWindows()
