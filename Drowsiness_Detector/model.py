import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights
from tqdm import tqdm  # <--- Import tqdm

# -----------------------------
# Dataset Class
# -----------------------------
class DrowsinessSequenceDataset(Dataset):
    def __init__(self, root_dir, sequence_length=10, transform=None):
        self.sequence_length = sequence_length
        self.transform = transform
        self.samples = []
        self.class_map = {'drowsy': 1, 'not_drowsy': 0}

        for class_name in os.listdir(root_dir):
            class_path = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_path):
                continue

            frame_files = sorted([
                os.path.join(class_path, f)
                for f in os.listdir(class_path)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ])

            # Split frames into sequences
            for i in range(0, len(frame_files) - sequence_length + 1, sequence_length):
                seq = frame_files[i:i + sequence_length]
                if len(seq) == sequence_length:
                    self.samples.append((seq, self.class_map[class_name]))

        print(f"Total sequences loaded: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        frame_paths, label = self.samples[idx]
        frames = []
        for img_path in frame_paths:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            frames.append(image)

        sequence = torch.stack(frames)  # Shape: [seq_len, 3, H, W]
        return sequence, torch.tensor(label)


# -----------------------------
# CNN+LSTM Model
# -----------------------------
class CNN_LSTM_Model(nn.Module):
    def __init__(self, hidden_size=128, num_classes=2):
        super(CNN_LSTM_Model, self).__init__()
        mobilenet = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        self.cnn = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))  # [B, 1280, 1, 1]
        self.lstm = nn.LSTM(input_size=1280, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):  # [B, T, 3, H, W]
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        x = self.cnn(x)
        x = self.pool(x).view(B, T, -1)
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])  # Output from last time step


# -----------------------------
# Training Script
# -----------------------------
def main():
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    # Dataset path (relative to your current working directory)
    dataset_path = "NTHU-DDD"

    # Debug path info
    print("Current working directory:", os.getcwd())
    print("Expected dataset path:", os.path.abspath(dataset_path))

    # Dataset and splits
    full_dataset = DrowsinessSequenceDataset(root_dir=dataset_path, sequence_length=10, transform=transform)

    if len(full_dataset) == 0:
        raise ValueError("Dataset is empty. Check the dataset path or folder structure.")

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=2)

    # Model, loss, optimizer
    model = CNN_LSTM_Model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    epochs = 10
    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0

        # tqdm progress bar for batches
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)

        for x, y in loop:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

            # Update tqdm description with current loss and accuracy
            loop.set_postfix(loss=total_loss/(total//y.size(0)), accuracy=100*correct/total)

        acc = correct / total * 100
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {total_loss:.4f} - Accuracy: {acc:.2f}%")

    # Save model
    torch.save(model.state_dict(), "cnn_lstm_drowsiness.pth")
    print("Model saved as cnn_lstm_drowsiness.pth")


if __name__ == "__main__":
    main()
