import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import pandas as pd
from PIL import Image
import os

# 1. DEFINISI ARSITEKTUR (Sama seperti sebelumnya)
class AutoRaceCNN(nn.Module):
    def __init__(self):
        super(AutoRaceCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(24, 36, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(36, 48, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(48, 64, kernel_size=3),
            nn.ReLU(),
            nn.Flatten()
        )
        # Hitung dimensi linear layer (berdasarkan input 480x160)
        # Hitung dimensi linear layer (berdasarkan input 480x160)
        self.linear_layers = nn.Sequential(
            nn.Linear(52800, 100), # <--- PERBAIKAN DI SINI (Ubah menjadi 52800)
            nn.ReLU(),
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.Linear(50, 4), # Output: W, A, S, D
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.linear_layers(x)
        return x

# 2. DATASET LOADER (Membaca CSV dan Gambar)
class DrivingDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data.iloc[idx, 0]
        image = Image.open(img_path).convert('RGB')
        
        # PERBAIKAN DI SINI:
        # Konversi paksa array Pandas menjadi numpy float32 yang writable
        label_array = self.data.iloc[idx, 1:5].values.astype('float32')
        labels = torch.tensor(label_array)
        
        if self.transform:
            image = self.transform(image)
        return image, labels

# 3. PROSES TRAINING
def train():
    # Setting device (pakai GPU kalau ada)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training menggunakan: {device}")

    # Load Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = DrivingDataset(csv_file='dataset/driving_log.csv', transform=transform)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = AutoRaceCNN().to(device)
    criterion = nn.BCELoss() # Binary Cross Entropy cocok untuk multi-label W,A,S,D
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 10 # Ubah ke 20-30 jika ingin lebih pintar
    print("Memulai Training...")

    for epoch in range(epochs):
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}")

    # 4. SIMPAN MODEL (Ini bagian yang tadi kurang!)
    torch.save(model.state_dict(), 'autorace_model.pth')
    print("Training Selesai! File 'autorace_model.pth' telah dibuat.")

if __name__ == "__main__":
    train()