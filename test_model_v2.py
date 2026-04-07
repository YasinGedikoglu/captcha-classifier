import os
import glob
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

# --- CONFIG ---
config = {
    "img_width": 168,
    "img_height": 80,
    "batch_size": 32,
    "hidden_size": 256,
    "cnn_out_channels": 128,
    "chars": "0123456789",
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

char_to_idx = {char: i + 1 for i, char in enumerate(config["chars"])}
idx_to_char = {i: char for char, i in char_to_idx.items()}

# --- DATASET & MODEL ---

class OCRDataset(Dataset):
    def __init__(self, file_list, transform=None):
        self.file_list = file_list
        self.transform = transform
    def __len__(self):
        return len(self.file_list)
    def __getitem__(self, idx):
        img_path = self.file_list[idx]
        image = Image.open(img_path).convert("L")
        label_str = os.path.basename(img_path).split('.')[0]
        label = [char_to_idx[c] for c in label_str if c in config["chars"]]
        
        if self.transform:
            image = self.transform(image)
        return image, label, label_str

def collate_fn(batch):
    images, labels, labels_str = zip(*batch)
    images = torch.stack(images, 0)
    return images, labels, labels_str

class CRNN(nn.Module):
    def __init__(self, num_chars, hidden_size, cnn_out):
        super(CRNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, cnn_out, 3, 1, 1), nn.BatchNorm2d(cnn_out), nn.ReLU()
        )
        self.rnn = nn.LSTM(cnn_out * 10, hidden_size, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_size * 2, num_chars + 1)

    def forward(self, x):
        x = self.cnn(x)
        b, c, h, w = x.size()
        x = x.permute(0, 3, 1, 2).reshape(b, w, c * h)
        x, _ = self.rnn(x)
        return self.fc(x).log_softmax(2).permute(1, 0, 2)

def decode_predictions(out, idx_to_char):
    out = out.permute(1, 0, 2)
    pred_idx = out.argmax(dim=-1)
    decoded_preds = []
    for i in range(pred_idx.size(0)):
        pred = pred_idx[i]
        char_list = []
        for j in range(len(pred)):
            if pred[j] != 0 and (not (j > 0 and pred[j] == pred[j - 1])):
                char_list.append(idx_to_char[pred[j].item()])
        decoded_preds.append(''.join(char_list))
    return decoded_preds

# --- EVALUATION ---

def evaluate_folder(folder_path, model, transform):
    files = glob.glob(os.path.join(folder_path, "*.jpg"))
    if not files:
        return 0.0
    
    loader = DataLoader(OCRDataset(files, transform), batch_size=config["batch_size"], shuffle=False, collate_fn=collate_fn)
    
    correct = 0
    total = 0
    
    model.eval()
    with torch.no_grad():
        for imgs, labels, labels_str in loader:
            imgs = imgs.to(config["device"])
            out = model(imgs)
            preds = decode_predictions(out, idx_to_char)
            
            for p, l in zip(preds, labels_str):
                if p == l:
                    correct += 1
                total += 1
    
    accuracy = (correct / total) * 100 if total > 0 else 0
    return accuracy

# --- MAIN ---

if __name__ == "__main__":
    MODEL_PATH = "captcha_model.pth"
    V2_BASE_PATH = "/Users/yasin/Documents/captcha_veriseti_v2"
    TEST_FOLDERS = ["combined", "rotation", "perspective", "elastic"]
    
    model = CRNN(len(config["chars"]), config["hidden_size"], config["cnn_out_channels"]).to(config["device"])
    model.load_state_dict(torch.load(MODEL_PATH, map_location=config["device"]))
    print(f"Model y\u00fcklendi: {MODEL_PATH}")
    
    transform = transforms.Compose([
        transforms.Resize((config["img_height"], config["img_width"])),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    sonuclar = {}
    print("\nTest b\u015flad\u0131...")
    for folder in TEST_FOLDERS:
        full_path = os.path.join(V2_BASE_PATH, folder)
        print(f"  --> {folder} test ediliyor...")
        acc = evaluate_folder(full_path, model, transform)
        sonuclar[folder] = acc
        print(f"      Acc: %{acc:.2f}")
    
    # --- PLOTTING ---
    plt.figure(figsize=(10, 6))
    folders = list(sonuclar.keys())
    accuracies = list(sonuclar.values())
    
    bars = plt.bar(folders, accuracies, color=['#E74C3C', '#3498DB', '#2ECC71', '#F1C40F'])
    plt.title('CAPTCHA V2 Test Results (Accuracy)', fontsize=14)
    plt.xlabel('Augmentation', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.ylim(0, 105)
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 2, f"%{yval:.1f}", ha='center', va='bottom', fontweight='bold')
    
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig("v2_test_sonuclari.png")
    print("\nGrafik kaydedildi: v2_test_sonuclari.png")
    plt.show()


