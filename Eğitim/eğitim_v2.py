import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import random

# --- 1. CONFIG ---
config = {
    "img_width": 168,
    "img_height": 80,
    "batch_size": 64, 
    "epochs": 50, 
    "patience": 5, 
    "lr": 0.0005,
    "hidden_size": 256,
    "cnn_out_channels": 128,
    "chars": "0123456789",
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

if config["device"] == "cuda":
    torch.backends.cudnn.benchmark = True # Performans artışı için

print(f"{config['device']} üzerinde çalışıyor...")

char_to_idx = {char: i + 1 for i, char in enumerate(config["chars"])}
idx_to_char = {i: char for char, i in char_to_idx.items()}

# --- 2. DATASET ---
class OCRDataset(Dataset):
    def __init__(self, file_list, transform=None):
        self.file_list = file_list
        self.transform = transform
    def __len__(self):
        return len(self.file_list)
    def __getitem__(self, idx):
        img_path = self.file_list[idx]
        image = Image.open(img_path).convert("L")
        
        dosya_adi = os.path.basename(img_path)
        label_str = dosya_adi.split('_')[0] if '_' in dosya_adi else dosya_adi.split('.')[0]
        
        label = [char_to_idx[c] for c in label_str if c in config["chars"]]
        if self.transform:
            image = self.transform(image)
        return image, torch.LongTensor(label), len(label)

def collate_fn(batch):
    images, labels, label_lengths = zip(*batch)
    images = torch.stack(images, 0)
    max_label_len = max(label_lengths)
    padded_labels = torch.zeros((len(labels), max_label_len), dtype=torch.long)
    for i, label in enumerate(labels):
        padded_labels[i, :len(label)] = label
    label_lengths = torch.LongTensor(label_lengths)
    return images, padded_labels, label_lengths

# --- 3. CRNN MODEL ---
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

def decode_labels(labels, label_lens, idx_to_char):
    decoded_labels = []
    for i in range(labels.size(0)):
        label = labels[i][:label_lens[i]]
        decoded_labels.append(''.join([idx_to_char[l.item()] for l in label]))
    return decoded_labels

# --- 4. ANA ÇALIŞTIRICI ---
if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Yeni veri seti yolu
    dataset_path = r"C:\Users\enes2\Documents\Yasin\captcha_datasets\geometric_distortion\rotation\*.jpg"
    all_files = sorted(glob.glob(dataset_path))
    
    existing_model_path = "captcha_model.pth"
    model_save_path = "captcha_model_v2.pth"

    if len(all_files) == 0:
        print(f"Uyarı: {dataset_path} konumunda hiç .jpg dosyası bulunamadı!")
        exit()

    # --- DINAMIK BÖLME (%70 / %15 / %15) ---
    random.seed(42)
    random.shuffle(all_files)

    total = len(all_files)
    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.15)

    train_files = all_files[:train_end]
    val_files = all_files[train_end:val_end]
    test_files = all_files[val_end:]

    print(f"Toplam Veri: {total} | Eğitim: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")

    tf = transforms.Compose([
        transforms.Resize((config["img_height"], config["img_width"])),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_loader = DataLoader(OCRDataset(train_files, tf), batch_size=config["batch_size"], shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(OCRDataset(val_files, tf), batch_size=config["batch_size"], shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(OCRDataset(test_files, tf), batch_size=config["batch_size"], shuffle=False, collate_fn=collate_fn)

    model = CRNN(len(config["chars"]), config["hidden_size"], config["cnn_out_channels"]).to(config["device"])

    # --- MODEL YÜKLE ---
    if os.path.exists(existing_model_path):
        model.load_state_dict(torch.load(existing_model_path, map_location=config["device"]))
        print(f"   [+] Mevcut model yüklendi: {existing_model_path}")

    criterion = nn.CTCLoss(blank=0, zero_infinity=True).to("cpu")
    optimizer = optim.Adam(model.parameters(), lr=config["lr"])

    train_losses, val_losses, val_accs = [], [], []
    best_val_loss = float('inf')
    epochs_no_improve = 0

    print("\nEğitim Başlıyor...")
    for epoch in range(config["epochs"]):
        model.train()
        t_l = 0
        for imgs, labels, label_lens in train_loader:
            imgs = imgs.to(config["device"])
            out = model(imgs) 
            out_cpu = out.cpu()
            in_lens = torch.full((out_cpu.size(1),), out_cpu.size(0), dtype=torch.long)
            if out_cpu.size(0) < max(label_lens): continue
            loss = criterion(out_cpu, labels.cpu(), in_lens, label_lens.cpu())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            t_l += loss.item()

        # Validasyon
        model.eval()
        v_l, correct, total_val = 0, 0, 0
        with torch.no_grad():
            for imgs, labels, label_lens in val_loader:
                imgs = imgs.to(config["device"])
                out = model(imgs).cpu()
                in_lens = torch.full((out.size(1),), out.size(0), dtype=torch.long)
                v_l += criterion(out, labels.cpu(), in_lens, label_lens.cpu()).item()
                preds_str = decode_predictions(out, idx_to_char)
                labels_str = decode_labels(labels, label_lens, idx_to_char)
                for p, l in zip(preds_str, labels_str):
                    if p == l: correct += 1
                    total_val += 1

        train_loss = t_l/len(train_loader)
        val_loss = v_l/len(val_loader)
        val_acc = (correct / total_val) * 100 if total_val > 0 else 0
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f"Epoch {epoch+1:3d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: %{val_acc:.2f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), model_save_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config['patience']:
                print(f"   [!] Erken Durdurma. En iyi model kaydedildi.")
                break

    # --- FINAL TEST ---
    print("\nFinal Test Başlıyor (Görülmemiş Veriler)...")
    model.load_state_dict(torch.load(model_save_path, map_location=config["device"]))
    model.eval()
    correct, total_test = 0, 0
    with torch.no_grad():
        for imgs, labels, label_lens in test_loader:
            imgs = imgs.to(config["device"])
            out = model(imgs).cpu()
            preds_str = decode_predictions(out, idx_to_char)
            labels_str = decode_labels(labels, label_lens, idx_to_char)
            for p, l in zip(preds_str, labels_str):
                if p == l: correct += 1
                total_test += 1
    
    test_acc = (correct / total_test) * 100 if total_test > 0 else 0
    print(f"Final Test Başarısı (v2): %{test_acc:.2f}")

    # Grafik Kaydı
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.title('v2 Kayıp')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(val_accs, label='Val Acc (%)', color='green')
    plt.title('v2 Başarı Oranı')
    plt.legend()
    plt.savefig("egitim_grafikleri_v2.png")
    print("\nEğitim tamamlandı. v2 modelleri ve grafikler hazır.")
