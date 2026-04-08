import glob
import random
import re
import os
import sys
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import random
import re

# --- 1. CONFIG (AYARLAR) ---
config = {
    "img_width": 168,
    "img_height": 80,
    "batch_size": 64, 
    "epochs": 100, 
    "patience": 15,      
    "lr": 0.0003,             # Başlangıç öğrenme hızı
    "min_lr": 1e-6,           # Minimum öğrenme hızı sınırı
    "weight_decay": 1e-4,     # L2 Regularizasyon
    "hidden_size": 256,
    "num_lstm_layers": 2,     # Daha derin LSTM
    "dropout": 0.3,           # Dropout oranı
    "cnn_out_channels": 128,
    "grad_clip": 0.5,         # Gradient clipping sınırı
    "chars": "0123456789",
    "split": {
        "train": 0.80,
        "val": 0.10,
        "test": 0.10
    },
    "dataset_path": r"C:\Users\enes2\Documents\Yasin\captcha_datasets\geometric_distortion\combined\*.jpg",
    "model_dir": os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"),
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

if config["device"] == "cuda":
    torch.backends.cudnn.benchmark = True

# Karakter Eşleme
char_to_idx = {char: i + 1 for i, char in enumerate(config["chars"])}
idx_to_char = {i: char for char, i in char_to_idx.items()}

# --- VERSİYONLAMA SİSTEMİ ---
def get_model_paths(model_dir):
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        print(f"   [!] Klasör oluşturuldu: {model_dir}")
        
    files = glob.glob(os.path.join(model_dir, "*v*.pth"))
    versions = []
    for f in files:
        match = re.search(r'v(\d+)\.pth', os.path.basename(f))
        if match:
            versions.append(int(match.group(1)))
            
    if not versions:
        return None, os.path.join(model_dir, "captcha_model_v1.pth"), 1
        
    max_v = max(versions)
    latest_file = os.path.join(model_dir, f"captcha_model_v{max_v}.pth")
    next_file = os.path.join(model_dir, f"captcha_model_v{max_v + 1}.pth")
    return latest_file, next_file, max_v + 1

# --- 2. DATASET (VERİ SETİ) ---
class OCRDataset(Dataset):
    def __init__(self, file_list, transform=None):
        self.file_list = file_list
        self.transform = transform
        
    def __len__(self):
        return len(self.file_list)
        
    def __getitem__(self, idx):
        img_path = self.file_list[idx]
        image = Image.open(img_path).convert("L")
        
        # --- ESNEK ETİKET AYIKLAMA ---
        filename = os.path.basename(img_path)
        label_raw = filename.split('.')[0]
        label_str = label_raw.split('_')[0]
        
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

# --- 3. CRNN MODEL (MİMARİ) ---
class CRNN(nn.Module):
    def __init__(self, num_chars, hidden_size, cnn_out, num_lstm_layers=2, dropout=0.3):
        super(CRNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout * 0.5),  # CNN'de hafif dropout
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d((2, 1)),
            nn.Dropout2d(dropout * 0.5),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d((2, 1)),
            nn.Dropout2d(dropout),
            nn.Conv2d(256, cnn_out, 3, 1, 1), nn.BatchNorm2d(cnn_out), nn.ReLU()
        )
        self.rnn = nn.LSTM(
            cnn_out * 10, hidden_size, 
            num_layers=num_lstm_layers,    # Çok katmanlı LSTM
            bidirectional=True, 
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0  # LSTM katmanları arası dropout
        )
        self.dropout = nn.Dropout(dropout)  # FC öncesi dropout
        self.fc = nn.Linear(hidden_size * 2, num_chars + 1)

    def forward(self, x):
        x = self.cnn(x)
        b, c, h, w = x.size()
        x = x.permute(0, 3, 1, 2).reshape(b, w, c * h)
        x, _ = self.rnn(x)
        x = self.dropout(x)  # RNN çıkışına dropout uygula
        return self.fc(x).log_softmax(2).permute(1, 0, 2)

# Yardimci Fonksiyonlar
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
    # Windows paralel okuma için optimize et
    print(f"--- Eğitim Sistemi Başlatıldı ---")
    print(f"Cihaz: {config['device']}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Versiyonları belirle
    load_path, save_path, current_v = get_model_paths(config["model_dir"])

    # Veri setini yükle
    all_files = sorted(glob.glob(config["dataset_path"]))
    if len(all_files) == 0:
        print(f"HATA: {config['dataset_path']} yolunda dosya bulunamadı!")
        exit()

    random.seed(42)
    random.shuffle(all_files)
    
    total = len(all_files)
    train_end = int(total * config["split"]["train"])
    val_end = train_end + int(total * config["split"]["val"])

    train_files = all_files[:train_end]
    val_files = all_files[train_end:val_end]
    test_files = all_files[val_end:]

    print(f"Toplam Veri: {total}")
    print(f"Eğitim: {len(train_files)} | Doğrulama: {len(val_files)} | Test: {len(test_files)}")

    tf = transforms.Compose([
        transforms.Resize((config["img_height"], config["img_width"])),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # Veri yükleme hızını GPU hızına yetiştirmek için paralel okuma
    train_loader = DataLoader(OCRDataset(train_files, tf), batch_size=config["batch_size"], 
                              shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    val_loader = DataLoader(OCRDataset(val_files, tf), batch_size=config["batch_size"], 
                            shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    test_loader = DataLoader(OCRDataset(test_files, tf), batch_size=config["batch_size"], 
                             shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)

    model = CRNN(
        len(config["chars"]), config["hidden_size"], config["cnn_out_channels"],
        num_lstm_layers=config["num_lstm_layers"], dropout=config["dropout"]
    ).to(config["device"])

    # Kayıp fonksiyonunu kesin olarak GPU'ya kilitliyoruz
    criterion = nn.CTCLoss(blank=0, zero_infinity=True).to(config["device"])
    optimizer = optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    
    # Learning Rate Scheduler — doğrulama kaybı düşmezse LR'yi otomatik azalt
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, 
        min_lr=config["min_lr"]
    )

    # --- MODEL YÜKLEME ---
    if load_path:
        print(f"\n[+] Mevcut max versiyon bulundu: '{os.path.basename(load_path)}'")
        print(f"    Eğitime buradan devam ediliyor. Yeni kaydedilecek: '{os.path.basename(save_path)}'")
        checkpoint = torch.load(load_path, map_location=config["device"])
        # Checkpoint hem model hem optimizer durumu içeriyorsa yükle
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                print("   [+] Optimizer durumu da yüklendi.")
            if 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                print("   [+] Scheduler durumu da yüklendi.")
        else:
            # Eski format — sadece model ağırlıkları
            model.load_state_dict(checkpoint)
            print("   [i] Eski format checkpoint — sadece ağırlıklar yüklendi.")
    else:
        print("\n[!] Klasörde model bulunamadı. Eğitime v1 olarak SIFIRDAN başlanıyor...")

    train_losses, val_losses, val_accs = [], [], []
    best_val_loss = float('inf')
    epochs_no_improve = 0

    print("\nEğitim Başlatılıyor...\n")
    for epoch in range(config["epochs"]):
        model.train()
        t_loss = 0
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['epochs']} [Eğitim]")
        for imgs, labels, label_lens in train_pbar:
            try:
                imgs = imgs.to(config["device"])
                labels = labels.to(config["device"])
                label_lens = label_lens.to(config["device"])
                
                out = model(imgs) # Sonuç kesinlikle GPU'da
                in_lens = torch.full((out.size(1),), out.size(0), dtype=torch.long).to(config["device"])
                
                if out.size(0) < max(label_lens): continue
                
                loss = criterion(out, labels, in_lens, label_lens)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"]) # Daha sıkı gradient clipping
                optimizer.step()
                t_loss += loss.item()
                
                train_pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            except KeyboardInterrupt:
                print("\n[!] Durduruldu.")
                sys.exit(0)

        model.eval()
        v_loss, correct, total_val = 0, 0, 0
        with torch.no_grad():
            for imgs, labels, label_lens in val_loader:
                imgs = imgs.to(config["device"])
                out = model(imgs).cpu()
                in_lens = torch.full((out.size(1),), out.size(0), dtype=torch.long)
                v_loss += criterion(out, labels.cpu(), in_lens, label_lens.cpu()).item()
                
                preds_str = decode_predictions(out, idx_to_char)
                labels_str = decode_labels(labels, label_lens, idx_to_char)
                for p, l in zip(preds_str, labels_str):
                    if p == l: correct += 1
                    total_val += 1

        avg_train_loss = t_loss / len(train_loader)
        avg_val_loss = v_loss / len(val_loader)
        val_acc = (correct / total_val) * 100 if total_val > 0 else 0
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        val_accs.append(val_acc)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1:3d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: %{val_acc:.2f} | LR: {current_lr:.2e}")

        # Scheduler: Doğrulama kaybına göre LR'yi otomatik azalt
        scheduler.step(avg_val_loss)

        # Erken Durdurma ve Model Kaydı
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            # Model + Optimizer + Scheduler durumlarını birlikte kaydet
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'epoch': epoch,
                'best_val_loss': best_val_loss,
            }, save_path)
            print(f"   [+] Yeni en iyi skor! Model '{os.path.basename(save_path)}' olarak güncellendi.")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config['patience']:
                print(f"\n[!] Erken Durdurma: {config['patience']} epochtur gelişme yok.")
                break

    # --- FINAL TEST ---
    print("\n" + "="*40)
    print(f"FINAL TEST (Versiyon: {current_v})")
    print("="*40)
    
    if os.path.exists(save_path):
        checkpoint = torch.load(save_path, map_location=config["device"])
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    model.eval()
    
    test_correct, test_total = 0, 0
    with torch.no_grad():
        for imgs, labels, label_lens in test_loader:
            imgs = imgs.to(config["device"])
            out = model(imgs).cpu()
            preds_str = decode_predictions(out, idx_to_char)
            labels_str = decode_labels(labels, label_lens, idx_to_char)
            for p, l in zip(preds_str, labels_str):
                if p == l: test_correct += 1
                test_total += 1

    final_acc = (test_correct / test_total) * 100 if test_total > 0 else 0
    print(f"\nFinal Test Başarı Oranı (v{current_v}): %{final_acc:.2f}")
    print(f"Doğru Tahmin: {test_correct} / Toplam Test Verisi: {test_total}")

    # Grafiklerin Çizdirilmesi
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Eğitim Kaybı')
    plt.plot(val_losses, label='Doğrulama Kaybı')
    plt.title(f'v{current_v} Kayıp Grafiği')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(val_accs, label='Doğrulama Başarısı (%)', color='green')
    plt.title(f'v{current_v} Başarı Oranı Grafiği')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    graph_name = f"egitim_sonuclari_v{current_v}.png"
    plt.savefig(graph_name)
    print(f"\n[✔] Eğitim tamamlandı. Grafik '{graph_name}' olarak kaydedildi.")
