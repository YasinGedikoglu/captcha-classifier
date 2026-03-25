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



# --- 1. CONFIG ---
config = {
    "img_width": 168, # 630x300 resimlerin orijinal en-boy orantısına (~2.1) uyarlandı
    "img_height": 80,
    "batch_size": 16,
    "epochs": 50, 
    "patience": 5, 
    "lr": 0.001,
    "hidden_size": 256,
    "cnn_out_channels": 128,
    "chars": "0123456789",
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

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
        label_str = os.path.basename(img_path).split('.')[0]
        label = [char_to_idx[c] for c in label_str if c in config["chars"]]
        if self.transform:
            image = self.transform(image)
        return image, torch.LongTensor(label), len(label)

# --- Custom Collate Function ---
def collate_fn(batch):
    images, labels, label_lengths = zip(*batch)
    images = torch.stack(images, 0)

    # Pad labels to the maximum length in the current batch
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

# --- Yardımcı Fonksiyonlar ---
def decode_predictions(out, idx_to_char):
    out = out.permute(1, 0, 2) # (batch, seq_len, num_chars)
    pred_idx = out.argmax(dim=-1) # (batch, seq_len)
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

if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Yerel bilgisayarınızdaki veri seti klasör yolu
dataset_path = r"C:\Users\enes2\Documents\Yasin\captcha_veriseti\*.jpg"
all_files = sorted(glob.glob(dataset_path))

if len(all_files) == 0:
    print(f"Uyarı: {dataset_path} konumunda hiç .jpg dosyası bulunamadı! Lütfen yolu kontrol edin.")

np.random.seed(42)
np.random.shuffle(all_files)

total = len(all_files)
# %70 Eğitim, %15 Doğrulama, %15 Test olarak dinamik ayırıyoruz
train_idx = int(total * 0.70)
val_idx = train_idx + int(total * 0.15)

train_files = all_files[:train_idx]
val_files = all_files[train_idx:val_idx]
test_files = all_files[val_idx:]

print(f"Toplam Veri: {total} | Eğitim: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")

tf = transforms.Compose([
    transforms.Resize((config["img_height"], config["img_width"])),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_loader = DataLoader(OCRDataset(train_files, tf), batch_size=config["batch_size"], shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(OCRDataset(val_files, tf), batch_size=config["batch_size"], shuffle=False, collate_fn=collate_fn)

model = CRNN(len(config["chars"]), config["hidden_size"], config["cnn_out_channels"]).to(config["device"])

criterion = nn.CTCLoss(blank=0, zero_infinity=True).to("cpu")
optimizer = optim.Adam(model.parameters(), lr=config["lr"])

train_losses, val_losses, val_accs = [], [], []
best_val_loss = float('inf')
epochs_no_improve = 0
model_save_path = "captcha_model.pth"

for epoch in range(config["epochs"]):
    model.train()
    t_l = 0
    for imgs, labels, label_lens in train_loader:
        imgs = imgs.to(config["device"])
        out = model(imgs) 

        # Loss hesaplaması için çıktıları CPU'ya çekiyoruz
        out_cpu = out.cpu()
        in_lens = torch.full((out_cpu.size(1),), out_cpu.size(0), dtype=torch.long)

        if out_cpu.size(0) < max(label_lens):
            continue

        loss = criterion(out_cpu, labels.cpu(), in_lens, label_lens.cpu())

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        t_l += loss.item()

    # Validasyon
    model.eval()
    v_l = 0
    correct = 0
    total_val = 0
    with torch.no_grad():
        for imgs, labels, label_lens in val_loader:
            imgs = imgs.to(config["device"])
            out = model(imgs).cpu()
            in_lens = torch.full((out.size(1),), out.size(0), dtype=torch.long)
            v_l += criterion(out, labels.cpu(), in_lens, label_lens.cpu()).item()
            
            # Accuracy Hesaplaması
            preds_str = decode_predictions(out, idx_to_char)
            labels_str = decode_labels(labels, label_lens, idx_to_char)
            for p, l in zip(preds_str, labels_str):
                if p == l:
                    correct += 1
                total_val += 1

    train_losses.append(t_l/len(train_loader))
    val_losses.append(v_l/len(val_loader))
    val_acc = (correct / total_val) * 100 if total_val > 0 else 0
    val_accs.append(val_acc)

    print(f"Epoch {epoch+1:3d} | Train Loss: {train_losses[-1]:.4f} | Val Loss: {val_losses[-1]:.4f} | Val Accuracy: %{val_acc:.2f}")

    # Early Stopping ve En İyi Modeli Kaydetme
    if val_losses[-1] < best_val_loss:
        best_val_loss = val_losses[-1]
        epochs_no_improve = 0
        torch.save(model.state_dict(), model_save_path)
        print(f"   [+] Yeni iyi skor! Model '{model_save_path}' güncellendi.")
    else:
        epochs_no_improve += 1
        print(f"   [-] İyileşme yok. Sabır: {epochs_no_improve}/{config['patience']}")
        if epochs_no_improve >= config['patience']:
            print(f"Erken Durdurma (Early Stopping) devreye girdi! Model {config['patience']} turdur ileri gidemiyor.")
            break

print("Eğitim döngüsü tamamlandı!")

# --- Grafiklerin Çizdirilmesi ---
epochs_range = range(1, len(train_losses) + 1)

plt.figure(figsize=(12, 5))

# Kayıp (Loss) Grafiği
plt.subplot(1, 2, 1)
plt.plot(epochs_range, train_losses, label='Eğitim Loss', marker='o')
plt.plot(epochs_range, val_losses, label='Doğrulama Loss', marker='o')
plt.title('Eğitim ve Doğrulama Kaybı (Loss)')
plt.xlabel('Epoch Sayısı')
plt.ylabel('Loss (CTCLoss)')
plt.legend()
plt.grid(True)

# Başarı Oranı (Accuracy) Grafiği
plt.subplot(1, 2, 2)
plt.plot(epochs_range, val_accs, label='Doğrulama Başarı Oranı (%)', color='green', marker='o')
plt.title('Doğrulama Başarı Oranı (Accuracy)')
plt.xlabel('Epoch Sayısı')
plt.ylabel('Başaı Oranı (%)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("egitim_grafikleri.png")
print("Grafikler başarıyla oluşturuldu ve 'egitim_grafikleri.png' adıyla kaydedildi.")
plt.show()
	