import torch
import torch.nn as nn
from torchvision import transforms

# --- 1. AĞ VE GÖRSEL AYARLARI ---

config = {
    "img_width": 168,
    "img_height": 80,
    "hidden_size": 256,
    "cnn_out_channels": 128,
    "chars": "0123456789",
    "device": "cpu"
}

char_to_idx = {char: i + 1 for i, char in enumerate(config["chars"])}
idx_to_char = {i: char for char, i in char_to_idx.items()}

# --- 2. GÖRSEL ÖN İŞLEME ---
predict_transform = transforms.Compose([
    transforms.Resize((config["img_height"], config["img_width"])),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# --- 3. MODEL MİMARİSİ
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

# --- 4. TAHMİN ÇÖZÜMLEME ---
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

# --- 5. MODELİ YÜKLEME FONKSİYONU ---
def get_model(weights_path: str):
    """
    Belirtilen yoldaki (.pth) ağırlık dosyasını alır ve modeli tahmine hazır halde getirir.
    """
    model = CRNN(len(config["chars"]), config["hidden_size"], config["cnn_out_channels"])
    model.load_state_dict(torch.load(weights_path, map_location=config["device"], weights_only=True))
    model.to(config["device"])
    
    model.eval() 
    
    return model
