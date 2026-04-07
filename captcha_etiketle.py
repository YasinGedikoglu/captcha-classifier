"""
Siteden birebir CAPTCHA indir + EasyOCR ile oku + KULLANICI ONAYI ile kaydet
- EasyOCR'ın okuduğunu gösterir, görsel otomatik açılır
- Enter       → EasyOCR'ın okuduğu doğru, kaydet
- 6 rakam yaz → senin yazdığın doğru etiket olarak kaydet
- s + Enter   → bu görseli atla
"""

import requests
import easyocr
import os
import time
import random
from PIL import Image, ImageTk
import io
import numpy as np
import tkinter as tk

KAYIT_KLASORU = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captcha_veriseti")
URL           = "https://nedirnasilneden.com/themes/nnn/captcha.php"
HEDEF_ADET    = 10

os.makedirs(KAYIT_KLASORU, exist_ok=True)

# EasyOCR ayarları
reader = easyocr.Reader(['en'], gpu=False, verbose=False)
print("EasyOCR hazır.\n")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/123.0.0.0 Safari/537.36",
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    "Referer": "https://nedirnasilneden.com/",
}

kaydedilen = 0
deneme     = 0

print(f"Hedef: {HEDEF_ADET} adet etiketli CAPTCHA")
print("-" * 45)
print("Enter        → EasyOCR doğru, kaydet")
print("6 rakam yaz  → senin yazdığın etiket olarak kaydet")
print("s            → bu görseli atla")
print("-" * 45 + "\n")

# Hızlı ve odak kaybettirmeyen özel pencere oluştur
root = tk.Tk()
root.title("CAPTCHA")
root.attributes('-topmost', True)    
root.geometry("300x150-50+50")       
lbl = tk.Label(root)
lbl.pack(expand=True)
root.update()

while kaydedilen < HEDEF_ADET:
    deneme += 1
    try:
        session  = requests.Session()
        response = session.get(URL, headers=HEADERS, timeout=10)

        if response.status_code != 200:
            print(f"[{deneme}] HTTP {response.status_code} – atlandı")
            continue

        img = Image.open(io.BytesIO(response.content)).convert("RGB")
        img_np = np.array(img)

        # EasyOCR ile okuma işlemi
        sonuclar = reader.readtext(img_np, detail=0, allowlist='0123456789')
        okunan   = "".join(sonuclar).replace(" ", "").strip()
        okunan   = "".join(c for c in okunan if c.isdigit())

        
        display_img = img.resize((img.width * 2, img.height * 2), Image.Resampling.LANCZOS)
        tkimage = ImageTk.PhotoImage(display_img)
        lbl.config(image=tkimage)
        lbl.image = tkimage   
        root.update()         

        print(f"\n[{deneme}] EasyOCR okudu: '{okunan}'")
        girdi = input("  Onay (Enter/duzelt/s): ").strip()

        if girdi.lower() == 's':
            print("  ⏭  Atlandı.")
            continue
        elif girdi.isdigit() and len(girdi) == 6:
            etiket = girdi           # kullanıcının düzeltmesi
        elif girdi == "" and len(okunan) == 6:
            etiket = okunan          # EasyOCR onayla
        else:
            print("  ⚠  Geçersiz giriş, atlandı.")
            continue

        dosya_yolu = os.path.join(KAYIT_KLASORU, f"{etiket}.jpg")
        if os.path.exists(dosya_yolu):
            print(f"  ⚠  {etiket}.jpg zaten var, atlandı.")
            continue

        with open(dosya_yolu, 'wb') as f:
            f.write(response.content)
        kaydedilen += 1
        print(f"  ✅ {kaydedilen:>3}/{HEDEF_ADET}  →  {etiket}.jpg kaydedildi")

        time.sleep(random.uniform(0.3, 0.8))

    except Exception as e:
        print(f"[{deneme}] Hata: {e}")
        time.sleep(1)

root.destroy()  
print(f"\nTamamlandi! {kaydedilen} CAPTCHA kaydedildi → {KAYIT_KLASORU}")
