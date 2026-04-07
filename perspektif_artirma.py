import cv2
import numpy as np
import os
import glob
from tqdm import tqdm
import random
import shutil

def perspektif_uygula(img):
    h, w = img.shape[:2]
    
    # %15 ile %30 arasında rastgele bir şiddet belirle
    bozulma_orani = random.uniform(0.15, 0.30)
    
    # Orijinal köşe noktaları
    pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    
    # Maksimum kayma miktarı
    dx = w * bozulma_orani
    dy = h * bozulma_orani
    
    # Rastgele yeni köşe noktaları
    pts2 = np.float32([
        [random.uniform(0, dx), random.uniform(0, dy)],
        [w - random.uniform(0, dx), random.uniform(0, dy)],
        [random.uniform(0, dx), h - random.uniform(0, dy)],
        [w - random.uniform(0, dx), h - random.uniform(0, dy)]
    ])
    
    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    return cv2.warpPerspective(img, matrix, (w, h), borderValue=(255, 255, 255))

def veriyi_artir_perspektif():
    # Dizinleri belirle
    ana_hedef = r"C:\Users\enes2\Documents\Yasin\captcha_datasets"
    main_dataset_dizin = os.path.join(ana_hedef, "main_dataset")
    perspective_dizin = os.path.join(ana_hedef, "geometric_distortion", "perspective")

    # Mevcut verileri SIL
    if os.path.exists(perspective_dizin):
        print(f"Eski veriler siliniyor: {perspective_dizin}")
        shutil.rmtree(perspective_dizin)
    
    # Çıkış dizinini yeniden oluştur
    os.makedirs(perspective_dizin, exist_ok=True)

    # Resimleri bul
    resim_uzantilari = ['*.jpg', '*.jpeg', '*.png']
    resimler = []
    for uzanti in resim_uzantilari:
        resimler.extend(glob.glob(os.path.join(main_dataset_dizin, uzanti)))

    if not resimler:
        print(f"HATA: '{main_dataset_dizin}' dizininde hiç resim bulunamadı!")
        return

    print(f"Toplam {len(resimler)} orijinal resim bulundu.")
    print(f"Bozulma oranı: %15 - %30 | Hedef: {perspective_dizin}")

    for resim_yolu in tqdm(resimler, desc="Yüksek Şiddetli Perspektif Uygulanıyor"):
        dosya_adi = os.path.basename(resim_yolu)
        dosya_temeli, uzanti = os.path.splitext(dosya_adi)

        # Resmi oku
        img = cv2.imread(resim_yolu)
        if img is None:
            continue

        # 4 adet perspektif varyasyonu üret
        for i in range(1, 5):
            sonuc_img = perspektif_uygula(img)
            
            # Yeni dosya adı formatı: dosya_p1.jpg, dosya_p2.jpg...
            yeni_isim = f"{dosya_temeli}_p{i}{uzanti}"
            cikisl_yolu = os.path.join(perspective_dizin, yeni_isim)
            
            # Kaydet
            cv2.imwrite(cikisl_yolu, sonuc_img)

    print("\nİşlem tamamlandı!")
    print(f"Perspektif veri seti: {len(os.listdir(perspective_dizin))} resim")

if __name__ == "__main__":
    veriyi_artir_perspektif()
