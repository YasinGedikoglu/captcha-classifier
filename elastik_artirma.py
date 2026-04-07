import cv2
import numpy as np
import os
import glob
from tqdm import tqdm
import random

def elastik_bozulma_uygula(img, alpha=150, sigma=10):
    """
    Saf OpenCV kullanarak elastik bozulma (Elastic Distortion) uygular.
    alpha: Bozulma şiddeti (yüksek değer = daha sert bozulma)
    sigma: Bozulma pürüzsüzlüğü (yüksek değer = daha dalgalı/yumuşak bozulma)
    """
    h, w = img.shape[:2]
    
    # Rastgele yer değiştirme alanları oluştur (Random displacement fields)
    dx = (np.random.rand(h, w) * 2 - 1).astype(np.float32)
    dy = (np.random.rand(h, w) * 2 - 1).astype(np.float32)
    
    # Gaussian Blur ile yer değiştirmeleri pürüzsüzleştir (Dalgalanma efekti verir)
    dx = cv2.GaussianBlur(dx, (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur(dy, (0, 0), sigma) * alpha
    
    # Grid oluştur
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    
    # Map koordinatlarını hesapla
    map_x = (x + dx).astype(np.float32)
    map_y = (y + dy).astype(np.float32)
    
    # Remap ile bozulmayı uygula (Beyaz arka plan-dolgu ile)
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=(255, 255, 255))

def veriyi_artir_elastik():
    # Dizinleri belirle
    ana_hedef = r"C:\Users\enes2\Documents\Yasin\captcha_datasets"
    main_dataset_dizin = os.path.join(ana_hedef, "main_dataset")
    elastic_dizin = os.path.join(ana_hedef, "geometric_distortion", "elastic")

    # Çıkış dizinini oluştur
    os.makedirs(elastic_dizin, exist_ok=True)

    # Resimleri bul
    resim_uzantilari = ['*.jpg', '*.jpeg', '*.png']
    resimler = []
    for uzanti in resim_uzantilari:
        resimler.extend(glob.glob(os.path.join(main_dataset_dizin, uzanti)))

    if not resimler:
        print(f"HATA: '{main_dataset_dizin}' dizininde hiç resim bulunamadı!")
        return

    print(f"Toplam {len(resimler)} orijinal resim bulundu.")
    print(f"Elastik bozulma varyasyonları üretiliyor: {elastic_dizin}")

    for resim_yolu in tqdm(resimler, desc="Elastik Bozulma Uygulanıyor"):
        dosya_adi = os.path.basename(resim_yolu)
        dosya_temeli, uzanti = os.path.splitext(dosya_adi)

        # Resmi oku
        img = cv2.imread(resim_yolu)
        if img is None:
            continue

        # 4 adet elastik varyasyon üret
        for i in range(1, 5):
            # Her seferinde hafif farklı alpha/sigma değerleri kullanarak çeşitliliği artır
            a = random.uniform(100, 200)
            s = random.uniform(8, 12)
            sonuc_img = elastik_bozulma_uygula(img, alpha=a, sigma=s)
            
            # Yeni dosya adı formatı: dosya_e1.jpg, dosya_e2.jpg...
            yeni_isim = f"{dosya_temeli}_e{i}{uzanti}"
            cikisl_yolu = os.path.join(elastic_dizin, yeni_isim)
            
            # Kaydet
            cv2.imwrite(cikisl_yolu, sonuc_img)

    print("\nİşlem tamamlandı!")
    print(f"Elastik veri seti: {len(os.listdir(elastic_dizin))} resim")

if __name__ == "__main__":
    veriyi_artir_elastik()
