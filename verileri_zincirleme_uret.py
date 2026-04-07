import cv2
import numpy as np
import os
import glob
from tqdm import tqdm
import random

def apply_rotation(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
    return cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))

def apply_perspective(img, bozulma_orani=0.2):
    h, w = img.shape[:2]
    pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    dx = w * bozulma_orani
    dy = h * bozulma_orani
    pts2 = np.float32([
        [random.uniform(0, dx), random.uniform(0, dy)],
        [w - random.uniform(0, dx), random.uniform(0, dy)],
        [random.uniform(0, dx), h - random.uniform(0, dy)],
        [w - random.uniform(0, dx), h - random.uniform(0, dy)]
    ])
    M = cv2.getPerspectiveTransform(pts1, pts2)
    return cv2.warpPerspective(img, M, (w, h), borderValue=(255, 255, 255))

def apply_elastic(img, alpha=150, sigma=10):
    h, w = img.shape[:2]
    dx = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (x + dx).astype(np.float32)
    map_y = (y + dy).astype(np.float32)
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=(255, 255, 255))

def generate_triple_chain_dataset():
    ana_hedef = r"C:\Users\enes2\Documents\Yasin\captcha_datasets"
    main_dataset_dizin = os.path.join(ana_hedef, "main_dataset")
    combined_dizin = os.path.join(ana_hedef, "geometric_distortion", "combined")

    os.makedirs(combined_dizin, exist_ok=True)
    
    resimler = glob.glob(os.path.join(main_dataset_dizin, "*.jpg"))
    if not resimler:
        print(f"HATA: {main_dataset_dizin} yolunda resim bulunamadı!")
        return

    print(f"Toplam {len(resimler)} resim için 64 varyasyon (Dönme x Perspektif x Elastik) üretiliyor...")
    print(f"Toplam hedef: {len(resimler) * 64} resim.")
    
    count = 0
    pbar = tqdm(total=len(resimler) * 64, desc="Zincirleme Üretim (Tam Kapasite)")
    
    for resim_yolu in resimler:
        dosya_adi = os.path.basename(resim_yolu)
        dosya_temeli, uzanti = os.path.splitext(dosya_adi)
        
        img_orig = cv2.imread(resim_yolu)
        if img_orig is None: continue

        # 1. Rotasyon Döngüsü (4)
        for r in range(1, 5):
            angle = random.uniform(-25, 25)
            img_rot = apply_rotation(img_orig, angle)
            
            # 2. Perspektif Döngüsü (4)
            for p in range(1, 5):
                p_rate = random.uniform(0.15, 0.30)
                img_persp = apply_perspective(img_rot, bozulma_orani=p_rate)
                
                # 3. Elastik Bozulma Döngüsü (4)
                for e in range(1, 5):
                    a = random.uniform(100, 250)
                    s = random.uniform(8, 14)
                    img_final = apply_elastic(img_persp, alpha=a, sigma=s)
                    
                    yeni_isim = f"{dosya_temeli}_r{r}_p{p}_e{e}{uzanti}"
                    cv2.imwrite(os.path.join(combined_dizin, yeni_isim), img_final)
                    count += 1
                    pbar.update(1)
    
    pbar.close()
    print(f"\nÜretim başarıyla tamamlandı! Toplam resim: {len(os.listdir(combined_dizin))}")

if __name__ == "__main__":
    generate_triple_chain_dataset()
