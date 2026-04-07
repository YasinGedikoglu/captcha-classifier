import os
import shutil
from PIL import Image
import glob
from tqdm import tqdm

def veriyi_artir():
    # Kaynak ve hedef dizinler
    kaynak_dizin = r'C:\Users\enes2\Documents\Yasin\captcha_veriseti'
    ana_hedef = 'captcha_datasets'
    main_dataset_dizin = os.path.join(ana_hedef, 'main_dataset')
    rotation_dizin = os.path.join(ana_hedef, 'geometric_distortion', 'rotation')

    # Dizinleri oluştur
    os.makedirs(main_dataset_dizin, exist_ok=True)
    os.makedirs(rotation_dizin, exist_ok=True)

    resim_uzantilari = ['*.jpg', '*.jpeg', '*.png']
    resimler = []
    for uzanti in resim_uzantilari:
        resimler.extend(glob.glob(os.path.join(kaynak_dizin, uzanti)))

    print(f"Toplam {len(resimler)} orijinal resim bulundu.")

    # Rotasyon açıları (±20° civarı)
    acilar = [-20, -10, 10, 20]

    for resim_yolu in tqdm(resimler, desc="Resimler işleniyor"):
        dosya_adi = os.path.basename(resim_yolu)
        dosya_temeli, uzanti = os.path.splitext(dosya_adi)

        # 1. Orijinal resmi kopyala
        shutil.copy2(resim_yolu, os.path.join(main_dataset_dizin, dosya_adi))

        # 2. Rotasyonları uygula ve kaydet
        with Image.open(resim_yolu) as img:
            dolgu_rengi = (255, 255, 255)

            for i, aci in enumerate(acilar, 1):
                dondurulmus_img = img.rotate(aci, fillcolor=dolgu_rengi, expand=False)
                
                yeni_isim = f"{dosya_temeli}_r{i}{uzanti}"
                dondurulmus_img.save(os.path.join(rotation_dizin, yeni_isim))

    print("\nİşlem tamamlandı!")
    print(f"Ana veri seti: {len(os.listdir(main_dataset_dizin))} resim")
    print(f"Rotasyon veri seti: {len(os.listdir(rotation_dizin))} resim")

if __name__ == "__main__":
    veriyi_artir()
