import os
import glob
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

# --- CONFIG ---
SOURCE_PATH = "/Users/yasin/Documents/captcha_veriseti"
BASE_TARGET_PATH = "/Users/yasin/Documents/captcha_veriseti_v2"


DIRS = {
    "rotation": os.path.join(BASE_TARGET_PATH, "rotation"),
    "perspective": os.path.join(BASE_TARGET_PATH, "perspective"),
    "elastic": os.path.join(BASE_TARGET_PATH, "elastic"),
    "combined": os.path.join(BASE_TARGET_PATH, "combined")
}

for d in DIRS.values():
    os.makedirs(d, exist_ok=True)

def apply_rotation(image):
    """\u00b120 derece rastgele d\u00f6nd\u00fcrme."""
    angle = np.random.uniform(-20, 20)
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

def apply_perspective(image):
    """Perspektif bozma (tilt/shift)."""
    h, w = image.shape[:2]
    pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    shift_w = w * 0.1
    shift_h = h * 0.1
    pts2 = np.float32([
        [np.random.uniform(0, shift_w), np.random.uniform(0, shift_h)],
        [w - np.random.uniform(0, shift_w), np.random.uniform(0, shift_h)],
        [np.random.uniform(0, shift_w), h - np.random.uniform(0, shift_h)],
        [w - np.random.uniform(0, shift_w), h - np.random.uniform(0, shift_h)]
    ])
    M = cv2.getPerspectiveTransform(pts1, pts2)
    return cv2.warpPerspective(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

def apply_elastic_distort(image, alpha=150, sigma=8):
    """P\u00fcr\u00fczs\u00fcz lokal dalgalanma (Elastik distorsiyon)."""
    shape = image.shape
    dx = gaussian_filter((np.random.rand(shape[0], shape[1]) * 2 - 1), sigma) * alpha
    dy = gaussian_filter((np.random.rand(shape[0], shape[1]) * 2 - 1), sigma) * alpha
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    map_x = np.float32(x + dx)
    map_y = np.float32(y + dy)
    return cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def process_image(img_path):
    img_orig = cv2.imread(img_path)
    if img_orig is None:
        return
    
    filename = os.path.basename(img_path)
    
    # 1. Sadece Rotation
    img_rot = apply_rotation(img_orig.copy())
    cv2.imwrite(os.path.join(DIRS["rotation"], filename), img_rot)
    
    # 2. Sadece Perspective
    img_persp = apply_perspective(img_orig.copy())
    cv2.imwrite(os.path.join(DIRS["perspective"], filename), img_persp)
    
    # 3. Sadece Elastic
    img_elastic = apply_elastic_distort(img_orig.copy())
    cv2.imwrite(os.path.join(DIRS["elastic"], filename), img_elastic)
    
    # 4. Combined
    img_comb = apply_rotation(img_orig.copy())
    img_comb = apply_perspective(img_comb)
    img_comb = apply_elastic_distort(img_comb)
    cv2.imwrite(os.path.join(DIRS["combined"], filename), img_comb)

if __name__ == "__main__":
    files = glob.glob(os.path.join(SOURCE_PATH, "*.jpg"))
    if not files:
        print(f"HATA: '{SOURCE_PATH}' klas\u00f6r\u00fcnde JPG dosyas\u0131 bulunamad\u0131.")
    else:
        print(f"Toplam {len(files)} g\u00f6rsel 4 farkl\u0131 versiyon i\u00e7in i\u015fleniyor...")
        for i, f in enumerate(files):
            process_image(f)
            if (i + 1) % 10 == 0:
                print(f"  [{i+1}/{len(files)}] i\u015flendi...")
        print(f"Bitti! Yeni veriseti alt klas\u00f6rlerle burada: {BASE_TARGET_PATH}")

