from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import io
import os
import torch


from model_def import get_model, predict_transform, decode_predictions, idx_to_char, config

app = FastAPI(
    title="Yapay Zeka CAPTCHA Çözücü API",
    description="Eğitilmiş PyTorch modeli ile görselden harf tahmini yapar.",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 1. MODELİ BELLEĞE YÜKLEME ---
try:
    BASE_DIR = os.path.dirname(os.path.dirname(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, "captcha_model.pth")
    
    print(f"[*] Model Yükleniyor: {MODEL_PATH}")
    model = get_model(MODEL_PATH)
    print(f"[+] Model başarıyla {config['device'].upper()} üzerine yüklendi ve hazır!")
except Exception as e:
    print(f"[-] Model yüklenirken hata oluştu: {e}")
    model = None


# --- 2. APİ ENDPOINTS ---

@app.get("/")
def home():
    return FileResponse(os.path.join(os.path.dirname(__file__), "web", "index.html"))

@app.get("/{filename}")
def serve_static(filename: str):
    file_path = os.path.join(os.path.dirname(__file__), "web", filename)
    if os.path.exists(file_path) and os.path.isfile(file_path):
        return FileResponse(file_path)
    raise HTTPException(status_code=404)

@app.post("/api/v1/solve")
async def solve_captcha(file: UploadFile = File(...)):

    if model is None:
         raise HTTPException(status_code=500, detail="Model başlatılamadı, lütfen sunucu loglarını kontrol edin.")

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Sadece resim dosyaları kabul edilir (JPG, PNG vb.)")

    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("L")
        
        input_tensor = predict_transform(image).unsqueeze(0).to(config["device"])
        
        with torch.no_grad():
            out = model(input_tensor)
            
        prediction = decode_predictions(out, idx_to_char)[0]
        
        return JSONResponse(status_code=200, content={
            "status": "success",
            "filename": file.filename,
            "captcha_text": prediction
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Sunucu hatası: {str(e)}")
