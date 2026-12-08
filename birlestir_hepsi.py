"""
Akıllı Buzdolabı - 1. + 2. + 3. aşamanın birleşimi
===================================================
Fotoğraf -> YOLO (nesne tespiti) -> kırpım -> EfficientNet-B0 (tazelik) -> SQLite (kalan gün)

Gerekli dosyalar (aynı klasörde):
    best_v7.pt                     <- YOLO v7 (26 sınıf)
    tazelik_efficientnet_b0.onnx   <- tazelik modeli
    raf_omru.py                    <- 3. aşama (veritabanı)

Kurulum:  pip install ultralytics onnxruntime
Kullanım: python birlestir_hepsi.py foto1.jpg foto2.jpg ...
"""

import sys, os
import numpy as np
import cv2
import onnxruntime as ort
from ultralytics import YOLO
from raf_omru import veritabani_olustur, tarama_isle, envanter_raporu, TAZELIK

YOLO_YOLU    = 'best_v7.pt'
TAZELIK_YOLU = 'tazelik_efficientnet_b0.onnx'
YOLO_GUVEN   = 0.40          # bunun altındaki tespitler yok sayılır
MIN_KIRPIM   = 32            # bundan küçük kırpımlarda tazelik tahmini güvenilmez

# Tazelik modelinin çıktı sırası (checkpoint'teki 'siniflar' alanı)
TAZELIK_SINIFLARI = ['taze', 'orta', 'curuk']

# ÖN İŞLEME - arkadaşınızın eğitim kodundakiyle AYNI olmalı.
# Varsayım: 224x224'e yeniden boyutlandırma + ImageNet ortalama/std (timm varsayılanı).
# Eğitimde farklı bir şey kullandıysa (ör. 256'ya boyutlandırıp ortadan 224 kırpma)
# sadece bu fonksiyonu değiştirin.
ORTALAMA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD      = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def on_isle(kirpim_bgr):
    rgb = cv2.cvtColor(kirpim_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    x = (rgb.astype(np.float32) / 255.0 - ORTALAMA) / STD
    return x.transpose(2, 0, 1)[None]          # (1, 3, 224, 224)


class Sistem:
    def __init__(self, db_yolu='buzdolabi.db'):
        self.yolo = YOLO(YOLO_YOLU)
        self.tazelik = ort.InferenceSession(TAZELIK_YOLU, providers=['CPUExecutionProvider'])
        self.giris_adi = self.tazelik.get_inputs()[0].name      # 'goruntu'
        self.db = veritabani_olustur(db_yolu)
        print('YOLO sınıf sayısı:', len(self.yolo.names))

    def tazelik_tahmin(self, kirpim_bgr):
        logit = self.tazelik.run(None, {self.giris_adi: on_isle(kirpim_bgr)})[0][0]
        olas = np.exp(logit - logit.max()); olas /= olas.sum()
        i = int(olas.argmax())
        return TAZELIK_SINIFLARI[i], float(olas[i])

    def tara(self, foto_yolu, simdi=None):
        sonuc = self.yolo(foto_yolu, conf=YOLO_GUVEN, verbose=False)[0]
        goruntu = sonuc.orig_img                   # ORİJİNAL çözünürlük (640'a sıkıştırılmış değil)
        H, W = goruntu.shape[:2]
        tespitler = []
        for kutu in sonuc.boxes:
            ad = sonuc.names[int(kutu.cls)]        # numara değil İSİM -> v7'de güvenli
            x1, y1, x2, y2 = map(float, kutu.xyxy[0])
            tz, tz_guven = None, None
            if ad in TAZELIK:
                kirpim = goruntu[max(0, int(y1)):min(H, int(y2)), max(0, int(x1)):min(W, int(x2))]
                if min(kirpim.shape[:2]) >= MIN_KIRPIM:
                    tz, tz_guven = self.tazelik_tahmin(kirpim)
            tespitler.append({'sinif': ad, 'kutu': (x1, y1, x2, y2), 'tazelik': tz})
            ek = f'  -> {tz} ({tz_guven:.2f})' if tz else ''
            print(f'   {ad:12s} güven {float(kutu.conf):.2f}{ek}')
        tarama_isle(self.db, tespitler, simdi)
        return tespitler


if __name__ == '__main__':
    fotolar = sys.argv[1:]
    if not fotolar:
        print('Kullanım: python birlestir_hepsi.py foto1.jpg [foto2.jpg ...]'); sys.exit()
    s = Sistem()
    for f in fotolar:
        print(f'\n{os.path.basename(f)}')
        s.tara(f)
    print(f"\n{'id':>3} {'ürün':12} {'tazelik':8} {'giriş':17} {'kalan':>6}  uyarı")
    for r in envanter_raporu(s.db):
        print(f'{r[0]:>3} {r[1]:12} {r[2]:8} {r[3]:17} {r[4]:>6}  {r[5]}')