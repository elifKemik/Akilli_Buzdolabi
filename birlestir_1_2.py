"""
Akıllı Buzdolabı - 1. aşama (YOLO) + 2. aşama (tazelik) birleşimi
==================================================================
Fotoğraf -> YOLO v7 nesneleri bulur -> tazelik sınıfıysa kutuyu orijinal
çözünürlükten kırpar -> EfficientNet-B0 taze / orta / çürük der.

Gerekli dosyalar:
    best_v7.pt                       (YOLO, 26 sınıf)
    tazelik_efficientnet_b0.onnx     (arkadaşınızın tazelik modeli)

Kurulum : pip install ultralytics onnxruntime
Kullanım: python birlestir_1_2.py foto1.jpg foto2.jpg ...
Çıktı   : sonuc/isaretli/  -> kutulu ve etiketli fotoğraflar
          sonuc/kirpmalar/ -> tazelik modeline giden kırpımlar
          sonuc/tespitler.csv
"""

import sys, os, csv
import numpy as np
import cv2
import onnxruntime as ort
from ultralytics import YOLO

YOLO_YOLU    = 'best_v7.pt'
TAZELIK_YOLU = 'tazelik_efficientnet_b0.onnx'
CIKTI        = 'sonuc'
YOLO_GUVEN   = 0.40          # bunun altındaki tespitler yok sayılır
MIN_KIRPIM   = 32            # bundan küçük kırpımda tazelik sorulmaz

# Tazelik modeline gidecek sınıflar (İSİMLE seçiliyor, numarayla değil)
TAZELIK = {'tomato', 'banana', 'cucumber', 'brinjal'}

# Tazelik modelinin çıktı sırası (checkpoint'teki 'siniflar' alanı)
TAZELIK_SINIFLARI = ['taze', 'orta', 'curuk']

# ÖN İŞLEME: tazelik modeli eğitilirken ne yapıldıysa AYNISI olmalı.
# Varsayım: 224x224'e boyutlandırma + ImageNet ortalama/std.
# Arkadaşınızın eğitim kodunda farklıysa sadece bu fonksiyonu değiştirin.
ORTALAMA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD      = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def on_isle(kirpim_bgr):
    rgb = cv2.cvtColor(kirpim_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    x = (rgb.astype(np.float32) / 255.0 - ORTALAMA) / STD
    return x.transpose(2, 0, 1)[None]              # (1, 3, 224, 224)

RENK = {'taze': (0, 170, 0), 'orta': (0, 165, 255), 'curuk': (0, 0, 230), None: (200, 120, 0)}


def main(fotolar):
    yolo = YOLO(YOLO_YOLU)
    tazelik = ort.InferenceSession(TAZELIK_YOLU, providers=['CPUExecutionProvider'])
    giris_adi = tazelik.get_inputs()[0].name
    print('YOLO sınıf sayısı:', len(yolo.names))

    os.makedirs(f'{CIKTI}/isaretli', exist_ok=True)
    os.makedirs(f'{CIKTI}/kirpmalar', exist_ok=True)
    satirlar = []

    for foto in fotolar:
        ad_foto = os.path.splitext(os.path.basename(foto))[0]
        sonuc = yolo(foto, conf=YOLO_GUVEN, verbose=False)[0]
        goruntu = sonuc.orig_img                   # ORİJİNAL çözünürlük
        cizim = goruntu.copy()
        H, W = goruntu.shape[:2]
        print(f'\n{os.path.basename(foto)}  ({W}x{H})')

        for i, kutu in enumerate(sonuc.boxes):
            sinif = sonuc.names[int(kutu.cls)]
            guven = float(kutu.conf)
            x1, y1, x2, y2 = [int(v) for v in kutu.xyxy[0]]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)

            durum, olas = None, [None, None, None]
            if sinif in TAZELIK:
                kirpim = goruntu[y1:y2, x1:x2]
                if min(kirpim.shape[:2]) >= MIN_KIRPIM:
                    logit = tazelik.run(None, {giris_adi: on_isle(kirpim)})[0][0]
                    p = np.exp(logit - logit.max()); p /= p.sum()
                    durum = TAZELIK_SINIFLARI[int(p.argmax())]
                    olas = [round(float(v), 3) for v in p]
                    cv2.imwrite(f'{CIKTI}/kirpmalar/{sinif}_{durum}_{ad_foto}_{i}.jpg', kirpim)

            # ekrana ve çizime yaz
            etiket = f'{sinif} {guven:.2f}' + (f' | {durum} {max(olas):.2f}' if durum else '')
            print('   ' + etiket)
            renk = RENK[durum]
            cv2.rectangle(cizim, (x1, y1), (x2, y2), renk, 2)
            cv2.putText(cizim, etiket, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 2)

            satirlar.append([os.path.basename(foto), sinif, round(guven, 3), x1, y1, x2, y2,
                             durum or '', *[v if v is not None else '' for v in olas]])

        cv2.imwrite(f'{CIKTI}/isaretli/{ad_foto}.jpg', cizim)

    with open(f'{CIKTI}/tespitler.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['foto', 'sinif', 'yolo_guven', 'x1', 'y1', 'x2', 'y2',
                    'tazelik', 'p_taze', 'p_orta', 'p_curuk'])
        w.writerows(satirlar)
    print(f'\nKaydedildi: {CIKTI}/tespitler.csv, {CIKTI}/isaretli/, {CIKTI}/kirpmalar/')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Kullanım: python birlestir_1_2.py foto1.jpg [foto2.jpg ...]')
    else:
        main(sys.argv[1:])