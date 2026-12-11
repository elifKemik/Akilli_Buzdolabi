"""
Akıllı Buzdolabı - Otomatik periyodik tarama
=============================================
Buzdolabını belirli aralıklarla kendiliğinden tarar ve olan değişiklikleri
(eklendi / çıkarıldı / tazelik değişti) saatiyle 'olaylar' tablosuna yazar.

İki mod var:

1) Kamera modu (gerçek kullanım)
   python otomatik_tarama.py --kamera 0 --aralik 60
   -> Her 60 dakikada kameradan bir kare çeker, kaydeder ve tarar.
      Durdurmak için Ctrl + C.

2) Deneme modu (sunum için)
   python otomatik_tarama.py --deneme deneme_fotolari/
   -> Klasördeki fotoğrafları ada göre sıralar ve her birini bir öncekinden
      "--aralik dakika sonra" çekilmiş gibi işler. Bir saat beklemeden
      senaryoyu birkaç saniyede gösterir. Fotoğrafları 01.jpg, 02.jpg ...
      diye adlandırırsanız sıra garanti olur.

Önemli
------
- Takip için kamera SABİT olmalı. Ürünler kutularının örtüşmesiyle eşleştiriliyor,
  kamera kayarsa her şey "yeni ürün" görünür.
- Bir ürünün "çıkarıldı" sayılması için art arda --kayip taramada görülmemesi
  gerekir (varsayılan 3). Deneme modunda az fotoğrafınız varsa --kayip 1 verin.
- Kapak kapalıyken dolabın içi karanlıktır. Kamera modunda içeride ışık olmalı,
  yoksa boş kare taranır ve her şey "görülmedi" sayılır. Bunun için çok karanlık
  karelerde tarama atlanır (KARANLIK_ESIGI).

Diğer seçenekler:
   --db buzdolabi.db   kullanılacak veritabanı
   --devam             deneme modunda önceki envanteri silmeden devam et
   --bekle 1.5         deneme modunda her fotoğraf arasında kaç saniye beklensin
"""

import argparse, glob, os, sys, time
from datetime import datetime, timedelta

import cv2

import raf_omru
from raf_omru import envanter_raporu, son_olaylar
from birlestir_hepsi import Sistem

KLASOR         = os.path.dirname(os.path.abspath(__file__))
KAYIT_KLASORU  = os.path.join(KLASOR, 'otomatik_kareler')   # kameradan çekilen kareler
KARANLIK_ESIGI = 25        # ortalama parlaklık (0-255) bunun altındaysa tarama atlanır
ISINMA_KARESI  = 10        # kamera açılınca ışığa alışsın diye atılan ilk kareler
UZANTILAR      = ('.jpg', '.jpeg', '.png')

OLAY_METNI = {'eklendi': 'EKLENDİ', 'cikarildi': 'ÇIKARILDI', 'tazelik': 'TAZELİK'}


# ------------------------------------------------------------------
# Ekrana yazdırma
# ------------------------------------------------------------------
def olaylari_yazdir(db, zaman):
    olaylar = son_olaylar(db, zaman=zaman)
    if not olaylar:
        print('   Değişiklik yok.')
        return
    for o in olaylar:
        ek = f"  ({o['aciklama']})" if o['aciklama'] else ''
        print(f"   * {OLAY_METNI[o['olay']]:10s} {o['urun']}{ek}")


def envanteri_yazdir(db, zaman):
    liste = envanter_raporu(db, zaman)
    print(f"\n   Dolapta {len(liste)} ürün:")
    for r in liste:
        print(f"   {r[0]:>3} {r[1]:12} {r[2]:6} kalan {r[4]:>5} gün  {r[5]}")


def tarama_yap(sistem, foto, zaman):
    print(f"\n=== {zaman:%d.%m.%Y %H:%M}  |  {os.path.basename(foto)} ===")
    sistem.tara(foto, zaman)
    print('   Olaylar:')
    olaylari_yazdir(sistem.db, zaman)


# ------------------------------------------------------------------
# 1) Deneme modu: klasördeki fotoğraflar sırayla, sanal saatle
# ------------------------------------------------------------------
def deneme_modu(sistem, klasor, aralik_dk, devam, bekle):
    fotolar = sorted(p for p in glob.glob(os.path.join(klasor, '*'))
                     if p.lower().endswith(UZANTILAR))
    if not fotolar:
        sys.exit(f'{klasor} içinde .jpg / .png fotoğraf bulunamadı.')

    if not devam:
        sistem.db.execute('DELETE FROM envanter')
        sistem.db.execute('DELETE FROM olaylar')
        sistem.db.commit()

    # Sanal saat: bugünün tam saatinden başla, her fotoğrafta 'aralik' kadar ilerle
    zaman = datetime.now().replace(minute=0, second=0, microsecond=0)
    print(f'{len(fotolar)} fotoğraf, her biri {aralik_dk} dakika arayla çekilmiş gibi işlenecek.')

    for i, foto in enumerate(fotolar):
        tarama_yap(sistem, foto, zaman)
        if i < len(fotolar) - 1:
            zaman += timedelta(minutes=aralik_dk)
            time.sleep(bekle)

    envanteri_yazdir(sistem.db, zaman)


# ------------------------------------------------------------------
# 2) Kamera modu: gerçek saatle, belirli aralıklarla
# ------------------------------------------------------------------
def kare_cek(kamera_no):
    """Kamerayı açar, birkaç kare atıp ışığa alıştırır, bir kare döndürür."""
    kamera = cv2.VideoCapture(kamera_no)
    if not kamera.isOpened():
        return None
    for _ in range(ISINMA_KARESI):
        kamera.read()
    ok, kare = kamera.read()
    kamera.release()      # kamerayı iki tarama arasında açık tutmuyoruz
    return kare if ok else None


def kamera_modu(sistem, kamera_no, aralik_dk):
    os.makedirs(KAYIT_KLASORU, exist_ok=True)
    print(f'Kamera {kamera_no} her {aralik_dk} dakikada bir taranacak. Durdurmak için Ctrl + C.')
    try:
        while True:
            zaman = datetime.now().replace(microsecond=0)
            kare = kare_cek(kamera_no)
            if kare is None:
                print(f'\n[{zaman:%H:%M}] Kameradan görüntü alınamadı, bu tarama atlandı.')
            elif kare.mean() < KARANLIK_ESIGI:
                print(f'\n[{zaman:%H:%M}] Görüntü çok karanlık (kapak kapalı olabilir), tarama atlandı.')
            else:
                foto = os.path.join(KAYIT_KLASORU, f'{zaman:%Y%m%d_%H%M%S}.jpg')
                cv2.imwrite(foto, kare)
                tarama_yap(sistem, foto, zaman)
            time.sleep(aralik_dk * 60)
    except KeyboardInterrupt:
        print('\nOtomatik tarama durduruldu.')
        envanteri_yazdir(sistem.db, datetime.now())


# ------------------------------------------------------------------
if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Buzdolabını belirli aralıklarla otomatik tarar.')
    mod = ap.add_mutually_exclusive_group(required=True)
    mod.add_argument('--kamera', type=int, help='kamera numarası (genelde 0)')
    mod.add_argument('--deneme', metavar='KLASOR', help='sırayla işlenecek fotoğraf klasörü')
    ap.add_argument('--aralik', type=float, default=60, help='iki tarama arası dakika (varsayılan 60)')
    ap.add_argument('--kayip', type=int, default=raf_omru.KAYIP_TARAMA,
                    help='kaç taramada görülmeyen ürün çıkarılmış sayılsın (varsayılan 3)')
    ap.add_argument('--db', default=os.path.join(KLASOR, 'buzdolabi.db'))
    ap.add_argument('--devam', action='store_true', help='deneme modunda önceki envanteri silme')
    ap.add_argument('--bekle', type=float, default=1.5, help='deneme modunda fotoğraflar arası saniye')
    a = ap.parse_args()

    raf_omru.KAYIP_TARAMA = a.kayip      # tarama_isle bu değeri her çağrıda okur
    sistem = Sistem(a.db)

    if a.deneme:
        deneme_modu(sistem, a.deneme, a.aralik, a.devam, a.bekle)
    else:
        kamera_modu(sistem, a.kamera, a.aralik)
