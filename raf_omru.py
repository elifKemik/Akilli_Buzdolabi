"""
Akıllı Buzdolabı - 3. Aşama: Raf ömrü ve kalan gün hesabı
===========================================================
Girdi : Her taramada YOLO (+ tazelik CNN) çıktısı
Çıktı : SQLite veritabanında envanter ve her ürün için kalan gün

Tablolar
--------
1) urun_raf_omru : Referans tablo. Her ürünün buzdolabında kaç gün dayandığı.
2) envanter      : Buzdolabındaki her fiziksel ürün (bir satır = bir nesne).

Kalan gün mantığı
-----------------
- Tazelik sınıfları (tomato, banana, cucumber, brinjal):
      kalan = tablo[ürün][durum] - (bugün - durum_baslangic)
  Tazelik durumu değişince (taze -> orta taze) sayaç sıfırlanır.
  Çürük -> kalan = 0.
- Diğer ürünler:
      kalan = tablo[ürün][taze] - (bugün - giris_zamani)

Aynı ürünü taramalar arasında eşleştirme
----------------------------------------
Kamera sabit olduğu için: aynı sınıf + kutular üst üste biniyor (IoU >= ESLESME_IOU)
ise aynı ürün sayılır. Eşleşmeyen yeni tespit = yeni ürün girişi.
KAYIP_TARAMA kadar art arda görülmeyen ürün = buzdolabından çıkarıldı.

Olaylar
-------
Her taramada olan değişiklikler 'olaylar' tablosuna saatiyle yazılır:
  eklendi   : yeni ürün görüldü
  cikarildi : ürün KAYIP_TARAMA kadar taramada görülmedi
  tazelik   : tazelik durumu değişti (ör. taze -> orta)
"""

import sqlite3
from datetime import datetime

DB_YOLU      = 'buzdolabi.db'
ESLESME_IOU  = 0.3   # kutular bu oranda örtüşürse aynı ürün
KAYIP_TARAMA = 3     # bu kadar taramada görülmezse "çıkarıldı"
TAZELIK      = {'tomato', 'banana', 'cucumber', 'brinjal'}

# (ürün, taze_gun, orta_gun)  - buzdolabında, gün cinsinden
# orta_gun sadece tazelik sınıfları için anlamlı; diğerlerinde None.
# DİKKAT: Değerler yaklaşık. Raporda kullanmadan önce USDA FoodKeeper
# uygulaması/kaynaklarıyla doğrulayıp kaynak gösterin.
RAF_OMRU = [
    ('tomato',        5,  2),
    ('banana',        4,  2),
    ('cucumber',      7,  3),
    ('brinjal',       5,  2),
    ('apple',        21, None),
    ('blue berry',    7, None),
    ('bread',         7, None),
    ('butter',       30, None),
    ('cabbage',      14, None),
    ('capsicum',      7, None),
    ('carrot',       21, None),
    ('cheese',       21, None),
    ('chicken',       2, None),
    ('chocolate',    60, None),
    ('corn',          3, None),
    ('egg',          28, None),
    ('flour',       180, None),
    ('fresh cream',   5, None),
    ('lemon',        21, None),
    ('meat',          3, None),
    ('milk',          7, None),
    ('mushroom',      5, None),
    ('potato',       14, None),
    ('shrimp',        2, None),
    ('stawberry',     4, None),
    ('sweet potato', 14, None),
]


# ------------------------------------------------------------------
# Veritabanı kurulumu
# ------------------------------------------------------------------
def veritabani_olustur(yol=DB_YOLU):
    db = sqlite3.connect(yol)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS urun_raf_omru (
        urun      TEXT PRIMARY KEY,
        taze_gun  INTEGER NOT NULL,
        orta_gun  INTEGER            -- tazelik sınıfları dışında NULL
    );

    CREATE TABLE IF NOT EXISTS envanter (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        urun             TEXT NOT NULL REFERENCES urun_raf_omru(urun),
        giris_zamani     TEXT NOT NULL,   -- ilk görüldüğü an
        son_gorulme      TEXT NOT NULL,   -- en son görüldüğü an
        x1 REAL, y1 REAL, x2 REAL, y2 REAL, -- son kutu (eşleştirme için)
        tazelik          TEXT,            -- 'taze' / 'orta' / 'curuk' / NULL
        durum_baslangic  TEXT,            -- mevcut tazelik durumunun başladığı an
        gorulmeme_sayisi INTEGER DEFAULT 0,
        aktif            INTEGER DEFAULT 1 -- 1: buzdolabında, 0: çıkarıldı
    );

    CREATE TABLE IF NOT EXISTS olaylar (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        zaman        TEXT NOT NULL,       -- olayın fark edildiği tarama zamanı
        olay         TEXT NOT NULL,       -- 'eklendi' / 'cikarildi' / 'tazelik'
        envanter_id  INTEGER,             -- envanter tablosundaki ürün
        urun         TEXT NOT NULL,
        aciklama     TEXT
    );
    """)
    db.executemany("INSERT OR REPLACE INTO urun_raf_omru VALUES (?, ?, ?)", RAF_OMRU)
    db.commit()
    return db


# ------------------------------------------------------------------
# Yardımcılar
# ------------------------------------------------------------------
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    kesisim = max(0, x2 - x1) * max(0, y2 - y1)
    alan_a = (a[2] - a[0]) * (a[3] - a[1])
    alan_b = (b[2] - b[0]) * (b[3] - b[1])
    return kesisim / (alan_a + alan_b - kesisim + 1e-9)


def olay_yaz(db, zaman, olay, envanter_id, urun, aciklama=None):
    db.execute("INSERT INTO olaylar (zaman, olay, envanter_id, urun, aciklama) "
               "VALUES (?, ?, ?, ?, ?)", (zaman, olay, envanter_id, urun, aciklama))


def gun_farki(bas, simdi):
    return (simdi - datetime.fromisoformat(bas)).total_seconds() / 86400


def kalan_gun(db, satir, simdi):
    """satir: envanter tablosundan bir kayıt (sqlite3.Row)"""
    taze_gun, orta_gun = db.execute(
        "SELECT taze_gun, orta_gun FROM urun_raf_omru WHERE urun = ?",
        (satir['urun'],)).fetchone()

    if satir['urun'] in TAZELIK and satir['tazelik']:
        if satir['tazelik'] == 'curuk':
            return 0.0
        sure = taze_gun if satir['tazelik'] == 'taze' else orta_gun
        gecen = gun_farki(satir['durum_baslangic'], simdi)
    else:
        sure = taze_gun
        gecen = gun_farki(satir['giris_zamani'], simdi)
    return max(0.0, sure - gecen)


# ------------------------------------------------------------------
# Her taramada çağrılacak ana fonksiyon
# ------------------------------------------------------------------
def tarama_isle(db, tespitler, simdi=None):
    """
    tespitler: [{'sinif': 'tomato', 'kutu': (x1,y1,x2,y2), 'tazelik': 'taze'}, ...]
               tazelik alanı sadece tazelik sınıflarında dolu, diğerlerinde None.
    """
    simdi = simdi or datetime.now()
    zaman = simdi.isoformat(timespec='seconds')
    db.row_factory = sqlite3.Row
    aktifler = db.execute("SELECT * FROM envanter WHERE aktif = 1").fetchall()
    eslesen_idler = set()
    bilinen = {r[0] for r in db.execute("SELECT urun FROM urun_raf_omru")}

    for t in tespitler:
        if t['sinif'] not in bilinen:      # raf ömrü tablosunda olmayan sınıf -> atla
            continue
        # 1) Aynı sınıftaki aktif ürünler arasında en çok örtüşeni bul
        en_iyi, en_iyi_iou = None, ESLESME_IOU
        for a in aktifler:
            if a['urun'] != t['sinif'] or a['id'] in eslesen_idler:
                continue
            o = iou(t['kutu'], (a['x1'], a['y1'], a['x2'], a['y2']))
            if o >= en_iyi_iou:
                en_iyi, en_iyi_iou = a, o

        if en_iyi:
            # 2a) Var olan ürün: konumu ve tazeliği güncelle
            eslesen_idler.add(en_iyi['id'])
            durum_bas = en_iyi['durum_baslangic']
            if t.get('tazelik') and t['tazelik'] != en_iyi['tazelik']:
                durum_bas = zaman          # durum değişti -> sayaç sıfırlanır
                olay_yaz(db, zaman, 'tazelik', en_iyi['id'], t['sinif'],
                         f"{en_iyi['tazelik'] or '-'} -> {t['tazelik']}")
            db.execute("""UPDATE envanter SET son_gorulme=?, x1=?, y1=?, x2=?, y2=?,
                          tazelik=?, durum_baslangic=?, gorulmeme_sayisi=0
                          WHERE id=?""",
                       (zaman, *t['kutu'], t.get('tazelik') or en_iyi['tazelik'],
                        durum_bas, en_iyi['id']))
        else:
            # 2b) Yeni ürün girişi
            imlec = db.execute("""INSERT INTO envanter (urun, giris_zamani, son_gorulme,
                          x1, y1, x2, y2, tazelik, durum_baslangic)
                          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                       (t['sinif'], zaman, zaman, *t['kutu'], t.get('tazelik'),
                        zaman if t.get('tazelik') else None))
            olay_yaz(db, zaman, 'eklendi', imlec.lastrowid, t['sinif'],
                     t.get('tazelik'))

    # 3) Bu taramada görülmeyenler
    for a in aktifler:
        if a['id'] in eslesen_idler:
            continue
        sayi = a['gorulmeme_sayisi'] + 1
        cikti = sayi >= KAYIP_TARAMA
        db.execute("UPDATE envanter SET gorulmeme_sayisi=?, aktif=? WHERE id=?",
                   (sayi, 0 if cikti else 1, a['id']))
        if cikti:
            olay_yaz(db, zaman, 'cikarildi', a['id'], a['urun'],
                     f"en son {a['son_gorulme'][:16].replace('T', ' ')} görüldü")
    db.commit()


def son_olaylar(db, adet=20, zaman=None):
    """En yeni olaylar. zaman verilirse sadece o taramanın olayları."""
    db.row_factory = sqlite3.Row
    if zaman:
        if isinstance(zaman, datetime):
            zaman = zaman.isoformat(timespec='seconds')
        return db.execute("SELECT * FROM olaylar WHERE zaman = ? ORDER BY id",
                          (zaman,)).fetchall()
    return db.execute("SELECT * FROM olaylar ORDER BY id DESC LIMIT ?",
                      (adet,)).fetchall()


# ------------------------------------------------------------------
# Envanteri kalan güne göre listele
# ------------------------------------------------------------------
def envanter_raporu(db, simdi=None):
    simdi = simdi or datetime.now()
    db.row_factory = sqlite3.Row
    liste = []
    for s in db.execute("SELECT * FROM envanter WHERE aktif = 1"):
        k = kalan_gun(db, s, simdi)
        uyari = 'AT / TÜKET' if k == 0 else ('YAKINDA' if k <= 1 else '')
        liste.append((s['id'], s['urun'], s['tazelik'] or '-', s['giris_zamani'][:16], round(k, 1), uyari))
    liste.sort(key=lambda x: x[4])        # en az kalan en üstte
    return liste


# ------------------------------------------------------------------
# YOLO + tazelik çıktısını tespit listesine çevirme (entegrasyon örneği)
# ------------------------------------------------------------------
def yolo_sonucunu_cevir(sonuc, tazelik_tahmini):
    """
    sonuc           : model(goruntu)[0]  (Ultralytics Results)
    tazelik_tahmini : fonksiyon(kirpim) -> 'taze' / 'orta' / 'curuk'
                      (arkadaşınızın CNN'i)
    """
    tespitler = []
    goruntu = sonuc.orig_img
    for kutu in sonuc.boxes:
        ad = sonuc.names[int(kutu.cls)]          # numara değil İSİM kullanılıyor
        x1, y1, x2, y2 = map(float, kutu.xyxy[0])
        tz = None
        if ad in TAZELIK:
            kirpim = goruntu[int(y1):int(y2), int(x1):int(x2)]
            tz = tazelik_tahmini(kirpim)
        tespitler.append({'sinif': ad, 'kutu': (x1, y1, x2, y2), 'tazelik': tz})
    return tespitler


# ------------------------------------------------------------------
# Deneme: model olmadan, elle uydurulmuş 3 günlük tarama
# ------------------------------------------------------------------
if __name__ == '__main__':
    import os
    if os.path.exists('deneme.db'):
        os.remove('deneme.db')
    db = veritabani_olustur('deneme.db')

    g1 = datetime(2026, 12, 1, 9, 0)
    tarama_isle(db, [
        {'sinif': 'tomato', 'kutu': (100, 100, 150, 150), 'tazelik': 'taze'},
        {'sinif': 'milk',   'kutu': (300, 50, 360, 200),  'tazelik': None},
        {'sinif': 'banana', 'kutu': (400, 300, 500, 340), 'tazelik': 'taze'},
    ], g1)

    g3 = datetime(2026, 12, 3, 9, 0)   # 2 gün sonra: domates orta tazeye döndü
    tarama_isle(db, [
        {'sinif': 'tomato', 'kutu': (102, 101, 151, 152), 'tazelik': 'orta'},
        {'sinif': 'milk',   'kutu': (301, 52, 359, 201),  'tazelik': None},
        {'sinif': 'banana', 'kutu': (401, 299, 499, 341), 'tazelik': 'taze'},
        {'sinif': 'egg',    'kutu': (200, 400, 260, 440), 'tazelik': None},   # yeni giriş
    ], g3)

    g4 = datetime(2026, 12, 4, 9, 0)
    print(f"{'id':>3} {'ürün':10} {'tazelik':8} {'giriş':17} {'kalan':>6}  uyarı")
    for r in envanter_raporu(db, g4):
        print(f"{r[0]:>3} {r[1]:10} {r[2]:8} {r[3]:17} {r[4]:>6}  {r[5]}")