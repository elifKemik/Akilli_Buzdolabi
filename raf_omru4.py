"""
Akıllı Buzdolabı - 3. Aşama: Raf ömrü ve kalan gün hesabı
===========================================================
Girdi : Her taramada YOLO (+ tazelik CNN) çıktısı
Çıktı : SQLite veritabanında envanter ve her ürün için kalan gün

Tablolar
--------
1) urun_raf_omru : Referans tablo. Her ürünün buzdolabında kaç gün dayandığı.
2) envanter      : Buzdolabındaki her fiziksel ürün (bir satır = bir nesne).
3) olaylar       : Hareket kaydı: ürün eklendi / çıkarıldı / tazeliği değişti.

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

raf_omru3 farkı: İyileşme = yeni ürün (iki taramada doğrulanarak)
------------------------------------------------------------------
Meyve sebze tazelenmez. Aynı yerde daha taze bir ürün görülüyorsa eskisi
alınmış, yerine yenisi konmuştur. Sıra: taze (0) -> orta / belirsiz (1) -> çürük (2).

- Kötüleşme (taze -> orta, orta -> çürük): hemen uygulanır, aynı ürün.
- İyileşme (orta -> taze, çürük -> orta/taze): ilk görüldüğünde sadece not alınır
  ('iyilesme_bekliyor'). Bir SONRAKİ taramada da daha taze görülürse:
      eski ürün 'cikarildi' (açıklama: son tazeliği | yenilendi),
      yeni ürün 'eklendi'  (giriş zamanı = iyileşmenin ilk görüldüğü tarama).
  Sonraki taramada eski durum görülürse not silinir (model bir kez yanılmış).

raf_omru4 farkı: NULL tarih düzeltmesi
--------------------------------------
raf_omru3'te tazeliği NULL kaydedilmiş bir ürün (ör. ilk taramada kırpım 32 px'ten küçüktü)
çıkarılıp aynı yerde tazeliğiyle geri gelince 'tazelik' doluyor ama 'durum_baslangic' NULL
kalıyordu. kalan_gun() -> gun_farki(None) -> TypeError ve /api/tara 500 hatası.
- 2b (geri gelen ürün): tazelik ilk kez doluyorsa durum_baslangic = bu tarama.
- 2a (eşleşen ürün): tazeliği olup durum_baslangic'i NULL kalmış eski kayıt -> giris_zamani.
- İyileşme doğrulaması: bekleyen_zaman NULL ise bu tarama kullanılır (giris_zamani NOT NULL).
- kalan_gun(): durum_baslangic NULL ise giris_zamani'ndan hesaplar, hiç tarih yoksa geçen süre 0.
- veritabani_olustur(): eski sürümlerden kalan bozuk satırlar açılışta onarılır.
Eşleştirme, geri gelme, iyileşme/kötüleşme ve raf ömrü kuralları raf_omru3 ile aynıdır.
"""

import sqlite3
from datetime import datetime

DB_YOLU      = 'buzdolabi.db'
ESLESME_IOU  = 0.3   # kutular bu oranda örtüşürse aynı ürün
KAYIP_TARAMA = 3     # bu kadar taramada görülmezse "çıkarıldı"
TAZELIK      = {'tomato', 'banana', 'cucumber', 'brinjal'}
# Tazelik seviyesi: büyüdükçe daha bozuk. orta ve belirsiz aynı seviyede.
TAZELIK_SIRA = {'taze': 0, 'orta': 1, 'belirsiz': 1, 'curuk': 2}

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
        aktif            INTEGER DEFAULT 1, -- 1: buzdolabında, 0: çıkarıldı
        bekleyen_tazelik TEXT,            -- doğrulama bekleyen daha taze durum
        bekleyen_zaman   TEXT,            -- o durumun ilk görüldüğü an
        cikis_zamani     TEXT             -- görülmediği için çıkarıldığı tarama
    );

    CREATE TABLE IF NOT EXISTS olaylar (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        zaman       TEXT NOT NULL,
        olay        TEXT NOT NULL,        -- 'eklendi' / 'cikarildi' / 'tazelik' / 'iyilesme_bekliyor'
        urun        TEXT NOT NULL,
        envanter_id INTEGER REFERENCES envanter(id),
        aciklama    TEXT                  -- eklendi: tazelik, tazelik: 'eski -> yeni'
    );
    """)
    # Eski sürümlerle oluşturulmuş buzdolabi.db'de yeni sütunlar yoksa ekle
    sutunlar = {r[1] for r in db.execute("PRAGMA table_info(envanter)")}
    for ad in ('bekleyen_tazelik', 'bekleyen_zaman', 'cikis_zamani'):
        if ad not in sutunlar:
            db.execute(f"ALTER TABLE envanter ADD COLUMN {ad} TEXT")
    # raf_omru3 hatasından kalmış olabilecek satırlar: tazelik var ama durum_baslangic NULL
    db.execute("UPDATE envanter SET durum_baslangic = giris_zamani "
               "WHERE tazelik IS NOT NULL AND durum_baslangic IS NULL")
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


def gun_farki(bas, simdi):
    return (simdi - datetime.fromisoformat(bas)).total_seconds() / 86400


def gecen_gun(simdi, *tarihler):
    """Verilen tarihlerden ilk dolu olandan bu yana geçen gün. Hiçbiri yoksa 0 (hiç süre geçmemiş say)."""
    for t in tarihler:
        if t:
            return gun_farki(t, simdi)
    return 0.0


def kalan_gun(db, satir, simdi):
    """satir: envanter tablosundan bir kayıt (sqlite3.Row)"""
    taze_gun, orta_gun = db.execute(
        "SELECT taze_gun, orta_gun FROM urun_raf_omru WHERE urun = ?",
        (satir['urun'],)).fetchone()

    if satir['urun'] in TAZELIK and satir['tazelik']:
        if satir['tazelik'] == 'curuk':
            return 0.0
        sure = taze_gun if satir['tazelik'] == 'taze' else orta_gun
        if sure is None:                 # orta_gun tanımsızsa taze süresine düş
            sure = taze_gun
        # durum_baslangic NULL ise (eski/bozuk kayıt) giriş zamanından hesapla
        gecen = gecen_gun(simdi, satir['durum_baslangic'], satir['giris_zamani'])
    else:
        sure = taze_gun
        gecen = gecen_gun(simdi, satir['giris_zamani'])
    return max(0.0, sure - gecen)


def olay_yaz(db, zaman, olay, urun, envanter_id, aciklama=None):
    db.execute("INSERT INTO olaylar (zaman, olay, urun, envanter_id, aciklama) VALUES (?, ?, ?, ?, ?)",
               (zaman, olay, urun, envanter_id, aciklama))


def son_olaylar(db, adet=15):
    """En yeni olay en üstte. Her olay: {'zaman', 'olay', 'urun', 'envanter_id', 'aciklama'}"""
    db.row_factory = sqlite3.Row
    return [dict(r) for r in db.execute(
        "SELECT zaman, olay, urun, envanter_id, aciklama FROM olaylar ORDER BY id DESC LIMIT ?", (adet,))]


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
    # Bir önceki taramada görülmediği için çıkarılan ürünler: aynı yerde tekrar görülürse
    # yeni ürün değil, GERİ GELEN ürün sayılır (giriş zamanı ve tazeliği korunur).
    onceki = db.execute("SELECT MAX(son_gorulme) FROM envanter").fetchone()[0]
    geri_adaylar = db.execute("SELECT * FROM envanter WHERE aktif = 0 AND cikis_zamani IS NOT NULL "
                              "AND cikis_zamani >= ?", (onceki or '',)).fetchall()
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
            eski_t, yeni_t = en_iyi['tazelik'], t.get('tazelik')
            sira = lambda d: TAZELIK_SIRA.get(d, 0)

            if yeni_t and eski_t and sira(yeni_t) < sira(eski_t):
                # Daha taze görünüyor: ürün değiştirilmiş olabilir
                if en_iyi['bekleyen_tazelik'] and sira(en_iyi['bekleyen_tazelik']) < sira(eski_t):
                    # İkinci kez görüldü -> doğrulandı: eskisi çıktı, yenisi girdi
                    db.execute("UPDATE envanter SET aktif=0, son_gorulme=? WHERE id=?",
                               (zaman, en_iyi['id']))
                    olay_yaz(db, zaman, 'cikarildi', t['sinif'], en_iyi['id'], f"{eski_t}|yenilendi")
                    baslangic = en_iyi['bekleyen_zaman'] or zaman   # giris_zamani NOT NULL
                    imlec = db.execute("""INSERT INTO envanter (urun, giris_zamani, son_gorulme,
                                  x1, y1, x2, y2, tazelik, durum_baslangic)
                                  VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                               (t['sinif'], baslangic, zaman, *t['kutu'], yeni_t, baslangic))
                    olay_yaz(db, zaman, 'eklendi', t['sinif'], imlec.lastrowid, f"{yeni_t}|yenilendi")
                    eslesen_idler.add(imlec.lastrowid)
                    continue
                # İlk kez görüldü -> sadece not al, ürün ve tazeliği aynı kalır
                db.execute("""UPDATE envanter SET son_gorulme=?, x1=?, y1=?, x2=?, y2=?,
                              gorulmeme_sayisi=0, bekleyen_tazelik=?, bekleyen_zaman=?
                              WHERE id=?""",
                           (zaman, *t['kutu'], yeni_t, zaman, en_iyi['id']))
                olay_yaz(db, zaman, 'iyilesme_bekliyor', t['sinif'], en_iyi['id'],
                         f"{eski_t} -> {yeni_t}")
                continue

            # Aynı durum ya da kötüleşme: aynı ürün, bekleyen not silinir
            durum_bas = en_iyi['durum_baslangic']
            if yeni_t and yeni_t != eski_t:
                durum_bas = zaman          # durum kötüleşti -> sayaç sıfırlanır
                if eski_t:
                    olay_yaz(db, zaman, 'tazelik', t['sinif'], en_iyi['id'],
                             f"{eski_t} -> {yeni_t}")
            elif (yeni_t or eski_t) and not durum_bas:
                durum_bas = en_iyi['giris_zamani']   # tazelik var ama başlangıç NULL kalmış eski kayıt
            db.execute("""UPDATE envanter SET son_gorulme=?, x1=?, y1=?, x2=?, y2=?,
                          tazelik=?, durum_baslangic=?, gorulmeme_sayisi=0,
                          bekleyen_tazelik=NULL, bekleyen_zaman=NULL
                          WHERE id=?""",
                       (zaman, *t['kutu'], yeni_t or eski_t,
                        durum_bas, en_iyi['id']))
        else:
            # 2b) Bir önceki fotoğrafta çıkmış ürün aynı yerde geri mi geldi?
            geri, geri_iou = None, ESLESME_IOU
            for g in geri_adaylar:
                if g['urun'] != t['sinif'] or g['id'] in eslesen_idler:
                    continue
                o = iou(t['kutu'], (g['x1'], g['y1'], g['x2'], g['y2']))
                if o >= geri_iou:
                    geri, geri_iou = g, o
            if geri:
                eslesen_idler.add(geri['id'])
                eski_t, yeni_t = geri['tazelik'], t.get('tazelik')
                durum_bas = geri['durum_baslangic']
                if yeni_t and eski_t and TAZELIK_SIRA.get(yeni_t, 0) > TAZELIK_SIRA.get(eski_t, 0):
                    durum_bas = zaman          # yokken kötüleşmiş
                else:
                    yeni_t = eski_t or yeni_t  # aynı ürün, tazelik geri dönmez
                if yeni_t and not durum_bas:
                    # Tazeliği ilk kez bu taramada ölçüldü (önceden NULL'dı): sayaç şimdi başlar.
                    # raf_omru3'te burası NULL kalıyor, kalan_gun() TypeError veriyordu.
                    durum_bas = zaman
                db.execute("""UPDATE envanter SET aktif=1, cikis_zamani=NULL, gorulmeme_sayisi=0,
                              son_gorulme=?, x1=?, y1=?, x2=?, y2=?, tazelik=?, durum_baslangic=?
                              WHERE id=?""", (zaman, *t['kutu'], yeni_t, durum_bas, geri['id']))
                olay_yaz(db, zaman, 'eklendi', t['sinif'], geri['id'], yeni_t or '')
                continue
            # 2c) Yeni ürün girişi
            imlec = db.execute("""INSERT INTO envanter (urun, giris_zamani, son_gorulme,
                          x1, y1, x2, y2, tazelik, durum_baslangic)
                          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                       (t['sinif'], zaman, zaman, *t['kutu'], t.get('tazelik'),
                        zaman if t.get('tazelik') else None))
            olay_yaz(db, zaman, 'eklendi', t['sinif'], imlec.lastrowid, t.get('tazelik'))

    # 3) Bu taramada görülmeyenler
    for a in aktifler:
        if a['id'] in eslesen_idler:
            continue
        sayi = a['gorulmeme_sayisi'] + 1
        cikti = sayi >= KAYIP_TARAMA
        db.execute("UPDATE envanter SET gorulmeme_sayisi=?, aktif=?, cikis_zamani=? WHERE id=?",
                   (sayi, 0 if cikti else 1, zaman if cikti else None, a['id']))
        if cikti:
            olay_yaz(db, zaman, 'cikarildi', a['urun'], a['id'], a['tazelik'] or '')
    db.commit()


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

    sabit = [{'sinif': 'milk',   'kutu': (301, 52, 359, 201),  'tazelik': None},
             {'sinif': 'banana', 'kutu': (401, 299, 499, 341), 'tazelik': 'taze'},
             {'sinif': 'egg',    'kutu': (200, 400, 260, 440), 'tazelik': None}]
    def domates(tz, saat):
        tarama_isle(db, [{'sinif': 'tomato', 'kutu': (101, 100, 150, 151), 'tazelik': tz}] + sabit,
                    datetime(2026, 12, 3, saat, 0))

    domates('taze', 12)   # model bir kez "taze" dedi -> sadece not alınır, domates orta kalır
    domates('orta', 13)   # tekrar orta -> o "taze" model hatasıymış, not silinir
    domates('taze', 14)   # yine taze görüldü -> not alınır
    domates('taze', 15)   # ikinci kez taze -> doğrulandı: eski domates çıktı, yeni domates girdi

    g4 = datetime(2026, 12, 4, 9, 0)
    print(f"{'id':>3} {'ürün':10} {'tazelik':8} {'giriş':17} {'kalan':>6}  uyarı")
    for r in envanter_raporu(db, g4):
        print(f"{r[0]:>3} {r[1]:10} {r[2]:8} {r[3]:17} {r[4]:>6}  {r[5]}")
    print()
    print('Olaylar (eskiden yeniye):')
    for o in reversed(son_olaylar(db, 30)):
        print(f"  {o['zaman'][5:16]}  {o['olay']:18} {o['urun']:8} {o['aciklama'] or ''}")