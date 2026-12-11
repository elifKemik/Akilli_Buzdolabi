"""
buzdolabi.db içindeki tabloları ekrana yazdırır.
Kullanım: python veritabani_goster.py
"""
import sqlite3

db = sqlite3.connect('buzdolabi.db')

def yazdir(baslik, sorgu):
    imlec = db.execute(sorgu)
    sutunlar = [s[0] for s in imlec.description]
    satirlar = imlec.fetchall()
    genislik = [max(len(str(x)) for x in [s] + [r[i] for r in satirlar]) for i, s in enumerate(sutunlar)]
    print(f'\n=== {baslik} ({len(satirlar)} satır) ===')
    print('  '.join(s.ljust(g) for s, g in zip(sutunlar, genislik)))
    print('  '.join('-' * g for g in genislik))
    for r in satirlar:
        print('  '.join(str('' if x is None else x).ljust(g) for x, g in zip(r, genislik)))

yazdir('TABLO 1: urun_raf_omru', 'SELECT * FROM urun_raf_omru ORDER BY urun')
yazdir('TABLO 2: envanter',
       """SELECT id, urun, giris_zamani, son_gorulme, tazelik,
                 durum_baslangic, gorulmeme_sayisi, aktif
          FROM envanter ORDER BY id""")
yazdir('TABLO 3: olaylar', 'SELECT * FROM olaylar ORDER BY id')
