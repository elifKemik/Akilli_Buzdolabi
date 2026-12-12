"""
Akıllı Buzdolabı - Web arayüzü
==============================
1. YOLO + 2. tazelik + 3. raf ömrü sistemini tarayıcıda kullanmak için.
2. Saklama koşulları önerileri + buzdolabındaki ürünlerle yemek önerileri sayfası.

Aynı klasörde olması gerekenler:
    best_v7.pt, tazelik_efficientnet_b0.onnx, birlestir_hepsi_v3.py, raf_omru4.py
    (isteğe bağlı) test_paket/test/images/  -> "Örnek fotoğraflar" için

Kurulum : pip install flask
Çalıştır: python arayuz9.py  ->  tarayıcıda http://127.0.0.1:5000

arayuz9 farkları (arayuz8'e göre): düşük güvenli tespitten ürünü geri alma
- Sorun: çürüyüp koyulaşan ürünlerde YOLO'nun güveni düşüyor (ör. çürük muz 0.36).
  0.40 eşiğinin altında kaldığı için ürün o fotoğrafta "çıkarıldı" sayılıyordu.
- YOLO artık bir kez KURTARMA_GUVEN (0.20) eşiğiyle çalışır. Normal tespitler yine
  0.40 ve üstüdür (sonuç arayuz8 ile aynı). 0.20-0.40 arasındaki kutular sadece şu iş için:
  TAKİP modunda, listede kayıtlı bir tazelik ürünü (domates, muz, salatalık, patlıcan)
  bu fotoğrafta görülmediyse ve AYNI SINIFTAN düşük güvenli bir kutu ESKİ YERİYLE
  örtüşüyorsa (IoU >= KURTARMA_IOU), ürün o kutuyla geri alınır ve tazeliği ölçülür.
  Etikette * ile gösterilir (konum hafızasındaki gibi "hafızadan tanındı").
- İlk taramada ve takip modu kapalıyken hiçbir şey değişmez (hatırlanacak ürün yok).
- Bundan sonra konum hafızası (başka sınıf sanılan ürün) arayuz8'deki gibi çalışır.

arayuz8 farkları (arayuz7'ye göre):
- birlestir_hepsi_v3: domates için ayrı tazelik kuralı. Kırpım oranı korunarak modele
  verilir, karar çürük olasılığından çıkar; arada kalan domates "Emin değilim" olur.
  Çürük domatesin "Taze" görünmesi sorunu için (ayrıntı ve ölçümler birlestir_hepsi_v3.py'de,
  test: domates_tazelik_testi.py). Diğer ürünler ve modeller değişmedi.
- tazelik_kirpimdan() ürün adını da alır (konum hafızasında yeniden etiketlenen ürün dahil).

arayuz7 farkları (arayuz6'ya göre):
- raf_omru3 yerine raf_omru4: tazeliği NULL olan ürün geri gelince durum_baslangic NULL
  kalıp kalan_gun() TypeError veriyordu (/api/tara 500). Düzeltildi.
- birlestir_hepsi yerine birlestir_hepsi_v2 (silinmiş raf_omru.py'ye bağımlı değil).
- Veritabanı yolu istenirse BUZDOLABI_DB ortam değişkeniyle değiştirilebilir (test için).
  Verilmezse arayuz6 ile aynı: bu klasördeki buzdolabi.db.
Arayüz, takip, konum hafızası ve eşleştirme davranışı arayuz6 ile aynıdır.

arayuz6 farkları:
- raf_omru3: tazelik iyileşirse (orta -> taze) iki fotoğrafta doğrulanınca eski ürün
  çıkarılır, yerine yeni ürün eklenir. Kötüleşme hemen uygulanır.
- Takip modunda "Bu fotoğrafta girenler" ve "Bu fotoğrafta çıkanlar" sadece SON fotoğrafın
  önceki fotoğrafa göre farkını gösterir. Tazelik değişimleri altta, bütün geçmiş
  açılır-kapanır "Tüm geçmiş" listesinde.
- Fotoğrafta görülmeyen ürün hemen çıkanlara düşer. Bir sonraki fotoğrafta aynı yerde
  tekrar görülürse girenlerde görünür ama aynı ürün sayılır: giriş zamanı ve tazeliği korunur.
- Konum hafızası (arayuz5'ten): çürüyüp YOLO'nun başka sınıf sandığı ürün
  eski yerinden tanınır, etikette * ile gösterilir.
"""

import os, base64, glob, sqlite3
from datetime import datetime, timedelta

import cv2
from flask import Flask, request, jsonify, Response

import raf_omru4 as raf_omru          # iyileşme = yeni ürün (iki taramada doğrulanır) + NULL tarih düzeltmesi
import birlestir_hepsi_v3 as birlestir_hepsi   # raf_omru4'ü kullanıyor + domates tazelik kuralı
from birlestir_hepsi_v3 import Sistem
from raf_omru4 import kalan_gun, TAZELIK, son_olaylar, tarama_isle, iou, ESLESME_IOU

KLASOR   = os.path.dirname(os.path.abspath(__file__))
YUKLEME  = os.path.join(KLASOR, 'yuklenenler')
ORNEKLER = os.path.join(KLASOR, 'test_paket', 'test', 'images')
DB_YOLU  = os.environ.get('BUZDOLABI_DB') or os.path.join(KLASOR, 'buzdolabi.db')
os.makedirs(YUKLEME, exist_ok=True)

TR = {
    'apple': ('Elma', '🍎'), 'banana': ('Muz', '🍌'), 'blue berry': ('Yaban mersini', '🫐'),
    'bread': ('Ekmek', '🍞'), 'brinjal': ('Patlıcan', '🍆'), 'butter': ('Tereyağı', '🧈'),
    'cabbage': ('Lahana', '🥬'), 'capsicum': ('Biber', '🫑'), 'carrot': ('Havuç', '🥕'),
    'cheese': ('Peynir', '🧀'), 'chicken': ('Tavuk', '🍗'), 'chocolate': ('Çikolata', '🍫'),
    'corn': ('Mısır', '🌽'), 'cucumber': ('Salatalık', '🥒'), 'egg': ('Yumurta', '🥚'),
    'flour': ('Un', '🌾'), 'fresh cream': ('Krema', '🍶'), 'lemon': ('Limon', '🍋'),
    'meat': ('Et', '🥩'), 'milk': ('Süt', '🥛'), 'mushroom': ('Mantar', '🍄'),
    'potato': ('Patates', '🥔'), 'shrimp': ('Karides', '🦐'), 'stawberry': ('Çilek', '🍓'),
    'sweet potato': ('Tatlı patates', '🍠'), 'tomato': ('Domates', '🍅'),
}
TAZELIK_TR = {'taze': 'Taze', 'orta': 'Orta taze', 'curuk': 'Çürük görünüyor', 'belirsiz': 'Emin değilim'}

# Takip modu: fotoğraflar aynı dolabın farklı saatleri sayılır, liste silinmez.
# Bir ürün art arda bu kadar fotoğrafta görünmezse "çıkarıldı" sayılır.
TAKIP_KAYIP = 1      # takip modunda: fotoğrafta görülmeyen ürün hemen çıkanlara düşer

# "Belirsiz" kuralı: model "çürük" dediğinde güveni bu değerin altındaysa
# kullanıcıya "Emin değilim, kontrol et" gösterilir (yanlış "at" uyarısını önler).
# Test: buzdolabındaki 83 taze kırpımda yanlış çürük 6 -> 0, gerçek 9 çürükten 8'i yakalandı.
BELIRSIZ_ESIK = 0.65
ASCII = str.maketrans('çğıöşüÇĞİÖŞÜ', 'cgiosuCGIOSU')
RENK_BGR = {'taze': (85, 122, 61), 'orta': (73, 185, 233), 'curuk': (45, 65, 200),
            'belirsiz': (157, 167, 143), None: (50, 58, 30)}

# ---------------------------------------------------------------------------
# Saklama koşulları:  sınıf -> (nerede saklanır, yaklaşık süre, ipucu)
# Süreler genel bilgidir; ürünün tazeliğine ve alındığı yere göre değişir.
# ---------------------------------------------------------------------------
SAKLAMA = {
    'apple':        ('Buzdolabı - sebzelik', '4-6 hafta',
                     'Etilen gazı yayar ve yanındaki ürünleri çabuk olgunlaştırır. Muz, salatalık ve yeşilliklerden ayrı tut.'),
    'banana':       ('Oda sıcaklığı', '3-7 gün',
                     'Olgunlaşana kadar oda sıcaklığında tut. Buzdolabında kabuğu kararır ama içi yenebilir. Sapını streçle sararsan daha geç olgunlaşır.'),
    'blue berry':   ('Buzdolabı - sebzelik', '5-10 gün',
                     'Yıkamadan, hava alan kapaklı bir kapta sakla. Yemeden hemen önce yıka. Uzun süre için dondurulabilir.'),
    'bread':        ('Oda sıcaklığı', '2-3 gün',
                     'Bez veya kağıt torbada, serin ve kuru yerde tut. Daha uzun süre için dilimleyip dondur. Buzdolabı ekmeği çabuk bayatlatır.'),
    'brinjal':      ('Buzdolabı - sebzelik', '5-7 gün',
                     'Soğuğa hassastır, çok soğuk raflarda kararabilir. Sebzelikte, kağıt torbada sakla.'),
    'butter':       ('Buzdolabı - orta raf', '1-2 ay',
                     'Kapalı kutusunda, kokulu yiyeceklerden uzak sakla. Kapak raflarına koyma. Dondurucuda 6 aya kadar dayanır.'),
    'cabbage':      ('Buzdolabı - sebzelik', '1-2 hafta',
                     'Bütün halde, dış yapraklarıyla sakla. Kesildiyse ağzını streçle kapat.'),
    'capsicum':     ('Buzdolabı - sebzelik', '1 hafta',
                     'Yıkamadan, kuru şekilde sakla. Nem küf yapar. Kesilmiş biberi kapalı kapta tut ve 2-3 günde tüket.'),
    'carrot':       ('Buzdolabı - sebzelik', '2-3 hafta',
                     'Yeşil saplarını kes, çünkü nemi çeker. Nemli kağıt havluya sarıp kapalı kapta tutarsan sert kalır.'),
    'cheese':       ('Buzdolabı - orta raf', '1-4 hafta',
                     'Beyaz peyniri kendi salamurasında sakla. Kaşar gibi peynirleri peynir kağıdına veya kapalı kaba koy.'),
    'chicken':      ('Buzdolabı - en alt raf', '1-2 gün (çiğ)',
                     'Kapalı kapta ve en alt rafta sakla ki suyu diğer yiyeceklerin üstüne damlamasın. Hemen pişirmeyeceksen dondur (9 aya kadar).'),
    'chocolate':    ('Oda sıcaklığı', '6-12 ay',
                     'Serin (15-20°C), kuru ve ışıksız yerde tut. Buzdolabında nem çeker ve yüzeyi beyazlaşabilir.'),
    'corn':         ('Buzdolabı - sebzelik', '1-3 gün',
                     'Kabuğuyla sakla, şekeri hızla nişastaya dönüşür, mümkün olduğunca çabuk tüket. Haşlayıp dondurabilirsin.'),
    'cucumber':     ('Buzdolabı - sebzelik', '1 hafta',
                     'Soğuğa hassastır, en soğuk bölgelerden uzak tut. Domates ve muz gibi etilen yayanlardan ayır.'),
    'egg':          ('Buzdolabı - orta raf', '3-4 hafta',
                     'Kapak rafında değil, iç raflarda ve kendi kutusunda sakla. Kapak sıcaklık değişimine açıktır.'),
    'flour':        ('Kiler / dolap', '6-12 ay',
                     'Kapalı kapta, serin ve kuru yerde sakla. Nem ve böcek için kapağı sıkı kapat.'),
    'fresh cream':  ('Buzdolabı - orta raf', 'Açılınca 3-4 gün',
                     'Açıldıktan sonra kapağını sıkıca kapat ve kokulu yiyeceklerden uzak tut. Etiketteki son kullanma tarihine dikkat et.'),
    'lemon':        ('Buzdolabı - sebzelik', '3-4 hafta',
                     'Kapalı poşette sebzelikte sakla. Oda sıcaklığında 1 hafta kadar dayanır.'),
    'meat':         ('Buzdolabı - en alt raf', '1-2 gün (kıyma), 3-5 gün (bütün)',
                     'Kapalı kapta ve en alt rafta sakla. Hemen pişirmeyeceksen porsiyonlayıp dondur. Çözdürdüğünü tekrar dondurma.'),
    'milk':         ('Buzdolabı - iç raf', 'Açılınca 3-4 gün',
                     'Kapak rafında değil, arka ve iç raflarda sakla. Kapağı sıkı kapat.'),
    'mushroom':     ('Buzdolabı - orta raf', '3-5 gün',
                     'Yıkamadan, kağıt torbada sakla. Plastik poşet nem tutup çabuk bozar. Yemeden hemen önce temizle.'),
    'potato':       ('Kiler / serin, karanlık yer', '2-5 hafta',
                     'Buzdolabına koyma, nişasta şekere dönüşür ve tadı bozulur. Işıktan uzak tut ki yeşillenmesin. Soğanla yan yana saklama.'),
    'shrimp':       ('Buzdolabı - en alt raf', '1 gün (taze)',
                     'Çok çabuk bozulur. Buz üzerinde veya en soğuk rafta sakla, hemen pişirmeyeceksen dondur.'),
    'stawberry':    ('Buzdolabı - sebzelik', '2-3 gün',
                     'Yıkamadan, kapaklı bir kapta ve üst üste yığmadan sakla. Ezik olanları ayır, diğerlerine küf bulaştırır.'),
    'sweet potato': ('Kiler / serin, karanlık yer', '2-3 hafta',
                     'Buzdolabına koyma. Serin, kuru ve havadar bir yerde sakla.'),
    'tomato':       ('Oda sıcaklığı, olgunlaşınca buzdolabı', '3-7 gün',
                     'Olgunlaşana kadar dışarıda tut, tadı ve kıvamı korunur. Tam olgunlaşınca buzdolabına alıp birkaç gün içinde tüket.'),
}

GENEL_IPUCLARI = [
    'Buzdolabı sıcaklığı 4°C veya altında olmalı. Dondurucu -18°C olmalı.',
    'Çiğ et, tavuk ve deniz ürünleri her zaman en alt rafta, kapalı kapta durmalı.',
    'Süt, yumurta ve peynir gibi ürünleri kapak raflarında değil iç raflarda sakla.',
    'Buzdolabını fazla doldurma, hava dolaşımı serinliği eşit dağıtır.',
    'Pişmiş yemekleri 2 saat içinde buzdolabına kaldır ve 3-4 günde tüket.',
]

# ---------------------------------------------------------------------------
# Yemek önerileri. 'gerekli' malzemeler dolapta varsa tarif önerilir.
# Tuz, yağ, baharat gibi temel kiler ürünlerinin evde olduğu varsayılır.
# ---------------------------------------------------------------------------
YEMEKLER = [
    {'ad': 'Menemen', 'emoji': '🍳', 'sure': 15,
     'gerekli': ['tomato', 'egg'], 'istege': ['capsicum', 'cheese'],
     'adimlar': ['Biberi ve domatesi küçük doğrayıp yağda yumuşayana kadar pişir.',
                 'Domatesler suyunu salıp çekince yumurtaları kır.',
                 'Hafifçe karıştırarak yumurtalar kıvam alana kadar pişir.',
                 'Tuz ve baharat ekleyip sıcak servis et.']},
    {'ad': 'Mantarlı omlet', 'emoji': '🍄', 'sure': 15,
     'gerekli': ['egg', 'mushroom'], 'istege': ['cheese', 'butter', 'capsicum'],
     'adimlar': ['Mantarları dilimleyip tereyağı veya yağda suyunu çekene kadar kavur.',
                 'Çırpılmış yumurtayı üzerine dök.',
                 'Peynir eklersen yumurta tam pişmeden ortasına serp.',
                 'Ortadan katlayıp sıcak servis et.']},
    {'ad': 'Çoban salata', 'emoji': '🥗', 'sure': 10,
     'gerekli': ['tomato', 'cucumber'], 'istege': ['capsicum', 'lemon'],
     'adimlar': ['Domates, salatalık ve biberi küçük küpler halinde doğra.',
                 'Tuz, zeytinyağı ve limon suyuyla karıştır.',
                 'Servisten hemen önce karıştır ki suyunu salmasın.']},
    {'ad': 'Fırında tavuk ve patates', 'emoji': '🍗', 'sure': 60,
     'gerekli': ['chicken', 'potato'], 'istege': ['carrot', 'capsicum', 'tomato'],
     'adimlar': ['Tavuğu baharat, yağ ve tuzla harmanla.',
                 'Patates ve diğer sebzeleri iri doğrayıp tepsiye diz, tavukları üstüne yerleştir.',
                 '200°C fırında yaklaşık 45-50 dakika, tavuk iyice pişene kadar pişir.',
                 'Tavuğun iç kısmının pembe kalmadığından emin ol.']},
    {'ad': 'Patlıcanlı kıymalı yemek', 'emoji': '🍆', 'sure': 45,
     'gerekli': ['brinjal', 'meat'], 'istege': ['tomato', 'capsicum'],
     'adimlar': ['Patlıcanları alacalı soyup tuzlu suda bekletip acısını al.',
                 'Kıymayı soğan, domates ve biberle kavur.',
                 'Patlıcanları kızartıp veya fırınlayıp kıymalı harçla doldur veya üstüne ser.',
                 'Az suyla kısık ateşte veya fırında yumuşayana kadar pişir.']},
    {'ad': 'Sebzeli tavuk sote', 'emoji': '🥘', 'sure': 25,
     'gerekli': ['chicken', 'capsicum'], 'istege': ['mushroom', 'carrot', 'tomato'],
     'adimlar': ['Tavuğu küçük küpler halinde doğrayıp yüksek ateşte mühürle.',
                 'Biber, mantar ve havucu ekleyip birkaç dakika çevir.',
                 'Tuz, baharat ve istersen domates ekleyip kapağı kapalı 10 dakika pişir.']},
    {'ad': 'Muzlu süt', 'emoji': '🥤', 'sure': 5,
     'gerekli': ['banana', 'milk'], 'istege': ['stawberry', 'blue berry', 'chocolate'],
     'adimlar': ['Muzu dilimleyip süt ve varsa çilek veya yaban mersiniyle blendıra koy.',
                 'Pürüzsüz olana kadar çek.',
                 'Soğuk servis et.']},
    {'ad': 'Meyve salatası', 'emoji': '🍓', 'sure': 10,
     'gerekli': ['apple', 'banana'], 'istege': ['stawberry', 'blue berry', 'lemon'],
     'adimlar': ['Meyveleri küçük parçalar halinde doğra.',
                 'Elma ve muzun kararmaması için üzerine biraz limon suyu sık.',
                 'Karıştırıp soğuk servis et.']},
    {'ad': 'Peynirli tost', 'emoji': '🥪', 'sure': 10,
     'gerekli': ['bread', 'cheese'], 'istege': ['tomato', 'butter'],
     'adimlar': ['Ekmek dilimlerinin arasına peynir ve varsa domates dilimleri koy.',
                 'Dışlarına çok az tereyağı sür.',
                 'Tost makinesinde veya tavada iki tarafı da altın rengi olana kadar kızart.']},
    {'ad': 'Tereyağlı mısır', 'emoji': '🌽', 'sure': 20,
     'gerekli': ['corn', 'butter'], 'istege': ['lemon'],
     'adimlar': ['Mısırı kaynar suda 15 dakika haşla.',
                 'Süzüp üzerine tereyağı sür, tuz serp.',
                 'İstersen limon sıkıp servis et.']},
    {'ad': 'Havuçlu lahana salatası', 'emoji': '🥬', 'sure': 10,
     'gerekli': ['cabbage', 'carrot'], 'istege': ['lemon'],
     'adimlar': ['Lahanayı ince ince doğra, havucu rendele.',
                 'Tuzla hafifçe ovup yumuşat.',
                 'Zeytinyağı ve limon suyuyla karıştır.']},
    {'ad': 'Patates püresi', 'emoji': '🥔', 'sure': 30,
     'gerekli': ['potato', 'milk'], 'istege': ['butter', 'cheese'],
     'adimlar': ['Patatesleri soyup haşla ve ezerek pürüzsüz hale getir.',
                 'Ilık süt ve tereyağını azar azar ekleyip karıştır.',
                 'Tuz ekle, istersen üstüne peynir rendele.']},
    {'ad': 'Fırında tatlı patates', 'emoji': '🍠', 'sure': 45,
     'gerekli': ['sweet potato'], 'istege': ['butter', 'cheese'],
     'adimlar': ['Tatlı patatesleri yıka ve çatalla delikler aç.',
                 '200°C fırında yaklaşık 40 dakika, yumuşayana kadar pişir.',
                 'Ortadan açıp tereyağı ekleyerek servis et.']},
    {'ad': 'Limonlu karides sote', 'emoji': '🦐', 'sure': 15,
     'gerekli': ['shrimp'], 'istege': ['butter', 'lemon', 'capsicum'],
     'adimlar': ['Karidesleri temizleyip kurula.',
                 'Tereyağında 2-3 dakika, pembeleşene kadar kavur. Fazla pişirme.',
                 'Limon suyu ve baharat ekleyip hemen servis et.']},
    {'ad': 'Krep', 'emoji': '🥞', 'sure': 25,
     'gerekli': ['flour', 'egg', 'milk'], 'istege': ['chocolate', 'banana', 'butter'],
     'adimlar': ['Un, yumurta ve sütü topaksız bir hamur olana kadar çırp.',
                 'Yağlanmış tavada ince ince döküp iki yüzünü pişir.',
                 'İçine çikolata veya muz koyup katlayarak servis et.']},
    {'ad': 'Kremalı mantar çorbası', 'emoji': '🍲', 'sure': 30,
     'gerekli': ['mushroom', 'fresh cream'], 'istege': ['flour', 'butter', 'milk'],
     'adimlar': ['Mantarları tereyağında kavur, varsa bir kaşık un ekleyip hafifçe kavur.',
                 'Sıcak su veya süt ekleyip 10-15 dakika kaynat.',
                 'Blenderdan geçir, kremayı ekleyip bir taşım kaynatıp servis et.']},
    {'ad': 'Elmalı kek', 'emoji': '🍰', 'sure': 55,
     'gerekli': ['apple', 'flour', 'egg'], 'istege': ['butter', 'milk'],
     'adimlar': ['Yumurta ve şekeri köpürene kadar çırp, yağ ve sütü ekle.',
                 'Unu ve kabartma tozunu ekleyip karıştır, rendelenmiş veya küp elmayı kat.',
                 '175°C fırında yaklaşık 40 dakika pişir.']},
    {'ad': 'Izgara et ve salata', 'emoji': '🥩', 'sure': 25,
     'gerekli': ['meat', 'tomato', 'cucumber'], 'istege': ['capsicum', 'lemon'],
     'adimlar': ['Eti tuz ve baharatla tatlandırıp çok sıcak tavada veya ızgarada her iki yüzünü pişir.',
                 'Pişince 5 dakika dinlendir.',
                 'Domates ve salatalıktan hazırladığın salatayla servis et.']},
    {'ad': 'Peynirli sebzeli yumurta', 'emoji': '🍳', 'sure': 15,
     'gerekli': ['egg', 'cheese'], 'istege': ['capsicum', 'tomato', 'mushroom'],
     'adimlar': ['Sebzeleri doğrayıp tavada yumuşat.',
                 'Yumurtaları üzerine kır, peyniri ekle.',
                 'Kapağı kapalı kısık ateşte pişir.']},
]

app = Flask(__name__)
sistem = Sistem(DB_YOLU, belirsiz_esik=BELIRSIZ_ESIK)
raf_omru.KAYIP_TARAMA = TAKIP_KAYIP
zaman_farki = {'gun': 0, 'saat': 0}   # sunum için "zamanı ileri sar"


def listeyi_sil():
    """Envanteri ve olay kayıtlarını siler."""
    sistem.db.execute("DELETE FROM envanter")
    sistem.db.execute("DELETE FROM olaylar")
    sistem.db.commit()


listeyi_sil()                         # sunucu her açıldığında dolap boş başlasın


def simdi():
    return datetime.now() + timedelta(days=zaman_farki['gun'], hours=zaman_farki['saat'])


OLAY_TR = {'eklendi': 'eklendi', 'cikarildi': 'çıkarıldı', 'tazelik': 'tazeliği değişti',
           'iyilesme_bekliyor': 'kontrol ediliyor', 'tazelik_yok_sayildi': 'tazeliği korundu'}


def hareketler_json(adet=60):
    """Bütün olaylar, en yeni en üstte. Arayüz bunları Girenler / Çıkanlar / Tazelik diye ayırır."""
    liste = []
    for o in son_olaylar(sistem.db, adet):
        ad, emoji = TR.get(o['urun'], (o['urun'], '🥫'))
        aciklama = o['aciklama'] or ''
        tz, _, ek = aciklama.partition('|')          # "orta|yenilendi" -> ("orta", "yenilendi")
        if o['olay'] == 'tazelik':
            onceki, sonraki = (aciklama.split(' -> ') + [''])[:2]
            aciklama = f"{TAZELIK_TR.get(onceki, onceki)} → {TAZELIK_TR.get(sonraki, sonraki)}"
        elif o['olay'] == 'eklendi':
            aciklama = TAZELIK_TR.get(tz, '')
            if ek == 'yenilendi':
                aciklama += ' · eskisinin yerine kondu'
        elif o['olay'] == 'cikarildi':
            aciklama = f"Son durumu: {TAZELIK_TR[tz]}" if tz in TAZELIK_TR else ''
            if ek == 'yenilendi':
                aciklama += ' · yerine yenisi kondu'
        elif o['olay'] == 'iyilesme_bekliyor':
            onceki, sonraki = (aciklama.split(' -> ') + [''])[:2]
            aciklama = (f"{TAZELIK_TR.get(onceki, onceki)} iken {TAZELIK_TR.get(sonraki, sonraki).lower()} "
                        f"görüldü. Yenisi mi kondu? Bir sonraki fotoğrafta doğrulanacak.")
        elif o['olay'] == 'tazelik_yok_sayildi':
            onceki, sonraki = (aciklama.split(' -> ') + [''])[:2]
            aciklama = (f"{TAZELIK_TR.get(onceki, onceki)} olarak kaldı "
                        f"(model {TAZELIK_TR.get(sonraki, sonraki).lower()} dedi)")
        liste.append({'olay': o['olay'], 'son': o['zaman'] == SON_TARAMA['zaman'], 'metin': f"{ad} {OLAY_TR.get(o['olay'], o['olay'])}",
                      'ad': ad, 'emoji': emoji, 'aciklama': aciklama,
                      'saat': datetime.fromisoformat(o['zaman']).strftime('%d.%m %H:%M')})
    return liste


def isaretli_gorsel(foto, tespitler):
    img = cv2.imread(foto)
    for t in tespitler:
        x1, y1, x2, y2 = [int(v) for v in t['kutu']]
        renk = RENK_BGR[t['tazelik']]
        ad = TR.get(t['sinif'], (t['sinif'], ''))[0]
        yazi = ad + (f" - {TAZELIK_TR[t['tazelik']]}" if t['tazelik'] else '')
        if t.get('konumdan') or t.get('hafizadan'):
            yazi += ' *'                        # * = hafızadan tanındı (konum / düşük güven)
        yazi = yazi.translate(ASCII)            # OpenCV Türkçe harf çizemiyor
        cv2.rectangle(img, (x1, y1), (x2, y2), renk, 2)
        (w, h), _ = cv2.getTextSize(yazi, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (x1, max(0, y1 - h - 8)), (x1 + w + 8, y1), renk, -1)
        cv2.putText(img, yazi, (x1 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return 'data:image/jpeg;base64,' + base64.b64encode(buf).decode()


def envanter_json():
    db = sistem.db
    db.row_factory = sqlite3.Row
    an = simdi()
    urunler = []
    for s in db.execute("SELECT e.*, r.taze_gun, r.orta_gun FROM envanter e "
                        "JOIN urun_raf_omru r ON r.urun = e.urun WHERE e.aktif = 1"):
        k = kalan_gun(db, s, an)
        if s['urun'] in TAZELIK and s['tazelik'] in ('orta', 'belirsiz'):
            toplam = s['orta_gun']      # belirsiz: temkinli olarak orta taze süresiyle hesaplanır
        else:
            toplam = s['taze_gun']
        ad, emoji = TR.get(s['urun'], (s['urun'], '🥫'))
        urunler.append({
            'id': s['id'], 'ad': ad, 'emoji': emoji, 'kalan': round(k, 1),
            'oran': max(0, min(1, k / toplam)) if toplam else 0,
            'tazelik': TAZELIK_TR.get(s['tazelik']) if s['tazelik'] else None,
            'tazelik_kod': s['tazelik'],
            'giris': datetime.fromisoformat(s['giris_zamani']).strftime('%d.%m %H:%M'),
            'sinif': s['urun'],
        })
    urunler.sort(key=lambda u: u['kalan'])
    return {'simdi': an.strftime('%d.%m.%Y %H:%M'), 'gun_farki': zaman_farki['gun'],
            'saat_farki': zaman_farki['saat'], 'urunler': urunler, 'hareketler': hareketler_json()}


@app.get('/')
def anasayfa():
    return Response(SAYFA, mimetype='text/html')


@app.get('/api/durum')
def durum():
    listeyi_sil()                     # sayfa her açıldığında/yenilendiğinde dolap boş başlasın
    zaman_farki['gun'] = zaman_farki['saat'] = 0
    ornekler = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ORNEKLER, 'DSC_57*.jpg')))[:6]
    return jsonify({**envanter_json(), 'ornekler': ornekler})


KONUM_IOU = 0.5   # eski ürünle bu kadar örtüşen başka sınıf tespiti "o ürün" sayılır


KURTARMA_GUVEN = 0.20   # takip modunda kayıtlı ürünü geri almak için bakılan en düşük YOLO güveni
KURTARMA_IOU   = 0.50   # düşük güvenli kutu ürünün eski kutusuyla en az bu kadar örtüşmeli


def yolo_tespit(yol):
    """
    YOLO + tazelik (birlestir_hepsi.Sistem.tara ile aynı), ama veritabanına yazmadan.
    YOLO tek sefer KURTARMA_GUVEN ile çalışır:
      tespitler : güven >= YOLO_GUVEN (0.40) olanlar  -> arayuz8 ile aynı liste
      dusukler  : KURTARMA_GUVEN <= güven < YOLO_GUVEN olanlar (tazelik ölçülmez, sadece aday)
    """
    sonuc = sistem.yolo(yol, conf=KURTARMA_GUVEN, verbose=False)[0]
    goruntu = sonuc.orig_img
    tespitler, dusukler = [], []
    for kutu in sonuc.boxes:
        ad = sonuc.names[int(kutu.cls)]
        x1, y1, x2, y2 = map(float, kutu.xyxy[0])
        guven = float(kutu.conf)
        if guven < birlestir_hepsi.YOLO_GUVEN:
            dusukler.append({'sinif': ad, 'kutu': (x1, y1, x2, y2), 'guven': guven})
            continue
        tz = None
        if ad in TAZELIK:
            tz = tazelik_kirpimdan(goruntu, (x1, y1, x2, y2), ad)
        tespitler.append({'sinif': ad, 'kutu': (x1, y1, x2, y2), 'tazelik': tz})
        print(f'   {ad:12s} güven {guven:.2f}' + (f'  -> {tz}' if tz else ''))
    return tespitler, goruntu, dusukler


def dusuk_guvenden_kurtar(tespitler, dusukler, goruntu):
    """
    Takip modu. Listede kayıtlı bir tazelik ürünü bu fotoğrafta kendi adıyla (0.40+) görülmediyse,
    aynı sınıftan ve eski yeriyle örtüşen düşük güvenli bir YOLO kutusu var mı bakılır.
    Varsa ürün o kutuyla tespit listesine eklenir (çürüyüp koyulaşınca YOLO güveni düşüyor).
    """
    sistem.db.row_factory = sqlite3.Row
    aktifler = sistem.db.execute("SELECT * FROM envanter WHERE aktif = 1").fetchall()
    kullanilan = set()
    for a in aktifler:
        if a['urun'] not in TAZELIK:
            continue
        a_kutu = (a['x1'], a['y1'], a['x2'], a['y2'])
        if any(t['sinif'] == a['urun'] and iou(t['kutu'], a_kutu) >= ESLESME_IOU for t in tespitler):
            continue                                    # zaten normal tespit edildi
        aday, en_iyi = None, KURTARMA_IOU
        for i, d in enumerate(dusukler):
            if i in kullanilan or d['sinif'] != a['urun']:
                continue
            o = iou(d['kutu'], a_kutu)
            if o >= en_iyi:
                aday, en_iyi = i, o
        if aday is None:
            continue
        kullanilan.add(aday)
        d = dusukler[aday]
        tz = tazelik_kirpimdan(goruntu, d['kutu'], d['sinif'])
        print(f"[kurtarma] {d['sinif']} güven {d['guven']:.2f} < {birlestir_hepsi.YOLO_GUVEN} "
              f"ama eski yeriyle örtüşüyor (IoU {en_iyi:.2f}) -> geri alındı" + (f'  -> {tz}' if tz else ''))
        tespitler.append({'sinif': d['sinif'], 'kutu': d['kutu'], 'tazelik': tz,
                          'hafizadan': True, 'yolo_guven': d['guven']})


def tazelik_kirpimdan(goruntu, kutu, urun=None):
    H, W = goruntu.shape[:2]
    x1, y1, x2, y2 = kutu
    kirpim = goruntu[max(0, int(y1)):min(H, int(y2)), max(0, int(x1)):min(W, int(x2))]
    if min(kirpim.shape[:2]) < birlestir_hepsi.MIN_KIRPIM:
        return None
    karar, guven = sistem.tazelik_tahmin(kirpim, urun)    # domates için ayrı kural (v3)
    return karar


def konum_hafizasi(tespitler, goruntu):
    """
    Takip modunda kamera sabit. Dolaptaki bir tazelik ürünü (ör. muz) bu fotoğrafta kendi adıyla
    görülmediyse ama TAM AYNI YERDE başka bir sınıf (ör. patates) bulunduysa, bu büyük ihtimalle
    çürüyüp rengi değiştiği için YOLO'nun yanlış tanıdığı aynı üründür.
    O tespit eski ürünün adıyla yeniden etiketlenir ve tazeliği yeniden ölçülür.
    """
    sistem.db.row_factory = sqlite3.Row
    aktifler = sistem.db.execute("SELECT * FROM envanter WHERE aktif = 1").fetchall()
    for a in aktifler:
        if a['urun'] not in TAZELIK:
            continue
        a_kutu = (a['x1'], a['y1'], a['x2'], a['y2'])
        # Kendi adıyla görüldüyse sorun yok
        if any(t['sinif'] == a['urun'] and iou(t['kutu'], a_kutu) >= ESLESME_IOU for t in tespitler):
            continue
        # Aynı yerdeki başka sınıf tespiti var mı?
        aday, en_iyi = None, KONUM_IOU
        for t in tespitler:
            if t['sinif'] in TAZELIK or t.get('konumdan'):
                continue
            o = iou(t['kutu'], a_kutu)
            # O tespit zaten dolapta kendi adıyla kayıtlı bir ürünse (gerçek patates) dokunma
            kendi_kaydi = any(b['urun'] == t['sinif'] and
                              iou(t['kutu'], (b['x1'], b['y1'], b['x2'], b['y2'])) >= ESLESME_IOU
                              for b in aktifler)
            if o >= en_iyi and not kendi_kaydi:
                aday, en_iyi = t, o
        if aday:
            print(f"[konum] {aday['sinif']} -> {a['urun']} (aynı yer, IoU {en_iyi:.2f})")
            aday['sinif'] = a['urun']
            aday['konumdan'] = True
            # Yeni kutu yanındaki ürünleri de kapsayabilir (ör. "tatlı patates" kutusu domates + limonlar).
            # Kamera sabit olduğu için ürünün ESKİ kutusunu kullan: kırpım sadece o ürünü içersin.
            aday['kutu'] = tuple(float(v) for v in a_kutu)
            aday['tazelik'] = tazelik_kirpimdan(goruntu, aday['kutu'], a['urun'])


SON_TARAMA = {'zaman': None}   # son fotoğrafın zamanı: Girenler / Çıkanlar sadece bu fotoğraftakileri gösterir


def konumlu_tara(yol, zaman, takip):
    SON_TARAMA['zaman'] = zaman.isoformat(timespec='seconds')   # raf_omru olaylara bu biçimde yazıyor
    tespitler, goruntu, dusukler = yolo_tespit(yol)
    if takip:
        dusuk_guvenden_kurtar(tespitler, dusukler, goruntu)   # önce: aynı sınıf, düşük güven
        konum_hafizasi(tespitler, goruntu)                    # sonra: başka sınıf sanılan ürün
    tarama_isle(sistem.db, tespitler, zaman)
    return tespitler


@app.post('/api/tara')
def tara():
    if 'foto' in request.files and request.files['foto'].filename:
        f = request.files['foto']
        ad = datetime.now().strftime('%Y%m%d_%H%M%S_') + os.path.basename(f.filename)
        yol = os.path.join(YUKLEME, ad)
        f.save(yol)
    elif request.form.get('ornek'):
        yol = os.path.join(ORNEKLER, os.path.basename(request.form['ornek']))
        if not os.path.exists(yol):
            return jsonify({'hata': 'Örnek fotoğraf bulunamadı.'}), 404
    else:
        return jsonify({'hata': 'Fotoğraf seçilmedi.'}), 400
    if cv2.imread(yol) is None:
        return jsonify({'hata': 'Bu dosya okunamadı. JPG veya PNG bir fotoğraf seçin.'}), 400

    takip = request.form.get('takip') == '1'
    if takip:
        # Takip modu: liste silinmez, her yeni fotoğraf bir saat sonra çekilmiş sayılır
        dolu = sistem.db.execute("SELECT COUNT(*) FROM envanter").fetchone()[0]
        if dolu:
            zaman_farki['saat'] += 1
        print('[tara] Takip modu, liste korunuyor:', os.path.basename(yol))
    else:
        # Yeni fotoğraf = yeni dolap: önceki taramalardan kalan ürünleri otomatik sil
        listeyi_sil()
        zaman_farki['saat'] = 0
        print('[tara] Önceki liste temizlendi, yeni fotoğraf taranıyor:', os.path.basename(yol))

    tespitler = konumlu_tara(yol, simdi(), takip)
    ozet =[{'ad': TR.get(t['sinif'], (t['sinif'], ''))[0], 'emoji': TR.get(t['sinif'], ('', '🥫'))[1],
             'tazelik': TAZELIK_TR.get(t['tazelik']) if t['tazelik'] else None,
             'tazelik_kod': t['tazelik']} for t in tespitler]
    return jsonify({'gorsel': isaretli_gorsel(yol, tespitler), 'tespitler': ozet, **envanter_json()})


@app.post('/api/zaman')
def zaman():
    istek = request.get_json(force=True)
    if istek.get('sifirla'):
        zaman_farki['gun'] = zaman_farki['saat'] = 0
    else:
        zaman_farki['gun'] += int(istek.get('gun', 0))
    return jsonify(envanter_json())


@app.post('/api/bosalt')
def bosalt():
    listeyi_sil()
    SON_TARAMA['zaman'] = None
    zaman_farki['gun'] = zaman_farki['saat'] = 0
    return jsonify(envanter_json())


@app.get('/api/oneriler')
def oneriler():
    """Saklama koşulları rehberi + dolaptaki ürünlerle yapılabilecek yemekler."""
    veri = envanter_json()

    mevcut = {}          # sınıf -> en az kalan gün (dolapta olan her ürün)
    kullanilabilir = {}  # sınıf -> en az kalan gün (yemekte kullanılabilecekler)
    atilacak = []        # çürük görünen veya süresi dolanlar
    for u in veri['urunler']:
        s = u['sinif']
        mevcut[s] = min(mevcut.get(s, 1e9), u['kalan'])
        if u['tazelik_kod'] == 'curuk' or u['kalan'] <= 0:
            if u['ad'] not in atilacak:
                atilacak.append(u['ad'])
            continue
        kullanilabilir[s] = min(kullanilabilir.get(s, 1e9), u['kalan'])

    # --- saklama rehberi ---
    rehber = []
    for sinif, (yer, sure, ipucu) in SAKLAMA.items():
        ad, emoji = TR.get(sinif, (sinif, '🥫'))
        icerde = sinif in mevcut
        rehber.append({
            'sinif': sinif, 'ad': ad, 'emoji': emoji, 'yer': yer, 'sure': sure, 'ipucu': ipucu,
            'icerde': icerde,
            'kalan': round(mevcut[sinif], 1) if icerde else None,
            'atilmali': icerde and sinif not in kullanilabilir,
        })
    rehber.sort(key=lambda r: (not r['icerde'], r['kalan'] if r['kalan'] is not None else 0, r['ad']))

    # --- yemek önerileri ---
    yemekler = []
    for y in YEMEKLER:
        eksik = [m for m in y['gerekli'] if m not in kullanilabilir]
        if len(eksik) > 1 or len(eksik) >= len(y['gerekli']):
            continue
        kullanilan = [m for m in y['gerekli'] + y['istege'] if m in kullanilabilir]
        acil = [TR[m][0] for m in kullanilan if kullanilabilir[m] <= 3]
        en_az = min((kullanilabilir[m] for m in kullanilan), default=99)
        yemekler.append({
            'ad': y['ad'], 'emoji': y['emoji'], 'sure': y['sure'],
            'hazir': not eksik,
            'eksik': [TR[m][0] for m in eksik],
            'var': [TR[m][0] for m in y['gerekli'] if m in kullanilabilir],
            'istege_var': [TR[m][0] for m in y['istege'] if m in kullanilabilir],
            'istege_yok': [TR[m][0] for m in y['istege'] if m not in kullanilabilir],
            'adimlar': y['adimlar'],
            'acil': acil,
            '_sira': (len(eksik), -len(acil), en_az, -len(kullanilan)),
        })
    yemekler.sort(key=lambda y: y['_sira'])
    for y in yemekler:
        del y['_sira']

    return jsonify({'rehber': rehber, 'yemekler': yemekler, 'genel': GENEL_IPUCLARI,
                    'atilacak': atilacak, 'urun_sayisi': len(veri['urunler'])})


SAYFA = r"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Buzdolabım</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect x='14' y='4' width='36' height='56' rx='7' fill='%23DCEBE4' stroke='%231E3A32' stroke-width='4'/%3E%3Cline x1='14' y1='24' x2='50' y2='24' stroke='%231E3A32' stroke-width='4'/%3E%3Cline x1='21' y1='11' x2='21' y2='18' stroke='%231E3A32' stroke-width='4' stroke-linecap='round'/%3E%3Cline x1='21' y1='31' x2='21' y2='42' stroke='%231E3A32' stroke-width='4' stroke-linecap='round'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Young+Serif&family=Instrument+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root{
    --emaye:#DCEBE4;      /* nane yeşili emaye - sayfa */
    --kapi:#F8FBF9;       /* buzdolabı kapağı - paneller */
    --cam:#BFD6CC;        /* cam raf */
    --krom:#8FA79D;       /* krom kenarlar */
    --murekkep:#1E3A32;   /* yazı */
    --soluk:#5B7369;
    --domates:#C2412C;    /* hemen tüket */
    --tereyag:#E2AE3A;    /* bu hafta */
    --feslegen:#3D7A55;   /* rahat */
    --baslik:'Young Serif', Georgia, serif;
    --govde:'Instrument Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
  }
  *{box-sizing:border-box}
  [hidden]{display:none !important}
  body{margin:0;background:var(--emaye);color:var(--murekkep);font-family:var(--govde);font-size:16px;line-height:1.5}
  button,input{font:inherit;color:inherit}
  :focus-visible{outline:3px solid var(--murekkep);outline-offset:2px}

  header{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:16px;
         padding:28px clamp(16px,4vw,48px) 20px}
  h1{font-family:var(--baslik);font-weight:400;font-size:clamp(2.2rem,5vw,3.4rem);line-height:1;margin:0;letter-spacing:-.01em}
  .saat{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
  .tarih{font-size:.95rem;color:var(--soluk);margin-right:4px}
  .tarih b{color:var(--murekkep);font-weight:600}

  .dugme{border:1.5px solid var(--murekkep);background:transparent;border-radius:999px;padding:8px 16px;cursor:pointer;font-weight:500}
  .dugme:hover{background:var(--murekkep);color:var(--kapi)}
  .dugme.dolu{background:var(--murekkep);color:var(--kapi)}
  .dugme.dolu:hover{background:#2E5649}
  .dugme:disabled{opacity:.45;cursor:not-allowed}
  .sessiz{border-color:transparent;color:var(--soluk);text-decoration:underline;padding:8px 6px}
  .sessiz:hover{background:transparent;color:var(--domates)}

  /* Sayfa sekmeleri */
  .sekmeler{display:flex;gap:8px;flex-wrap:wrap;padding:0 clamp(16px,4vw,48px) 20px}
  .sekme{border:1.5px solid var(--murekkep);background:transparent;border-radius:999px;padding:8px 18px;cursor:pointer;font-weight:500}
  .sekme:hover{background:#EEF5F1}
  .sekme.aktif{background:var(--murekkep);color:var(--kapi)}
  .sekme:disabled{opacity:.45;cursor:not-allowed}

  main{display:grid;grid-template-columns:minmax(300px,5fr) 7fr;gap:24px;padding:0 clamp(16px,4vw,48px) 48px}
  @media (max-width:900px){main{grid-template-columns:1fr}}

  .kapak{background:var(--kapi);border-radius:28px;padding:24px;border:1px solid #fff;
         box-shadow:inset 0 0 0 1px var(--cam)}
  h2{font-family:var(--baslik);font-weight:400;font-size:1.5rem;margin:0 0 4px}
  .alt{color:var(--soluk);margin:0 0 16px;font-size:.95rem}

  /* Fotoğraf alanı */
  .birak{display:block;border:2px dashed var(--krom);border-radius:16px;padding:28px 16px;text-align:center;cursor:pointer;background:#fff}
  .birak.uzerinde{border-color:var(--murekkep);background:#EEF5F1}
  .birak p{margin:0 0 12px;color:var(--soluk)}
  .birak input{display:none}
  .ornekler{margin-top:16px}
  .ornekler p{margin:0 0 8px;font-size:.9rem;color:var(--soluk)}
  .kucukler{display:flex;gap:8px;flex-wrap:wrap}
  .kucukler button{padding:0;border:2px solid transparent;border-radius:10px;overflow:hidden;width:64px;height:64px;cursor:pointer;background:#fff}
  .kucukler button:hover{border-color:var(--murekkep)}
  .kucukler img{width:100%;height:100%;object-fit:cover;display:block}

  .sonuc{margin-top:20px}
  .sonuc img{width:100%;border-radius:16px;display:block;border:1px solid var(--cam)}
  .bulunan{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0 0;padding:0;list-style:none}
  .bulunan li{background:#fff;border:1px solid var(--cam);border-radius:8px;padding:3px 10px;font-size:.9rem}
  .bulunan li.taze{border-color:var(--feslegen)}
  .bulunan li.orta{border-color:var(--tereyag)}
  .bulunan li.curuk{border-color:var(--domates);color:var(--domates)}
  .bulunan li.belirsiz{border-color:var(--krom);border-style:dashed;color:var(--soluk)}
  .urun .etiket.belirsiz{color:#6B5A1E}
  .durum{min-height:1.5em;margin:12px 0 0;font-size:.95rem}
  .durum.hata{color:var(--domates)}

  /* Raflar */
  .ust{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
  .sayac{color:var(--soluk);font-size:.95rem}
  .dolap{position:relative;margin-top:16px;padding:30px 14px 16px;background:#EEF4F1;border:10px solid #fff;
         border-radius:26px;box-shadow:0 0 0 1px var(--cam), inset 0 10px 24px rgba(30,58,50,.08)}
  .lamba{position:absolute;top:9px;left:50%;transform:translateX(-50%);width:72px;height:7px;border-radius:4px;
         background:#FFF7DE;box-shadow:0 0 14px 4px rgba(255,241,196,.9)}
  .raf{margin-top:18px;border:2px solid;border-radius:12px;padding:12px 12px 14px;
       box-shadow:0 7px 0 -1px rgba(191,214,204,.95)}
  .raf:first-of-type{margin-top:0}
  .raf.hemen{border-color:#D9A79E;background:#FBF2F0}
  .raf.hafta{border-color:#DDC690;background:#FBF7EA}
  .raf.rahat{border-color:#A8C7B2;background:#F0F6F2}
  .raf h3{font-family:var(--govde);font-weight:600;font-size:1rem;margin:0 0 10px;display:flex;align-items:center;gap:8px}
  .raf h3 .nokta{width:10px;height:10px;border-radius:50%}
  .raf h3 .uyari{width:18px;height:18px;flex:none}
  .raf h3 small{font-weight:400;color:var(--soluk)}
  .raf-ici{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}
  .bos-raf{color:var(--soluk);font-size:.9rem;padding:6px 0 0;margin:0}

  .urun{background:#fff;border-radius:12px;padding:10px 12px 12px;border:1px solid var(--cam);display:grid;
        grid-template-columns:auto 1fr;column-gap:10px;align-items:center}
  .urun .emoji{font-size:1.9rem;line-height:1;grid-row:span 2}
  .urun .ad{font-weight:600;line-height:1.2}
  .urun .giris{font-size:.8rem;color:var(--soluk)}
  .urun .kalan{grid-column:1 / -1;margin-top:8px;display:flex;align-items:baseline;gap:4px}
  .urun .kalan b{font-family:var(--baslik);font-weight:400;font-size:1.6rem;line-height:1}
  .urun .cubuk{grid-column:1 / -1;height:5px;border-radius:3px;background:#E6EEEA;margin-top:6px;overflow:hidden}
  .urun .cubuk span{display:block;height:100%;border-radius:3px}
  .urun .etiket{grid-column:1 / -1;margin-top:6px;font-size:.8rem;font-weight:500}
  .hemen .urun{border-color:#E9B3A8}
  .hemen .kalan b, .hemen .etiket{color:var(--domates)}
  .hemen .cubuk span{background:var(--domates)}
  .hafta .cubuk span{background:var(--tereyag)}
  .rahat .cubuk span{background:var(--feslegen)}

  .bos{text-align:center;padding:48px 16px;color:var(--soluk)}
  .bos .buyuk{font-size:3rem;margin-bottom:8px}
  .not{margin:20px 0 0;font-size:.85rem;color:var(--soluk)}

  /* Takip modu ve son hareketler */
  .takip{display:flex;gap:10px;align-items:flex-start;margin-top:16px;padding:12px 14px;background:#fff;
         border:1px solid var(--cam);border-radius:12px;cursor:pointer}
  .takip input{width:18px;height:18px;margin:2px 0 0;accent-color:var(--murekkep);flex:none}
  .takip b{font-weight:600}
  .takip small{display:block;color:var(--soluk);font-size:.85rem}
  .hareketler{margin-top:20px}
  .hareketler h3{font-family:var(--govde);font-weight:600;font-size:1rem;margin:0 0 8px}
  .hareketler ol{list-style:none;margin:0;padding:0;border:1px solid var(--cam);border-radius:12px;background:#fff;overflow:hidden}
  .hareketler li{display:grid;grid-template-columns:auto 1fr auto;gap:10px;align-items:center;padding:8px 12px;border-top:1px solid #E6EEEA}
  .hareketler li:first-child{border-top:0}
  .hareketler .simge{font-size:1.3rem}
  .hareketler .metin small{display:block;color:var(--soluk);font-size:.8rem}
  .hareketler .zaman{font-size:.85rem;color:var(--soluk);white-space:nowrap}
  .hareketler li.eklendi .metin b{color:var(--feslegen)}
  .hareketler li.cikarildi .metin b{color:var(--domates)}
  .hareketler li.tazelik .metin b,.hareketler li.iyilesme_bekliyor .metin b{color:#9A6B0E}
  .hareket-iki{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:16px}
  .hareketler h3 .sayi{font-weight:400;color:var(--soluk);font-size:.85rem;margin-left:4px}
  .hareketler .bos{padding:10px 12px;color:var(--soluk);font-size:.85rem;border:1px dashed var(--cam);border-radius:12px}
  @media (max-width:900px){.hareket-iki{grid-template-columns:1fr}}
  .gecmis{margin-top:16px}
  .gecmis summary{cursor:pointer;font-weight:600;padding:6px 0}
  .gecmis ol{margin-top:8px}

  /* Saklama ve yemek sayfası */
  main.oneri{grid-template-columns:minmax(300px,1fr) minmax(300px,1fr);align-items:start}
  @media (max-width:900px){main.oneri{grid-template-columns:1fr}}
  .uyari-kutu{background:#FBF2F0;border:1px solid #E9B3A8;border-radius:12px;padding:10px 14px;margin:0 0 16px;font-size:.9rem;color:var(--domates)}
  .yemek-liste,.saklama-liste{display:grid;gap:12px}
  .yemek{background:#fff;border:1px solid var(--cam);border-radius:16px;padding:14px 16px}
  .yemek.hazir{border-color:#A8C7B2}
  .yemek-ust{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
  .yemek-ust .emoji{font-size:2rem;line-height:1}
  .yemek-ust .baslik-blok{flex:1;min-width:140px}
  .yemek-ust h3{font-family:var(--baslik);font-weight:400;font-size:1.2rem;margin:0;line-height:1.2}
  .yemek-ust .meta{font-size:.85rem;color:var(--soluk)}
  .rozet{border-radius:999px;padding:3px 12px;font-size:.8rem;font-weight:600;white-space:nowrap}
  .rozet.yesil{background:#E3F0E8;color:var(--feslegen);border:1px solid #A8C7B2}
  .rozet.sari{background:#FBF3DC;color:#8A6410;border:1px solid #DDC690}
  .acil{margin:10px 0 0;font-size:.88rem;color:var(--domates);font-weight:500}
  .malz{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0 0;padding:0;list-style:none}
  .malz li{border-radius:8px;padding:2px 9px;font-size:.85rem;border:1px solid var(--cam);background:#F4F8F6}
  .malz li.var{border-color:#A8C7B2;background:#E9F3ED}
  .malz li.yok{border-color:#DDC690;background:#FBF3DC}
  .malz li.istege{color:var(--soluk);border-style:dashed}
  .yemek details,.saklama details,.rehber-tum{margin-top:10px}
  .yemek summary,.rehber-tum > summary{cursor:pointer;font-weight:600;font-size:.9rem}
  .yemek ol{margin:8px 0 0;padding-left:22px;font-size:.92rem}
  .yemek ol li{margin-bottom:4px}
  .saklama{background:#fff;border:1px solid var(--cam);border-radius:14px;padding:12px 14px}
  .saklama.atilmali{border-color:#E9B3A8;background:#FBF2F0}
  .saklama-ust{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
  .saklama-ust .emoji{font-size:1.7rem;line-height:1}
  .saklama-ust .ad{font-weight:600;flex:1;min-width:100px}
  .yer{font-size:.78rem;font-weight:600;background:#E3EEE9;border:1px solid var(--cam);border-radius:999px;padding:2px 10px}
  .saklama .sure{margin:8px 0 0;font-size:.88rem}
  .saklama .sure b{font-weight:600}
  .saklama .ipucu{margin:4px 0 0;font-size:.88rem;color:var(--soluk)}
  .saklama .dolapta{margin:6px 0 0;font-size:.82rem;font-weight:500;color:var(--feslegen)}
  .saklama.atilmali .dolapta{color:var(--domates)}
  .saklama .dolapta b{font-family:var(--baslik);font-weight:400}
  .genel{margin:0 0 16px;padding:12px 16px 12px 32px;background:#EEF4F1;border-radius:12px;font-size:.9rem}
  .genel li{margin-bottom:4px}
  .genel li:last-child{margin-bottom:0}
  .bolum-baslik{font-family:var(--govde);font-weight:600;font-size:1rem;margin:16px 0 8px}

  @media (prefers-reduced-motion:no-preference){
    .yeni{animation:gir .5s ease-out}
    @keyframes gir{from{transform:translateY(-6px);opacity:0}to{transform:none;opacity:1}}
  }
</style>
</head>
<body>
<header>
  <h1>Buzdolabım</h1>
  <div class="saat" aria-live="polite">
    <span class="tarih">Sistem saati: <b id="tarih">-</b> <span id="fark"></span></span>
    <button class="dugme" id="ileri" title="Sunum için zamanı bir gün ileri alır">1 gün ileri al</button>
    <button class="dugme sessiz" id="bugun" hidden>Bugüne dön</button>
  </div>
</header>

<nav class="sekmeler" aria-label="Sayfalar">
  <button type="button" class="sekme aktif" data-sayfa="buzdolabi" aria-current="page">Buzdolabım</button>
  <button type="button" class="sekme" data-sayfa="oneri" aria-current="false">Saklama ve yemek önerileri</button>
</nav>

<main id="sayfa-buzdolabi">
  <section class="kapak" aria-labelledby="tara-baslik">
    <h2 id="tara-baslik">Buzdolabını tara</h2>
    <p class="alt">Buzdolabının içini çeken bir fotoğraf yükle. Ürünler bulunur ve tazeliği kontrol edilir.</p>

    <label class="birak" id="birak">
      <p>Fotoğrafı buraya sürükle</p>
      <span class="dugme dolu">Fotoğraf seç</span>
      <input type="file" id="dosya" accept="image/*">
    </label>

    <label class="takip">
      <input type="checkbox" id="takip">
      <span><b>Takip modu</b>
        <small>Fotoğraflar aynı dolabın farklı saatlerde çekilmiş halleri sayılır. Liste silinmez, her yeni fotoğraf
          bir saat sonrası gibi işlenir. Önceki fotoğrafa göre girenler ve çıkanlar ayrı listelerde görünür.</small></span>
    </label>


    <div class="ornekler" id="ornekler" hidden>
      <p>Ya da örnek bir buzdolabı fotoğrafı dene:</p>
      <div class="kucukler" id="kucukler"></div>
    </div>

    <p class="durum" id="durum" role="status"></p>
    <div class="sonuc" id="sonuc"></div>
  </section>

  <section class="kapak" aria-labelledby="envanter-baslik">
    <div class="ust">
      <h2 id="envanter-baslik">İçeride neler var</h2>
      <span class="sayac" id="sayac"></span>
    </div>
    <div id="raflar"></div>
    <div class="hareketler" id="hareketler" hidden aria-live="polite"></div>
    <p class="not">Kalan günler, ürünün buzdolabına girdiği andan itibaren yaklaşık saklama sürelerine göre hesaplanır.
      Model bir ürünün durumundan yeterince emin değilse "Emin değilim" yazar, o ürünü gözle kontrol et.
      Domateslerde model sadece çürüklüğü güvenilir ölçebildiği için arada kalan domatesler "Emin değilim" görünür.
      <button class="dugme sessiz" id="bosalt">Listeyi temizle</button></p>
  </section>
</main>

<main class="oneri" id="sayfa-oneri" hidden>
  <section class="kapak" aria-labelledby="yemek-baslik">
    <div class="ust">
      <h2 id="yemek-baslik">Bununla ne pişirsem?</h2>
      <span class="sayac" id="yemek-sayac"></span>
    </div>
    <p class="alt">Buzdolabındaki ürünlerle yapabileceğin yemekler. Tüketilmesi yaklaşan ürünleri kullananlar önce gelir.</p>
    <div id="atilacak-uyari"></div>
    <div class="yemek-liste" id="yemekler" aria-live="polite"></div>
    <p class="not">Tuz, yağ, baharat ve su gibi temel malzemelerin evde olduğu varsayılır. Tarifler kısa özetlerdir, pişirme sürelerini kendi fırının ve ocağına göre ayarla.</p>
  </section>

  <section class="kapak" aria-labelledby="saklama-baslik">
    <h2 id="saklama-baslik">Nasıl saklamalı?</h2>
    <p class="alt">Ürünlerin ömrünü uzatmak için saklama koşulları ve ipuçları.</p>
    <ul class="genel" id="genel-ipuclari"></ul>
    <h3 class="bolum-baslik" id="icerde-baslik" hidden>Şu an dolabında olanlar</h3>
    <div class="saklama-liste" id="saklama-icerde"></div>
    <details class="rehber-tum" id="rehber-tum">
      <summary id="rehber-ozet">Tüm ürünler için rehber</summary>
      <div class="saklama-liste" id="saklama-diger" style="margin-top:12px"></div>
    </details>
    <p class="not">Süreler yaklaşık değerlerdir. Ürünün üzerindeki son kullanma tarihi ve saklama koşulları her zaman önceliklidir. Kokusu, görüntüsü veya dokusu şüpheli yiyecekleri tüketme.</p>
  </section>
</main>

<script>
const $ = s => document.querySelector(s);
const RAFLAR = [
  {sinif:'hemen', baslik:'Hemen tüket', aciklama:'1 gün veya daha az', renk:'var(--domates)', kosul:u => u.kalan <= 1},
  {sinif:'hafta', baslik:'Bu hafta tüketilmeli', aciklama:'2 – 7 gün', renk:'var(--tereyag)', kosul:u => u.kalan > 1 && u.kalan <= 7},
  {sinif:'rahat', baslik:'Uzun süre dayanır', aciklama:'7 günden fazla', renk:'var(--feslegen)', kosul:u => u.kalan > 7},
];
let oncekiIdler = new Set();
const UYARI = '<svg class="uyari" viewBox="0 0 24 24" role="img" aria-label="Uyarı"><path d="M12 3 2 21h20L12 3z" fill="#F3D9D3" stroke="#B5523F" stroke-width="2" stroke-linejoin="round"/><path d="M12 10v5" stroke="#B5523F" stroke-width="2.2" stroke-linecap="round"/><circle cx="12" cy="18" r="1.3" fill="#B5523F"/></svg>';

function gunYazi(k){
  if (k <= 0) return '<b>0</b> gün';
  if (k < 1) return '<b>' + Math.round(k*24) + '</b> saat';
  return '<b>' + Math.floor(k) + '</b> gün';
}
function etiket(u){
  if (u.tazelik_kod === 'curuk') return 'Çürük görünüyor, at';
  if (u.tazelik_kod === 'belirsiz') return 'Emin değilim, gözle kontrol et';
  if (u.kalan <= 0) return 'Süresi doldu';
  return u.tazelik || '';
}

function ciz(veri){
  $('#tarih').textContent = veri.simdi;
  const farklar = [];
  if (veri.gun_farki) farklar.push(veri.gun_farki + ' gün');
  if (veri.saat_farki) farklar.push(veri.saat_farki + ' saat');
  $('#fark').textContent = farklar.length ? '(+' + farklar.join(' ') + ')' : '';
  $('#bugun').hidden = !farklar.length;
  hareketCiz(veri.hareketler || [], veri.urunler || []);
  const u = veri.urunler;
  $('#sayac').textContent = u.length ? u.length + ' ürün' : '';
  if (!u.length){
    $('#raflar').innerHTML = '<div class="bos"><div class="buyuk">🧊</div>Buzdolabı boş görünüyor. İlk taramayı yapınca ürünler burada raf raf listelenir.</div>';
    oncekiIdler = new Set(); return;
  }
  $('#raflar').innerHTML = '<div class="dolap"><span class="lamba" aria-hidden="true"></span>' + RAFLAR.map(r => {
    const grup = u.filter(r.kosul);
    const ici = grup.length ? grup.map(x => `
      <article class="urun ${oncekiIdler.size && !oncekiIdler.has(x.id) ? 'yeni' : ''}">
        <span class="emoji" aria-hidden="true">${x.emoji}</span>
        <span class="ad">${x.ad}</span>
        <span class="giris">Girdi: ${x.giris}</span>
        <span class="kalan">${gunYazi(x.kalan)} kaldı</span>
        <span class="cubuk" aria-hidden="true"><span style="width:${Math.round(x.oran*100)}%"></span></span>
        ${etiket(x) ? `<span class="etiket ${x.tazelik_kod === 'belirsiz' ? 'belirsiz' : ''}">${etiket(x)}</span>` : ''}
      </article>`).join('') : '<p class="bos-raf">Bu rafta ürün yok.</p>';
    return `<div class="raf ${r.sinif}">
      <h3>${r.sinif === 'hemen' ? UYARI : `<span class="nokta" style="background:${r.renk}"></span>`}${r.baslik} <small>${r.aciklama}</small></h3>
      <div class="raf-ici">${ici}</div></div>`;
  }).join('') + '</div>';
  oncekiIdler = new Set(u.map(x => x.id));
}

function hareketCiz(liste, urunler){
  const kutu = $('#hareketler');
  kutu.hidden = !$('#takip').checked || !liste.length;
  if (kutu.hidden) return;
  const simge = {eklendi:'＋', cikarildi:'−', tazelik:'↻', iyilesme_bekliyor:'?', tazelik_yok_sayildi:'＝'};
  const satir = (h, kisa) => `
    <li class="${h.olay}">
      <span class="simge" aria-hidden="true">${h.emoji}</span>
      <span class="metin"><b>${simge[h.olay] || ''}</b> ${kisa ? h.ad : h.metin}${h.aciklama ? `<small>${h.aciklama}</small>` : ''}</span>
      <span class="zaman">${h.saat}</span>
    </li>`;
  const bolum = (baslik, l, bos, kisa) => `<section><h3>${baslik}<span class="sayi">${l.length}</span></h3>` +
    (l.length ? `<ol>${l.map(h => satir(h, kisa)).join('')}</ol>` : `<p class="bos">${bos}</p>`) + '</section>';
  // Üstteki listeler sadece SON fotoğraftaki değişiklikler: önceki fotoğrafa göre ne girdi, ne çıktı
  const son = liste.filter(h => h.son);
  const girenler = son.filter(h => h.olay === 'eklendi');
  const cikanlar = son.filter(h => h.olay === 'cikarildi');
  const tazelik  = son.filter(h => h.olay !== 'eklendi' && h.olay !== 'cikarildi');
  kutu.innerHTML =
    '<div class="hareket-iki">' +
      bolum('Bu fotoğrafta girenler', girenler, 'Önceki fotoğrafa göre yeni ürün yok.', true) +
      bolum('Bu fotoğrafta çıkanlar', cikanlar, 'Önceki fotoğrafa göre eksilen ürün yok.', true) +
    '</div>' +
    (tazelik.length ? bolum('Tazelik değişimleri', tazelik, '', false) : '') +
    `<details class="gecmis"><summary>Tüm geçmiş (${liste.length} hareket)</summary>` +
      `<ol>${liste.map(h => satir(h, false)).join('')}</ol></details>`;
}

async function istek(url, secenek){
  const yanit = await fetch(url, secenek);
  const veri = await yanit.json();
  if (!yanit.ok) throw new Error(veri.hata || 'Sunucu hatası');
  return veri;
}

async function tara(formVeri){
  $('#durum').className = 'durum';
  $('#durum').textContent = 'Taranıyor… Modeller birkaç saniye içinde sonuç verecek.';
  document.querySelectorAll('button').forEach(b => b.disabled = true);
  try {
    formVeri.append('takip', $('#takip').checked ? '1' : '0');
    const v = await istek('/api/tara', {method:'POST', body:formVeri});
    const tz = v.tespitler.filter(t => t.tazelik).length;
    $('#durum').textContent = v.tespitler.length
      ? `${v.tespitler.length} ürün bulundu` + (tz ? `, ${tz} tanesinin tazeliği kontrol edildi.` : '.')
      : 'Bu fotoğrafta tanınan bir ürün bulunamadı.';
    $('#sonuc').innerHTML = `<img src="${v.gorsel}" alt="İşaretlenmiş buzdolabı fotoğrafı">
      <ul class="bulunan">${v.tespitler.map(t =>
        `<li class="${t.tazelik_kod||''}">${t.emoji} ${t.ad}${t.tazelik ? ' (' + t.tazelik.toLowerCase() + ')' : ''}</li>`).join('')}</ul>`;
    ciz(v);
  } catch(e){
    $('#durum').className = 'durum hata';
    $('#durum').textContent = e.message;
  } finally {
    document.querySelectorAll('button').forEach(b => b.disabled = false);
  }
}

$('#dosya').addEventListener('change', e => {
  if (!e.target.files[0]) return;
  const f = new FormData(); f.append('foto', e.target.files[0]); tara(f); e.target.value = '';
});
const birak = $('#birak');
['dragenter','dragover'].forEach(o => birak.addEventListener(o, e => {e.preventDefault(); birak.classList.add('uzerinde');}));
['dragleave','drop'].forEach(o => birak.addEventListener(o, e => {e.preventDefault(); birak.classList.remove('uzerinde');}));
birak.addEventListener('drop', e => {
  const d = e.dataTransfer.files[0]; if (!d) return;
  const f = new FormData(); f.append('foto', d); tara(f);
});

$('#ileri').addEventListener('click', async () => {
  ciz(await istek('/api/zaman', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({gun:1})}));
  if (!$('#sayfa-oneri').hidden) oneriYukle();
});
$('#bugun').addEventListener('click', async () => {
  ciz(await istek('/api/zaman', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({sifirla:true})}));
  if (!$('#sayfa-oneri').hidden) oneriYukle();
});
$('#takip').addEventListener('change', async () => {
  ciz(await istek('/api/bosalt', {method:'POST'}));   // mod değişince temiz başla
  $('#sonuc').innerHTML = ''; $('#durum').textContent = '';
});
$('#bosalt').addEventListener('click', async () => {
  if (!confirm('Buzdolabı listesi tamamen silinsin mi?')) return;
  $('#sonuc').innerHTML = ''; $('#durum').textContent = '';
  ciz(await istek('/api/bosalt', {method:'POST'}));
});

/* ---------- Saklama ve yemek önerileri sayfası ---------- */
function sayfaAc(ad){
  $('#sayfa-buzdolabi').hidden = ad !== 'buzdolabi';
  $('#sayfa-oneri').hidden = ad !== 'oneri';
  document.querySelectorAll('.sekme').forEach(b => {
    const aktif = b.dataset.sayfa === ad;
    b.classList.toggle('aktif', aktif);
    b.setAttribute('aria-current', aktif ? 'page' : 'false');
  });
  if (ad === 'oneri') oneriYukle();
}
document.querySelectorAll('.sekme').forEach(b => b.addEventListener('click', () => sayfaAc(b.dataset.sayfa)));

function yemekHtml(y){
  const malz = [
    ...y.var.map(m => `<li class="var">✓ ${m}</li>`),
    ...y.eksik.map(m => `<li class="yok">✕ ${m} (eksik)</li>`),
    ...y.istege_var.map(m => `<li class="var istege">✓ ${m} (isteğe bağlı)</li>`),
    ...y.istege_yok.map(m => `<li class="istege">${m} (isteğe bağlı)</li>`),
  ].join('');
  return `<article class="yemek ${y.hazir ? 'hazir' : ''}">
    <div class="yemek-ust">
      <span class="emoji" aria-hidden="true">${y.emoji}</span>
      <div class="baslik-blok"><h3>${y.ad}</h3><span class="meta">Yaklaşık ${y.sure} dakika</span></div>
      <span class="rozet ${y.hazir ? 'yesil' : 'sari'}">${y.hazir ? 'Hemen yapılabilir' : '1 malzeme eksik'}</span>
    </div>
    ${y.acil.length ? `<p class="acil">Tüketilmesi yaklaşanları kullanır: ${y.acil.join(', ')}</p>` : ''}
    <ul class="malz">${malz}</ul>
    <details><summary>Yapılışı</summary><ol>${y.adimlar.map(a => `<li>${a}</li>`).join('')}</ol></details>
  </article>`;
}

function saklamaHtml(r){
  const dolapta = r.icerde
    ? `<p class="dolapta">${r.atilmali ? 'Dolabında var ama süresi dolmuş veya çürük görünüyor, tüketme.' : 'Dolabında: ' + gunYazi(r.kalan) + ' kaldı'}</p>`
    : '';
  return `<article class="saklama ${r.atilmali ? 'atilmali' : ''}">
    <div class="saklama-ust">
      <span class="emoji" aria-hidden="true">${r.emoji}</span>
      <span class="ad">${r.ad}</span>
      <span class="yer">${r.yer}</span>
    </div>
    <p class="sure">Dayanma süresi: <b>${r.sure}</b></p>
    <p class="ipucu">${r.ipucu}</p>
    ${dolapta}
  </article>`;
}

function oneriCiz(v){
  $('#atilacak-uyari').innerHTML = v.atilacak.length
    ? `<p class="uyari-kutu">Çürük görünen veya süresi dolan ürünler yemek önerilerine dahil edilmedi: ${v.atilacak.join(', ')}.</p>` : '';

  if (!v.urun_sayisi){
    $('#yemekler').innerHTML = '<div class="bos"><div class="buyuk">🍽️</div>Henüz dolapta ürün yok. Önce Buzdolabım sayfasından bir fotoğraf tarayınca öneriler burada çıkar.</div>';
    $('#yemek-sayac').textContent = '';
  } else if (!v.yemekler.length){
    $('#yemekler').innerHTML = '<div class="bos"><div class="buyuk">🤔</div>Dolaptaki ürünlerle eşleşen bir tarif bulunamadı. Yeni ürünler eklenince tekrar dene.</div>';
    $('#yemek-sayac').textContent = '';
  } else {
    $('#yemekler').innerHTML = v.yemekler.map(yemekHtml).join('');
    const hazir = v.yemekler.filter(y => y.hazir).length;
    $('#yemek-sayac').textContent = hazir + ' hazır, ' + (v.yemekler.length - hazir) + ' bir malzeme eksik';
  }

  $('#genel-ipuclari').innerHTML = v.genel.map(g => `<li>${g}</li>`).join('');
  const icerde = v.rehber.filter(r => r.icerde), diger = v.rehber.filter(r => !r.icerde);
  $('#icerde-baslik').hidden = !icerde.length;
  $('#saklama-icerde').innerHTML = icerde.map(saklamaHtml).join('');
  $('#saklama-diger').innerHTML = diger.map(saklamaHtml).join('');
  $('#rehber-ozet').textContent = icerde.length
    ? 'Diğer ürünler için saklama rehberi (' + diger.length + ')'
    : 'Tüm ürünler için saklama rehberi (' + diger.length + ')';
  $('#rehber-tum').open = !icerde.length;
}

async function oneriYukle(){
  try { oneriCiz(await istek('/api/oneriler')); }
  catch(e){ $('#yemekler').innerHTML = `<p class="durum hata">${e.message}</p>`; }
}

(async () => {
  const v = await istek('/api/durum');
  if (v.ornekler.length){
    $('#ornekler').hidden = false;
    $('#kucukler').innerHTML = v.ornekler.map(o =>
      `<button type="button" data-ornek="${o}" title="${o}"><img src="/ornek/${encodeURIComponent(o)}" alt="Örnek buzdolabı fotoğrafı"></button>`).join('');
    document.querySelectorAll('[data-ornek]').forEach(b => b.addEventListener('click', () => {
      const f = new FormData(); f.append('ornek', b.dataset.ornek); tara(f);
    }));
  }
  ciz(v);
})();
</script>
</body>
</html>"""


@app.get('/ornek/<ad>')
def ornek_gorsel(ad):
    yol = os.path.join(ORNEKLER, os.path.basename(ad))
    if not os.path.exists(yol):
        return Response(status=404)
    with open(yol, 'rb') as f:
        return Response(f.read(), mimetype='image/jpeg')


if __name__ == '__main__':
    import threading, webbrowser
    ADRES = 'http://127.0.0.1:5000'
    print(f'\nArayüz hazır: {ADRES}  (tarayıcı otomatik açılıyor, kapatmak için Ctrl+C)\n')
    threading.Timer(1.5, lambda: webbrowser.open(ADRES)).start()   # sunucu başlayınca tarayıcıyı aç
    app.run(host='127.0.0.1', port=5000, threaded=False)