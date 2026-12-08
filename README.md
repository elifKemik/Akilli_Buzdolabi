# Akıllı Buzdolabı Envanter ve Gıda Tazelik Takip Sistemi

Pamukkale Üniversitesi, Disiplinlerarası Mühendislik Projesi.

Buzdolabının içinden çekilen bir fotoğraftaki ürünleri bulan, meyve ve sebzelerin tazeliğini değerlendiren ve her ürünün kaç gün daha dayanacağını hesaplayan sistem.

```
Fotoğraf → 1. Nesne tespiti (YOLO26s)
        → 2. Tazelik sınıflandırma (EfficientNet-B0): taze / orta / çürük
        → 3. Raf ömrü (SQLite): kalan gün hesabı
        → Web arayüzü
```

---

## Kurulum

### 1. Gerekenler

Bilgisayarında bunların kurulu olması gerekiyor:

| Program | Nereden | Kontrol komutu |
|---|---|---|
| **Python 3.10 veya üzeri** | [python.org/downloads](https://www.python.org/downloads/) | `python --version` |
| **Git** | [git-scm.com](https://git-scm.com/) | `git --version` |

Python'u Windows'a kurarken ilk ekrandaki **"Add Python to PATH"** kutusunu işaretle. İşaretlemezsen `python` komutu çalışmaz.

GPU (ekran kartı) gerekmiyor. Sistem işlemciyle çalışıyor.

### 2. Repoyu indir

```
git clone https://github.com/KULLANICI/Akilli_Buzdolabi.git
cd Akilli_Buzdolabi
```

Git kullanmak istemezsen GitHub sayfasındaki yeşil **Code** düğmesinden **Download ZIP** ile indirip klasöre açabilirsin.

### 3. Sanal ortam oluştur

Proje kütüphanelerinin bilgisayardaki diğer Python projelerine karışmaması için:

**Windows (PowerShell):**
```
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**
```
python3 -m venv .venv
source .venv/bin/activate
```

Satırın başında `(.venv)` görünüyorsa sanal ortam açık demektir.

PowerShell "running scripts is disabled" hatası verirse bir kez şunu çalıştır, sonra `activate` komutunu tekrarla:
```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 4. Kütüphaneleri yükle

```
pip install -r requirements.txt
```

Bu komut şu kütüphaneleri yükler:

| Kütüphane | Ne için |
|---|---|
| `ultralytics` | YOLO nesne tespit modeli (PyTorch'u da birlikte kurar) |
| `onnxruntime` | Tazelik modelini çalıştırmak |
| `opencv-python` | Fotoğraf okuma, kırpma, kutu çizme |
| `numpy` | Sayısal işlemler |
| `flask` | Web arayüzü |

İlk kurulum internet hızına göre birkaç dakika sürebilir, çünkü PyTorch büyük bir kütüphane. Bu sadece bir kez yapılır.

### 5. Model dosyaları

İki model repoda hazır geliyor, ayrıca indirmen gerekmiyor:

| Dosya | Boyut | Görevi |
|---|---|---|
| `best_v7.pt` | 20 MB | Nesne tespiti (YOLO) |
| `tazelik_efficientnet_b0.onnx` | 16 MB | Tazelik sınıflandırma |

---

## Çalıştırma

Sanal ortam açıkken, proje klasöründe:

### Web arayüzü

```
python arayuz.py
```

Modeller birkaç saniyede yüklenir ve tarayıcı **http://127.0.0.1:5000** adresinde kendiliğinden açılır. Buzdolabı fotoğrafını sürükleyip bırakman ya da "Fotoğraf seç" ile yüklemen yeterli.

- **1 gün ileri al:** Sunum için sistem saatini ileri alır. Ürünlerin kalan süreye göre raftan rafa kaydığı görülür.
- **Listeyi temizle:** Envanteri sıfırlar.

PowerShell penceresini açık tut, kapatırsan arayüz de kapanır. Durdurmak için `Ctrl + C`.

### Komut satırından

```
python birlestir_hepsi.py foto1.jpg foto2.jpg      # 1 + 2 + 3. aşama
python birlestir_1_2.py foto1.jpg                  # sadece tespit + tazelik
python veritabani_goster.py                        # veritabanındaki tabloları gösterir
python raf_omru.py                                 # modelsiz, örnek senaryo ile 3. aşama
```

`birlestir_1_2.py` sonuçları `sonuc/` klasörüne kaydeder: işaretli fotoğraflar, tazelik kırpımları ve `tespitler.csv`.

### Deneme fotoğrafları

Test veri seti lisans ve boyut nedeniyle repoda yok. Kendi buzdolabı fotoğraflarınla deneyebilirsin. Fotoğraf `.jpg` veya `.png` olmalı (iPhone'un `.heic` formatı çalışmaz).

Test setin varsa proje klasörüne `test_paket/test/images/` yapısıyla koy. Arayüz oradaki buzdolabı fotoğraflarını "Örnek fotoğraflar" olarak gösterir.

---

## Aşamalar

**1. Nesne tespiti.** YOLO26s, buzdolabı görüntüleriyle eğitildi, 26 sınıf. Test setinde (çekim oturumuna göre bölünmüş, sızıntısız) mAP@0,5 = 0,803, precision 0,856, recall 0,755.

**2. Tazelik.** EfficientNet-B0. Domates, muz, salatalık ve patlıcan kırpımlarını taze, orta taze veya çürük olarak sınıflandırır. Kırpımlar orijinal çözünürlükteki fotoğraftan alınır.

**3. Raf ömrü.** Tek bir SQLite veritabanında (`buzdolabi.db`) iki tablo:
- `urun_raf_omru`: her ürünün buzdolabında yaklaşık kaç gün dayandığı
- `envanter`: buzdolabındaki her ürün, giriş zamanı, son görülme zamanı ve tazelik durumu

Kalan gün = saklama süresi − geçen süre. Tazelik durumu değişince sayaç yeniden başlar. Ardışık taramalarda aynı ürün, sınıf ve kutu örtüşmesiyle (IoU ≥ 0,3) eşleştirilir. Art arda 3 taramada görülmeyen ürün çıkarılmış sayılır.

## Dosyalar

| Dosya | Görevi |
|---|---|
| `arayuz.py` | Web arayüzü (Flask) |
| `birlestir_hepsi.py` | 1 + 2 + 3. aşama birlikte, komut satırından |
| `birlestir_1_2.py` | Sadece 1 + 2. aşama, işaretli fotoğraf ve CSV üretir |
| `raf_omru.py` | 3. aşama: veritabanı, eşleştirme ve kalan gün hesabı |
| `veritabani_goster.py` | Veritabanındaki iki tabloyu ekrana yazdırır |
| `best_v7.pt` | YOLO modeli |
| `tazelik_efficientnet_b0.onnx` | Tazelik modeli |
| `requirements.txt` | Yüklenecek kütüphanelerin listesi |

Çalışırken oluşan `buzdolabi.db`, `sonuc/` ve `yuklenenler/` repoya gönderilmez (`.gitignore`). Veritabanını sıfırlamak için `buzdolabi.db` dosyasını silmek yeterli.

## Bilinen sınırlamalar

- Tazelik modeli yakın çekim meyve fotoğraflarıyla eğitildi. Buzdolabı kırpımları küçük ve sarı ışıklı olduğundan taze domatesleri "çürük" olarak sınıflandırabiliyor.
- Yeri değiştirilen ürün yeni ürün olarak kaydedilir.
- Tespit modelinin hataları envantere de yansır.
- Raf ömrü değerleri yaklaşıktır.

## Ekip

Elif Serra Kemik, Dilanur Bal, Ayşen Çiftçi