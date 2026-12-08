"""
Akıllı Buzdolabı - Web arayüzü
==============================
1. YOLO + 2. tazelik + 3. raf ömrü sistemini tarayıcıda kullanmak için.

Aynı klasörde olması gerekenler:
    best_v7.pt, tazelik_efficientnet_b0.onnx, birlestir_hepsi.py, raf_omru.py
    (isteğe bağlı) test_paket/test/images/  -> "Örnek fotoğraflar" için

Kurulum : pip install flask
Çalıştır: python arayuz.py   ->  tarayıcıda http://127.0.0.1:5000
"""

import os, base64, glob, sqlite3
from datetime import datetime, timedelta

import cv2
from flask import Flask, request, jsonify, Response

from birlestir_hepsi import Sistem
from raf_omru import kalan_gun, TAZELIK

KLASOR   = os.path.dirname(os.path.abspath(__file__))
YUKLEME  = os.path.join(KLASOR, 'yuklenenler')
ORNEKLER = os.path.join(KLASOR, 'test_paket', 'test', 'images')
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
TAZELIK_TR = {'taze': 'Taze', 'orta': 'Orta taze', 'curuk': 'Çürük görünüyor'}
ASCII = str.maketrans('çğıöşüÇĞİÖŞÜ', 'cgiosuCGIOSU')
RENK_BGR = {'taze': (85, 122, 61), 'orta': (73, 185, 233), 'curuk': (45, 65, 200), None: (50, 58, 30)}

app = Flask(__name__)
sistem = Sistem(os.path.join(KLASOR, 'buzdolabi.db'))
zaman_farki = {'gun': 0}          # sunum için "zamanı ileri sar"


def simdi():
    return datetime.now() + timedelta(days=zaman_farki['gun'])


def isaretli_gorsel(foto, tespitler):
    img = cv2.imread(foto)
    for t in tespitler:
        x1, y1, x2, y2 = [int(v) for v in t['kutu']]
        renk = RENK_BGR[t['tazelik']]
        ad = TR.get(t['sinif'], (t['sinif'], ''))[0]
        yazi = ad + (f" - {TAZELIK_TR[t['tazelik']]}" if t['tazelik'] else '')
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
        if s['urun'] in TAZELIK and s['tazelik'] == 'orta':
            toplam = s['orta_gun']
        else:
            toplam = s['taze_gun']
        ad, emoji = TR.get(s['urun'], (s['urun'], '🥫'))
        urunler.append({
            'id': s['id'], 'ad': ad, 'emoji': emoji, 'kalan': round(k, 1),
            'oran': max(0, min(1, k / toplam)) if toplam else 0,
            'tazelik': TAZELIK_TR.get(s['tazelik']) if s['tazelik'] else None,
            'tazelik_kod': s['tazelik'],
            'giris': datetime.fromisoformat(s['giris_zamani']).strftime('%d.%m %H:%M'),
        })
    urunler.sort(key=lambda u: u['kalan'])
    return {'simdi': an.strftime('%d.%m.%Y %H:%M'), 'gun_farki': zaman_farki['gun'], 'urunler': urunler}


@app.get('/')
def anasayfa():
    return Response(SAYFA, mimetype='text/html')


@app.get('/api/durum')
def durum():
    ornekler = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ORNEKLER, 'DSC_57*.jpg')))[:6]
    return jsonify({**envanter_json(), 'ornekler': ornekler})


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

    tespitler = sistem.tara(yol, simdi())
    ozet = [{'ad': TR.get(t['sinif'], (t['sinif'], ''))[0], 'emoji': TR.get(t['sinif'], ('', '🥫'))[1],
             'tazelik': TAZELIK_TR.get(t['tazelik']) if t['tazelik'] else None,
             'tazelik_kod': t['tazelik']} for t in tespitler]
    return jsonify({'gorsel': isaretli_gorsel(yol, tespitler), 'tespitler': ozet, **envanter_json()})


@app.post('/api/zaman')
def zaman():
    istek = request.get_json(force=True)
    if istek.get('sifirla'):
        zaman_farki['gun'] = 0
    else:
        zaman_farki['gun'] += int(istek.get('gun', 0))
    return jsonify(envanter_json())


@app.post('/api/bosalt')
def bosalt():
    sistem.db.execute("DELETE FROM envanter")
    sistem.db.commit()
    zaman_farki['gun'] = 0
    return jsonify(envanter_json())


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

<main>
  <section class="kapak" aria-labelledby="tara-baslik">
    <h2 id="tara-baslik">Buzdolabını tara</h2>
    <p class="alt">Buzdolabının içini çeken bir fotoğraf yükle. Ürünler bulunur, domates, muz, salatalık ve patlıcanın tazeliği kontrol edilir.</p>

    <label class="birak" id="birak">
      <p>Fotoğrafı buraya sürükle</p>
      <span class="dugme dolu">Fotoğraf seç</span>
      <input type="file" id="dosya" accept="image/*">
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
    <p class="not">Kalan günler, ürünün buzdolabına girdiği andan itibaren yaklaşık saklama sürelerine göre hesaplanır.
      Tazelik tahmini deneme aşamasındadır, buzdolabı ışığında yanılabilir.
      <button class="dugme sessiz" id="bosalt">Listeyi temizle</button></p>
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
  if (u.kalan <= 0) return 'Süresi doldu';
  return u.tazelik || '';
}

function ciz(veri){
  $('#tarih').textContent = veri.simdi;
  $('#fark').textContent = veri.gun_farki ? '(+' + veri.gun_farki + ' gün)' : '';
  $('#bugun').hidden = !veri.gun_farki;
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
        ${etiket(x) ? `<span class="etiket">${etiket(x)}</span>` : ''}
      </article>`).join('') : '<p class="bos-raf">Bu rafta ürün yok.</p>';
    return `<div class="raf ${r.sinif}">
      <h3>${r.sinif === 'hemen' ? UYARI : `<span class="nokta" style="background:${r.renk}"></span>`}${r.baslik} <small>${r.aciklama}</small></h3>
      <div class="raf-ici">${ici}</div></div>`;
  }).join('') + '</div>';
  oncekiIdler = new Set(u.map(x => x.id));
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

$('#ileri').addEventListener('click', async () => ciz(await istek('/api/zaman', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({gun:1})})));
$('#bugun').addEventListener('click', async () => ciz(await istek('/api/zaman', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({sifirla:true})})));
$('#bosalt').addEventListener('click', async () => {
  if (!confirm('Buzdolabı listesi tamamen silinsin mi?')) return;
  $('#sonuc').innerHTML = ''; $('#durum').textContent = '';
  ciz(await istek('/api/bosalt', {method:'POST'}));
});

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