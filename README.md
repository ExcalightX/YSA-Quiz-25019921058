# Yapay Sinir Ağı ile El Yazısı Rakam Tanıma

## Öğrenci Bilgileri

* **Ad Soyad:** Göktuğ Vefa Uysal
* **Öğrenci No:** 25019921058

## Projenin Amacı

MNIST veri seti üzerinde eğitilen bir yapay sinir ağı ile el yazısı rakamların (0–9) tanınması.

## Veri Seti

MNIST: 28×28 piksel gri tonlamalı rakam görüntüleri. 60.000 eğitim, 10.000 test örneği.

## Kullanılan Teknolojiler

Python, TensorFlow / Keras, NumPy, Matplotlib

## Çalıştırma

```bash
pip install -r requirements.txt
python main.py
```

## Model Mimarisi

|Katman|Çıkış boyutu|Aktivasyon|Parametre|
|-|-|-|-|
|Giriş + Flatten|784|–|0|
|Dense (gizli 1)|128|ReLU|100.480|
|Dense (gizli 2)|64|ReLU|8.256|
|Dense (çıkış)|10|Softmax|650|

Toplam parametre: **109.386**

## Eğitim Parametreleri

* Optimizer: Adam
* Loss: Sparse Categorical Crossentropy
* Metrik: Accuracy
* Epoch: 5
* Batch size: 64

## Sonuçlar

|Epoch|Eğitim doğruluğu|Eğitim kaybı|
|-|-|-|
|1|%91,90|0,2768|
|2|%96,48|0,1173|
|3|%97,61|0,0793|
|4|%98,26|0,0581|
|5|%98,70|0,0431|

**Test doğruluğu: %97,21 – Test kaybı: 0,0975**

Sonuçlar küçük farklarla donanıma ve kütüphane sürümüne göre değişebilir.

### Örnek görüntüler
<img src="ornek_goruntuler.png" width="700">

### Eğitim grafikleri
<img src="egitim_dogruluk.png" width="450">
<img src="egitim_kayip.png" width="450">

### Model tahminleri
<img src="tahminler.png" width="700">

##Sorular ve Cevaplar

**1. Görüntüleri neden normalize ettiniz?**
Piksel değerleri 0–255 arasındadır. 255'e bölerek 0–1 aralığına getirdim. Küçük ve benzer ölçekteki girdiler gradyanların dengeli kalmasını sağlar, böylece model daha hızlı ve kararlı öğrenir.

**2. Çıkış katmanında neden 10 nöron kullandınız?**
Problemde 10 sınıf (0–9 rakamları) vardır. Her nöron bir rakamın olasılığını temsil eder.

**3. Softmax aktivasyon fonksiyonunun görevi nedir?**
Çıkış katmanının ham değerlerini, toplamı 1 olan olasılıklara dönüştürür. En yüksek olasılığa sahip sınıf modelin tahmini olur.

**4. Bir epoch ve toplam iterasyon sayısı**

* Bir epoch: 60.000 / 64 = 937,5 → **938 iterasyon** (937 tam batch + 32 örneklik son batch)
* 5 epoch: 938 × 5 = **4.690 iterasyon**

**5. Başarı oranı ve performansı artırma yolları**
Modelim test verisinde **%97,21** doğruluk elde etti. Eğitim doğruluğunun (%98,70) test doğruluğundan biraz yüksek olması hafif bir aşırı öğrenmeye işaret ediyor. Performansı artırmak için:

* Görüntünün uzamsal yapısını kullanan bir CNN (Conv2D + MaxPooling) kullanılabilir.
* Dropout ile aşırı öğrenme azaltılabilir.
* Veri artırma (küçük döndürme, kaydırma, yakınlaştırma) yapılabilir.
* Doğrulama seti ve Early Stopping ile epoch sayısı, ayrıca katman/nöron sayısı ve öğrenme oranı ayarlanabilir.

