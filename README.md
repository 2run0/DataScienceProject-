# Spaceship Titanic — Veri Bilimi Projesi

Kaggle [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) yarışması için geliştirilmiş, modüler ve uçtan uca çalışan bir makine öğrenmesi projesidir. Yolcuların uzay-zaman anomalisi sonucu taşınıp taşınmadığını (`Transported`) tahmin eder.

## Proje Yapısı

```
├── data/                      # Ham ve işlenmiş veri setleri
│   ├── train.csv              # Eğitim verisi
│   ├── test.csv               # Test verisi
│   ├── sample_submission.csv  # Kaggle örnek teslim formatı
│   └── processed/             # Ön işleme çıktıları
├── src/                       # Modüler kaynak kodlar
│   ├── __init__.py
│   ├── utils.py               # Yol yönetimi ve yardımcılar
│   ├── preprocess.py          # Veri yükleme, temizleme, özellik mühendisliği
│   └── model.py               # Model eğitimi, değerlendirme, tahmin
├── notebooks/                 # Keşifsel analiz ve deney notebook'ları
├── outputs/                   # Üretilen teslim dosyaları
├── main.py                    # Uçtan uca çalıştırma betiği
├── requirements.txt           # Python bağımlılıkları
└── README.md
```

## Kurulum

Python 3.10 veya üzeri gereklidir.

```bash
# Sanal ortam oluştur (önerilir)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Bağımlılıkları yükle
pip install -r requirements.txt
```

`data/train.csv` ve `data/test.csv` dosyalarının mevcut olduğundan emin olun. Kaggle yarışma sayfasından indirilebilir.

## Çalıştırma

Proje kök dizininden:

```bash
python main.py
```

Bu komut sırasıyla:

1. Ham veriyi yükler ve ön işler (eksik değer doldurma, özellik mühendisliği, one-hot kodlama)
2. İşlenmiş eğitim verisini `data/processed/final_train_data.csv` olarak kaydeder
3. Altı farklı modeli doğrulama setinde karşılaştırır
4. XGBoost + LightGBM + Random Forest ensemble modelini tüm eğitim verisiyle eğitir
5. `outputs/submission.csv` teslim dosyasını üretir

### Komut Satırı Seçenekleri

| Argüman | Açıklama |
|---------|----------|
| `--submission-file dosya.csv` | Çıktı dosya adını değiştirir |
| `--single-model` | Ensemble yerine en iyi tek modeli kullanır |
| `--skip-evaluation` | Model karşılaştırmasını atlar |
| `--no-save-processed` | İşlenmiş CSV kaydını devre dışı bırakır |
| `--validation-size 0.2` | Doğrulama oranını ayarlar |

Örnek:

```bash
python main.py --submission-file submission_v2.csv --validation-size 0.15
```

## Modül Mimarisi

### `src/preprocess.py`

- **Veri yükleme:** Platform bağımsız `pathlib` tabanlı yollar
- **Özellik mühendisliği:** Grup/soyisim tabanlı eksik değer doldurma, toplam harcama, kabin ayrıştırma
- **Kodlama:** One-hot encoding ve sütun hizalama

### `src/model.py`

- **Model karşılaştırması:** Logistic Regression, Naive Bayes, Decision Tree, Random Forest, XGBoost, LightGBM
- **Ensemble:** Soft voting ile üç güçlü modelin birleşimi
- **Teslim:** Kaggle formatında `PassengerId` + `Transported` (bool)

### `src/utils.py`

- Proje kök dizini ve `data/`, `outputs/` yol yardımcıları
- Ortak istatistik fonksiyonları

## Notebook'lar

`notebooks/` klasöründeki dosyalar geliştirme sürecinden kalan keşifsel analiz ve deney kayıtlarıdır. Üretim hattı için `main.py` kullanılmalıdır.

## Lisans

Bu proje eğitim amaçlıdır.
