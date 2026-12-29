# FraudLens

**FET445 Veri Madenciliği final projesi, Güz 2026.** Bank Account Fraud (BAF) veri setiyle, hangi online banka hesabı açma başvurularının dolandırıcılık amaçlı olduğunu tahmin ediyoruz.

**Ekip:** Abduaziz Abdulhay, Ebrar Çolak, Abdullah Fostok
**Sunum videosu:** https://youtu.be/QoeKR_EMi3Q

## Sonuç

En iyi model, bütün özniteliklerle **gradyan artırma**. Test kümesinde (200.000 başvuru) dolandırıcılığın %54'ünü, dürüst müşterilerin %5'ine yanlış alarm vererek yakalıyor.

| Üye | Öznitelik seçimi | En iyi modeli | PR-AUC (5 kat) | PR-AUC (test) | Recall, %5 FPR (test) |
|---|---|---|---|---|---|
| - | - | Kukla model | 0,011 | 0,011 | 0,000 |
| Abduaziz | Filtre (ANOVA F) | **Gradyan artırma** (tümü) | **0,172 ± 0,012** | **0,164** | **0,539** |
| Ebrar | Ağaç önemi | AdaBoost (tümü) | 0,151 ± 0,012 | 0,151 | 0,513 |
| Abdullah | PCA | Oylama (tümü) | 0,152 ± 0,017 | 0,153 | 0,516 |

Bütün modeller: `sonuclar/ekip_tablosu.csv` ve son notebook.

## Çalıştırma

```bash
git clone https://github.com/stardust07a/FraudLens.git
cd FraudLens
pip install -r requirements.txt
python veri_indir.py        # Base.csv dosyasını data/ klasörüne indirir (hesap gerekmez)
python -m pytest -q         # hızlı kontrol
jupyter notebook
```

Notebook'lar **bu sırayla** çalıştırılır. Süreler iki çekirdekli, 8 GB bellekli bir bilgisayar içindir.

| Sıra | Notebook | İçerik | Süre |
|---|---|---|---|
| 1 | `AbduazizAbdulhay_23040301021_FraudLens_FET445_1.ipynb` | Veri sözlüğü, bölme, veri kalitesi, öznitelik türetme | 1 dk |
| 2 | `EbrarColak_23040301090_FraudLens_FET445_1.ipynb` | Keşifsel veri analizi | 1 dk |
| 3 | `AbduazizAbdulhay_23040301021_FraudLens_FET445_2.ipynb` | Filtre yolu: LR, naive Bayes, gradyan artırma, extra trees | 12 dk |
| 4 | `EbrarColak_23040301090_FraudLens_FET445_2.ipynb` | Ağaç önemi yolu: karar ağacı, naive Bayes, rastgele orman, AdaBoost | 20 dk |
| 5 | `AbdullahFostok_23040301011_FraudLens_FET445_1.ipynb` | PCA yolu: k-NN, LR, bagging, oylama | 42 dk |
| 6 | `AbdullahFostok_23040301011_FraudLens_FET445_2.ipynb` | Ekip karşılaştırması, hata analizi, adalet | 4 dk |

Son notebook, öncekilerin `sonuclar/` klasörüne yazdığı dosyaları okur.

## Ortak kurallar

- Tek bölme: %80 eğitim, %20 test, sınıf oranı korunur, tohum 42 (`fraudlens.py`).
- Aynı 150.000 satırlık eğitim örneklemi ve aynı 5 kat.
- Ön işleme ve öznitelik seçimi pipeline içinde, her katta yeniden öğrenilir.
- Ölçütler: PR-AUC (birincil), %5 yanlış pozitif oranında recall, ROC-AUC, F1 (makro).
- Test kümesi modeller, ayarlar ve eşikler belirlendikten sonra bir kez kullanıldı.

## Veri ve lisans

S. Jesus vd., "Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation," NeurIPS 2022. [Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) · [Kaynak depo](https://github.com/feedzai/bank-account-fraud)

Lisans CC BY-NC-ND 4.0: atıfla, ticari olmayan amaçla kullanılabilir; değiştirilmiş hâli paylaşılamaz. Bu yüzden veri depoya konmaz. Veri sentetiktir, gerçek kişilere ait bilgi içermez.
