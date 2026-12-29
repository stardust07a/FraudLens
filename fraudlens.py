"""FraudLens ortak kodu: veri, ön işleme ve değerlendirme.

Ekipteki herkes bu dosyayı kullanır. Böylece bütün modeller aynı eğitim/test bölmesi,
aynı 5 kat, aynı ön işleme ve aynı 4 ölçütle karşılaştırılır.
"""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TOHUM = 42
HEDEF = "fraud_bool"
VERI_YOLU = Path(__file__).resolve().parent / "data" / "Base.csv"
TEST_ORANI = 0.20
ORNEKLEM_BOYUTU = 150_000   # modellerin eğitildiği satır sayısı
AYAR_BOYUTU = 50_000        # pahalı modellerin ayarının arandığı satır sayısı
MAKS_FPR = 0.05
OLCUTLER = ["PR-AUC", "Recall@%5FPR", "ROC-AUC", "F1 (makro)"]   # ilki birincil ölçüt

KATEGORIK = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
IKILI = [
    "email_is_free", "phone_home_valid", "phone_mobile_valid",
    "has_other_cards", "foreign_request", "keep_alive_session",
]
HAM_SAYISAL = [
    "income", "name_email_similarity", "prev_address_months_count",
    "current_address_months_count", "customer_age", "days_since_request",
    "intended_balcon_amount", "zip_count_4w", "velocity_6h", "velocity_24h",
    "velocity_4w", "bank_branch_count_8w", "date_of_birth_distinct_emails_4w",
    "credit_risk_score", "bank_months_count", "proposed_credit_limit",
    "session_length_in_minutes", "device_distinct_emails_8w",
]
TURETILMIS = ["log_days_since_request", "hiz_orani", "zayif_iletisim"]
SAYISAL = HAM_SAYISAL + TURETILMIS

# Veri setinin belgesine göre yalnızca bu sütunlarda negatif değer "eksik" demektir.
# velocity_6h ve credit_risk_score da negatif olabilir ama belge onları eksik saymaz.
NEGATIFI_EKSIK = [
    "prev_address_months_count", "current_address_months_count",
    "intended_balcon_amount", "bank_months_count",
    "session_length_in_minutes", "device_distinct_emails_8w",
]


# --- Veri ---------------------------------------------------------------------

def veriyi_yukle(yol=VERI_YOLU):
    """Ham Base.csv dosyasını okur."""
    if not Path(yol).exists():
        raise FileNotFoundError("data/Base.csv bulunamadı. Önce 'python veri_indir.py' çalıştırın.")
    return pd.read_csv(yol)


def ayir(df):
    """Tek ve ortak bölme: %80 eğitim, %20 test. Sınıf oranı iki tarafta da aynıdır."""
    return train_test_split(df, test_size=TEST_ORANI, stratify=df[HEDEF], random_state=TOHUM)


def temizle(df):
    """Eksik kodlarını NaN yapar, üç yeni öznitelik türetir ve model girdilerini seçer.

    Her satır tek başına işlenir, veriden bir şey öğrenilmez; bu yüzden sızıntı yaratmaz.
    month ve device_fraud_count (hep 0) girdiye alınmaz.
    """
    X = df[HAM_SAYISAL + IKILI + KATEGORIK].copy()
    X[NEGATIFI_EKSIK] = X[NEGATIFI_EKSIK].where(X[NEGATIFI_EKSIK] >= 0)
    # Çok çarpık: yarısı 0,02 günden kısa, en uzunu 78 gün
    X["log_days_since_request"] = np.log1p(X["days_since_request"])
    # Son 6 saatteki başvuru yoğunluğu, 4 haftalık olağan düzeyin kaç katı?
    X["hiz_orani"] = X["velocity_6h"] / X["velocity_4w"]
    # Kaç iletişim bilgisi güven vermiyor? (0-3)
    X["zayif_iletisim"] = X["email_is_free"] + (1 - X["phone_home_valid"]) + (1 - X["phone_mobile_valid"])
    return X[SAYISAL + IKILI + KATEGORIK]


def orneklem(df_egitim, n=ORNEKLEM_BOYUTU):
    """Eğitim kümesinden sınıf oranını koruyan örneklem. Herkes aynı satırları alır."""
    ornek, _ = train_test_split(df_egitim, train_size=n, stratify=df_egitim[HEDEF], random_state=TOHUM)
    return temizle(ornek), ornek[HEDEF]


def model_verisi():
    """Modelleme notebook'larının girdisi: X_egitim, y_egitim, X_test, y_test."""
    egitim, test = ayir(veriyi_yukle())
    X, y = orneklem(egitim)
    return X, y, temizle(test), test[HEDEF]


def ayar_orneklemi(X, y, n=AYAR_BOYUTU):
    """Ayar aramasını hızlandıran, eğitim örnekleminin içinden alınan alt örneklem."""
    Xa, _, ya, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=TOHUM)
    return Xa, ya


# --- Ön işleme ------------------------------------------------------------------

def on_isleme():
    """Ortak ön işleme: medyanla doldurma + eksik göstergesi, ölçekleme, one-hot."""
    sayisal = Pipeline([
        ("doldur", SimpleImputer(strategy="median", add_indicator=True)),
        ("olcekle", StandardScaler()),
    ])
    return ColumnTransformer([
        ("sayisal", sayisal, SAYISAL),
        ("kategorik", OneHotEncoder(handle_unknown="ignore", sparse_output=False), KATEGORIK),
        ("ikili", "passthrough", IKILI),
    ])


def model_kur(tahminci, secici=None):
    """Ön işleme + (varsa) öznitelik seçimi + model. Hepsi her katın içinde yeniden öğrenilir."""
    adimlar = [("hazirlik", on_isleme())]
    if secici is not None:
        adimlar.append(("secim", secici))
    return Pipeline(adimlar + [("model", tahminci)])


def sutun_adlari(hazirlik):
    """Ön işlemeden çıkan sütunların okunabilir adları."""
    return np.array([a.split("__", 1)[1].replace("missingindicator_", "eksik: ")
                     for a in hazirlik.get_feature_names_out()])


def sutun_sayisi(model):
    """Modelin kaç sütun gördüğü."""
    return int(getattr(model[-1], "n_features_in_", len(model[0].get_feature_names_out())))


# --- Değerlendirme --------------------------------------------------------------

def katlar():
    """Herkesin kullandığı 5 katlı tabakalı çapraz doğrulama."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=TOHUM)


def esik_bul(y, skor, maks_fpr=MAKS_FPR):
    """Yanlış pozitif oranını maks_fpr altında tutan en düşük eşik."""
    fpr, _, esik = roc_curve(y, skor, drop_intermediate=False)
    return esik[np.flatnonzero(fpr <= maks_fpr)[-1]]


def recall_sabit_fpr(y, skor, maks_fpr=MAKS_FPR):
    """Yanlış pozitif oranı en fazla maks_fpr iken ulaşılan en yüksek recall."""
    fpr, tpr, _ = roc_curve(y, skor, drop_intermediate=False)
    return tpr[fpr <= maks_fpr].max()


def olc(y, skor, esik):
    """Dört ortak ölçüt. F1, verilen karar eşiğiyle hesaplanır."""
    return dict(zip(OLCUTLER, [
        average_precision_score(y, skor),
        recall_sabit_fpr(y, skor),
        roc_auc_score(y, skor),
        f1_score(y, skor >= esik, average="macro"),
    ]))


def puanla(model, X, parca=10_000):
    """Dolandırıcılık olasılığı. Parça parça hesaplanır, yoksa k-NN belleği doldurur."""
    return np.concatenate([model.predict_proba(X.iloc[i:i + parca])[:, 1] for i in range(0, len(X), parca)])


def cv_degerlendir(model, X, y, egitim_skoru_n=20_000):
    """Modeli ortak 5 katta değerlendirir.

    Döner: kat tablosu, katman dışı skorlar, karar eşiği.
    Eşik yalnızca katman dışı skorlardan, %5 yanlış pozitif oranına göre seçilir.
    "Eğitim PR-AUC" aşırı öğrenmeyi görmek içindir; her katın eğitim kısmından 20.000 satırda ölçülür.
    """
    skor, ekler, dogrulama = np.zeros(len(y)), [], []
    for e, d in katlar().split(X, y):
        t = perf_counter()
        m = clone(model).fit(X.iloc[e], y.iloc[e])
        sure = perf_counter() - t
        skor[d] = puanla(m, X.iloc[d])
        k, _ = train_test_split(e, train_size=egitim_skoru_n, stratify=y.iloc[e], random_state=TOHUM)
        ekler.append({"Eğitim PR-AUC": average_precision_score(y.iloc[k], puanla(m, X.iloc[k])),
                      "Süre (sn)": sure, "Sütun": sutun_sayisi(m)})
        dogrulama.append(d)
    esik = esik_bul(y, skor)
    satirlar = [{**olc(y.iloc[d], skor[d], esik), **ek} for d, ek in zip(dogrulama, ekler)]
    return pd.DataFrame(satirlar, index=pd.RangeIndex(1, 6, name="kat")), skor, esik


def ozet(tablo):
    """Kat tablosunu tek satıra indirir: ölçütler 'ortalama ± standart sapma'."""
    s = {o: f"{tablo[o].mean():.3f} ± {tablo[o].std():.3f}" for o in OLCUTLER}
    s["Eğitim PR-AUC"] = round(tablo["Eğitim PR-AUC"].mean(), 3)
    s["Sütun"] = f"{tablo['Sütun'].mean():.0f}"
    s["Süre (sn)"] = round(tablo["Süre (sn)"].mean(), 1)
    return s


# --- Ortak karşılaştırma ve son test ------------------------------------------------

def hepsini_degerlendir(modeller, X, y):
    """{(model adı, öznitelik kümesi): pipeline} sözlüğündeki her modeli 5 katta değerlendirir."""
    sonuc = {}
    for ad, m in modeller.items():
        tablo, skor, esik = cv_degerlendir(m, X, y)
        sonuc[ad] = {"tablo": tablo, "skor": skor, "esik": esik}
        print(f"{' | '.join(ad):55s} PR-AUC {tablo['PR-AUC'].mean():.3f}")
    return sonuc


def cv_tablosu(sonuc):
    """Karşılaştırma tablosu; her ölçütte ortalaması en yüksek olan değer * ile işaretlenir."""
    t = pd.DataFrame({ad: ozet(s["tablo"]) for ad, s in sonuc.items()}).T
    t.index.names = ["Model", "Öznitelikler"]
    for o in OLCUTLER:
        en_iyi = max(sonuc, key=lambda ad: sonuc[ad]["tablo"][o].mean())
        t.loc[en_iyi, o] += " *"
    return t


def son_test(modeller, sonuc, X, y, X_test, y_test):
    """SON ADIM, bir kez çalıştırılır. Modeller eğitim örneklemiyle eğitilir, test kümesinde ölçülür.

    Ayarlar ve karar eşikleri çapraz doğrulamada belirlenmiştir; burada hiçbir şey seçilmez.
    """
    satirlar, skorlar = {}, {}
    for ad, m in modeller.items():
        skorlar[ad] = puanla(clone(m).fit(X, y), X_test)
        satirlar[ad] = olc(y_test, skorlar[ad], sonuc[ad]["esik"])
    t = pd.DataFrame(satirlar).T
    t.index.names = ["Model", "Öznitelikler"]
    return t, skorlar


def kaydet(uye, yol, sonuc, test, skorlar, en_iyi):
    """Ekip karşılaştırması için üyenin sonuçlarını sonuclar/ klasörüne yazar."""
    satirlar = []
    for (model, kume), s in sonuc.items():
        r = {"Üye": uye, "Seçim yolu": yol, "Model": model, "Öznitelikler": kume, "Eşik": s["esik"]}
        for o in OLCUTLER:
            r[f"{o} ort"], r[f"{o} ss"] = s["tablo"][o].mean(), s["tablo"][o].std()
            r[f"{o} test"] = test.loc[(model, kume), o]
        for o in ["Eğitim PR-AUC", "Sütun", "Süre (sn)"]:
            r[o] = s["tablo"][o].mean()
        satirlar.append(r)
    ad = uye.split()[0].lower()
    pd.DataFrame(satirlar).to_csv(f"sonuclar/{ad}_sonuclar.csv", index=False)
    pd.concat([s["tablo"].assign(Model=a[0], Öznitelikler=a[1]) for a, s in sonuc.items()]).to_csv(f"sonuclar/{ad}_katlar.csv")
    np.savez_compressed(f"sonuclar/{ad}_en_iyi_skorlar.npz", ad=" | ".join(en_iyi), esik=sonuc[en_iyi]["esik"],
                        cv=sonuc[en_iyi]["skor"].astype("float32"), test=skorlar[en_iyi].astype("float32"))
    print("Kaydedildi:", f"sonuclar/{ad}_*")
