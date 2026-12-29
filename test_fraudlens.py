"""Hızlı kontroller. Veri indirmeden çalışır:  python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

import fraudlens as fl


@pytest.fixture
def sahte():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({s: rng.normal(50, 10, n) for s in fl.HAM_SAYISAL})
    for s in fl.IKILI:
        df[s] = rng.integers(0, 2, n)
    for s in fl.KATEGORIK:
        df[s] = rng.choice(["A", "B"], n)
    df["month"] = rng.integers(0, 8, n)
    df["device_fraud_count"] = 0
    df[fl.HEDEF] = np.arange(n) % 10 == 0
    df[fl.HEDEF] = df[fl.HEDEF].astype(int)
    return df


def test_bolme_cakismaz_ve_orani_korur(sahte):
    egitim, test = fl.ayir(sahte)
    assert egitim.index.intersection(test.index).empty
    assert len(egitim) + len(test) == len(sahte)
    assert egitim[fl.HEDEF].mean() == pytest.approx(test[fl.HEDEF].mean(), abs=0.01)


def test_bolme_herkeste_aynidir(sahte):
    assert fl.ayir(sahte)[1].index.equals(fl.ayir(sahte)[1].index)


def test_hedef_ve_ay_girdiye_sizmaz(sahte):
    X = fl.temizle(sahte)
    assert not {fl.HEDEF, "month", "device_fraud_count"} & set(X.columns)


def test_yalnizca_eksik_kodlari_nan_olur(sahte):
    sahte.loc[0, ["bank_months_count", "credit_risk_score", "velocity_6h"]] = -1
    X = fl.temizle(sahte)
    assert np.isnan(X.loc[0, "bank_months_count"])
    assert X.loc[0, "credit_risk_score"] == -1 and X.loc[0, "velocity_6h"] == -1


def test_medyan_yalnizca_egitimden_ogrenilir(sahte):
    X = fl.temizle(sahte)
    X.loc[200:, "income"] = 1e6
    h = fl.on_isleme().fit(X.iloc[:200])
    medyan = h.named_transformers_["sayisal"]["doldur"].statistics_[0]
    assert medyan == pytest.approx(X["income"].iloc[:200].median())


def test_esik_fpr_sinirini_asmaz():
    rng = np.random.default_rng(1)
    y = (np.arange(5000) % 50 == 0).astype(int)
    skor = rng.random(5000) + 0.3 * y
    tahmin = skor >= fl.esik_bul(y, skor)
    assert tahmin[y == 0].mean() <= fl.MAKS_FPR
    assert tahmin[y == 1].mean() == pytest.approx(fl.recall_sabit_fpr(y, skor))


def test_secim_yalnizca_egitim_katindan_ogrenilir(sahte):
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.linear_model import LogisticRegression
    X, y = fl.temizle(sahte), sahte[fl.HEDEF]
    m = fl.model_kur(LogisticRegression(max_iter=500), SelectKBest(f_classif, k=5)).fit(X.iloc[:200], y.iloc[:200])
    bozuk = X.copy()
    bozuk.loc[200:, "income"] = 1e6
    m2 = fl.model_kur(LogisticRegression(max_iter=500), SelectKBest(f_classif, k=5)).fit(bozuk.iloc[:200], y.iloc[:200])
    assert (m["secim"].get_support() == m2["secim"].get_support()).all() and fl.sutun_sayisi(m) == 5
