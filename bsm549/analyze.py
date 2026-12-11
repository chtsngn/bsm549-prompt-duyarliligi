"""Sonuç özeti: doğruluk, varyantlar arası yayılım, temel prompt'a göre karar değişimi, kalibrasyon, maliyet.

  python -m bsm549.analyze            # tüm kayıtlar
  python -m bsm549.analyze --items 20 # yalnız her iki modelde de ortak ilk N örnek (pilot karşılaştırması)

Tanımlar
  doğruluk      : pred == gold (hata/seçenek dışı cevap yanlış sayılır)
  yayılım       : aynı model×görev×koşulda 12 varyantın doğrulukları arasında max − min ve std
  karar değişimi: varyanttaki karar, aynı örnekte temel prompt'un kararından farklı mı (bileşen bazında ortalama)
  ECE           : 10 eşit aralıklı kutu, güven = Jev/Laya'da en yüksek olasılık, Gemini'de sözel güven/100
  Brier (üst)   : (güven − doğru_mu)^2 ortalaması; tüm modellerde aynı tanım
  makro-F1      : her varyantta sınıf başına F1'in ortalaması (sınıflar = görevin altın etiketleri), sonra 12 varyantın
                  ortalaması, en küçüğü ve en büyüğü
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd

from . import store as S

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "results"


def load(items=None, repeat=0):
    con = S.connect()
    df = pd.read_sql_query(
        "SELECT model, task, item_id, gold, data_lang, prompt_lang, variant, component, repeat, pred, confidence,"
        " input_tokens, output_tokens, cost_usd, latency_ms, error FROM calls", con)
    con.close()
    df = df[df.repeat == repeat].copy()
    df["cond"] = df.data_lang + "-" + df.prompt_lang
    if items:
        keep = set()
        for task, g in df.groupby("task"):
            ids = sorted(set.intersection(*[set(x.item_id) for _, x in g.groupby("model")]))
            keep |= set(ids[:items])
        df = df[df.item_id.isin(keep)]
    df["correct"] = (df.pred == df.gold).astype(float)
    return df


def ece(conf, correct, bins=10):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    ok = ~np.isnan(conf)
    conf, correct = conf[ok], correct[ok]
    if not len(conf):
        return np.nan
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return sum(abs(conf[idx == b].mean() - correct[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())


def summarize(df):
    keys = ["model", "task", "cond"]
    acc = df.groupby(keys + ["variant"]).correct.mean().unstack("variant")
    spread = pd.DataFrame({"base": acc["base"], "ort": acc.mean(axis=1), "min": acc.min(axis=1), "max": acc.max(axis=1),
                           "yayılım": acc.max(axis=1) - acc.min(axis=1), "std": acc.std(axis=1)})
    base = df[df.variant == "base"].set_index(keys + ["item_id"]).pred.rename("base_pred")
    d = df.join(base, on=keys + ["item_id"])
    d = d[d.variant != "base"]
    d["flip"] = (d.pred != d.base_pred).astype(float)
    flips = d.groupby(keys + ["component"]).flip.mean().unstack("component")
    flips["hepsi"] = d.groupby(keys).flip.mean()
    cal = df.groupby(keys).apply(lambda g: pd.Series({
        "ECE": ece(g.confidence, g.correct),
        "Brier": np.nanmean((g.confidence - g.correct) ** 2),
        "ort_güven": g.confidence.mean(), "doğruluk": g.correct.mean()}), include_groups=False)
    cost = df.groupby("model").agg(istek=("item_id", "size"), hata=("error", lambda e: e.notna().sum()),
                                   girdi_tok=("input_tokens", "mean"), çıktı_tok=("output_tokens", "mean"),
                                   maliyet=("cost_usd", "sum"), gecikme_ms=("latency_ms", "median"))
    return spread, flips, cal, cost


def f1_macro(gold, pred, labels):
    fs = []
    for lab in labels:
        tp = ((pred == lab) & (gold == lab)).sum()
        fp = ((pred == lab) & (gold != lab)).sum()
        fn = ((pred != lab) & (gold == lab)).sum()
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        fs.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(fs))


def macro_f1(df):
    keys = ["model", "task", "cond"]
    labels = {t: sorted(g.gold.unique()) for t, g in df.groupby("task")}
    per = df.groupby(keys + ["variant"]).apply(
        lambda g: f1_macro(g.gold.values, g.pred.values, labels[g.name[1]]), include_groups=False).unstack("variant")
    acc = df.groupby(keys).correct.mean()
    return pd.DataFrame({"doğruluk": acc, "makro_f1": per.mean(axis=1), "f1_min": per.min(axis=1),
                         "f1_max": per.max(axis=1), "f1_yayılım": per.max(axis=1) - per.min(axis=1)})


def noise():
    """Gürültü tabanı: temel prompt aynen tekrarlandığında karar ne sıklıkla değişiyor (repeat>0 vs repeat 0)."""
    con = S.connect()
    df = pd.read_sql_query("SELECT model, task, item_id, data_lang||'-'||prompt_lang AS cond, repeat, pred, confidence"
                           " FROM calls WHERE variant='base' AND error IS NULL", con)
    con.close()
    r0 = df[df.repeat == 0].set_index(["model", "task", "cond", "item_id"])
    rows = []
    for (m, t, c, r), g in df[df.repeat > 0].groupby(["model", "task", "cond", "repeat"]):
        g = g.join(r0[["pred", "confidence"]], on=["model", "task", "cond", "item_id"], rsuffix="_0")
        rows.append(dict(model=m, task=t, cond=c, repeat=r, n=len(g), karar_değişimi=(g.pred != g.pred_0).mean(),
                         ort_güven_farkı=(g.confidence - g.confidence_0).abs().mean()))
    return pd.DataFrame(rows).groupby(["model", "task", "cond"])[["n", "karar_değişimi", "ort_güven_farkı"]].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=int, default=0)
    a = ap.parse_args()
    df = load(a.items or None)
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.precision", 3)
    spread, flips, cal, cost = summarize(df)
    print("\n## Doğruluk ve varyantlar arası yayılım\n", spread)
    print("\n## Temel prompt'a göre karar değişimi (bileşen bazında)\n", flips)
    print("\n## Kalibrasyon\n", cal)
    f1 = macro_f1(df)
    print("\n## Makro-F1 (12 varyant)\n", f1)
    print("\n## Maliyet ve hata\n", cost)
    nz = noise()
    print("\n## Gürültü tabanı (temel prompt tekrarı)\n", nz)
    nz.to_csv(OUT / "gurultu.csv")
    errs = df[df.error.notna()].groupby(["model", "error"]).size()
    if len(errs):
        print("\n## Hatalar\n", errs.head(20))
    tag = f"_n{a.items}" if a.items else ""
    for name, t in (("yayilim", spread), ("karar_degisimi", flips), ("kalibrasyon", cal), ("makro_f1", f1)):
        t.to_csv(OUT / f"{name}{tag}.csv")


if __name__ == "__main__":
    main()
