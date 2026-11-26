"""Örnek düzeyinde bootstrap ile güven aralıkları ve eşli karşılaştırmalar.

Birim örnektir (item): bir örneğin 12 varyanttaki kararları birlikte yeniden örneklenir, böylece varyantlar
arası bağımlılık korunur. Eşli karşılaştırmalarda (model A − model B, tr-tr − tr-en) iki taraf aynı örnek
kümesiyle yeniden örneklenir. B = 2000, %95 yüzdelik aralık; aralık 0'ı içermiyorsa fark "anlamlı" sayılır.

  python -m bsm549.stats   → results/stats_*.csv ve özet tablo
"""
import itertools
import pathlib

import numpy as np
import pandas as pd

from . import store as S

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
B, SEED = 2000, 549
SHORT = {"jev-1.14.0": "Jev", "gemini-3.1-flash-lite": "Gemini", "laya-multilingual": "Laya"}


def load():
    con = S.connect()
    df = pd.read_sql_query("SELECT model, task, item_id, gold, data_lang||'-'||prompt_lang AS cond, variant, component,"
                           " repeat, pred, confidence FROM calls WHERE error IS NULL", con)
    con.close()
    df["model"] = df.model.map(SHORT)
    df["correct"] = (df.pred == df.gold).astype(float)
    return df


def item_table(df):
    """Her (model, görev, koşul, örnek) için örnek düzeyi ölçüler."""
    main = df[df.repeat == 0]
    keys = ["model", "task", "cond", "item_id"]
    base = main[main.variant == "base"].set_index(keys)
    var = main[main.variant != "base"].join(base[["pred"]], on=keys, rsuffix="_base")
    var["flip"] = (var.pred != var.pred_base).astype(float)
    t = pd.DataFrame({
        "acc_base": base.correct,
        "acc_mean": main.groupby(keys).correct.mean(),
        "flip": var.groupby(keys).flip.mean(),
        "conf": main.groupby(keys).confidence.mean(),
    })
    for comp in ("instructions", "criteria", "options"):
        t[f"flip_{comp}"] = var[var.component == comp].groupby(keys).flip.mean()
    rep = df[(df.variant == "base") & (df.repeat > 0)].join(base[["pred"]], on=keys, rsuffix="_0")
    t["noise"] = (rep.pred != rep.pred_0).astype(float).groupby([rep[k] for k in keys]).mean()
    t["noise"] = t["noise"].fillna(0.0)
    t["flip_net"] = t["flip"] - t["noise"]
    return t.reset_index()


def boot_idx(n, rng):
    return rng.integers(0, n, size=(B, n))


def ci(values, rng):
    v = np.asarray(values, float)
    means = v[boot_idx(len(v), rng)].mean(axis=1)
    return v.mean(), *np.percentile(means, [2.5, 97.5])


def ece_boot(conf, correct, rng, bins=10):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)

    def ece(c, y):
        idx = np.minimum((c * bins).astype(int), bins - 1)
        tot = 0.0
        for b in range(bins):
            m = idx == b
            if m.any():
                tot += abs(c[m].mean() - y[m].mean()) * m.mean()
        return tot
    point = ece(conf, correct)
    ix = boot_idx(len(conf), rng)[:500]  # ECE pahalı; 500 tekrar yeterli
    vals = [ece(conf[i], correct[i]) for i in ix]
    return point, *np.percentile(vals, [2.5, 97.5])


def summary(t, df, rng):
    rows = []
    for (m, task, cond), g in t.groupby(["model", "task", "cond"]):
        r = dict(model=m, task=task, cond=cond, n=len(g))
        for col in ("acc_base", "acc_mean", "flip", "flip_net", "noise", "flip_instructions", "flip_criteria", "flip_options"):
            r[col], r[col + "_lo"], r[col + "_hi"] = ci(g[col], rng)
        sub = df[(df.model == m) & (df.task == task) & (df.cond == cond) & (df.repeat == 0)]
        r["ece"], r["ece_lo"], r["ece_hi"] = ece_boot(sub.confidence, sub.correct, rng)
        r["conf_mean"] = sub.confidence.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def paired(t, rng, metric, a_sel, b_sel, by):
    """Eşli fark: aynı örnekler üzerinde metric(a) − metric(b), by sütunlarına göre gruplu."""
    rows = []
    for key, g in t.groupby(by):
        a = g.query(a_sel).set_index("item_id")[metric]
        b = g.query(b_sel).set_index("item_id")[metric]
        common = a.index.intersection(b.index)
        if not len(common):
            continue
        d = (a.loc[common] - b.loc[common]).values
        mean, lo, hi = ci(d, rng)
        rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,)), metric=metric, a=a_sel, b=b_sel,
                         n=len(common), fark=mean, lo=lo, hi=hi, anlamlı=not (lo <= 0 <= hi)))
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    df = load()
    t = item_table(df)
    t.to_csv(OUT / "item_table.csv", index=False)
    s = summary(t, df, rng)
    s.to_csv(OUT / "stats_ozet.csv", index=False)

    comps = []
    # 1) Modeller arası: karar değişimi (ham ve gürültüden arındırılmış) ve doğruluk, her görev × koşulda
    for a, b in itertools.combinations(["Jev", "Gemini", "Laya"], 2):
        for metric in ("flip", "flip_net", "acc_mean"):
            comps.append(paired(t, rng, metric, f"model=='{a}'", f"model=='{b}'", ["task", "cond"]))
    # 2) Prompt dili: aynı Türkçe veride Türkçe − İngilizce prompt
    for metric in ("acc_mean", "flip"):
        comps.append(paired(t, rng, metric, "cond=='tr-tr'", "cond=='tr-en'", ["model", "task"]))
    # 3) Veri dili: İngilizce − Türkçe veri (İngilizce prompt ile)
    comps.append(paired(t, rng, "acc_mean", "cond=='en-en'", "cond=='tr-en'", ["model", "task"]))
    # 4) Bileşenler: seçenek − talimat, seçenek − kriter (aynı model×görev×koşul, örnek düzeyinde)
    long = t.melt(id_vars=["model", "task", "cond", "item_id"], value_vars=["flip_instructions", "flip_criteria", "flip_options"],
                  var_name="comp", value_name="v")
    long = long.pivot_table(index=["model", "task", "cond", "item_id"], columns="comp", values="v").reset_index()
    for other in ("flip_instructions", "flip_criteria"):
        rows = []
        for key, g in long.groupby(["model", "task", "cond"]):
            mean, lo, hi = ci((g.flip_options - g[other]).values, rng)
            rows.append(dict(model=key[0], task=key[1], cond=key[2], metric=f"flip_options − {other}", n=len(g),
                             fark=mean, lo=lo, hi=hi, anlamlı=not (lo <= 0 <= hi)))
        comps.append(pd.DataFrame(rows))
    c = pd.concat(comps, ignore_index=True)
    c.to_csv(OUT / "stats_karsilastirma.csv", index=False)

    pd.set_option("display.width", 220, "display.max_rows", 200, "display.precision", 3)
    view = s[["model", "task", "cond", "acc_mean", "acc_mean_lo", "acc_mean_hi", "flip", "flip_lo", "flip_hi",
              "noise", "flip_net", "flip_net_lo", "flip_net_hi", "ece", "ece_lo", "ece_hi"]]
    print(view.to_string(index=False))
    print()
    print(c[["model", "task", "cond", "metric", "a", "b", "fark", "lo", "hi", "anlamlı"]].to_string(index=False))


if __name__ == "__main__":
    main()
