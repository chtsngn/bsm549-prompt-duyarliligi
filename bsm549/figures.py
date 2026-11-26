"""Bildiri şekilleri (PDF + 300 dpi PNG, results/figures/). Önce `python -m bsm549.stats` çalıştırılmalı.

  Şekil 1  varyantlar arası doğruluk yayılımı
  Şekil 2  bileşene göre karar değişimi (%95 GA) ve Jev'in gürültü tabanı
  Şekil 3  güvenilirlik diyagramları (kalibrasyon)
  Şekil 4  dil koşuluna göre doğruluk; XNLI'de çeviri hatalı örnekler çıkarılınca

Renk modeli izler (Jev mavi, Gemini turuncu, Laya yeşil; doğrulanmış kategorik palet), koşul çizgi stiliyle ayrılır.
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import stats as ST  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"
MODELS = ["Jev", "Gemini", "Laya"]
COLOR = {"Jev": "#2a78d6", "Gemini": "#eb6834", "Laya": "#1baf7a"}
CONDS = ["en-en", "tr-en", "tr-tr"]
COND_LABEL = {"en-en": "EN veri\nEN prompt", "tr-en": "TR veri\nEN prompt", "tr-tr": "TR veri\nTR prompt"}
TASK_LABEL = {"xnli": "XNLI (çıkarım)", "sib200": "SIB-200 (konu)"}
COMP = [("instructions", "Talimat"), ("criteria", "Kriter"), ("options", "Seçenek")]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def _comma(ax, axis="y"):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def save(fig, name):
    for ax in fig.axes:  # Türkçe metin: ondalık ayracı virgül
        _comma(ax, "y")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)


def legend_models(ax, **kw):
    handles = [plt.Line2D([], [], marker="s", ls="", color=COLOR[m], markersize=7, label=m) for m in MODELS]
    ax.legend(handles=handles, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.08), **kw)


def fig1(df):
    acc = df[df.repeat == 0].groupby(["model", "task", "cond", "variant"]).correct.mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, task in zip(axes, ["xnli", "sib200"]):
        for ci, cond in enumerate(CONDS):
            for mi, m in enumerate(MODELS):
                x = ci + (mi - 1) * 0.26
                g = acc[(acc.model == m) & (acc.task == task) & (acc.cond == cond)]
                vals = g[g.variant != "base"].correct.values
                base = g[g.variant == "base"].correct.values[0]
                ax.plot([x, x], [vals.min(), vals.max()], color=COLOR[m], lw=2, alpha=0.35, solid_capstyle="round")
                jitter = np.linspace(-0.06, 0.06, len(vals))
                ax.scatter(x + jitter, vals, s=9, color=COLOR[m], edgecolor="white", linewidth=0.4, zorder=3)
                ax.scatter([x], [base], s=34, marker="D", facecolor="white", edgecolor=COLOR[m], linewidth=1.4, zorder=4)
        ax.set_xticks(range(3), [COND_LABEL[c] for c in CONDS])
        ax.set_title(TASK_LABEL[task], loc="left")
        ax.set_ylim(0.35, 1.0)
        ax.set_xlim(-0.5, 2.5)
    axes[0].set_ylabel("Doğruluk")
    handles = [plt.Line2D([], [], marker="s", ls="", color=COLOR[m], markersize=6, label=m) for m in MODELS]
    handles += [plt.Line2D([], [], marker="o", ls="", color=INK2, markersize=3.5, label="varyant (11)"),
                plt.Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor=INK2, markersize=5, label="temel prompt")]
    axes[0].legend(handles=handles, ncol=5, loc="lower left", bbox_to_anchor=(0, 1.1))
    save(fig, "sekil1_varyant_dogruluk")


def fig2(s):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharey="row")
    for r, task in enumerate(["xnli", "sib200"]):
        for c, cond in enumerate(CONDS):
            ax = axes[r, c]
            for mi, m in enumerate(MODELS):
                row = s[(s.model == m) & (s.task == task) & (s.cond == cond)].iloc[0]
                for k, (comp, _) in enumerate(COMP):
                    x = k + (mi - 1) * 0.26
                    v, lo, hi = row[f"flip_{comp}"], row[f"flip_{comp}_lo"], row[f"flip_{comp}_hi"]
                    ax.bar(x, v * 100, width=0.24, color=COLOR[m], edgecolor="white", linewidth=0.8)
                    ax.errorbar(x, v * 100, yerr=[[(v - lo) * 100], [(hi - v) * 100]], color=INK2, lw=0.8, capsize=1.5)
                if m == "Jev":
                    ax.axhline(row["noise"] * 100, color=COLOR["Jev"], lw=1, ls=(0, (3, 2)))
            ax.set_xticks(range(3), [lab for _, lab in COMP])
            if r == 0:
                ax.set_title(COND_LABEL[cond].replace(chr(10), ", "), loc="left")
            if c == 0:
                ax.set_ylabel(f"{TASK_LABEL[task]}\nkararı değişen örnek (%)")
    handles = [plt.Line2D([], [], marker="s", ls="", color=COLOR[m], markersize=6, label=m) for m in MODELS]
    handles.append(plt.Line2D([], [], color=COLOR["Jev"], lw=1, ls=(0, (3, 2)), label="Jev gürültü tabanı (aynı prompt tekrarı)"))
    axes[0, 0].legend(handles=handles, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.12))
    fig.text(0.01, -0.02, "Temel prompt'a göre kararı değişen örneklerin oranı; hata çubukları örnek düzeyinde bootstrap %95 GA. "
             "Seçenek: seçenek adları ya da sırası.", fontsize=6.6, color=INK2)
    fig.tight_layout(h_pad=1.6)
    save(fig, "sekil2_bilesen_karar_degisimi")


def fig3(df, s):
    main = df[(df.repeat == 0) & df.confidence.notna()]
    bins = np.linspace(0, 1, 11)
    styles = {"en-en": "-", "tr-en": (0, (1, 1.2)), "tr-tr": (0, (4, 1.5))}
    short = {"en-en": "EN–EN", "tr-en": "TR–EN", "tr-tr": "TR–TR"}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    for ax, m in zip(axes, MODELS):
        ax.plot([0, 1], [0, 1], color=GRID, lw=1, zorder=1)
        lines = ["ECE"]
        for cond in CONDS:
            g = main[(main.model == m) & (main.cond == cond)]
            idx = np.clip(np.digitize(g.confidence, bins) - 1, 0, 9)
            conf = g.confidence.groupby(idx).mean()
            accb = g.correct.groupby(idx).mean()
            n = g.correct.groupby(idx).size()
            keep = n >= 20  # az örnekli kutular gürültülü
            ece = s[(s.model == m) & (s.cond == cond)].ece.mean()
            ax.plot(conf[keep], accb[keep], color=COLOR[m], ls=styles[cond], lw=1.6, marker="o", markersize=3)
            lines.append(f"{short[cond]}  {ece:.2f}".replace(".", ","))
        ax.text(0.97, 0.04, "\n".join(lines), transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8,
                color=INK2, linespacing=1.35)
        ax.set_title(m, loc="left", color=INK)
        ax.set_xlim(0.25, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Güven")
        ax.grid(axis="x", color=GRID, lw=0.6)
        _comma(ax, "x")
    axes[0].set_ylabel("Doğruluk")
    handles = [plt.Line2D([], [], color=INK2, ls=styles[c], lw=1.6, label=f"{short[c]}: {COND_LABEL[c].replace(chr(10), ', ')}")
               for c in CONDS]
    handles.append(plt.Line2D([], [], color=GRID, lw=1, label="tam kalibrasyon"))
    axes[0].legend(handles=handles, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.12), handlelength=2.6, fontsize=7.2)
    fig.text(0.01, -0.1, "Renk modeli gösterir. Jev ve Laya: en yüksek olasılık; Gemini: sözel güven (0–100)/100. "
             "ECE iki görevin ortalaması; 20'den az örnekli kutular çizilmedi.", fontsize=6.6, color=INK2)
    save(fig, "sekil3_kalibrasyon")


def fig4(df, s):
    rev = pd.read_csv(ROOT / "results" / "xnli_tr_ceviri_inceleme.csv")
    bad = set(rev[rev.karar != "saglam"].item_id)
    main = df[df.repeat == 0]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, task in zip(axes, ["xnli", "sib200"]):
        for ci, cond in enumerate(CONDS):
            for mi, m in enumerate(MODELS):
                x = ci + (mi - 1) * 0.26
                row = s[(s.model == m) & (s.task == task) & (s.cond == cond)].iloc[0]
                v, lo, hi = row.acc_mean, row.acc_mean_lo, row.acc_mean_hi
                ax.bar(x, v, width=0.24, color=COLOR[m], edgecolor="white", linewidth=0.8)
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color=INK2, lw=0.8, capsize=1.5)
                if task == "xnli":
                    g = main[(main.model == m) & (main.task == task) & (main.cond == cond) & ~main.item_id.isin(bad)]
                    ax.scatter([x], [g.correct.mean()], marker="_", s=90, color=INK, linewidth=1.6, zorder=5)
        ax.set_xticks(range(3), [COND_LABEL[c] for c in CONDS])
        ax.set_title(TASK_LABEL[task], loc="left")
        ax.set_ylim(0.4, 1.0)
    axes[0].set_ylabel("Doğruluk (12 varyant ort., %95 GA)")
    handles = [plt.Line2D([], [], marker="s", ls="", color=COLOR[m], markersize=6, label=m) for m in MODELS]
    handles.append(plt.Line2D([], [], marker="_", ls="", color=INK, markersize=9, markeredgewidth=1.6,
                              label=f"XNLI: çeviri hatalı {len(bad)} örnek çıkarılınca"))
    axes[0].legend(handles=handles, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.1))
    save(fig, "sekil4_dil_kosulu")


def main():
    df = ST.load()
    s = pd.read_csv(ROOT / "results" / "stats_ozet.csv")
    fig1(df)
    fig2(s)
    fig3(df, s)
    fig4(df, s)
    print("şekiller:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
