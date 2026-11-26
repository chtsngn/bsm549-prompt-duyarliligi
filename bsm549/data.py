"""Ham veriden sabit tohumlu, paralel (TR/EN aynı örnekler) örneklem üretir.

XNLI: test setinden sınıf başına 100 örnek (toplam 300), etiketler 0=entailment 1=neutral 2=contradiction.
SIB-200: test setinin tamamı (204 örnek), 7 konu.
Çıktı: data/sample/<görev>.jsonl, her satır {"id", "task", "label", "tr": {...}, "en": {...}}.
"""
import json
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "sample"
SEED = 549
XNLI_LABELS = ["entailment", "neutral", "contradiction"]
XNLI_PER_CLASS = 100


def xnli():
    tr = pd.read_parquet(RAW / "xnli_tr_test.parquet")
    en = pd.read_parquet(RAW / "xnli_en_test.parquet")
    assert len(tr) == len(en) and (tr.label.values == en.label.values).all(), "XNLI TR/EN hizalı değil"
    picked = (tr.assign(row=range(len(tr)))
                .groupby("label", group_keys=False)
                .sample(n=XNLI_PER_CLASS, random_state=SEED)
                .sort_values("row").row.tolist())
    return [dict(id=f"xnli-{i:04d}", task="xnli", label=XNLI_LABELS[int(tr.label[i])],
                 tr=dict(premise=tr.premise[i], hypothesis=tr.hypothesis[i]),
                 en=dict(premise=en.premise[i], hypothesis=en.hypothesis[i])) for i in picked]


def sib200():
    tr = pd.read_csv(RAW / "sib200_tur_Latn_test.tsv", sep="\t")
    en = pd.read_csv(RAW / "sib200_eng_Latn_test.tsv", sep="\t")
    assert (tr.index_id.values == en.index_id.values).all() and (tr.category.values == en.category.values).all()
    return [dict(id=f"sib-{int(tr.index_id[i]):04d}", task="sib200", label=tr.category[i],
                 tr=dict(text=tr.text[i]), en=dict(text=en.text[i])) for i in range(len(tr))]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("xnli", xnli()), ("sib200", sib200())):
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts = pd.Series([r["label"] for r in rows]).value_counts().to_dict()
        print(name, len(rows), counts)


def load(task):
    with open(OUT / f"{task}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    main()
