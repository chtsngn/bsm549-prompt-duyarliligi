"""Model çıktılarını depoda paylaşılabilir biçime çevirir ve geri yükler.

results/calls.sqlite (~130 MB) GitHub'ın dosya sınırını aştığı için depoda yoktur. Onun yerine:
  results/calls.parquet   60.480 çağrının tamamı: istek gövdesi, ham yanıt, karar, olasılıklar, güven, token, maliyet
  results/ledger.parquet  ödenen her çağrının harcama kaydı

  python -m bsm549.export            # calls.sqlite → parquet
  python -m bsm549.export --restore  # parquet → calls.sqlite (analyze/stats/figures bunu okur)
"""
import argparse
import pathlib

import pandas as pd

from . import store as S

OUT = pathlib.Path(S.DB).parent
CALLS, LEDGER = OUT / "calls.parquet", OUT / "ledger.parquet"


def export():
    con = S.connect()
    # rowid sırası korunur: ECE bootstrap'ı satır sırasına bağlı, geri yüklenen veritabanı aynı sonucu verir
    calls = pd.read_sql_query("SELECT * FROM calls ORDER BY rowid", con)
    ledger = pd.read_sql_query("SELECT * FROM ledger ORDER BY rowid", con)
    con.close()
    calls.to_parquet(CALLS, compression="zstd", index=False)
    ledger.to_parquet(LEDGER, compression="zstd", index=False)
    print(f"{len(calls)} çağrı → {CALLS.name}, {len(ledger)} harcama kaydı → {LEDGER.name}")


def restore():
    if pathlib.Path(S.DB).exists():
        raise SystemExit(f"{S.DB} zaten var; üzerine yazılmadı.")
    calls, ledger = pd.read_parquet(CALLS), pd.read_parquet(LEDGER)
    con = S.connect()
    calls.to_sql("calls", con, if_exists="append", index=False)
    ledger.to_sql("ledger", con, if_exists="append", index=False)
    con.commit()
    con.close()
    print(f"{len(calls)} çağrı ve {len(ledger)} harcama kaydı {S.DB} içine yüklendi")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--restore", action="store_true")
    restore() if ap.parse_args().restore else export()


if __name__ == "__main__":
    main()
