"""Gemini Batch API: işleri parçalara bölüp gönderir, durumlarını izler, sonuçları calls tablosuna yazar.

  python -m bsm549.gbatch submit [--task ..] [--cond ..] [--variants ..] [--limit N] [--repeats R] [--chunk 3000] [--dry-run]
  python -m bsm549.gbatch status
  python -m bsm549.gbatch collect

Batch fiyatı standart fiyatın yarısı; sonuçlar genelde birkaç saat içinde (en geç 24 saat) gelir.
Gönderilen her parçanın işleri results/batches/<parça>.jsonl'de, durumu results/batches/index.json'da tutulur;
böylece toplama başka bir oturumda da yapılabilir. Harcama tavanı (--budget) gönderimden önce uygulanır.
"""
import argparse
import json
import pathlib
import time
import urllib.error
import urllib.request

from . import prompts as P, store as S
from .models import Gemini, _key
from .run import CONDS, TASKS, build_jobs

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIR = ROOT / "results" / "batches"
INDEX = DIR / "index.json"
API = "https://generativelanguage.googleapis.com/v1beta"
DONE_STATES = {"BATCH_STATE_SUCCEEDED", "BATCH_STATE_FAILED", "BATCH_STATE_CANCELLED", "BATCH_STATE_EXPIRED",
               "JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}


def _key():
    return _key("GEMINI_API_KEY")


def _call(method, url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, method=method,
                                 headers={"x-goog-api-key": _key(), "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read()[:500].decode(errors='replace')}") from None


def _index():
    return json.loads(INDEX.read_text()) if INDEX.exists() else []


def _save_index(idx):
    DIR.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps(idx, ensure_ascii=False, indent=2))


def _pending_keys():
    """Gönderilmiş ama henüz toplanmamış parçalardaki işler: aynı iş iki kez gönderilmesin."""
    keys = set()
    for b in _index():
        if not b.get("collected"):
            keys |= {json.loads(line)["key"] for line in (DIR / f"{b['id']}.jsonl").open()}
    return keys


def submit(a):
    model = Gemini.__new__(Gemini)
    tasks = TASKS if a.task == "all" else (a.task,)
    conds = list(CONDS) if a.cond == "all" else a.cond.split(",")
    variants = set(filter(None, a.variants.split(",")))
    jobs = build_jobs(model, tasks, conds, variants, a.limit, a.repeats)
    con = S.connect()
    skip = S.done_keys(con) | _pending_keys()
    todo = [j for j in jobs if j["key"] not in skip]
    chars = sum(len(P.llm_text(j["prompt"], j["fields"])) for j in todo) / max(1, len(todo))
    est = len(todo) * ((chars / 3.5) * Gemini.batch_price_in + Gemini.max_output_tokens * Gemini.batch_price_out)
    spent = S.spent(con, "gemini")
    pending_est = sum(b.get("estimate", 0) for b in _index() if not b.get("collected"))
    print(f"{len(jobs)} iş, {len(jobs) - len(todo)} kayıtlı ya da bekleyen, {len(todo)} gönderilecek")
    print(f"Batch tahmini ≤ {est:.4f} $ | harcanan {spent:.4f} $ | bekleyen parçalar ≤ {pending_est:.4f} $ | tavan {a.budget:.2f} $")
    if spent + pending_est + est > a.budget:
        raise SystemExit("Tahmin tavanı aşıyor; gönderilmedi.")
    if a.dry_run or not todo:
        return
    DIR.mkdir(parents=True, exist_ok=True)
    idx = _index()
    for start in range(0, len(todo), a.chunk):
        part = todo[start:start + a.chunk]
        bid = time.strftime("%Y%m%dT%H%M%S") + f"-{start // a.chunk:02d}"
        with (DIR / f"{bid}.jsonl").open("w", encoding="utf-8") as f:
            for j in part:
                f.write(json.dumps(dict(
                    key=j["key"], task=j["task"], item_id=j["item"]["id"], gold=j["item"]["label"],
                    data_lang=j["dlang"], prompt_lang=j["plang"], variant=j["prompt"]["variant"],
                    component=j["prompt"]["component"], repeat=j["repeat"], request=j["request"],
                    to_label=P.name_to_label(j["prompt"])), ensure_ascii=False) + "\n")
        body = {"batch": {"display_name": f"bsm549-{bid}", "input_config": {"requests": {"requests": [
            {"request": j["request"], "metadata": {"key": j["key"]}} for j in part]}}}}
        op = _call("POST", f"{API}/models/{Gemini.name}:batchGenerateContent", body)
        part_est = est * len(part) / len(todo)
        idx.append(dict(id=bid, name=op["name"], n=len(part), estimate=part_est, submitted=time.strftime("%Y-%m-%dT%H:%M:%S")))
        _save_index(idx)
        print(f"  gönderildi {bid}: {op['name']} ({len(part)} istek, ≤ {part_est:.4f} $)")


def _state(op):
    meta = op.get("metadata", {})
    return meta.get("state") or op.get("state") or ("BATCH_STATE_SUCCEEDED" if op.get("done") and "response" in op else "?")


def status(_a=None):
    for b in _index():
        if b.get("collected"):
            print(f"{b['id']}: toplandı ({b.get('ok', '?')} başarılı, {b.get('err', '?')} hatalı)")
            continue
        op = _call("GET", f"{API}/{b['name']}")
        meta = op.get("metadata", {})
        stats = meta.get("batchStats") or {}
        print(f"{b['id']}: {_state(op)} {json.dumps(stats)}")


def _inlined(op):
    r = op.get("response") or {}
    inl = r.get("inlinedResponses")
    if isinstance(inl, dict):
        inl = inl.get("inlinedResponses")
    return inl or []


def collect(_a=None):
    con = S.connect()
    idx = _index()
    for b in idx:
        if b.get("collected"):
            continue
        op = _call("GET", f"{API}/{b['name']}")
        st = _state(op)
        if st not in DONE_STATES:
            print(f"{b['id']}: henüz bitmedi ({st})")
            continue
        rows = [json.loads(line) for line in (DIR / f"{b['id']}.jsonl").open(encoding="utf-8")]
        by_key = {r["key"]: r for r in rows}
        results = _inlined(op)
        ok = err = 0
        for i, res in enumerate(results):
            key = (res.get("metadata") or {}).get("key") or rows[i]["key"]
            meta = by_key[key]
            row = {k: meta[k] for k in ("key", "task", "item_id", "gold", "data_lang", "prompt_lang", "variant",
                                        "component", "repeat", "request")}
            row["model"] = Gemini.name
            if "response" in res:
                row.update(Gemini.parse(res["response"], meta["to_label"], Gemini.batch_price_in, Gemini.batch_price_out))
                if row.get("pred") is None and not row.get("error"):
                    row["error"] = "seçenek dışı cevap"
            else:
                row.update(error=f"batch: {json.dumps(res.get('error'))[:300]}", raw=res)
            row["latency_ms"] = None
            S.save(con, row)
            err += bool(row.get("error"))
            ok += not row.get("error")
        b.update(collected=True, state=st, ok=ok, err=err, returned=len(results))
        _save_index(idx)
        print(f"{b['id']}: {st}, {len(results)}/{b['n']} sonuç, {ok} başarılı, {err} hatalı")
    print(f"Gemini toplam harcama: {S.spent(con, 'gemini'):.4f} $")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--task", default="all", choices=TASKS + ("all",))
    s.add_argument("--cond", default="all")
    s.add_argument("--variants", default="")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--repeats", type=int, default=1)
    s.add_argument("--chunk", type=int, default=3000)
    s.add_argument("--budget", type=float, default=1.50)
    s.add_argument("--dry-run", action="store_true")
    sub.add_parser("status")
    sub.add_parser("collect")
    a = ap.parse_args()
    dict(submit=submit, status=status, collect=collect)[a.cmd](a)


if __name__ == "__main__":
    main()
