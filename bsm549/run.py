"""Deney koşucusu: (model × görev × dil koşulu × varyant × örnek × tekrar) işlerini çalıştırır.

Örnekler:
  python -m bsm549.run --model jev --task xnli --limit 5 --dry-run
  python -m bsm549.run --model laya --task all --cond all
  python -m bsm549.run --model gemini --task xnli --limit 5 --variants base

Her çağrı results/calls.sqlite'a yazılır; başarıyla kaydedilmiş bir iş tekrar gönderilmez.
Gemini için harcama tavanı (--budget, varsayılan 1,50 $) toplam harcamaya göre uygulanır: tahmin tavanı
aşıyorsa koşu hiç başlamaz, koşu sırasında aşılacaksa durur. Standart API yalnız pilot içindir (--max-paid).
"""
import argparse
import concurrent.futures as cf
import threading
import time

from . import data as D, prompts as P, store as S
from .models import MODELS

CONDS = {"en-en": ("en", "en"), "tr-tr": ("tr", "tr"), "tr-en": ("tr", "en")}
TASKS = ("xnli", "sib200")


def build_jobs(model, tasks, conds, variants, limit, repeats):
    jobs = []
    for task in tasks:
        spec = P.load_spec(task)
        items = D.load(task)[:limit] if limit else D.load(task)
        vids = [v["id"] for v in spec["variants"] if not variants or v["id"] in variants]
        for cond in conds:
            dlang, plang = CONDS[cond]
            for vid in vids:
                prompt = P.resolve(spec, vid, plang)
                for item in items:
                    fields = item[dlang]
                    request = model.request(prompt, fields)
                    for r in range(repeats):
                        jobs.append(dict(task=task, item=item, dlang=dlang, plang=plang, prompt=prompt, fields=fields,
                                         repeat=r, key=S.make_key(model.name, request, r), request=request))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--task", default="all", choices=TASKS + ("all",))
    ap.add_argument("--cond", default="all", help="en-en,tr-tr,tr-en ya da all")
    ap.add_argument("--variants", default="", help="virgülle varyant kimlikleri; boşsa hepsi")
    ap.add_argument("--limit", type=int, default=0, help="görev başına ilk N örnek (0 = hepsi)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--budget", type=float, default=1.50, help="Gemini toplam harcama tavanı ($)")
    ap.add_argument("--max-paid", type=int, default=1000, help="standart API ile tek koşuda en çok ücretli istek")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    tasks = TASKS if a.task == "all" else (a.task,)
    conds = list(CONDS) if a.cond == "all" else a.cond.split(",")
    variants = set(filter(None, a.variants.split(",")))
    Model = MODELS[a.model]
    model = Model.__new__(Model)  # iş listesi için anahtar ya da model yüklemeden
    jobs = build_jobs(model, tasks, conds, variants, a.limit, a.repeats)
    con = S.connect()
    done = S.done_keys(con)
    todo = [j for j in jobs if j["key"] not in done]
    print(f"{model.name}: {len(jobs)} iş, {len(jobs) - len(todo)} önbellekte, {len(todo)} gönderilecek")

    paid = a.model == "gemini"
    if paid:
        chars = sum(len(P.llm_text(j["prompt"], j["fields"])) for j in todo) / max(1, len(todo))
        est = Model.estimate(model, len(todo), chars)
        spent = S.spent(con, "gemini")
        print(f"Gemini: şimdiye kadar {spent:.4f} $, bu koşu tahmini ≤ {est:.4f} $, tavan {a.budget:.2f} $")
        if spent + est > a.budget:
            raise SystemExit("Tahmin tavanı aşıyor; koşu başlamadı.")
        if len(todo) > a.max_paid:
            raise SystemExit(f"{len(todo)} ücretli istek standart API sınırını ({a.max_paid}) aşıyor; tam koşu Batch API ile.")
    if a.dry_run or not todo:
        return

    model = Model()
    workers = a.workers or Model.workers
    stop = threading.Event()
    stats = dict(ok=0, err=0)
    t0 = time.time()

    def work(j):
        if stop.is_set():
            return
        if paid and S.spent(con, "gemini") >= a.budget:
            stop.set()
            return
        row = dict(key=j["key"], model=model.name, task=j["task"], item_id=j["item"]["id"], gold=j["item"]["label"],
                   data_lang=j["dlang"], prompt_lang=j["plang"], variant=j["prompt"]["variant"],
                   component=j["prompt"]["component"], repeat=j["repeat"], request=j["request"])
        try:
            res = model.predict(j["prompt"], j["fields"])
            row.update(res)
            if res.get("pred") is None and not res.get("error"):
                row["error"] = "seçenek dışı cevap"
        except Exception as e:  # noqa: BLE001 — her hata satıra yazılır, koşu sürer
            row["error"] = str(e)[:500]
        S.save(con, row)
        stats["err" if row.get("error") else "ok"] += 1
        n = stats["ok"] + stats["err"]
        if n % 50 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)}  hata {stats['err']}  {time.time() - t0:.0f} sn", flush=True)

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(work, todo))
    if stop.is_set():
        print("Harcama tavanına ulaşıldı, koşu durduruldu.")
    if paid:
        print(f"Gemini toplam harcama: {S.spent(con, 'gemini'):.4f} $")
    print(f"bitti: {stats['ok']} başarılı, {stats['err']} hatalı, {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
