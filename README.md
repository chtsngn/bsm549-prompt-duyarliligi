# Tipli karar modellerinde prompt duyarlılığı

BSM 549 Üretken Yapay Zekâda Modelleme ve Optimizasyon dersi projesi (SUBÜ, 2026 Güz).

Bu çalışma, anlamı koruyan prompt değişikliklerinin model kararlarını ne kadar değiştirdiğini Türkçe ve İngilizce görevlerde ölçer. Karşılaştırılan modeller:
- Jev (TypeSafe AI, `jev-1.14.0`): metin üretmeyen bir System One karar modeli.
- Laya (`convaiinnovations/laya-multilingual`): aynı tipli arayüzü kullanan açık ağırlıklı bir model.
- Gemini 3.1 Flash-Lite (`gemini-3.1-flash-lite`): üretken bir LLM.

Bu depoda kod, prompt'lar, 60.480 model çağrısının tamamı, istatistik çıktıları ve şekiller vardır.

## Bulgular

- **Doğruluk:** Jev ile Gemini arasında hiçbir görev ve dil koşulunda anlamlı fark yok.
- **Karar değişimi:** Prompt değiştiğinde iki model de kararlarının %1,7–4,6'sını değiştiriyor.
- **Gürültü tabanı:** Jev aynı isteğin tekrarında da kararlarının %0,7–2,2'sini değiştiriyor. Bu gürültü çıkarılınca Jev, altı durumun üçünde Gemini'den anlamlı olarak daha kararlı.
- **Laya:** Aynı arayüzü kullansa da kararlarının %24,5'ine kadarını değiştiriyor. En etkili prompt bileşeni seçenek adları ve sırası.
- **Kalibrasyon:** En iyi Jev (ECE 0,04–0,10). Gemini'nin sözel güveni yanıtların %54,9'unda tam 100.
- **Çeviri hataları:** XNLI Türkçe örneklemin en az %6,7'sinde çeviri anlamı bozuyor. Bu örnekler çıkarılınca İngilizce–Türkçe doğruluk farkı Jev ve Gemini'de yaklaşık yarıya iniyor.

## Depo yapısı

| Yol | İçerik |
| --- | --- |
| `bsm549/data.py` | Ham veriden sabit tohumlu (549), paralel TR/EN örneklem |
| `bsm549/prompts.py` | Temel prompt ve tek bileşeni değiştiren varyantlar; Jev/Laya istek gövdesi ve LLM metni |
| `bsm549/models.py` | Jev, Laya ve Gemini istemcileri |
| `bsm549/store.py` | SQLite önbellek (`calls`) ve harcama defteri (`ledger`) |
| `bsm549/run.py` | İşleri üretir, önbellektekileri atlar, Gemini harcama tavanını uygular |
| `bsm549/gbatch.py` | Gemini Batch API: `submit`, `status`, `collect` |
| `bsm549/analyze.py`, `stats.py`, `figures.py` | Özet tablolar, bootstrap güven aralıkları ve eşli karşılaştırmalar, Şekil 1–4 |
| `bsm549/export.py` | Çağrıları Parquet'e aktarır ve geri yükler |
| `prompts/xnli.json`, `prompts/sib200.json` | 12'şer prompt, Türkçe ve İngilizce |
| `data/raw/`, `data/sample/` | Ham test dosyaları ve kullanılan örneklem |
| `results/calls.parquet` | 60.480 çağrı: istek, ham yanıt, karar, olasılıklar, güven, token, maliyet |
| `results/ledger.parquet` | Ödenen her çağrının harcama kaydı |
| `results/*.csv` | Özet tablolar ve istatistikler |
| `results/xnli_tr_ceviri_inceleme.csv` | Elle incelenen 22 XNLI Türkçe örneği |
| `results/figures/` | Şekil 1–4, PDF ve PNG |

## Veri

| Veri seti | Kaynak | Kullanılan kısım | Lisans |
| --- | --- | --- | --- |
| XNLI | [`facebook/xnli`](https://huggingface.co/datasets/facebook/xnli), test, rev `b8dd5d7af5` | TR/EN paralel; her sınıftan 100, toplam 300 örnek | CC BY-NC 4.0 |
| SIB-200 | [`Davlan/sib200`](https://huggingface.co/datasets/Davlan/sib200), test, rev `38977a667f` | `tur_Latn` / `eng_Latn`; 204 örneğin tamamı | CC BY-SA 4.0 |

Ham test dosyaları `data/raw/` altındadır. Veri setleri yukarıdaki lisanslarla, kaynak gösterilerek paylaşılmıştır.

## Analizi yeniden üretme

Analiz için API anahtarı gerekmez; hiçbir model yeniden çağrılmaz:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m bsm549.export --restore   # results/calls.parquet → results/calls.sqlite
python -m bsm549.analyze
python -m bsm549.stats
python -m bsm549.figures
```

Geri yüklenen veritabanıyla `stats` ve `analyze` çıktıları depodaki CSV'lerle birebir aynıdır.

## Deneyleri yeniden koşma

Bunun için API anahtarları gerekir. `TYPESAFE_API_KEY` (Jev) ve `GEMINI_API_KEY` ortam değişkeni olarak ya da proje kökündeki `.env` dosyasında verilir; `.env` depoya girmez.

```bash
python -m bsm549.data
python -m bsm549.run --model jev  --task all --cond all
python -m bsm549.run --model jev  --task all --cond all --variants base --repeats 3
python -m bsm549.run --model laya --task all --cond all
python -m bsm549.run --model laya --task all --cond all --variants base --repeats 2
python -m bsm549.gbatch submit --dry-run      # maliyet tahmini
python -m bsm549.gbatch submit
python -m bsm549.gbatch submit --variants base --repeats 2
python -m bsm549.gbatch collect
```

Dil koşulları şunlardır: `en-en` (İngilizce veri ve prompt), `tr-en` (Türkçe veri, İngilizce prompt), `tr-tr` (Türkçe veri ve prompt).

Kayıtlı bir istek ikinci kez gönderilmez. Gemini için toplam harcama tavanı `--budget` ile verilir (varsayılan 1,50 $). Standart API'de tek koşuda en çok 1.000 ücretli istek gönderilir; tam koşu Batch API ile yapılır.

Deneyler 26 Kasım 2026'da Python 3.14.3 ile yapıldı. Toplam maliyet Gemini için 0,74 $, Jev için 0,42 $ oldu; Laya yerelde, ücretsiz çalıştı. Sonuçlar model sürümlerine bağlıdır; Jev sık güncellenen bir hizmettir.

## Lisans

Kod MIT lisanslıdır (`LICENSE`). Veri setleri kendi lisanslarına tabidir (yukarıdaki tablo).
