"""Üç model için tek arayüz: predict(prompt, item_fields) -> sonuç sözlüğü.

Sonuç: pred (kanonik etiket ya da None), probs ({kanonik etiket: olasılık} ya da None), confidence (0–1),
input_tokens, output_tokens, thought_tokens, cost_usd, latency_ms, request (gönderilen gövde), raw (ham yanıt).
Anahtarlar .env dosyalarından okunur ve hiçbir yere yazılmaz.
"""
import json
import os
import pathlib
import random
import re
import time
import urllib.error
import urllib.request

from . import prompts as P

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _key(name, *fallbacks):
    """API anahtarı: önce ortam değişkeni, sonra proje kökündeki .env, sonra verilen yedek .env dosyaları."""
    if os.environ.get(name):
        return os.environ[name]
    for path in (ROOT / ".env", *fallbacks):
        path = pathlib.Path(path).expanduser()
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() == name and v.strip():
                return v.strip().strip('"\'')
    raise SystemExit(f"{name} bulunamadı: ortam değişkeni ya da .env dosyası gerekli")


def _post(url, body, headers, timeout=90, tries=5):
    data = json.dumps(body, ensure_ascii=False).encode()
    for attempt in range(tries):
        req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json", **headers})
        t = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read()), int((time.time() - t) * 1000)
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode(errors="replace")
            if e.code in (429, 500, 502, 503, 504) and attempt < tries - 1:
                time.sleep(min(60, 2 ** attempt * 2) + random.random())
                continue
            raise RuntimeError(f"HTTP {e.code}: {msg}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < tries - 1:
                time.sleep(2 ** attempt * 2)
                continue
            raise RuntimeError(f"ağ: {e}") from None


def _map_choice(prompt, answer):
    to_label = P.name_to_label(prompt)
    probs = {to_label[k]: float(v) for k, v in (answer.get("probabilities") or {}).items() if k in to_label}
    return to_label.get(answer.get("choice")), probs or None


class Jev:
    name = "jev-1.14.0"
    price_in = 0.042 / 1e6  # $/token, çıktı ücretsiz (kaynak: knowledge/concepts/jev-system-one)
    workers = 4

    def __init__(self):
        self.key = _key("TYPESAFE_API_KEY", "~/Projects/jev-box-test/.env")

    def request(self, prompt, fields):
        return dict(model=self.name, state=P.state(prompt, fields), questions={"q": P.typed_question(prompt)})

    def predict(self, prompt, fields):
        body = self.request(prompt, fields)
        raw, ms = _post("https://api.typesafe.ai/v1/systemone", body,
                        {"Authorization": f"Bearer {self.key}", "User-Agent": "bsm549/0.1"})
        ans = raw["answers"]["q"]
        pred, probs = _map_choice(prompt, ans)
        tin = raw.get("usage", {}).get("input_tokens", 0)
        # Kalibrasyon için güven = en yüksek olasılık (Laya ile aynı tanım). Jev'in kendi "confidence"
        # alanı farklı bir ölçü (ör. olasılıklar 0,53/0,44 iken 0,30); ham yanıtta saklı kalıyor.
        return dict(pred=pred, probs=probs, confidence=max(probs.values()) if probs else None, input_tokens=tin,
                    output_tokens=raw.get("usage", {}).get("output_tokens"), thought_tokens=None,
                    cost_usd=tin * self.price_in, latency_ms=ms, request=body, raw=raw)


class Laya:
    name = "laya-multilingual"
    checkpoint = "convaiinnovations/laya-multilingual"
    workers = 1  # tek süreçte model; iş parçacığı güvenliği varsayılmıyor

    def __init__(self):
        import laya  # ağır içe aktarma yalnız gerektiğinde
        self.agent = laya.Agent(self.checkpoint)

    def request(self, prompt, fields):
        return dict(model=self.name, state=P.state(prompt, fields), questions={"q": P.typed_question(prompt)})

    def predict(self, prompt, fields):
        body = self.request(prompt, fields)
        t = time.time()
        out = self.agent.predict(body["state"], body["questions"])
        ms = int((time.time() - t) * 1000)
        ans = out["answers"]["q"]
        pred, probs = _map_choice(prompt, ans)
        conf = max(probs.values()) if probs else None
        return dict(pred=pred, probs=probs, confidence=conf, input_tokens=None, output_tokens=None,
                    thought_tokens=None, cost_usd=0.0, latency_ms=ms, request=body,
                    raw=json.loads(json.dumps(out, default=str)))


class Gemini:
    name = "gemini-3.1-flash-lite"
    # Standart API fiyatı, $/token (ai.google.dev/gemini-api/docs/pricing, 2026-11-26). Düşünme token'ı çıktı sayılır.
    price_in, price_out = 0.25 / 1e6, 1.50 / 1e6
    batch_price_in, batch_price_out = 0.125 / 1e6, 0.75 / 1e6  # Batch API: yarı fiyat
    max_output_tokens = 40
    workers = 4

    def __init__(self):
        self.key = _key("GEMINI_API_KEY")

    def request(self, prompt, fields):
        names = [o["name"] for o in prompt["options"]]
        return {
            "contents": [{"role": "user", "parts": [{"text": P.llm_text(prompt, fields)}]}],
            "generationConfig": {
                "temperature": 0, "maxOutputTokens": self.max_output_tokens,
                "responseMimeType": "application/json",
                "responseSchema": {"type": "object", "required": ["label", "confidence"],
                                   "properties": {"label": {"type": "string", "enum": names},
                                                  "confidence": {"type": "integer"}}},
            },
        }

    def predict(self, prompt, fields):
        body = self.request(prompt, fields)
        raw, ms = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{self.name}:generateContent",
                        body, {"x-goog-api-key": self.key})
        res = self.parse(raw, P.name_to_label(prompt), self.price_in, self.price_out)
        return dict(res, latency_ms=ms, request=body)

    @staticmethod
    def parse(raw, to_label, price_in, price_out):
        """generateContent yanıtını sonuç satırına çevirir (standart ve Batch ortak)."""
        u = raw.get("usageMetadata", {})
        tin, tout, tthink = u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0), u.get("thoughtsTokenCount") or 0
        res = dict(pred=None, probs=None, confidence=None, input_tokens=tin, output_tokens=tout, thought_tokens=tthink,
                   cost_usd=tin * price_in + (tout + tthink) * price_out, raw=raw)
        try:
            text = "".join(p.get("text", "") for p in raw["candidates"][0]["content"]["parts"] if not p.get("thought"))
            try:
                ans = json.loads(text)
            except ValueError:
                # Az sayıda yanıt MAX_TOKENS ile kapanış parantezinden önce kesiliyor; etiket ve güven tam ise oku.
                m = re.search(r'"label"\s*:\s*"([^"]+)"\s*,\s*"confidence"\s*:\s*(\d+)', text)
                if not m:
                    raise
                ans = {"label": m.group(1), "confidence": int(m.group(2))}
                res["truncated_json"] = True
            res["pred"] = to_label.get(ans.get("label"))
            c = ans.get("confidence")
            res["confidence"] = max(0.0, min(1.0, float(c) / 100)) if c is not None else None
        except (KeyError, IndexError, ValueError, TypeError) as e:
            res["error"] = f"ayrıştırma: {e}"
        return res

    def estimate(self, n, prompt_chars):
        """Kaba üst tahmin: ~3,5 karakter/token girdi, çıktı tavanı kadar çıktı."""
        return n * ((prompt_chars / 3.5) * self.price_in + self.max_output_tokens * self.price_out)


MODELS = {"jev": Jev, "laya": Laya, "gemini": Gemini}
