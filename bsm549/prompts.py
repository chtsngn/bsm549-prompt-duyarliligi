"""Prompt tanımları: her görev için bir temel prompt ve tek bileşeni değiştiren varyantlar.

prompts/<görev>.json yapısı:
  fields:   {dil: {alan: görünen ad}}            -> Jev/Laya state anahtarları ve LLM'deki alan adları
  base:     {dil: {instructions, options: {etiket: [ad, açıklama]}, order: [etiket, ...]}}
  variants: [{id, component, <dil>: {...üzerine yazılanlar}}]
    component = base | instructions | criteria | options
    instructions -> {"instructions": "..."}
    criteria     -> {"desc": {etiket: "yeni açıklama"}}
    options      -> {"names": {etiket: "yeni ad"}} ve/veya {"order": [etiket, ...]}

Her varyant temel prompt'tan yalnız kendi bileşeninde ayrılır; böylece etkisi o bileşene atfedilebilir.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
COMPONENTS = {"base", "instructions", "criteria", "options"}

# LLM'e giden sabit çerçeve: varyantlar bunu değiştirmez, yalnız soru/kriter/seçenek kısmını değiştirir.
LLM_FRAME = {
    "tr": dict(question="Soru", options="Seçenekler",
               answer="Seçeneklerden yalnız birini seç ve cevabından ne kadar emin olduğunu 0 ile 100 arasında bir sayıyla ver."),
    "en": dict(question="Question", options="Options",
               answer="Choose exactly one of the options and give how confident you are in your answer as a number from 0 to 100."),
}


def load_spec(task):
    spec = json.loads((ROOT / "prompts" / f"{task}.json").read_text(encoding="utf-8"))
    ids = [v["id"] for v in spec["variants"]]
    assert len(ids) == len(set(ids)), f"{task}: tekrarlanan varyant kimliği"
    labels = set(spec["base"]["en"]["order"])
    for v in spec["variants"]:
        assert v["component"] in COMPONENTS, v
        for lang in ("tr", "en"):
            p = resolve(spec, v["id"], lang)
            assert {o["label"] for o in p["options"]} == labels, (task, v["id"], lang)
            names = [o["name"] for o in p["options"]]
            assert len(set(names)) == len(names), (task, v["id"], lang, "aynı ad iki seçenekte")
    return spec


def resolve(spec, variant_id, lang):
    """Bir varyantın bir dildeki tam hâli: talimat, sıralı seçenekler (etiket, ad, açıklama), alan adları."""
    base = spec["base"][lang]
    v = next(x for x in spec["variants"] if x["id"] == variant_id)
    over = v.get(lang, {})
    names = {k: base["options"][k][0] for k in base["order"]}
    descs = {k: base["options"][k][1] for k in base["order"]}
    names.update(over.get("names", {}))
    descs.update(over.get("desc", {}))
    order = over.get("order", base["order"])
    return dict(
        variant=variant_id, component=v["component"], lang=lang,
        instructions=over.get("instructions", base["instructions"]),
        options=[dict(label=k, name=names[k], desc=descs[k]) for k in order],
        fields=spec["fields"][lang],
    )


def state(prompt, item_fields):
    """Jev/Laya için state: alan adları prompt dilinde, metinler veri dilinde."""
    return {prompt["fields"][k]: v for k, v in item_fields.items()}


def typed_question(prompt):
    return {"type": "choice", "instructions": prompt["instructions"],
            "criteria": {o["name"]: o["desc"] for o in prompt["options"]}}


def llm_text(prompt, item_fields):
    f = LLM_FRAME[prompt["lang"]]
    lines = [f"{prompt['fields'][k][:1].upper()}{prompt['fields'][k][1:]}: {v}" for k, v in item_fields.items()]
    lines += ["", f"{f['question']}: {prompt['instructions']}", "", f"{f['options']}:"]
    lines += [f"- {o['name']}: {o['desc']}" for o in prompt["options"]]
    lines += ["", f["answer"]]
    return "\n".join(lines)


def name_to_label(prompt):
    return {o["name"]: o["label"] for o in prompt["options"]}
