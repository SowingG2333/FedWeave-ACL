"""FedClash scoring functions for the six evaluation languages."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from typing import Any


def extract_final_numeric_answer(text: str) -> int | None:
    text = str(text)
    patterns = (
        r"####\s*(-?\d[\d,]*)",
        r"(?:answer is|final answer is|the answer is)\s*[:\-]?\s*(-?\d[\d,]*)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            try:
                return int(match.group(1).replace(",", ""))
            except ValueError:
                continue
    matches = re.findall(r"-?\d[\d,]*", text)
    if not matches:
        return None
    candidate = matches[-1].replace(",", "")
    try:
        return int(candidate)
    except ValueError:
        return None


_AR_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_EN_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_arabic(text: str) -> str:
    s = _AR_DIACRITICS.sub("", text)
    s = re.sub(r"[أإآ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه")
    return s


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _strip_punct(text: str) -> str:
    return "".join(ch if not unicodedata.category(ch).startswith("P") else " " for ch in text)


# ---------------------------------------------------------------------------
# 0. Extractive QA (XQuAD): Official Multilingual Token/Char F1 + EM
# ---------------------------------------------------------------------------


def _norm_qa_tokens(text: str, lang: str) -> list[str]:
    s = str(text or "").strip().translate(_AR_DIGITS)
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if lines:
        s = lines[0]
    s = re.sub(
        r"^(?:answer|ответ|antwort|respuesta|答案|الإجابة|الجواب|إجابة)\s*[:：\-]\s*",
        "",
        s,
        flags=re.IGNORECASE,
    )
    if lang == "ar":
        s = normalize_arabic(s)
    s = _strip_punct(s.casefold())
    if lang == "en":
        s = _EN_ARTICLES.sub(" ", s)
    if lang == "zh":
        return re.findall(r"[a-z0-9]+|[^\s]", s)
    return [tok for tok in s.split() if tok]


def _f1_tokens(p_toks: list[str], t_toks: list[str]) -> float:
    if not p_toks or not t_toks:
        return 1.0 if p_toks == t_toks else 0.0
    pc, tc = Counter(p_toks), Counter(t_toks)
    inter = sum((pc & tc).values())
    if inter == 0:
        return 0.0
    prec = inter / len(p_toks)
    rec = inter / len(t_toks)
    return 2.0 * prec * rec / (prec + rec)


def score_extractive_qa(
    pred: str, target: str, meta: dict[str, Any] | None = None
) -> dict[str, float]:
    lang = str((meta or {}).get("lang", "en"))
    golds = list((meta or {}).get("all_answers", []) or [target])
    p_toks = _norm_qa_tokens(pred, lang)
    best_f1 = 0.0
    best_em = 0.0
    for g in golds:
        t_toks = _norm_qa_tokens(g, lang)
        best_f1 = max(best_f1, _f1_tokens(p_toks, t_toks))
        if p_toks == t_toks and len(t_toks) > 0:
            best_em = 1.0
    return {"main": float(best_f1), "qa_f1": float(best_f1), "qa_em": float(best_em)}


# ---------------------------------------------------------------------------
# 1. Structured Entity JSON (WikiANN): Strict JSON {"PER","ORG","LOC"} KV-F1
# ---------------------------------------------------------------------------


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    s = str(text or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except (ValueError, RecursionError):
        start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except (ValueError, RecursionError):
            return None
    return None


def _ner_pairs(obj: dict[str, Any], lang: str = "en") -> Counter:
    allowed = {"per", "org", "loc"}
    keys_lower = {str(k).strip().casefold() for k in obj}
    if not keys_lower.issubset(allowed) or not keys_lower:
        return Counter()
    pairs: Counter = Counter()
    for k, v in obj.items():
        kl = str(k).strip().casefold()
        items = v if isinstance(v, list) else ([v] if isinstance(v, str) and v.strip() else [])
        for item in items:
            norm = " ".join(str(item).strip().casefold().split())
            if lang == "ar":
                norm = normalize_arabic(norm)
            if norm:
                pairs[(kl, norm)] += 1
    return pairs


def score_json_ner(pred: str, target: str, meta: dict[str, Any] | None = None) -> dict[str, float]:
    lang = str((meta or {}).get("lang", "en"))
    p_obj = _extract_json_dict(pred)
    t_obj = _extract_json_dict(target)
    if t_obj is None or p_obj is None:
        return {"main": 0.0, "json_valid": 0.0, "ner_f1": 0.0}
    p_pairs = _ner_pairs(p_obj, lang=lang)
    t_pairs = _ner_pairs(t_obj, lang=lang)
    if not t_pairs or not p_pairs:
        return {"main": 0.0, "json_valid": 1.0, "ner_f1": 0.0}
    inter = sum((p_pairs & t_pairs).values())
    prec = inter / sum(p_pairs.values())
    rec = inter / sum(t_pairs.values())
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"main": float(f1), "json_valid": 1.0, "ner_f1": float(f1)}


# ---------------------------------------------------------------------------
# 2. Symbolic Math (MGSM): Final Numeric Answer Exact Match (incl. Arabic digits)
# ---------------------------------------------------------------------------


def score_symbolic_math(pred: str, target: str) -> dict[str, float]:
    p_norm = str(pred or "").translate(_AR_DIGITS)
    t_norm = str(target or "").translate(_AR_DIGITS)
    p_ans = extract_final_numeric_answer(p_norm)
    t_ans = extract_final_numeric_answer(t_norm)
    em = 1.0 if (p_ans is not None and t_ans is not None and p_ans == t_ans) else 0.0
    return {"main": em, "exact_match": em}


# ---------------------------------------------------------------------------
# 3. Logic NLI (XNLI): Strict Pure Native-Language 3-Way Exact Match
# ---------------------------------------------------------------------------

NATIVE_NLI_MAP: dict[str, dict[str, int]] = {
    "en": {"entailment": 0, "neutral": 1, "contradiction": 2},
    "zh": {"蕴含": 0, "中立": 1, "矛盾": 2},
    "ru": {"следование": 0, "нейтрально": 1, "противоречие": 2},
    "de": {"folgerung": 0, "neutral": 1, "widerspruch": 2},
    "es": {"implicacion": 0, "neutral": 1, "contradiccion": 2},
    "ar": {
        normalize_arabic("استلزام"): 0,
        normalize_arabic("محايد"): 1,
        normalize_arabic("تناقض"): 2,
    },
}


def _extract_native_nli_class(text: str, lang: str) -> int | None:
    s = str(text or "").strip()
    if not s:
        return None
    # Inspect first non-empty line primarily, fall back to full output
    first_line = next((ln.strip() for ln in s.splitlines() if ln.strip()), s)
    cmap = NATIVE_NLI_MAP.get(lang, NATIVE_NLI_MAP["en"])

    def _norm(raw: str) -> str:
        x = raw.casefold()
        if lang == "ar":
            x = normalize_arabic(x)
        elif lang in ("es", "de"):
            x = strip_accents(x)
        return x

    for cand in (first_line, s):
        nc = _norm(cand)
        # Find earliest occurrence among the 3 exact native labels for this language
        best_pos = None
        best_cls = None
        for lbl, cid in cmap.items():
            if lang == "zh":
                pos = nc.find(lbl)
            else:
                m = re.search(rf"(?<!\w){re.escape(lbl)}(?!\w)", nc)
                pos = m.start() if m else -1
            if pos != -1 and (best_pos is None or pos < best_pos):
                best_pos = pos
                best_cls = cid
        if best_cls is not None:
            return best_cls
    return None


def score_logic_nli(pred: str, target: str, meta: dict[str, Any] | None = None) -> dict[str, float]:
    lang = str((meta or {}).get("lang", "en"))
    p_cls = _extract_native_nli_class(pred, lang)
    t_cls = _extract_native_nli_class(target, lang)
    if t_cls is None and meta and "label_id" in meta:
        t_cls = int(meta["label_id"])
    em = 1.0 if (p_cls is not None and t_cls is not None and p_cls == t_cls) else 0.0
    return {"main": em, "accuracy": em}


def score_example(
    task: str, pred: str, target: str, meta: dict[str, Any] | None = None
) -> dict[str, float]:
    if task == "extractive_qa":
        return score_extractive_qa(pred, target, meta=meta)
    if task == "json_ner":
        return score_json_ner(pred, target, meta=meta)
    if task == "symbolic_math":
        return score_symbolic_math(pred, target)
    if task == "logic_nli":
        return score_logic_nli(pred, target, meta=meta)
    if task == "massive_action":
        return score_massive_action(pred, target)
    raise ValueError(f"Unknown FedClash task: {task}")


def _norm_slot_val(val: str) -> str:
    s = unicodedata.normalize("NFKC", str(val)).strip().lower()
    s = normalize_arabic(s)
    s = re.sub(r"[\s\u3000]+", " ", s)
    s = s.strip(".,;:!?\"'`()[]{}«»。，、；：！？")
    return s


def _parse_action_json(text: str) -> tuple[str, set[tuple[str, str]]] | None:
    raw = text.strip()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, dict):
        return None
    if "intent" not in obj or "slots" not in obj:
        return None
    intent = str(obj["intent"]).strip().lower()
    slots_obj = obj["slots"]
    if not isinstance(slots_obj, dict):
        return None
    pairs: set[tuple[str, str]] = set()
    for k, v in slots_obj.items():
        kn = str(k).strip().lower()
        if isinstance(v, list):
            for item in v:
                vn = _norm_slot_val(str(item))
                if vn:
                    pairs.add((kn, vn))
        else:
            vn = _norm_slot_val(str(v))
            if vn:
                pairs.add((kn, vn))
    return intent, pairs


def score_massive_action(pred: str, target: str) -> dict[str, float]:
    gold = _parse_action_json(target)
    hyp = _parse_action_json(pred)
    if gold is None or hyp is None:
        return {"main": 0.0, "valid_json": 0.0, "intent_em": 0.0, "slot_f1": 0.0}
    g_int, g_slots = gold
    p_int, p_slots = hyp
    intent_em = 1.0 if p_int == g_int else 0.0
    if not g_slots and not p_slots:
        slot_f1 = 1.0
    elif not g_slots or not p_slots:
        slot_f1 = 0.0
    else:
        inter = len(g_slots & p_slots)
        slot_f1 = (2.0 * inter) / (len(g_slots) + len(p_slots)) if inter > 0 else 0.0
    return {
        "main": 0.5 * intent_em + 0.5 * slot_f1,
        "valid_json": 1.0,
        "intent_em": intent_em,
        "slot_f1": slot_f1,
    }
