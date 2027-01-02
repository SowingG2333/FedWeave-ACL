"""Reconstruct the seven FedClash files using only public upstream releases and indices."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from shutil import copyfileobj
from urllib.error import URLError
from urllib.request import urlopen

import pyarrow.parquet as pq

from fedweave.data import DATA, TASKS, check_data

BASE = DATA.parent
LABELS = {
    "en": ["entailment", "neutral", "contradiction"],
    "zh": ["蕴含", "中立", "矛盾"],
    "ru": ["следование", "нейтрально", "противоречие"],
    "de": ["Folgerung", "neutral", "Widerspruch"],
    "es": ["implicación", "neutral", "contradicción"],
    "ar": ["استلزام", "محايد", "تناقض"],
}


def read_json(name):
    return json.loads((BASE / name).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def get_source(directory, name, spec, item, offline):
    path = directory / name / item["path"]
    expected = item["sha256"]
    if path.is_file():
        if sha256(path) != expected:
            raise ValueError(f"Source checksum mismatch. Check or remove {path} before retrying.")
        return path
    url = (
        f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{item['path']}"
    )
    if offline:
        raise FileNotFoundError(f"Missing {path}. Expected source: {url}")
    print(f"Fetching {name}/{item['path']}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / "download"
        for attempt in range(3):
            try:
                with urlopen(url, timeout=120) as response, partial.open("wb") as output:
                    copyfileobj(response, output)
                break
            except (TimeoutError, URLError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        if sha256(partial) != expected:
            raise ValueError(f"Source checksum mismatch for {url}")
        partial.replace(path)
    return path


def source_key(row, test):
    lang = row["lang"]
    split = "test" if test else "train"
    task = row["task"]
    if task == "extractive_qa":
        return "xquad", lang
    if task == "symbolic_math":
        return ("mgsm", lang) if test else ("mathoctopus", "train")
    name = {"json_ner": "wikiann", "massive_action": "massive", "logic_nli": "xnli"}[task]
    return name, f"{lang}-{split}"


def load_sources(indices, directory, offline):
    """Select only the referenced physical rows, before any filtering or shuffling."""
    wanted = defaultdict(set)
    for filename, rows in indices.items():
        for row in rows:
            wanted[source_key(row, filename == "test.jsonl")].add(int(row["source_row"]))
    specs = read_json("sources.json")
    sources = {}
    for (name, key), positions in sorted(wanted.items()):
        spec = specs[name]
        path = get_source(directory, name, spec, spec["files"][key], offline)
        if name == "mathoctopus":
            with path.open(encoding="utf-8") as stream:
                selected = {i: json.loads(line) for i, line in enumerate(stream) if i in positions}
        else:
            table = pq.read_table(path)
            order = sorted(positions)
            selected = dict(zip(order, table.take(order).to_pylist()))
            if name == "massive":
                info = json.loads(table.schema.metadata[b"huggingface"])["info"]
                intents = info["features"]["intent"]["names"]
                for record in selected.values():
                    record["intent"] = intents[record["intent"]]
        if positions != selected.keys():
            raise ValueError(f"Missing rows in {path}")
        sources[name, key] = selected
    return sources


def _wikiann_join(tokens: list[str], lang: str) -> str:
    if lang == "zh":
        out = []
        for tok in tokens:
            if out and re.match(r"[A-Za-z0-9]$", out[-1]) and re.match(r"^[A-Za-z0-9]", tok):
                out.append(" " + tok)
            else:
                out.append(tok)
        return "".join(out).strip()
    s = " ".join(tokens)
    s = re.sub(r"\s+([,.;:!?)\]])", r"\1", s)
    return re.sub(r"([(\[])\s+", r"\1", s).strip()


def _wikiann_ents(tokens: list[str], tags: list[int], lang: str) -> dict[str, list[str]]:
    id_to_type = {1: "PER", 2: "PER", 3: "ORG", 4: "ORG", 5: "LOC", 6: "LOC"}
    ents: dict[str, list[str]] = {"PER": [], "ORG": [], "LOC": []}
    ct, buf = None, []

    def _fl():
        nonlocal ct, buf
        if ct and buf:
            sp = _wikiann_join(buf, lang)
            if sp and sp not in ents[ct]:
                ents[ct].append(sp)
        ct, buf = None, []

    for tok, tg in zip(tokens, tags):
        tg = int(tg)
        if tg == 0:
            _fl()
        elif tg in (1, 3, 5):
            _fl()
            ct = id_to_type[tg]
            buf = [tok]
        elif tg in (2, 4, 6):
            if ct == id_to_type[tg]:
                buf.append(tok)
            else:
                _fl()
                ct = id_to_type[tg]
                buf = [tok]
    _fl()
    return ents


_EQ_RE = re.compile(r"<<([^<>]+)>>")
_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def _sym_tgt(chosen: str) -> str | None:
    eqs = _EQ_RE.findall(chosen)
    if not eqs:
        return None
    steps, final = [], None
    for eq in eqs:
        if "=" not in eq:
            continue
        lhs, rhs = eq.rsplit("=", 1)
        lhs, rhs = lhs.strip(), rhs.strip().replace(",", "")
        if not lhs or not _NUM_RE.match(rhs):
            return None
        steps.append(f"{lhs} = {rhs}")
        final = rhs
    if not steps or final is None:
        return None
    final = final.removesuffix(".0")
    m = re.search(r"####\s*(-?\d[\d,]*)", chosen)
    if m:
        final = m.group(1).replace(",", "")
    return "\n".join(steps) + f"\n#### {final}"


def _parse_massive_slots(annot_utt: str) -> dict[str, object]:
    matches = re.findall(r"\[\s*([a-zA-Z0-9_]+)\s*:\s*([^\]]+?)\s*\]", annot_utt)
    slots: dict[str, object] = {}
    for k, v in matches:
        k_clean = k.strip()
        v_clean = v.strip()
        if not v_clean:
            continue
        if k_clean in slots:
            if isinstance(slots[k_clean], list):
                if v_clean not in slots[k_clean]:
                    slots[k_clean].append(v_clean)
            elif slots[k_clean] != v_clean:
                slots[k_clean] = [slots[k_clean], v_clean]
        else:
            slots[k_clean] = v_clean
    return slots


def render(row, split, sources, templates):
    task, lang, style = row["task"], row["lang"], row["style_id"]
    index = int(row["source_row"])
    name, key = source_key(row, split == "test")
    raw = sources[name, key][index]
    tag = "te" if split == "test" else "tr"
    template = templates[task][lang][style]
    meta = {"lang": lang}
    if name == "xquad":
        source = f"xquad_{raw['id']}"
        prompt = template.format(context=raw["context"].strip(), question=raw["question"].strip())
        answers = [answer.strip() for answer in raw["answers"]["text"]]
        target = answers[0]
        # The original validation and test records use a different JSON key order.
        if split.startswith("train-"):
            meta["all_answers"] = answers
        else:
            meta = {"all_answers": answers, "lang": lang}
    elif name == "wikiann":
        source = f"wikiann_{tag}_{lang}_{index}"
        text = _wikiann_join(raw["tokens"], lang)
        entities = _wikiann_ents(raw["tokens"], raw["ner_tags"], lang)
        prompt = template.format(text=text)
        target = json.dumps(entities, ensure_ascii=False)
        meta.update(text=text, n_entities=sum(map(len, entities.values())), raw_idx=index)
    elif name == "massive":
        source = f"massive_{tag}_{raw['id']}"
        prompt = template.format(utterance=raw["utt"].strip())
        action = {"intent": raw["intent"], "slots": _parse_massive_slots(raw["annot_utt"])}
        target = json.dumps(action, ensure_ascii=False)
        meta["intent"] = raw["intent"]
    elif name == "mathoctopus":
        question = raw["prompt"].split("### Instruction:\n", 1)[-1].split("\n\n### Response:", 1)[0]
        prompt = template.format(question=question.strip())
        target = _sym_tgt(raw["chosen"])
        if target is None:
            raise ValueError(f"Invalid symbolic target at row {index}")
        # Preserve the original problem ID shared across translations.
        problem = hashlib.md5(target.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]
        source = f"mgsm_tr_{problem}"
    elif name == "mgsm":
        source = f"mgsm_te_{index}"
        prompt = template.format(question=str(raw["question"]).strip())
        number = str(raw["answer"]).strip().replace(",", "")
        target = f"#### {number}"
        meta["answer_number"] = number
    elif name == "xnli":
        source = f"xnli_{tag}_{index}"
        prompt = template.format(
            premise=raw["premise"].strip(), hypothesis=raw["hypothesis"].strip()
        )
        meta["label_id"] = int(raw["label"])
        target = LABELS[lang][meta["label_id"]]
    else:
        raise ValueError(name)

    prefix = source
    if row["example_index"]:
        prefix = f"{source.split('_')[0]}_{tag}_{row['example_index']}"
    record = {
        "id": f"{prefix}_{lang}_{style}",
        "source_id": source,
        "pair_id": None if name == "wikiann" else source,
        "task": task,
        "task_id": TASKS.index(task),
        "lang": lang,
        "style_id": style,
        "prompt": prompt,
        "target": target,
        "meta": meta,
    }
    if split.startswith("train-"):
        return {"client_id": int(row["client_id"]), **record}
    if split == "validation":
        record["client_id"] = int(row["client_id"])
    return record


def rebuild(directory, offline):
    expected = read_json("sha256.json")
    templates = read_json("templates.json")
    indices = {}
    for filename in expected:
        csv_path = BASE / "indices" / Path(filename).with_suffix(".csv")
        with csv_path.open(encoding="utf-8", newline="") as stream:
            indices[filename] = list(csv.DictReader(stream))
    sources = load_sources(indices, directory, offline)
    with tempfile.TemporaryDirectory(dir=BASE, prefix=".build-") as tmp:
        for filename, rows in indices.items():
            path = Path(tmp) / filename
            with path.open("w", encoding="utf-8", newline="\n") as output:
                for row in rows:
                    record = render(row, path.stem, sources, templates)
                    output.write(
                        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                    )
            if sha256(path) != expected[filename]:
                raise ValueError(
                    f"Reconstruction mismatch for {filename}. Existing data unchanged."
                )
            print(f"Verified {filename} ({len(rows)} rows)")
        DATA.mkdir(exist_ok=True)
        for filename in expected:
            (Path(tmp) / filename).replace(DATA / filename)
    check_data()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir", type=Path, default=BASE / "upstream", help="Source download cache"
    )
    parser.add_argument(
        "--offline", action="store_true", help="Read previously obtained files only"
    )
    args = parser.parse_args()
    rebuild(args.source_dir, args.offline)
