"""Load frozen FedClash partitions in the order used for local sampling."""

import json
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "fedclash"
PARTITIONS = ("task-iid", "a05", "a03", "a01", "bi-a01")
TASKS = ("extractive_qa", "json_ner", "massive_action", "symbolic_math", "logic_nli")
TRAIN_LANGS = ("en", "zh", "ru", "de")
TEST_LANGS = (*TRAIN_LANGS, "es", "ar")


def rows(split):
    path = DATA / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path.name}. Run python prepare_data.py from the repository root."
        )
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def clients_for(partition):
    if partition not in PARTITIONS:
        raise ValueError(partition)
    clients = [{"client_id": i, "examples": []} for i in range(32)]
    for row in rows(f"train-{partition}"):
        cid = row.pop("client_id")
        if not 0 <= cid < len(clients):
            raise ValueError(f"Invalid client {cid}")
        clients[cid]["examples"].append(row)
    return clients


def test_views():
    views = {lang: [] for lang in TEST_LANGS}
    for row in rows("test"):
        views[row["lang"]].append(row)
    return views


def check_data():
    validation = list(rows("validation"))
    test = list(rows("test"))
    for split, langs, size in [(validation, TRAIN_LANGS, 16), (test, TEST_LANGS, 96)]:
        assert Counter((r["lang"], r["task"]) for r in split) == {
            (lang, task): size for lang in langs for task in TASKS
        }
    held_out = {r["source_id"] for r in validation + test}
    mono = {}
    mono_counts = []
    for partition in PARTITIONS:
        clients = clients_for(partition)
        training = [r for c in clients for r in c["examples"]]
        assert Counter(r["task"] for r in training) == {t: 864 for t in TASKS}
        assert {r["lang"] for r in training} == set(TRAIN_LANGS)
        assert len({r["source_id"] for r in training}) == 4320
        assert not held_out.intersection(r["source_id"] for r in training)
        for c in clients:
            examples = c["examples"]
            assert len(examples) >= 30
            assert len({r["lang"] for r in examples}) == (2 if partition == "bi-a01" else 1)
            if partition == "task-iid":
                assert Counter(r["task"] for r in examples) == {t: 27 for t in TASKS}
        assignment = {r["id"]: c["client_id"] for c in clients for r in c["examples"]}
        counts = [
            (
                Counter(r["task"] for r in c["examples"]),
                Counter(r["style_id"] for r in c["examples"]),
            )
            for c in clients
        ]
        if partition == "a01":
            mono_counts = counts
            mono = assignment
        if partition == "bi-a01":
            assert mono_counts == counts
            assert mono.keys() == assignment.keys()
            assert sum(mono[k] != assignment[k] for k in mono) == 1418
        print(f"{partition}: {len(clients)} clients, {len(training)} training examples")
    print(f"Shared splits: {len(validation)} validation, {len(test)} test examples")


if __name__ == "__main__":
    check_data()
