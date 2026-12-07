import gzip
import json

from src.video import labels as L


def test_member_id():
    assert L.member_id("VideoUFO/abc.12.mp4") == "abc.12"
    assert L.member_id("x.3") == "x.3"


def test_table_and_topics(tmp_path):
    rows = [{"id": f"v.{i}", "topic": "tree" if i % 2 else "dog", "brief": "b", "concepts": ["a"], "Dynamic Degree": 1} for i in range(10)]
    with gzip.open(tmp_path / "labels_000.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tab = L.load_table(tmp_path)
    assert len(tab) == 10 and tab["v.1"]["topic"] == "tree"
    cls, topics = L.topic_classes([f"VideoUFO/v.{i}.mp4" for i in range(10)] + ["zzz.mp4"], tab, top_k=5, min_clips=3)
    assert sorted(topics) == ["dog", "tree"] and cls[-1] == -1 and cls[0] == topics.index("dog")
