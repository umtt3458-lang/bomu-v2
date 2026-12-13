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


def test_load_names_and_csv(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "ufo_2.json").write_text(json.dumps(["VideoUFO/v.0.mp4", "VideoUFO/v.1.mp4"]))
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "ufo_1.json").write_text(json.dumps(["VideoUFO/v.2.mp4"]))
    assert L.load_names(tmp_path) == ["VideoUFO/v.0.mp4", "VideoUFO/v.1.mp4", "VideoUFO/v.2.mp4"]
    csv = tmp_path / "t.csv"
    csv.write_text("ID,Topic,Dynamic Degree\nv.0,dog,1\nv.1,tree,0\nzz,cat,1\n")
    tab = L.topic_table_from_csv(str(csv), ["v.0", "v.1", "v.2"])
    assert tab == {"v.0": {"topic": "dog", "dyn": "1", "caption": ""}, "v.1": {"topic": "tree", "dyn": "0", "caption": ""}}


def test_lines_from_chunks_handles_split_utf8_and_quoted_newlines():
    import csv
    data = 'ID,Topic,Caption\nv.0,köpek,"iki\nsatır"\nv.1,ağaç,x\n'.encode("utf-8")
    chunks = [data[i:i + 5] for i in range(0, len(data), 5)]      # çok baytlı karakterleri bölen küçük parçalar
    rows = list(csv.DictReader(L.lines_from_chunks(chunks)))
    assert [r["Topic"] for r in rows] == ["köpek", "ağaç"] and rows[0]["Caption"] == "iki\nsatır"
