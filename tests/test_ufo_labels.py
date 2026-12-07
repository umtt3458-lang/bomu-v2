import json

import pytest

from experiments import ufo_labels as u

pd = pytest.importorskip("pandas")


def test_concepts_filter_and_order():
    c = u.concepts("The video shows a man walking on the road; the tree leaves sway. The road is long.")
    assert c[:5] == ["man", "walking", "road", "tree", "leaves"]
    assert len(c) == len(set(c)) and "the" not in c and "video" not in c


def test_main_small_csv(tmp_path):
    csv = tmp_path / "a.csv"
    pd.DataFrame([{"ID": "x.0", "Topic": "walk", "Detailed Caption": "A man walks past a tree under the sky.",
                   "Brief Caption": "man walks", "Start Time": "0", "End Time": "4", "Aesthetic Quality": 0.5,
                   "Background Consistency": 0.9, "Dynamic Degree": 1, "Imaging Quality": 0.4, "Motion Smoothness": 0.98,
                   "Subject Consistency": 0.8}]).to_csv(csv, index=False)
    assert u.main(["--src", str(csv), "--out", str(tmp_path / "o"), "--min-count", "1", "--max-df", "1.0"]) == 0
    meta = json.load(open(tmp_path / "o" / "meta.json"))
    assert meta["satir"] == 1
    assert "tree" in json.load(open(tmp_path / "o" / "vocab.json"))


def test_shards_and_filler_removed(tmp_path):
    rows = [{"ID": f"x.{i}", "Topic": "t", "Detailed Caption": "A man sits near unique%d zebra." % (i % 3) + " filler" * 1,
             "Brief Caption": "b", "Start Time": "0", "End Time": "4", "Aesthetic Quality": 0.5, "Background Consistency": 0.9,
             "Dynamic Degree": 1, "Imaging Quality": 0.4, "Motion Smoothness": 0.98, "Subject Consistency": 0.8} for i in range(30)]
    csv = tmp_path / "a.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    assert u.main(["--src", str(csv), "--out", str(tmp_path / "o"), "--shard-rows", "10", "--max-df", "0.9", "--min-count", "2"]) == 0
    assert len(list((tmp_path / "o").glob("labels_*"))) == 3
    voc = json.load(open(tmp_path / "o" / "vocab.json"))
    assert "man" not in voc and "filler" not in voc   # her klipte geçen dolgu atıldı
