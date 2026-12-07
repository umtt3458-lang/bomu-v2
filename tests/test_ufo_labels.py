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
    assert u.main(["--src", str(csv), "--out", str(tmp_path / "o")]) == 0
    meta = json.load(open(tmp_path / "o" / "meta.json"))
    assert meta["satir"] == 1
    assert "tree" in json.load(open(tmp_path / "o" / "vocab.json"))
