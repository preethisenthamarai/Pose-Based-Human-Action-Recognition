import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pose_action import config, data, utd


def test_utd_import_maps_and_groups(tmp_path, monkeypatch):
    src = tmp_path / "RGB"
    src.mkdir()
    for name in ["a3_s1_t1_color.avi", "a3_s1_t2_color.avi", "a4_s2_t1_color.avi",
                 "a13_s1_t1_color.avi", "a23_s3_t4_color.avi",
                 "a1_s1_t1_color.avi",              # swipe: not used
                 "a3_s1_t3_depth.avi"]:             # depth: ignored
        (src / name).write_bytes(b"x")
    monkeypatch.setattr(config, "DATA_RAW", tmp_path / "raw")
    utd.run(src)
    raw = tmp_path / "raw"
    assert len(list((raw / "waving").iterdir())) == 2
    assert len(list((raw / "clapping").iterdir())) == 1
    assert len(list((raw / "punching_kicking").iterdir())) == 1
    assert len(list((raw / "walking").iterdir())) == 1
    assert (raw / "waving" / "src9001_01.avi").exists()


def test_public_dataset_detection():
    assert data.public_dataset(Path("waving__src9003_02.npy")) == "UTD-MHAD"
    assert data.public_dataset(Path("waving__src0042_02.npy")) == "HMDB51"
    assert data.public_dataset(Path("waving__p1_02.npy")) is None
