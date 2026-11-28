import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pose_action import config, hmdb51


def _make_tree(root):
    names = {
        "clap": ["Prom_Night_clap_f_nm_np1_fr_goo_0.avi", "Prom_Night_clap_f_nm_np1_fr_goo_1.avi",
                 "Other_Film_clap_u_cm_np2_ri_bad_3.avi"],
        "kick": ["Some_Movie_kick_f_nm_np1_le_med_2.avi"],
        "punch": ["Some_Movie_punch_f_nm_np1_le_med_0.avi"],
        "walk": ["a_b_walk_f_cm_np1_fr_goo_5.avi"],
    }
    for cls, files in names.items():
        (root / cls).mkdir(parents=True)
        for f in files:
            (root / cls / f).write_bytes(b"x")


def test_parse_clip_source_and_tags():
    m = hmdb51.parse_clip(Path("Prom_Night_clap_f_nm_np1_fr_goo_0.avi"), "clap")
    assert (m["body"], m["cam"], m["np"], m["q"]) == ("f", "nm", "np1", "goo")
    assert m["source"] == "promnight"


def test_prepare_maps_and_filters(tmp_path, monkeypatch):
    src = tmp_path / "hmdb"
    _make_tree(src)
    monkeypatch.setattr(config, "DATA_RAW", tmp_path / "raw")
    hmdb51.run(src, per_class=2)
    clap = list((tmp_path / "raw" / "clapping").iterdir())
    assert len(clap) == 2                                    # bad-quality clip excluded
    assert all(p.name.startswith("src") for p in clap)
    pk = list((tmp_path / "raw" / "punching_kicking").iterdir())
    assert len(pk) == 2                                      # punch + kick merged
    # clips from the same source movie share one src id
    assert len({p.name.split("_")[0] for p in pk}) == 1


def test_duplicate_folders_and_rerun_do_not_double(tmp_path, monkeypatch):
    src = tmp_path / "hmdb"
    _make_tree(src)
    _make_tree(src / "copy_of_everything")           # same videos present twice
    monkeypatch.setattr(config, "DATA_RAW", tmp_path / "raw")
    monkeypatch.setattr(config, "DATA_KEYPOINTS", tmp_path / "kp")
    hmdb51.run(src, per_class=100)
    hmdb51.run(src, per_class=100)                    # re-running must not accumulate
    # 3 unique clap clips and 2 unique punch/kick clips, not 6 and 4
    assert len(list((tmp_path / "raw" / "clapping").iterdir())) == 3
    assert len(list((tmp_path / "raw" / "punching_kicking").iterdir())) == 2
