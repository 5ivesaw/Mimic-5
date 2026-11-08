from conftest import make_cand

from mimic5.config import PlannerCfg, StorageCfg
from mimic5.planner import Planner
from mimic5.store import ClipStore
from mimic5.synth import render


def test_exact_and_rough_fallback(tmp_path):
    st = ClipStore(tmp_path / "bank", StorageCfg())
    st.add_clip(make_cand("hello"), 1, 1)
    st.add_clip(make_cand("yellow"), 1, 2)
    st.add_clip(make_cand("potato"), 2, 3)
    cfg = PlannerCfg(mode="natural", substitute=False, phonetic_fallback=True)
    planner = Planner(st, cfg)
    exact = planner.plan("hello")
    assert exact.items[0].kind == "exact" and exact.coverage == 1
    rough = planner.plan("hella")
    assert rough.items[0].kind == "phonetic-approx" and rough.coverage == 0
    assert rough.approximated == [("hella", rough.items[0].used)]
    cfg.phonetic_fallback = False
    assert planner.plan("hella").missing == ["hella"]
    st.close()


def test_subword_and_syllable_fallback_hierarchy(tmp_path):
    st = ClipStore(tmp_path / "subbank", StorageCfg())
    # Only longer word 'playing' and syllables 'sun' + 'day' exist
    st.add_clip(make_cand("playing", n=6400), 1, 1)
    st.add_clip(make_cand("sun", n=3200), 1, 2)
    st.add_clip(make_cand("day", n=3200), 1, 3)
    planner = Planner(st, PlannerCfg(mode="mimic", mimic_strict=True, phonetic_fallback=True))

    # 'play' is recovered as a subword prefix slice of 'playing'
    p_sub = planner.plan("play")
    assert p_sub.items[0].kind == "subword"
    assert p_sub.items[0].sub_range is not None
    r_sub = render(p_sub, st)
    assert 0.1 < r_sub.duration < 0.42

    # 'sunday' is decomposed into recorded syllables 'sun' + 'day'
    p_syl = planner.plan("sunday")
    assert [it.used for it in p_syl.items] == ["sun", "day"]
    assert all(it.kind == "syllable" for it in p_syl.items)
    st.close()


def test_no_data_cannot_invent_voice(tmp_path):
    st = ClipStore(tmp_path / "empty", StorageCfg())
    p = Planner(st, PlannerCfg(phonetic_fallback=True)).plan("never recorded")
    assert not p.clips and len(p.missing) == 2
    st.close()
