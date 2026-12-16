"""Regression tests for physical evidence, scoped parsing and protected reranking."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import task1_solver as a
import task2_parser as p
import task2_retriever as r
from track_cleaner import clean_track_from_arrays


def track(name="flight", speed=100., alt=1000.):
    """A level eastbound trajectory, one observation every ten seconds."""
    times = np.arange(0., 1201., 10.)
    return clean_track_from_arrays(name, times, times / 1100, times*0, times*0+alt, times*0+speed)


@pytest.mark.parametrize("speed,status", [("100 m/s", "吻合"), ("360 m/s", "吻合"),
                                          ("360 km/h", "吻合"), ("100 km/h", "矛盾")])
def test_speed_unit_evidence(speed, status):
    text = "00时00分0秒至00时03分0秒速度保持" + speed
    assert a._narrative_checks(track(), {"X": text})["X"][0].startswith(status)


@pytest.mark.parametrize("text", [
    "以约2.8米/秒继续下降", "爬升至1000米，随后爬升至9450米", "高度净升高约221米",
    "高度保持1000米，脱离后爬升至8400米", "高度1000米，最后降至0米",
])
def test_vertical_rate_and_later_measurements_are_not_false_negatives(text):
    checks = a._narrative_checks(track(), {"X": "00时00分0秒至00时03分0秒" + text})
    assert not any("矛盾" in item for item in checks["X"])


def test_missing_values_do_not_refute_or_confirm_claim():
    result = a._narrative_checks(track(speed=np.nan), {"X": "00时00分0秒至00时03分0秒速度500m/s"})
    assert all(x.startswith("待核") for x in result["X"])


def test_motion_sign_and_altitude():
    check = a._narrative_checks(track(), {"Y": "00时00分0秒至00时03分0秒向西飞行高度约5000米"})
    assert sum("矛盾" in x for x in check["Y"]) == 2


def test_clause_checks_do_not_vote():
    geo = {"regions":{"a": {"visits":[{"start_rel_t":0., "end_rel_t":10.},
                                       {"start_rel_t":20., "end_rel_t":30.}],
                           "altitude_max":{"visit_index":0}, "visited":True,
                           "altitude_violation_seconds":12., "speed_violation_seconds":2.}}}
    text = "区域a高度违规的持续时间比超速更长；第2次访问开始早于第1次访问结束；区域a最大高度出现在第2次访问期间"
    result = a._region_checks({"X":text, "Y":text, "Z":"资料不明"},geo)
    assert result["X"] == result["Y"] and not result["Z"]
    assert sum("矛盾" in x for x in result["X"]) == 2
    assert any("分句1吻合" in x for x in result["X"])


def test_cross_region_compare_uses_full_interval():
    regions = {"a": {"speed_violation_intervals_rel":[(2,3),(7,9)]},
               "b": {"speed_violation_intervals_rel":[(5,6)]}}
    assert not list(a._region_clause_checks("区域a的超速时间均早于区域b",regions))
    regions["a"]["speed_violation_intervals_rel"].pop()
    assert list(a._region_clause_checks("区域a的超速时间均早于区域b",regions))[0][0]


def test_contrast_follows_contiguous_blocks_and_abstains_on_clear_margin():
    ev = {"blocks_8":a._point_blocks(track(),8),
          "parsed_option_sequences":a._parse_option_sequences({"X":"加速平飞→定速爬升","Y":"减速平飞→定速下降"}),
          "option_alignment_cost":{"X":.51,"Y":.52}}
    for item in a._joint_contrast(ev).values():
        first, last = item["stage_blocks"]
        assert first[1] == 1 and first[2]+1 == last[1] and last[2] == 8
    ev["option_alignment_cost"]["Y"] = .7
    assert not a._joint_contrast(ev)


def test_parser_adjacent_and_repeated_events():
    query = p._lexical_query("爬升，紧接着进入盘旋，随后再次爬升", [])
    assert [x.direct for x in query.transitions] == [True, False]
    assert len({x.event_id for x in query.events}) == 3


def test_modifiers_and_union():
    query = p._lexical_query("急剧加速或爬升的合计时长由长到短", [])
    assert query.rank_by_union_duration and query.events[0].modifiers == ["急速"]


def test_unfounded_negative_polygon_is_rejected():
    text = "经过区域A"
    lexical = p._lexical_query(text, ["区域A"])
    parsed = lexical.model_copy(deep=True)
    parsed.region_relations[0].relation = "not_pass_through"
    with pytest.raises(ValueError, match="否定区域"):
        p._validate_model_parse(parsed,lexical,text)


def test_intersection_does_not_inherit_total_event_duration():
    query = p.ParsedRetrievalQuery(
        events=[p.BehaviorEventSpec(event_id=k, canonical_label="盘旋绕飞", min_duration_s=600.) for k in ("a","b")],
        region_relations=[p.RegionRelationSpec(region_id="R",relation="dwell_contains_event",target_event_ids=["a","b"])])
    assert not r._dwell_capacity(query)
    query.region_relations[0].target_event_ids=["a"]
    assert r._dwell_capacity(query) == {"R":600.}


def test_one_visit_duration_is_required_even_without_decoded_event():
    t = track()
    corpus = r.TrackCorpusIndex([t],[{"planar_segments":[]}],r.TrackSpatialIndex([t]))
    q = p.ParsedRetrievalQuery(
        events=[p.BehaviorEventSpec(canonical_label="盘旋绕飞",min_duration_s=600.)],
        region_relations=[p.RegionRelationSpec(region_id="R",relation="dwell_contains_event",target_event_ids=["e1"])])
    short = r._evaluate_track_against_query(corpus,0,q,{"R":[(0.,350.,False),(400.,750.,True)]},1.)
    long = r._evaluate_track_against_query(corpus,0,q,{"R":[(0.,610.,False)]},1.)
    assert not short["feasible"] and long["feasible"] and not long["complete"]
    assert r._priority(long) < r._priority(short)


def test_possible_local_interval_ignores_missing_but_honors_exclusions():
    event = p.BehaviorEventSpec(canonical_label="盘旋绕飞",min_duration_s=600.,during_alt_max=1200.)
    assert not r._range_possible(track(alt=1800.),event,10.)
    assert r._range_possible(track(alt=np.nan),event,10.)
    t = track()
    t.alt[45:80] = 1800.
    assert not r._range_possible(t,event,10.)


def test_hostile_rerank_cannot_cross_duration_gate():
    tracks = [track("short"), track("fit")]
    sem = [{"planar_segments":[dict(label="盘旋绕飞",start_rel_t=0.,end_rel_t=end,duration_s=end,confidence=conf)]}
           for end,conf in [(580.,.99),(610.,.5)]]
    c = r.TrackCorpusIndex(tracks,sem,r.TrackSpatialIndex(tracks))
    question={"样本编号":"fixture","文本查询":"至少10分钟的盘旋绕飞","top_k":1}
    parsed = p._lexical_query(question["文本查询"],[])
    with patch.object(r,"parse_retrieval_query",return_value=parsed), \
         patch.object(r,"call_llm_json",return_value={"ranked_indices":[2]}) as hub:
        ans = r.retrieve_for_question(question,c,simulate=False)
    assert ans["结果"][0]["航迹编号"] == "fit"
    messages=hub.call_args.args[0]
    assert sum(len(m["content"].encode()) for m in messages) <= 9500
    row=json.loads(messages[1]["content"].splitlines()[2])
    assert row[4][-3:-1] == [1,1]


def test_valid_assignment_beats_shorter_confident_alternative():
    t=track()
    segments=[dict(label="盘旋绕飞",start_rel_t=a0,end_rel_t=b,duration_s=b-a0,confidence=conf)
              for a0,b,conf in [(0.,400.,.99),(500.,1200.,.45)]]
    c=r.TrackCorpusIndex([t],[{"planar_segments":segments}],r.TrackSpatialIndex([t]))
    parsed=p._lexical_query("至少10分钟的盘旋绕飞",[])
    result=r._evaluate_track_against_query(c,0,parsed,{},1.)
    assert result["complete"] and result["assigned"]["e1"]["start_rel_t"] == 500.


def test_duration_order_is_preserved_after_applying_bounds():
    tracks=[track("loud"),track("long")]
    sem=[{"planar_segments":[dict(label="盘旋绕飞",start_rel_t=0.,end_rel_t=b,duration_s=b,confidence=conf)]}
         for b,conf in [(700.,.99),(900.,.55)]]
    c=r.TrackCorpusIndex(tracks,sem,r.TrackSpatialIndex(tracks))
    q={"样本编号":"union", "文本查询":"至少10分钟的盘旋绕飞，按累计时长降序","top_k":1}
    assert r.retrieve_for_question(q,c,simulate=True)["结果"][0]["航迹编号"]=="long"


def test_negative_regions_and_observed_windows_do_not_bleed():
    parsed=p._lexical_query("途经区域甲，避开区域乙和区域丙",["区域甲","区域乙","区域丙"])
    assert {r.region_id for r in parsed.region_relations if r.relation=="not_pass_through"} == {"区域乙","区域丙"}
    spec=p.ParsedRetrievalQuery(region_relations=[
        p.RegionRelationSpec(region_id=rid,relation="dwell_enter_offset_before_overlap_start")
        for rid in ["区域甲","区域乙"]])
    p._apply_sanity_guards(spec,"进入区域甲的观测区间应符合要求；进入区域乙的时间点另计",["区域甲","区域乙"])
    assert [r.observed_window for r in spec.region_relations] == [True,False]


def test_speed_equal_to_cap_is_legal():
    regions={"a":{"visits":[],"speed_max":{"value":100.,"time_rel":20.},
                  "speed_violation_intervals_rel":[(0.,20.)],"rules":{"speed_max":100.}}}
    result=list(a._region_clause_checks("区域a速度最大值出现时刻处于速度超限时间窗之内",regions))
    assert len(result)==1 and not result[0][0]

def test_tied_scalar_options_show_trends_without_planar_leakage():
    evidence={"min_cost_options":["X","Y"],
              "parsed_option_sequences":{"X":["速度保持","加速"],"Y":["速度保持","减速"]}}
    view=a._single_contrast(track(),"spd",evidence)
    assert view["differing_stages"]=={"2":{"X":"加速","Y":"减速"}}
    assert "spd_slope_ms2" in view["columns"] and "straightness" not in view["columns"]
    assert all(abs(row[-1])<1e-8 for row in view["observations"])
    missing=a._single_contrast(track(speed=np.nan),"spd",evidence)
    assert all(row[-1] is None for row in missing["observations"])
    evidence["min_cost_options"]=["X"]
    assert not a._single_contrast(track(),"spd",evidence)
