"""Transport-level regression tests for failing Task 1 MCQ completions."""
from pathlib import Path
import io
import json
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import task1_solver as solver
import llm_client as client
from common import read_jsonl
from neural_segmenter import TrajectorySegmenter


@pytest.fixture(scope="module")
def sample():
    """Use a purely synthetic 1B sequence question with real model evidence."""
    import numpy as np
    t = np.linspace(0.0, 600.0, 61)
    pts = [
        {"时间戳": float(ti), "经度": 116.0 + 0.001 * i, "纬度": 39.0,
         "高度": float(2000.0 + (1000.0 * ti / 300.0 if ti <= 300 else 1000.0)),
         "速度": 120.0}
        for i, ti in enumerate(t)
    ]
    q = {
        "样本编号": "synth_1b_01",
        "航迹数据": {"航迹编号": "synth_trk_01", "起始时间": "2025-05-01T08:00:00Z", "点位序列": pts},
        "文本指令": "判断该航迹高度层变化序列：\nA. 爬升-巡航保持\nB. 下降-巡航保持\nC. 巡航保持-爬升\nD. 爬升-巡航保持（备选）",
    }
    seg = TrajectorySegmenter(device="cpu")
    track = solver.clean_track_from_json(q["航迹数据"])
    sem = seg.segment_track(track)
    kind, _, _ = solver.build_task1_evidence(q, track, sem)
    assert kind == "1B"
    return q, track, sem
    q = qs[42]
    track = solver.clean_track_from_json(q["航迹数据"])
    sem = seg.segment_track(track)
    kind, _, _ = solver.build_task1_evidence(q, track, sem)
    assert kind == "1B"
    return q, track, sem


@pytest.fixture
def transport(monkeypatch, sample):
    """Mock only the HTTP transport and keep parsing, deadlines and strict mode active."""
    q, track, sem = sample
    calls = []
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost/v1")
    monkeypatch.setenv("LLM_MODEL", "tclf90/Qwen3.5-9B-AWQ")
    monkeypatch.setenv("LLM_API_KEY", "fixture")
    monkeypatch.setenv("B01_STRICT_NO_FALLBACK", "1")
    monkeypatch.setenv("B01_CHOICE_SCHEMA", "1")
    monkeypatch.setattr(client, "_supports_chat_template_kwargs", {})
    deadlines = []
    original = client._request_content

    def observe(*args, **kwargs):
        deadlines.append(kwargs["deadline"])
        return original(*args, **kwargs)

    def run(replies):
        def respond(req, timeout):
            calls.append(json.loads(req.data))
            item = replies.pop(0)
            if isinstance(item, Exception):
                raise item
            return io.BytesIO(json.dumps({"choices":[{"message":{"content":item}}]}).encode())
        monkeypatch.setattr(client, "urlopen", respond)
        return solver.solve_task1_sample(q, None, precomputed_track=track, precomputed_sem=sem, simulate=False)
    monkeypatch.setattr(client, "_request_content", observe)
    return run, calls, deadlines


def test_two_invalid_json_replies_trigger_fresh_choice(transport):
    run, calls, deadlines = transport
    result = run(['{"analysis":"truncated', "still broken", '{"answer":"C"}'])
    assert result["结果"] == "C" and not result["_meta"]["used_fallback"]
    assert len(calls)==3 and len(set(deadlines))==1
    assert calls[-1]["messages"][1] == calls[0]["messages"][1]
    assert len(calls[-1]["messages"]) == 2
    assert "analysis" not in calls[-1]["messages"][0]["content"]
    assert calls[-1]["chat_template_kwargs"] == {"enable_thinking":False}
    assert "response_format" not in calls[-1]
    schema=calls[1]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["answer"]["enum"]==list("ABCD")


def test_unsupported_schema_allows_plain_choice(transport):
    run,calls,deadlines=transport
    rejected=client.HTTPError("fixture",400,"unsupported",{},io.BytesIO(b"response_format unsupported"))
    out=run(["empty",rejected,"B"])
    assert out["结果"]=="B" and len(calls)==3 and len(set(deadlines))==1
    assert "response_format" not in calls[-1]


@pytest.mark.parametrize("bad",['<think>D</think>',"B or C",'{"answer":"D","answer":"A"}',
                                 '{"answer":"C"} {"answer":"D"}','{"answer":"B"', '{"answer":null}',""])
def test_invalid_or_ambiguous_retries_still_fail_strictly(transport,bad):
    run,calls,deadlines=transport
    with pytest.raises(RuntimeError, match="1B"):
        run(["bad",bad,bad])
    assert len(calls)==3 and len(set(deadlines))==1


def test_normal_and_generic_gateway(transport,monkeypatch):
    run,calls,_=transport
    monkeypatch.setenv("B01_CHOICE_SCHEMA","0")
    # v10: vote2 uses BCDA permutation where displayed "D" maps back to original "A";
    # if DP/cost disagrees with mock "A", force_third may run a 3rd verification call.
    assert run(['{"answer":"A"}','{"answer":"D"}','{"answer":"C"}'])["结果"]=="A" and len(calls) in (2, 3)
    assert run(['{"answer":"unknown"}','{"answer":"D"}'])["结果"]=="D"
    assert all("response_format" not in c for c in calls)

