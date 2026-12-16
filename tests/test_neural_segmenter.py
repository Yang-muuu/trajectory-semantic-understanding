"""V3 regressions for physical windows, decoding, synthetic truth and inference."""

import itertools
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training import synth_generator as synth
import neural_segmenter as ns
from track_cleaner import clean_track_from_arrays


def track(n=61, dt=5.):
    """Construct a straight flight at 100 m/s with a known altitude staircase."""
    t = np.arange(n)*dt
    alt = 500. + 200.*(t >= 80.) + 300.*(t >= 180.)
    x = np.degrees(t*100./6371008.8)
    return clean_track_from_arrays("fixture",t,x,np.zeros(n),alt,np.full(n,100.))


def test_feature_grid_and_physical_windows():
    """Check units, endpoint coverage, native-window geometry and masked readings."""
    c = track()
    c.alt[20], c.alt_valid[20] = np.nan, False
    c.spd[21], c.spd_valid[21] = np.nan, False
    grid, f = ns.extract_track_features(c)
    assert f.shape == (len(grid), ns.FEATURE_DIM) == (61, 86)
    assert f.dtype == np.float32 and np.isfinite(f).all()
    assert f[20,0] == pytest.approx(.07) and f[20,1] == 0.
    assert f[21,6] == pytest.approx(.4) and f[21,7] == 0.
    assert f[20,2] == f[20,3] == f[21,8] == f[21,9] == 0.
    np.testing.assert_allclose(f[:,13], grid/300., rtol=1e-6)
    assert f[30,14] == pytest.approx(1.) and np.all(f[30,15:18] == 0.)
    assert f[30,59] == 1.
    small, subsampled = ns.extract_track_grid_features(c,max_frames=7)
    np.testing.assert_allclose(small,np.linspace(0,300,7))
    np.testing.assert_allclose(subsampled, f[::10])
    empty_grid, empty = ns.extract_track_grid_features(track(0))
    assert empty.shape == (len(empty_grid), ns.FEATURE_DIM) == (0, 86)
    grid, one = ns.extract_track_grid_features(track(1))
    assert grid.tolist() == [0.] and np.isfinite(one).all()


def test_smoothed_geometric_features_ignore_single_step_heading_jitter():
    """Keep a straight ENU path with alternating 12-degree errors nearly straight."""
    t = np.arange(151)*8.
    angle = np.r_[0., np.deg2rad(12.)*np.where(np.arange(t.size - 1) % 2, 1., -1.)]
    lon, lat = np.degrees(np.cumsum(320.*np.array([np.cos(angle), np.sin(angle)]), axis=1)/6_371_008.8)
    c = clean_track_from_arrays("heading-jitter", t, lon, lat, np.full(t.size, 800.), np.full(t.size, 40.))
    g, x = ns.extract_track_grid_features(c)
    center = np.argmin(abs(g - 600.))
    straight, net, absolute, variance, aspect, closure = x[center, 14:56].reshape(7, 6)[-2]
    assert straight > .99 and abs(net) < .05 and absolute < .12
    assert variance >= 0. and aspect < .04 and closure == 0.


def test_scalar_windows_separate_quantized_ramps_stairs_and_oscillation():
    """Use fit, sustained plateaus and residual crossings at sparse sampling cadence."""
    c = track(61, 15.)
    t = c.rel_t
    ramp = np.round((550. + 2.*t) / 15.) * 15.
    stairs = 550. + 450.*(t // 225.)
    wave = 1400. + 170.*np.sin(2.*np.pi*t/150.)
    rows = []
    for heights in (ramp, stairs, wave):
        c.alt[:] = heights
        g, features = ns.extract_track_grid_features(c)
        rows.append(features[np.argmin(abs(g - 450.)), 76:81])
    smooth, stepped, periodic = rows
    assert smooth[1] > .98 and smooth[2] < .1 and smooth[3] == 0.
    assert stepped[2] > .85 and stepped[3] >= 2.
    assert periodic[4] > max(smooth[4], stepped[4])


def test_feature_extraction_speed():
    """Measure warmed extraction alone on both cadence regimes and one long ADS-B track."""
    rng = np.random.default_rng(76)
    tracks = [synth.generate_track(rng,domain=d).cleaned() for d in ("2025_sim","2026_adsb")*5]
    tracks.append(track(3560,16.))
    for c in tracks:
        ns.extract_track_grid_features(c)
    start = perf_counter()
    for _ in range(4):
        for c in tracks:
            ns.extract_track_grid_features(c)
    assert (perf_counter()-start)/(4*len(tracks)) < .003


def test_kinematics_and_window_semantics():
    """Check observed step heights and dominant labels over clipped intervals."""
    c = track()
    stats = ns.compute_segment_kinematics(c,0,300)
    assert stats["step_count_alt"] == 2 and stats["max_step_jump_alt"] == 300.
    assert stats["delta_alt"] == 500. and stats["climb_rate_mean"] == pytest.approx(500/300)
    assert stats["step_count_spd"] == 0 and stats["plateau_frac_spd"] == 1.
    assert stats["straightness"] == pytest.approx(1.)
    assert ns.compute_segment_kinematics(c,400,500)["mean_alt"] is None
    sem = {h+"_segments":[dict(label="A",start_rel_t=0.,end_rel_t=40.),
                          dict(label="B",start_rel_t=40.,end_rel_t=80.),
                          dict(label="A",start_rel_t=80.,end_rel_t=120.)] for h in ns.HEADS}
    s = ns.summarize_window_semantics(sem,10,100)["alt"]
    assert s["dominant_label"] == "A" and [i["duration_s"] for i in s["intervals"]] == [30,40,20]
    assert ns.summarize_window_semantics(sem,40,40)["spd"]["dominant_label"] == "B"


def test_viterbi_and_duration_merging():
    """Compare DP with exhaustive scoring and merge a confident short run by its emissions."""
    rng = np.random.default_rng(615)
    p = rng.dirichlet([1,1,1],size=6)
    for bonus in (2.5,-.8):
        path = ns._viterbi_paths(p[None],np.array([6]),bonus)[0]
        def score(states):
            """Score one complete state path in log-probability space."""
            return np.log(p[np.arange(6),states]).sum()+bonus*np.sum(np.diff(states)==0)
        assert score(path) == pytest.approx(max(score(s) for s in itertools.product(range(3),repeat=6)))
    p = np.vstack((np.tile([.998,.001,.001],(6,1)), [.001,.009,.99], np.tile([.001,.998,.001],(6,1))))
    grid = np.arange(len(p))*10.
    result = ns.viterbi_decode_segments(p,grid,("A","B","C"),stay_bonus=0,min_duration_s=40)
    assert [s["label"] for s in result] == ["A","B"]
    assert result[0]["end_rel_t"] == result[1]["start_rel_t"] == 55.
    assert sum(s["duration_s"] for s in result) == grid[-1]
    assert all(s["second_label"] != s["label"] for s in result)
    p[7:] = [.998,.001,.001]
    assert len(ns.viterbi_decode_segments(p,grid,("A","B","C"),0,40)) == 1


def test_phase_decoder_keeps_short_terminal_and_initial_phases_on_long_flights():
    """Keep strongly observed short flight phases despite long total duration."""
    grid = np.arange(501)*20.
    truth = np.full(grid.size, 4)
    truth[:4], truth[4:7], truth[-8:-4], truth[-4:] = 1, 2, 6, 7
    p = np.full((grid.size, len(ns.PHASE_CLASSES)), .001)
    p[np.arange(len(grid)), truth] = .993
    path = ns._viterbi_paths(p[None], np.array([len(grid)]), ns.DECODE_CONFIG["stay_bonus"])[0]
    segments = ns._decode_head_segments(path, p, grid, "phase", ns.DECODE_CONFIG)
    assert [s["label"] for s in segments] == ["滑行", "起飞", "航路巡航", "进近", "着陆"]
    assert [s["duration_s"] for s in segments if s["label"] != "航路巡航"] == [70., 60., 80., 70.]


def test_synthetic_domains_truth_and_questions():
    """Exercise every label, both corruption processes, and independently verify benchmark answers."""
    rng = np.random.default_rng(42)
    corpus = [synth.generate_track(rng,str(i)) for i in range(60)]
    duplicate = synth.generate_track(np.random.default_rng(42),"0")
    np.testing.assert_equal(corpus[0].observations,duplicate.observations)
    for j,names in enumerate(ns.HEADS.values()):
        assert set(np.concatenate([s.labels[:,j] for s in corpus])) == set(range(len(names)))
    for s in corpus:
        t = s.observations[:,0]
        if s.domain == "2025_sim":
            assert len(np.unique(t)) < len(t) and (np.diff(t)<0).any()
            assert 60 <= round(s.edges[-1], 8) <= 3600
            assert np.all((np.diff(np.unique(t)) >= 6. - 1e-8) & (np.diff(np.unique(t)) <= 15. + 1e-8))
        else:
            assert (np.diff(t) > 0).all()
            assert 1800 <= round(s.edges[-1], 8) <= 16000
            assert np.all((np.diff(t) >= 3. - 1e-8) & (np.diff(t) <= 24. + 1e-8))
        np.testing.assert_equal(s.grid_labels((s.edges[:-1]+s.edges[1:])/2),s.labels)
        assert s.labels.shape == (len(s.edges)-1, 4)
    assert any(np.array_equal(s.labels[:, 3], [0, 1, 2, 3, 4, 5, 6, 7, 1, 0]) for s in corpus if len(s.labels) == 10)
    assert any(np.all(s.labels[:, 3] == 6) and s.labels[-1, 0] == 0 for s in corpus if len(s.labels) == 2)
    assert any(np.isnan(s.observations[:,3:5]).any() for s in corpus if s.domain == "2026_adsb")
    bench = synth.make_benchmark(corpus[:16],rng)
    assert (len(bench["task1"]),len(bench["task2"]),len(bench["answers"])) == (100,40,140)
    q = bench["task2"][0]
    ranked = sorted(corpus[:16],key=lambda s:(-np.diff(s.edges)[s.labels[:,0]==0].sum(),s.track_id))
    assert [r["航迹编号"] for r in bench["answers"][q["样本编号"]]] == [s.track_id for s in ranked[:q["top_k"]]]
    for i,q in enumerate(bench["task1"]):
        s = corpus[int(q["航迹数据"]["航迹编号"])]
        names = list(ns.HEADS.values())[i%3]
        truth = " → ".join(names[k] for k,_ in itertools.groupby(s.labels[:,i%3]))
        answer = bench["answers"][q["样本编号"]]
        assert answer+". "+truth in q["文本指令"].splitlines()


@pytest.fixture
def torch_cpu():
    """Keep small CPU model tests single-threaded and restore the caller's thread count."""
    import torch

    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield torch
    finally:
        torch.set_num_threads(prev)


def test_forward_parameters_and_padding(torch_cpu):
    """Verify head widths, unit vectors and invariance to arbitrary padded values."""
    torch = torch_cpu
    model = ns.TrajectorySemanticNet().eval()
    assert 4_500_000 <= model.count_parameters() <= 5_800_000
    x = torch.randn(2,19,ns.FEATURE_DIM)
    with torch.inference_mode():
        pred = model(x,[7,19])
        single = model(x[:1,:7])
    for key,width in (("alt",6),("spd",6),("planar",10),("phase",8),("embedding",128)):
        assert pred[key].shape == (2,19,width)
        torch.testing.assert_close(single[key][0],pred[key][0,:7],atol=2e-5,rtol=2e-5)
    torch.testing.assert_close(pred["embedding"].norm(dim=-1),torch.ones(2,19))
    torch.testing.assert_close(pred["track_embedding"].norm(dim=-1),torch.ones(2))
    torch.testing.assert_close(pred["track_embedding"][0],single["track_embedding"][0],atol=2e-5,rtol=2e-5)


def test_checkpoint_roundtrip(torch_cpu,tmp_path):
    """Reload strict local weights and compare batched probabilities with direct unpadded inference."""
    torch = torch_cpu
    model = ns.TrajectorySemanticNet().eval()
    path = tmp_path/"weights.pt"
    mean, std = torch.linspace(0,.2,ns.FEATURE_DIM), torch.full((ns.FEATURE_DIM,),2.)
    torch.save(dict(model_state_dict=model.state_dict(),feat_mean=mean,feat_std=std,
                    feature_dim=ns.FEATURE_DIM,config={}),path)
    segmenter = ns.TrajectorySegmenter(path,device="cpu")
    c = track(18)
    batch = segmenter.segment_tracks_batch([track(0),c,track(35)],keep_frame_probs=True)
    assert batch[0]["alt_segments"] == [] and batch[0]["alt_probs"].shape == (0,6)
    assert batch[0]["phase_segments"] == [] and batch[0]["phase_probs"].shape == (0,8)
    assert not batch[0]["track_embedding"].any()
    grid, features = ns.extract_track_grid_features(c)
    with torch.inference_mode():
        out = model((torch.from_numpy(features)[None]-mean)/std)
    for head in ns.HEADS:
        np.testing.assert_allclose(batch[1][head+"_probs"],out[head][0].softmax(-1).numpy(),atol=3e-6)
    np.testing.assert_array_equal(batch[1]["grid_t"],grid)
    assert np.linalg.norm(batch[1]["track_embedding"]) == pytest.approx(1.)
    result = segmenter.segment_track(c)
    assert "grid_t" not in result
    assert result["phase_segments"]
    assert set(result["phase_segments"][0]) == set(result["planar_segments"][0])
    assert all(s["label"] in ns.PHASE_CLASSES for s in result["phase_segments"])
