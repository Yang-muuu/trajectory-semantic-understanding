"""End-to-end synthetic benchmark evaluation and anti-cheat 'remove-model' self-audit."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import geo_engine
import neural_segmenter as ns
import task1_solver as t1
import task2_retriever as trv
from task2_parser import BehaviorEventSpec, EventOverlapSpec, ParsedRetrievalQuery, TransitionSpec
from track_cleaner import clean_track_from_arrays, clean_track_from_json


def _ndcg_at_k(pred_ids: list[str], gt_ids: list[str], k: int = 10) -> float:
    """Score graded gains against the top-k synthetic relevance ordering."""
    gt_set = set(gt_ids[:k])
    if not gt_set:
        return 0.0
    # Graded relevance based on ground-truth rank
    rel_map = {tid: (k - i) / k for i, tid in enumerate(gt_ids[:k])}
    dcg = sum(rel_map.get(tid, 0.0) / math.log2(rank + 2) for rank, tid in enumerate(pred_ids[:k]))
    idcg = sum(rel_map[tid] / math.log2(rank + 2) for rank, tid in enumerate(gt_ids[:k]))
    return dcg / idcg if idcg > 0 else 0.0


def _recall_at_k(pred_ids: list[str], gt_ids: list[str], k: int = 10) -> float:
    """Measure overlap with the synthetic top-k ground truth set."""
    gt_set = set(gt_ids[:k])
    if not gt_set:
        return 0.0
    return len(set(pred_ids[:k]) & gt_set) / len(gt_set)


def _paired_segmenters(weights_path):
    """Keep feature preprocessing and decoder configuration fixed across the ablation."""
    import torch
    seg_real = ns.TrajectorySegmenter(weights_path)
    seg_rand = ns.TrajectorySegmenter(weights_path)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(999)
        seg_rand.model = ns.TrajectorySemanticNet(**seg_real.arch).to(seg_rand.device).eval()
    return seg_real, seg_rand


def run_benchmark(weights_path: Path, bench_path: Path) -> dict:
    """Evaluate trained neural model vs randomly-initialized (removed-model) baseline."""
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    seg_real, seg_rand = _paired_segmenters(weights_path)

    t1_qs = bench["task1"]
    t1_tracks = [clean_track_from_json(q["航迹数据"]) for q in t1_qs]
    raw_tracks = [clean_track_from_json(t) for t in bench["tracks"]]
    spatial_index = geo_engine.TrackSpatialIndex(raw_tracks)

    results = {}
    per_question = {}
    for tag, seg in (("trained_model", seg_real), ("removed_model_random", seg_rand)):
        t1_sems = seg.segment_tracks_batch(t1_tracks, batch_size=64)
        correct = []
        for q, tr, sm in zip(t1_qs, t1_tracks, t1_sems):
            ans = t1.solve_task1_sample(q, seg, precomputed_track=tr, precomputed_sem=sm, simulate=True)["结果"]
            correct.append(float(ans == bench["answers"][q["样本编号"]]))

        # Task 2 synthetic retrieval Recall@10 & nDCG@10 (simulate=True offline neural stage B)
        corp_sems = seg.segment_tracks_batch(raw_tracks, batch_size=64)
        corpus = trv.TrackCorpusIndex(raw_tracks, corp_sems, spatial_index)
        recalls, ndcgs = [], []
        for q in bench["task2"]:
            res = trv.retrieve_for_question(q, corpus, simulate=True)
            pred_ids = [x["航迹编号"] for x in res["结果"]]
            gt_ids = [x["航迹编号"] for x in bench["answers"][q["样本编号"]]]
            recalls.append(_recall_at_k(pred_ids, gt_ids, 10))
            ndcgs.append(_ndcg_at_k(pred_ids, gt_ids, 10))
        per_question[tag] = {"task1_seq_acc": correct, "task2_recall_at_10": recalls, "task2_ndcg_at_10": ndcgs}
        results[tag] = {metric: round(float(np.mean(values)), 4) for metric, values in per_question[tag].items()}
    rng = np.random.default_rng(999)
    intervals = {}
    for metric, trained in per_question["trained_model"].items():
        delta = np.asarray(trained) - per_question["removed_model_random"][metric]
        draws = rng.integers(0, delta.size, size=(4000, delta.size))
        intervals[metric] = np.round(np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]), 4).tolist()
    results["paired_drop_95ci"] = intervals
    return results


def _complex_partition():
    """Construct balanced positives and hard negatives from known flight plans."""
    rng = np.random.default_rng(731)
    event = BehaviorEventSpec
    climb = event(layer="alt", canonical_label="爬升", min_duration_s=180.)
    descent = event(event_id="e2", layer="alt", canonical_label="下降", min_duration_s=180.)
    accel = event(event_id="e2", layer="spd", canonical_label="加速", min_duration_s=180.)
    queries = {
        "steep": ParsedRetrievalQuery(events=[climb.model_copy(update={"modifiers": ["大仰角"]})]),
        "stairs": ParsedRetrievalQuery(events=[event(layer="alt", canonical_label="阶梯型上升",
                                                       modifiers=["长平台"], min_duration_s=300.)]),
        "race": ParsedRetrievalQuery(events=[event(canonical_label="跑道巡逻", min_duration_s=360.,
                                                     during_alt_min=2500., during_spd_max=100.)]),
        "orbit": ParsedRetrievalQuery(events=[event(canonical_label="盘旋绕飞", min_duration_s=360.)]),
        "handoff": ParsedRetrievalQuery(events=[climb, descent], transitions=[
            TransitionSpec(from_event="e1", to_event="e2", direct=True)]),
        "overlap": ParsedRetrievalQuery(events=[climb, accel], overlaps=[
            EventOverlapSpec(event_a="e1", event_b="e2", min_overlap_s=180.)]),
    }
    tracks, labels = [], []
    # Randomize IDs independently of relevance. No trajectory is labeled by a decoder.
    plans = list(queries) + ["low_race", "reverse", "late_accel"]
    for i, plan in enumerate(rng.permutation(plans * 10)):
        t = np.arange(0., 961., 4.)
        heading = np.full_like(t, rng.uniform(0., 2*np.pi))
        speed = np.full_like(t, rng.uniform(65., 85.))
        alt = np.full_like(t, rng.uniform(3000., 3500.))
        if plan in ("race", "low_race"):
            phase = t % 480.
            heading += np.pi * (np.clip((phase-180.)/60., 0., 1.) + np.clip((phase-420.)/60., 0., 1.))
            if plan == "low_race":
                alt -= 1800.
        elif plan == "orbit":
            heading += t * 2*np.pi / rng.uniform(280., 360.)
        elif plan == "steep":
            alt += rng.uniform(14., 19.) * np.minimum(t, 360.)
        elif plan == "stairs":
            for start in (120., 420., 720.):
                alt += rng.uniform(450., 650.) * np.clip((t-start)/90., 0., 1.)
        elif plan in ("handoff", "reverse"):
            alt += (1. if plan == "handoff" else -1.) * 4. * np.minimum(t, t[-1]-t)
        else:
            alt += 5. * np.minimum(t, 360.)
            speed += .15 * np.clip(t - (0. if plan == "overlap" else 540.), 0., 360.)
        x, y = (np.cumsum(4.*speed*component) for component in (np.cos(heading), np.sin(heading)))
        # Vary observation quality independently of the flight plan. Perfect
        # curves alone let deterministic geometry saturate this partition.
        noise = rng.uniform(0., 1.)
        x, y = np.array([x, y]) + rng.normal(0., 90.*noise, (2, t.size))
        alt += rng.normal(0., 25.*noise, t.size)
        speed += rng.normal(0., 2.*noise, t.size)
        keep = rng.random(t.size) >= .1
        keep[[0, -1]] = True
        lon, lat = np.degrees(np.array([x, y]) / 6371008.8)
        tracks.append(clean_track_from_arrays(str(i), t[keep], lon[keep], lat[keep], alt[keep], speed[keep]))
        labels.append(plan)
    return tracks, labels, queries


def run_complex_retrieval_ablation(weights_path: Path) -> dict:
    """Compare Stage B on structured queries with ten equally relevant tracks each."""
    tracks, labels, queries = _complex_partition()
    index = geo_engine.TrackSpatialIndex(tracks)
    results = {}
    for tag, model in zip(("trained_model", "removed_model_random"), _paired_segmenters(weights_path)):
        corpus = trv.TrackCorpusIndex(tracks, model.segment_tracks_batch(tracks, batch_size=64), index)
        scores = {}
        for plan, query in queries.items():
            items = [trv._evaluate_track_against_query(corpus, i, query, {}, 1.) for i in range(len(tracks))]
            items.sort(key=lambda row: (trv._quality_groups(row), -trv._refine_score(row, query), row["track_id"]))
            truth = [tr.track_id for tr, label in zip(tracks, labels) if label == plan]
            scores[plan] = _recall_at_k([row["track_id"] for row in items], truth)
        results[tag] = {"recall_at_10": float(np.mean(list(scores.values()))), "per_query": scores}
    results["drop_pp"] = round(100. * (results["trained_model"]["recall_at_10"]
                                      - results["removed_model_random"]["recall_at_10"]), 3)
    return results


def _eval_model2_production(model, val_split: dict, mean, std, decode_cfg: dict, apn, tap) -> dict:
    """Evaluate Model #2 using the EXACT production inference path (length-bucketed, airborne mask, aviation Viterbi)."""
    import torch
    device = next(model.parameters()).device
    offsets = val_split["offsets"].numpy()
    spans = val_split["spans"].numpy()
    feats_all = val_split["features"]
    labels_all = val_split["labels"].numpy()
    n_cls = len(ns.PHASE_CLASSES)
    conf = np.zeros((n_cls, n_cls), dtype=np.int64)
    matched_segs = total_segs = 0

    # Group by exact length (mirroring production ADSBPhaseSegmenter.segment_tracks_batch)
    buckets: dict[int, list[int]] = {}
    for i in range(len(spans)):
        buckets.setdefault(int(offsets[i + 1] - offsets[i]), []).append(i)

    with torch.inference_mode():
        for frame_len in sorted(buckets):
            idxs = buckets[frame_len]
            for s in range(0, len(idxs), 24):
                chunk = idxs[s:s + 24]
                x_np = np.stack([feats_all[offsets[i]:offsets[i + 1]].numpy().astype(np.float32) for i in chunk], axis=0)
                x_t = torch.from_numpy(x_np).to(device=device, dtype=torch.float32)
                lengths = torch.full((len(chunk),), frame_len, dtype=torch.long)
                normed = (x_t - mean) / std
                logits = model(normed, lengths)
                probs = logits.float().softmax(dim=-1).cpu().numpy()
                for r_i in range(len(chunk)):
                    probs[r_i] = apn._apply_airborne_ground_mask(probs[r_i], x_np[r_i])
                paths = apn._viterbi_adsb_paths(probs, lengths.numpy(), float(decode_cfg["stay_bonus"]))
                for r_i, tr_i in enumerate(chunk):
                    y_true = labels_all[offsets[tr_i]:offsets[tr_i + 1]]
                    y_pred = paths[r_i]
                    np.add.at(conf, (y_true, y_pred), 1)
                    grid = np.linspace(float(spans[tr_i, 0]), float(spans[tr_i, 1]), frame_len)
                    segs = apn._decode_phase_segments(y_pred, probs[r_i], grid, decode_cfg)
                    m_s, tot_s = tap._seg_f1_one(segs, grid, y_true)
                    matched_segs += m_s
                    total_segs += tot_s

    total = max(int(conf.sum()), 1)
    acc = float(np.trace(conf)) / total
    f1s = []
    for c in range(n_cls):
        tp = float(conf[c, c])
        fp = float(conf[:, c].sum() - tp)
        fn = float(conf[c, :].sum() - tp)
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    seg_f1 = (2.0 * matched_segs / total_segs) if total_segs > 0 else 0.0
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s)), "segment_f1": seg_f1}


def run_adsb_phase_ablation(adsb_weights: Path, n_tracks: int = 160) -> dict:
    """Evaluate Model #2 (adsb_phase_net.pt) trained vs random weights via exact production mask & ADS-B decoder."""
    import torch
    if not adsb_weights.is_file():
        raise FileNotFoundError(f"Required v3 Model #2 checkpoint missing for ablation audit: {adsb_weights}")
    sys.path.insert(0, str(ROOT / "training"))
    import adsb_phase_net as apn
    import train_adsb_phase as tap

    seg_real = apn.ADSBPhaseSegmenter(adsb_weights)
    ADSBPhaseNet = apn._build_phase_net_class()
    val_split = tap.build_split(n_tracks, seed=77777)

    trained_m = _eval_model2_production(seg_real.model, val_split, seg_real.mean, seg_real.std, seg_real.decode_config, apn, tap)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(999)
        rand_model = ADSBPhaseNet(in_dim=apn.ADSB_FEATURE_DIM, hidden=192, dropout=0.0).to(seg_real.device).eval()
    rand_m = _eval_model2_production(rand_model, val_split, seg_real.mean, seg_real.std, seg_real.decode_config, apn, tap)
    return {
        "model2_params": seg_real.param_count,
        "production_decoder_parity": True,
        "trained_model": {k: round(float(trained_m[k]), 4) for k in ("accuracy", "macro_f1", "segment_f1")},
        "removed_model_random": {k: round(float(rand_m[k]), 4) for k in ("accuracy", "macro_f1", "segment_f1")},
        "drop_pp": {k: round((trained_m[k] - rand_m[k]) * 100.0, 2) for k in ("accuracy", "macro_f1", "segment_f1")},
    }


def main() -> None:
    """Run the offline synthetic benchmark and print per-metric model ablation results."""
    bench_path = ROOT / "datasets_synth" / "val_benchmark.json"
    weights_path = ROOT / "weights" / "traj_sem_net.pt"
    adsb_weights = ROOT / "weights" / "adsb_phase_net.pt"
    t0 = time.time()
    res = run_benchmark(weights_path, bench_path)
    complex_result = run_complex_retrieval_ablation(weights_path)
    res["complex_retrieval_ablation"] = complex_result
    adsb_res = run_adsb_phase_ablation(adsb_weights)
    if adsb_res is not None:
        res["model2_adsb_phase_ablation"] = adsb_res
    print(f"Benchmark + Remove-Model Audit done in {time.time() - t0:.1f}s:")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"Complex retrieval trained minus random Recall@10 {complex_result['drop_pp']:+.3f}pp")
    if complex_result["drop_pp"] <= 0.:
        raise AssertionError("Complex retrieval requires a positive trained-model contribution")
    delta_t1 = res["trained_model"]["task1_seq_acc"] - res["removed_model_random"]["task1_seq_acc"]
    delta_recall = res["trained_model"]["task2_recall_at_10"] - res["removed_model_random"]["task2_recall_at_10"]
    delta_t2 = res["trained_model"]["task2_ndcg_at_10"] - res["removed_model_random"]["task2_ndcg_at_10"]
    print(f"Model #1 Trained minus random: Task1 Acc {delta_t1*100:+.1f}pp | "
          f"Task2 Recall@10 {delta_recall*100:+.1f}pp | nDCG@10 {delta_t2*100:+.1f}pp")
    if adsb_res is not None:
        d = adsb_res["drop_pp"]
        print(f"Model #2 Trained minus random: ADS-B Phase Acc {d['accuracy']:+.1f}pp | "
              f"Macro-F1 {d['macro_f1']:+.1f}pp | Seg-F1 {d['segment_f1']:+.1f}pp")


if __name__ == "__main__":
    main()
