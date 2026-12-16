"""Reproducible component ablation & missing-rate stress benchmark on pure synthetic trajectories.

Run from the repository root:
    python experiments/run_component_ablations.py --out experiments/results_component_ablations.json
Optional comparison against historical v8 checkpoint (if available locally):
    python experiments/run_component_ablations.py --v8-weights /path/to/traj_sem_net_v8.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "training", ROOT / "scripts", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import adsb_phase_net as apn
import consistency_audit as ca
import geo_engine
import neural_segmenter as ns
import physics_segmenter as ps
import synth_generator as sg
import task1_solver as t1
import task2_retriever as trv
import train_adsb_phase as tap
import track_cleaner as tc
from track_cleaner import CleanTrack, clean_track_from_arrays, clean_track_from_json


def _param_breakdown(model: torch.nn.Module, head_prefixes: tuple[str, ...]) -> dict:
    total = backbone = readout = 0
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        if any(name.startswith(pref) for pref in head_prefixes):
            readout += n
        else:
            backbone += n
    assert backbone + readout == total
    return {"backbone": backbone, "readout": readout, "total": total}


def _segment_f1_from_paths(pred_path: np.ndarray, true_path: np.ndarray, iou_thr: float = 0.5) -> tuple[int, int]:
    """Compute segment-level IoU>=0.5 matched count and total count (pred + true)."""
    def _spans(arr):
        if len(arr) == 0:
            return []
        out = []
        s = 0
        for i in range(1, len(arr) + 1):
            if i == len(arr) or arr[i] != arr[s]:
                out.append((int(arr[s]), s, i))
                s = i
        return out

    p_spans = _spans(pred_path)
    t_spans = _spans(true_path)
    used = set()
    matched = 0
    for pl, pa, pb in p_spans:
        best_j, best_iou = -1, 0.0
        for j, (tl, ta, tb) in enumerate(t_spans):
            if j in used or tl != pl:
                continue
            inter = max(0, min(pb, tb) - max(pa, ta))
            union = max(pb, tb) - min(pa, ta)
            iou = inter / union if union > 0 else 0.0
            if iou >= iou_thr and iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0:
            used.add(best_j)
            matched += 1
    return matched, len(p_spans) + len(t_spans)


def _eval_paths_against_truth(pred_paths: dict[str, list[np.ndarray]], true_paths: dict[str, list[np.ndarray]]) -> dict:
    summary = {}
    macro_list, seg_list = [], []
    for head, classes in ns.HEADS.items():
        if head not in pred_paths:
            continue
        n_cls = len(classes)
        conf = np.zeros((n_cls, n_cls), dtype=np.int64)
        matched = total_s = 0
        for yp, yt in zip(pred_paths[head], true_paths[head], strict=True):
            np.add.at(conf, (yt, yp), 1)
            m, tot = _segment_f1_from_paths(yp, yt)
            matched += m
            total_s += tot
        acc = float(np.trace(conf)) / max(int(conf.sum()), 1)
        f1s = []
        for c in range(n_cls):
            tp = float(conf[c, c])
            denom = float(conf[:, c].sum() + conf[c, :].sum())
            if conf[c, :].sum() > 0:
                f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
        mf1 = float(np.mean(f1s)) if f1s else 0.0
        sf1 = (2.0 * matched / total_s) if total_s > 0 else 0.0
        summary[head] = {"accuracy": round(acc, 4), "macro_f1": round(mf1, 4), "segment_f1": round(sf1, 4)}
        macro_list.append(mf1)
        seg_list.append(sf1)
    summary["avg_macro_f1"] = round(float(np.mean(macro_list)), 4)
    summary["avg_segment_f1"] = round(float(np.mean(seg_list)), 4)
    return summary


def _raw_uncleaned_track(st: sg.SyntheticTrack) -> CleanTrack:
    """Bypass position/time-jump/Hampel outlier rejection while keeping identical ENU/rate pipeline."""
    from unittest.mock import patch
    t, lon, lat, alt, spd, _ = st.observations.T
    with patch.object(tc, "_position_outliers", side_effect=lambda tm, lo, la, **kw: ~(np.isfinite(lo) & np.isfinite(la))), \
         patch.object(tc, "_adaptive_excursions", side_effect=lambda tm, lo, la, sp: np.zeros(len(tm), dtype=bool)), \
         patch.object(tc, "_time_jump_outliers", side_effect=lambda tm, lo, la, al, sp, po: np.zeros(len(tm), dtype=bool)), \
         patch.object(tc, "_measurement_outliers", side_effect=lambda tm, v, *a, **kw: np.zeros(len(tm), dtype=bool)), \
         patch.object(tc, "_moving_zero_outliers", side_effect=lambda tm, sp, sv, *a, **kw: np.zeros(len(tm), dtype=bool)):
        return clean_track_from_arrays(st.track_id, st.epoch + t, lon, lat, alt, spd)


def _predict_model1_paths(
    seg: ns.TrajectorySegmenter,
    tracks: list[CleanTrack],
    *,
    use_viterbi: bool = True,
    batch_size: int = 64,
) -> tuple[dict[str, list[np.ndarray]], list[np.ndarray], float]:
    """Run Model #1 batched inference and return per-head frame paths + grids + latency."""
    data = [ns.extract_track_grid_features(tr) for tr in tracks]
    grids = [g for g, _ in data]
    pred_paths: dict[str, list[np.ndarray]] = {h: [] for h in ns.HEADS}
    stay = float(seg.config.get("stay_bonus", ns.DECODE_CONFIG["stay_bonus"])) if use_viterbi else 0.0
    if seg.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(tracks), batch_size):
            chunk = data[offset : offset + batch_size]
            lengths = np.array([len(g) for g, _ in chunk])
            batch = torch.nn.utils.rnn.pad_sequence(
                [torch.from_numpy(f if len(f) else np.zeros((1, ns.FEATURE_DIM), np.float32)) for _, f in chunk],
                batch_first=True,
            ).to(seg.device)
            outputs = seg.model((batch - seg.mean) / seg.std, lengths.clip(1))
            for head in ns.HEADS:
                probs = outputs[head].float().softmax(-1).cpu().numpy()
                if use_viterbi:
                    paths = ns._viterbi_paths(probs, lengths, stay)
                else:
                    paths = probs.argmax(axis=-1)
                for row_i, length in enumerate(lengths):
                    pred_paths[head].append(paths[row_i, :length].astype(np.int64))
    if seg.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    return pred_paths, grids, elapsed_s


def _physics_paths_on_grids(tracks: list[CleanTrack], grids: list[np.ndarray]) -> dict[str, list[np.ndarray]]:
    """Project deterministic physics segments onto the same evaluation grid (alt/spd/planar)."""
    out: dict[str, list[np.ndarray]] = {h: [] for h in ("alt", "spd", "planar")}
    default_cls = {"alt": ns.ALT_CLASSES.index("巡航保持"), "spd": ns.SPD_CLASSES.index("速度保持"),
                   "planar": ns.PLANAR_CLASSES.index("直线飞行")}
    for tr, grid in zip(tracks, grids, strict=True):
        phys = ps.analyze_track_physics(tr)
        for head in ("alt", "spd", "planar"):
            cls_names = ns.HEADS[head]
            arr = np.full(len(grid), default_cls[head], dtype=np.int64)
            for seg in phys.get(head + "_segments", []):
                lbl = seg["label"]
                if lbl in cls_names:
                    idx = cls_names.index(lbl)
                    mask = (grid >= seg["start_rel_t"] - 1e-6) & (grid <= seg["end_rel_t"] + 1e-6)
                    arr[mask] = idx
            out[head].append(arr)
    return out


def _apply_dropout(st: sg.SyntheticTrack, drop_rate: float, rng: np.random.Generator) -> sg.SyntheticTrack:
    if drop_rate <= 0.0:
        return st
    obs = st.observations
    n = len(obs)
    if n <= 6:
        return st
    keep = rng.random(n) >= drop_rate
    # Preserve true chronological endpoints even when synthetic observations are shuffled.
    keep[int(np.argmin(obs[:, 0]))] = True
    keep[int(np.argmax(obs[:, 0]))] = True
    if keep.sum() < 4:
        order = np.argsort(obs[:, 0], kind="stable")
        keep[order[np.linspace(0, n - 1, 4, dtype=int)]] = True
    return sg.SyntheticTrack(
        track_id=st.track_id, domain=st.domain, epoch=st.epoch,
        observations=obs[keep].copy(), edges=st.edges, labels=st.labels,
    )


def _eval_model2_variants(adsb_weights: Path, n_tracks: int = 200) -> dict:
    seg = apn.ADSBPhaseSegmenter(adsb_weights)
    ADSBPhaseNet = apn._build_phase_net_class()
    val_split = tap.build_split(n_tracks, seed=77777)

    def _run(model, *, use_mask: bool, use_viterbi: bool) -> dict:
        device = next(model.parameters()).device
        offsets = val_split["offsets"].numpy()
        spans = val_split["spans"].numpy()
        feats_all = val_split["features"]
        labels_all = val_split["labels"].numpy()
        n_cls = len(ns.PHASE_CLASSES)
        conf = np.zeros((n_cls, n_cls), dtype=np.int64)
        matched = total_s = 0
        buckets: dict[int, list[int]] = {}
        for i in range(len(spans)):
            buckets.setdefault(int(offsets[i + 1] - offsets[i]), []).append(i)
        with torch.inference_mode():
            for flen in sorted(buckets):
                idxs = buckets[flen]
                for s in range(0, len(idxs), 24):
                    chunk = idxs[s : s + 24]
                    x_np = np.stack([feats_all[offsets[i]:offsets[i + 1]].numpy().astype(np.float32) for i in chunk], axis=0)
                    x_t = torch.from_numpy(x_np).to(device=device, dtype=torch.float32)
                    lengths = torch.full((len(chunk),), flen, dtype=torch.long)
                    probs = model((x_t - seg.mean) / seg.std, lengths).float().softmax(dim=-1).cpu().numpy()
                    if use_mask:
                        for ri in range(len(chunk)):
                            probs[ri] = apn._apply_airborne_ground_mask(probs[ri], x_np[ri])
                    if use_viterbi:
                        paths = apn._viterbi_adsb_paths(probs, lengths.numpy(), float(seg.decode_config["stay_bonus"]))
                    else:
                        paths = probs.argmax(axis=-1)
                    for ri, ti in enumerate(chunk):
                        yt = labels_all[offsets[ti]:offsets[ti + 1]]
                        yp = paths[ri]
                        np.add.at(conf, (yt, yp), 1)
                        grid = np.linspace(float(spans[ti, 0]), float(spans[ti, 1]), flen)
                        segs = apn._decode_phase_segments(yp, probs[ri], grid, seg.decode_config)
                        m, tot = tap._seg_f1_one(segs, grid, yt)
                        matched += m
                        total_s += tot
        acc = float(np.trace(conf)) / max(int(conf.sum()), 1)
        f1s = []
        for c in range(n_cls):
            tp = float(conf[c, c])
            denom = float(conf[:, c].sum() + conf[c, :].sum())
            f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
        return {
            "accuracy": round(acc, 4),
            "macro_f1": round(float(np.mean(f1s)), 4),
            "segment_f1": round((2.0 * matched / total_s) if total_s > 0 else 0.0, 4),
        }

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(999)
        rand_m = ADSBPhaseNet(in_dim=apn.ADSB_FEATURE_DIM, hidden=192, dropout=0.0).to(seg.device).eval()

    out = {
        "n_tracks": n_tracks,
        "params": _param_breakdown(seg.model, ("head", "classifier", "proj")),
        "full_production": _run(seg.model, use_mask=True, use_viterbi=True),
        "no_viterbi_argmax": _run(seg.model, use_mask=True, use_viterbi=False),
        "no_airborne_mask": _run(seg.model, use_mask=False, use_viterbi=True),
        "random_control": _run(rand_m, use_mask=True, use_viterbi=True),
    }
    seg.to_cpu()
    return out


def _eval_stage_b_component_ablations(seg: ns.TrajectorySegmenter) -> dict:
    """Ablate Stage B components on the 90-track x 6-family complex synthetic retrieval partition."""
    tracks, labels, queries = ca._complex_partition()
    index = geo_engine.TrackSpatialIndex(tracks)
    sems_full = seg.segment_tracks_batch(tracks, batch_size=64)

    def _score_queries(sems, q_map) -> dict:
        corpus = trv.TrackCorpusIndex(tracks, sems, index)
        per_q = {}
        for plan, q in q_map.items():
            items = [trv._evaluate_track_against_query(corpus, i, q, {}, 1.0) for i in range(len(tracks))]
            items.sort(key=lambda r: (trv._quality_groups(r), -trv._refine_score(r, q), r["track_id"]))
            truth = [tr.track_id for tr, lbl in zip(tracks, labels) if lbl == plan]
            per_q[plan] = round(ca._recall_at_k([r["track_id"] for r in items], truth, 10), 4)
        return {"recall_at_10": round(float(np.mean(list(per_q.values()))), 4), "per_query": per_q}

    # 1. Full Stage B
    res = {"full_stage_b": _score_queries(sems_full, queries)}

    # 2. Without deterministic physics fusion
    sems_no_phys = [dict(s, physics_segments={"alt_segments": [], "spd_segments": [], "planar_segments": []}) for s in sems_full]
    res["no_physics_fusion"] = _score_queries(sems_no_phys, queries)

    # 3. Without modifier kinematics (strip event modifiers)
    q_no_mod = {
        k: q.model_copy(update={"events": [e.model_copy(update={"modifiers": []}) for e in q.events]})
        for k, q in queries.items()
    }
    res["no_modifier_scoring"] = _score_queries(sems_full, q_no_mod)

    # 4. Without Allen temporal transitions / overlaps
    q_no_allen = {k: q.model_copy(update={"transitions": [], "overlaps": []}) for k, q in queries.items()}
    res["no_allen_relations"] = _score_queries(sems_full, q_no_allen)

    # 5. Random weights control (removed model)
    _, seg_rand = ca._paired_segmenters(ns.DEFAULT_WEIGHTS)
    sems_rand = seg_rand.segment_tracks_batch(tracks, batch_size=64)
    res["removed_model_random"] = _score_queries(sems_rand, queries)
    seg_rand.to_cpu()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v8-weights", type=Path, default=None, help="Optional historical v8 4.66M weights path")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/results_component_ablations.json")
    args = parser.parse_args()

    if args.v8_weights is not None and not args.v8_weights.is_file():
        raise FileNotFoundError(f"--v8-weights file not found: {args.v8_weights}")

    t_start = time.perf_counter()
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    seg_v9 = ns.TrajectorySegmenter(ns.DEFAULT_WEIGHTS)
    actual_dev = str(seg_v9.device)
    print(f"[ABLATION] HostGPU: {device_name} | ExecutionDevice: {actual_dev} | PyTorch {torch.__version__}", flush=True)
    m1_head_prefs = ("alt_head", "spd_head", "planar_head", "phase_head", "embed_head", "attention_score")
    m1_v9_params = _param_breakdown(seg_v9.model, m1_head_prefs)
    print("[ABLATION] Model #1 v9 params:", m1_v9_params, flush=True)

    # Generate independent held-out synthetic tracks (seed=202602, 400 tracks)
    rng = np.random.default_rng(202602)
    synth_400 = [sg.generate_track(rng, f"eval_{i:04d}", sg._draw_domain(rng)) for i in range(400)]
    clean_400 = [st.cleaned() for st in synth_400]
    raw_400 = [_raw_uncleaned_track(st) for st in synth_400]

    # Exp 1: Cleaning & outlier statistics + downstream Model #1 F1
    pos_out_frac = float(np.mean([tr.pos_outlier.mean() for tr in clean_400]))
    alt_miss_frac = float(np.mean([(~tr.alt_valid).mean() for tr in clean_400]))
    spd_miss_frac = float(np.mean([(~tr.spd_valid).mean() for tr in clean_400]))
    p_clean, grids_c, lat_c = _predict_model1_paths(seg_v9, clean_400, use_viterbi=True)
    # Align grid timestamps back to st.epoch using tr.start_epoch - st.epoch (zero clock-origin drift)
    truth_c = {
        h: [st.grid_labels(g + (tr.start_epoch - st.epoch))[:, hi] for st, tr, g in zip(synth_400, clean_400, grids_c)]
        for hi, h in enumerate(ns.HEADS)
    }
    m_clean = _eval_paths_against_truth(p_clean, truth_c)
    m_clean_3h = _eval_paths_against_truth({h: p_clean[h] for h in ("alt", "spd", "planar")}, {h: truth_c[h] for h in ("alt", "spd", "planar")})

    p_raw, grids_r, _ = _predict_model1_paths(seg_v9, raw_400, use_viterbi=True)
    truth_r = {
        h: [st.grid_labels(g + (tr.start_epoch - st.epoch))[:, hi] for st, tr, g in zip(synth_400, raw_400, grids_r)]
        for hi, h in enumerate(ns.HEADS)
    }
    m_raw = _eval_paths_against_truth(p_raw, truth_r)
    exp1_cleaning = {
        "n_tracks": len(synth_400),
        "flagged_pos_outlier_pct": round(100.0 * pos_out_frac, 3),
        "invalid_alt_pct": round(100.0 * alt_miss_frac, 3),
        "invalid_spd_pct": round(100.0 * spd_miss_frac, 3),
        "uncleaned_raw": m_raw,
        "full_cleaned": m_clean,
    }
    print("[EXP 1] Cleaning avg Macro-F1:", m_raw["avg_macro_f1"], "->", m_clean["avg_macro_f1"],
          "| Seg-F1:", m_raw["avg_segment_f1"], "->", m_clean["avg_segment_f1"], flush=True)

    # Exp 2: Model #1 capacity, Viterbi vs Argmax, Physics-only, Random control
    p_argmax, _, lat_argmax = _predict_model1_paths(seg_v9, clean_400, use_viterbi=False)
    m_argmax = _eval_paths_against_truth(p_argmax, truth_c)

    p_phys = _physics_paths_on_grids(clean_400, grids_c)
    m_phys = _eval_paths_against_truth(p_phys, {h: truth_c[h] for h in ("alt", "spd", "planar")})

    _, seg_rand = ca._paired_segmenters(ns.DEFAULT_WEIGHTS)
    p_rand, _, _ = _predict_model1_paths(seg_rand, clean_400, use_viterbi=True)
    m_rand = _eval_paths_against_truth(p_rand, truth_c)
    seg_rand.to_cpu()

    exp2_model1 = {
        "n_tracks": len(synth_400),
        "physics_only_3heads": m_phys,
        "model1_v9_3heads_reference": m_clean_3h,
        "model1_v9_11.91M_viterbi": {**m_clean, "params": m1_v9_params, "latency_ms_per_track": round(1000.0 * lat_c / len(clean_400), 3)},
        "model1_v9_11.91M_argmax": {**m_argmax, "params": m1_v9_params, "latency_ms_per_track": round(1000.0 * lat_argmax / len(clean_400), 3)},
        "model1_v9_random_control": m_rand,
    }
    if args.v8_weights is not None and args.v8_weights.is_file():
        seg_v8 = ns.TrajectorySegmenter(args.v8_weights)
        p_v8, _, lat_v8 = _predict_model1_paths(seg_v8, clean_400, use_viterbi=True)
        m_v8 = _eval_paths_against_truth(p_v8, truth_c)
        exp2_model1["model1_v8_4.66M_viterbi"] = {
            **m_v8,
            "params": _param_breakdown(seg_v8.model, m1_head_prefs),
            "latency_ms_per_track": round(1000.0 * lat_v8 / len(clean_400), 3),
        }
        seg_v8.to_cpu()
    print("[EXP 2] Model #1 v9 Viterbi vs Argmax Seg-F1:", m_clean["avg_segment_f1"], "vs", m_argmax["avg_segment_f1"], flush=True)

    # Exp 2b: Model #2 ADS-B phase ablation
    exp2_model2 = _eval_model2_variants(apn.DEFAULT_ADSB_WEIGHTS, n_tracks=200)
    print("[EXP 2b] Model #2 full vs no_viterbi vs no_mask:",
          exp2_model2["full_production"], exp2_model2["no_viterbi_argmax"], exp2_model2["no_airborne_mask"], flush=True)

    # Exp 3: End-to-end synthetic Task 1/Task 2 benchmark + Stage B component ablations
    bench_obj = sg.make_benchmark(synth_400, np.random.default_rng(202603))
    tmp_bench = args.out.parent / ".tmp_synth_bench.json"
    tmp_bench.parent.mkdir(parents=True, exist_ok=True)
    tmp_bench.write_text(json.dumps(bench_obj, ensure_ascii=False), encoding="utf-8")
    try:
        e2e_bench = ca.run_benchmark(ns.DEFAULT_WEIGHTS, tmp_bench)
        if args.v8_weights is not None and args.v8_weights.is_file():
            e2e_v8 = ca.run_benchmark(args.v8_weights, tmp_bench)
            e2e_bench["model1_v8_4.66M"] = e2e_v8["trained_model"]
    finally:
        tmp_bench.unlink(missing_ok=True)
    stage_b_abl = _eval_stage_b_component_ablations(seg_v9)
    print("[EXP 3] E2E benchmark:", e2e_bench["trained_model"], "| Stage B abl:",
          {k: v["recall_at_10"] for k, v in stage_b_abl.items()}, flush=True)

    # Exp 4: Missing-rate stress test (0%, 30%, 50%, 70%) on 300 held-out tracks
    rng_drop = np.random.default_rng(202604)
    synth_300 = synth_400[:300]
    dropout_results = {}
    for rate in (0.0, 0.30, 0.50, 0.70):
        dropped = [_apply_dropout(st, rate, rng_drop) for st in synth_300]
        cleaned_d = [st.cleaned() for st in dropped]
        preds_d, grids_d, lat_d = _predict_model1_paths(seg_v9, cleaned_d, use_viterbi=True)
        truth_d = {
            h: [st.grid_labels(g + (tr.start_epoch - st.epoch))[:, hi] for st, tr, g in zip(dropped, cleaned_d, grids_d)]
            for hi, h in enumerate(ns.HEADS)
        }
        m_d = _eval_paths_against_truth(preds_d, truth_d)
        phys_d = _eval_paths_against_truth(_physics_paths_on_grids(cleaned_d, grids_d), {h: truth_d[h] for h in ("alt", "spd", "planar")})
        mean_dt = float(np.mean([np.median(np.diff(tr.rel_t)) for tr in cleaned_d if len(tr.rel_t) >= 2]))
        dropout_results[f"{int(rate * 100)}pct"] = {
            "drop_rate": rate,
            "mean_median_dt_s": round(mean_dt, 2),
            "model1_v9": m_d,
            "physics_only_3heads": phys_d,
            "latency_ms_per_track": round(1000.0 * lat_d / len(cleaned_d), 3),
        }
        print(f"[EXP 4] Drop {int(rate*100)}%: median_dt={mean_dt:.2f}s | M1 Macro-F1={m_d['avg_macro_f1']} | Phys={phys_d['avg_macro_f1']}", flush=True)

    seg_v9.to_cpu()
    payload = {
        "hardware": {"device": device_name, "execution_device": actual_dev, "torch": torch.__version__},
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "exp1_cleaning": exp1_cleaning,
        "exp2_model1": exp2_model1,
        "exp2_model2_adsb": exp2_model2,
        "exp3_e2e_and_stage_b": {"e2e_synthetic_400": e2e_bench, "stage_b_complex_ablations": stage_b_abl},
        "exp4_missing_rate_stress": dropout_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {args.out} in {payload['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
