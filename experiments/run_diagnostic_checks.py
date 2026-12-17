"""Reproducible diagnostic checks complementing the main component ablations.

Computes strictly deterministic checks directly from the repository modules:
1. Option-only Hamming-distance baseline on the 100 synthetic Task 1 MCQs.
2. Physics-segment projection grid coverage, overlap, and reverse-order sensitivity
   on the 400 held-out synthetic tracks.
3. Identical-grid subset sensitivity (tracks whose cleaned and uncleaned grids match
   exactly) for the 400-track cleaning ablation.
4. Adaptive uniform grid-length distribution on the 300-track missing-rate stress test.
5. 70%-dropout irregular-sampling clipping (>300 s) and nearest-neighbor duplicate
   grid-index mapping statistics on the 600-track validation pool.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import run_component_ablations as rca
from src import neural_segmenter as ns
from src import physics_segmenter as ps
from training import synth_generator as sg


def _option_only_hamming_baseline(synth_400: list[sg.SyntheticTrack]) -> dict:
    bench = sg.make_benchmark(synth_400, np.random.default_rng(202603))
    uniq_min = 0
    uniq_correct = 0
    four_way_ties = 0
    other_ties = 0
    first_correct = 0
    expected_correct = 0.0
    for q in bench["task1"]:
        ans = bench["answers"][q["样本编号"]]
        opts = {}
        for line in q["文本指令"].splitlines()[1:]:
            key, body = line.split(". ", 1)
            opts[key] = [tok.strip() for tok in body.split(" → ")]
        keys = sorted(opts)
        dists = {
            k: sum(sum(a != b for a, b in zip(opts[k], opts[k2])) for k2 in keys if k2 != k)
            for k in keys
        }
        best_d = min(dists.values())
        best = [k for k in keys if dists[k] == best_d]
        if best[0] == ans:
            first_correct += 1
        if len(best) == 1:
            uniq_min += 1
            if best[0] == ans:
                uniq_correct += 1
                expected_correct += 1.0
        else:
            if len(best) == 4:
                four_way_ties += 1
            else:
                other_ties += 1
            if ans in best:
                expected_correct += 1.0 / len(best)
    n = len(bench["task1"])
    return {
        "n_questions": n,
        "unique_min_count": uniq_min,
        "unique_min_correct": uniq_correct,
        "four_way_ties": four_way_ties,
        "other_ties": other_ties,
        "first_candidate_acc": round(first_correct / n, 4),
        "uniform_tie_break_expected_acc": round(expected_correct / n, 4),
    }


def _physics_overlap_and_order(clean_400, grids_c, truth_c) -> dict:
    total_frames = int(sum(len(g) for g in grids_c))
    heads = ("alt", "spd", "planar")
    default_cls = {
        "alt": ns.ALT_CLASSES.index("巡航保持"),
        "spd": ns.SPD_CLASSES.index("速度保持"),
        "planar": ns.PLANAR_CLASSES.index("直线飞行"),
    }
    uncovered = {h: 0 for h in heads}
    multi_covered = {h: 0 for h in heads}
    fwd = {h: [] for h in heads}
    rev = {h: [] for h in heads}
    for tr, grid in zip(clean_400, grids_c, strict=True):
        phys = ps.analyze_track_physics(tr)
        for head in heads:
            cls_names = ns.HEADS[head]
            cnt = np.zeros(len(grid), dtype=np.int32)
            arr_f = np.full(len(grid), default_cls[head], dtype=np.int64)
            arr_r = np.full(len(grid), default_cls[head], dtype=np.int64)
            segs = [s for s in phys.get(head + "_segments", []) if s["label"] in cls_names]
            for s in segs:
                idx = cls_names.index(s["label"])
                mask = (grid >= s["start_rel_t"] - 1e-6) & (grid <= s["end_rel_t"] + 1e-6)
                cnt[mask] += 1
                arr_f[mask] = idx
            for s in reversed(segs):
                idx = cls_names.index(s["label"])
                mask = (grid >= s["start_rel_t"] - 1e-6) & (grid <= s["end_rel_t"] + 1e-6)
                arr_r[mask] = idx
            uncovered[head] += int((cnt == 0).sum())
            multi_covered[head] += int((cnt >= 2).sum())
            fwd[head].append(arr_f)
            rev[head].append(arr_r)
    truth_3 = {h: truth_c[h] for h in heads}
    m_fwd = rca._eval_paths_against_truth(fwd, truth_3)
    m_rev = rca._eval_paths_against_truth(rev, truth_3)
    return {
        "total_grid_frames": total_frames,
        "uncovered_frames": uncovered,
        "multi_covered_frames": multi_covered,
        "planar_multi_covered_pct": round(100.0 * multi_covered["planar"] / total_frames, 2),
        "forward_order": {"avg_macro_f1": m_fwd["avg_macro_f1"], "avg_segment_f1": m_fwd["avg_segment_f1"]},
        "reverse_order": {"avg_macro_f1": m_rev["avg_macro_f1"], "avg_segment_f1": m_rev["avg_segment_f1"]},
    }


def _identical_grid_cleaning_check(synth_400, clean_400, raw_400, seg_v9) -> dict:
    p_clean, grids_c, _ = rca._predict_model1_paths(seg_v9, clean_400, use_viterbi=True)
    truth_c = {
        h: [st.grid_labels(g + (tr.start_epoch - st.epoch))[:, hi] for st, tr, g in zip(synth_400, clean_400, grids_c)]
        for hi, h in enumerate(ns.HEADS)
    }
    p_raw, grids_r, _ = rca._predict_model1_paths(seg_v9, raw_400, use_viterbi=True)
    truth_r = {
        h: [st.grid_labels(g + (tr.start_epoch - st.epoch))[:, hi] for st, tr, g in zip(synth_400, raw_400, grids_r)]
        for hi, h in enumerate(ns.HEADS)
    }
    same_idx: list[int] = []
    start_diff_n = 0
    end_diff_n = 0
    max_start_diff = 0.0
    max_end_diff = 0.0
    for i, (trc, gc, trr, gr) in enumerate(zip(clean_400, grids_c, raw_400, grids_r, strict=True)):
        sd = abs((trc.start_epoch + gc[0]) - (trr.start_epoch + gr[0]))
        ed = abs((trc.start_epoch + gc[-1]) - (trr.start_epoch + gr[-1]))
        if sd > 1e-6:
            start_diff_n += 1
            max_start_diff = max(max_start_diff, float(sd))
        if ed > 1e-6:
            end_diff_n += 1
            max_end_diff = max(max_end_diff, float(ed))
        if sd <= 1e-6 and ed <= 1e-6 and len(gc) == len(gr) and np.allclose(gc, gr, atol=1e-6):
            same_idx.append(i)
    m_c_sub = rca._eval_paths_against_truth(
        {h: [p_clean[h][i] for i in same_idx] for h in ns.HEADS},
        {h: [truth_c[h][i] for i in same_idx] for h in ns.HEADS},
    )
    m_r_sub = rca._eval_paths_against_truth(
        {h: [p_raw[h][i] for i in same_idx] for h in ns.HEADS},
        {h: [truth_r[h][i] for i in same_idx] for h in ns.HEADS},
    )
    summary = {
        "n_total": len(synth_400),
        "n_identical_grid": len(same_idx),
        "n_boundary_diff": len(synth_400) - len(same_idx),
        "n_start_diff": start_diff_n,
        "max_start_diff_s": round(max_start_diff, 2),
        "n_end_diff": end_diff_n,
        "max_end_diff_s": round(max_end_diff, 2),
        "subset_uncleaned": {
            "avg_macro_f1": m_r_sub["avg_macro_f1"],
            "avg_segment_f1": m_r_sub["avg_segment_f1"],
            "planar_segment_f1": m_r_sub["planar"]["segment_f1"],
        },
        "subset_cleaned": {
            "avg_macro_f1": m_c_sub["avg_macro_f1"],
            "avg_segment_f1": m_c_sub["avg_segment_f1"],
            "planar_segment_f1": m_c_sub["planar"]["segment_f1"],
        },
    }
    return summary, grids_c, truth_c


def _stress_grid_lengths(synth_400) -> dict:
    rng_drop = np.random.default_rng(202604)
    synth_300 = synth_400[:300]
    out = {}
    for rate in (0.0, 0.30, 0.50, 0.70):
        dropped = [rca._apply_dropout(st, rate, rng_drop) for st in synth_300]
        cleaned_d = [st.cleaned() for st in dropped]
        lens = [len(ns.extract_track_grid_features(tr)[0]) for tr in cleaned_d]
        out[f"{int(rate * 100)}pct"] = {
            "min": int(min(lens)),
            "median": int(np.median(lens)),
            "max": int(max(lens)),
            "n_capped_512": int(sum(l == 512 for l in lens)),
        }
    return out


def _cfc_val_drop70_mapping_stats(seed: int = 42, n_val: int = 600, max_len: int = 160) -> dict:
    rng_va = np.random.default_rng(seed * 100 + 2)
    val_tracks = [sg.generate_track(rng_va, f"va_{i:04d}", sg._draw_domain(rng_va)) for i in range(n_val)]
    rng_r = np.random.default_rng(seed * 1000 + 70)
    total_steps = 0
    total_unique_grid = 0
    tracks_with_dup = 0
    clipped_gt_300 = 0
    max_raw_dt = 0.0
    for st in val_tracks:
        obs = st.observations
        n = len(obs)
        if n > 8:
            keep = rng_r.random(n) >= 0.70
            keep[int(np.argmin(obs[:, 0]))] = True
            keep[int(np.argmax(obs[:, 0]))] = True
            if keep.sum() < 6:
                order = np.argsort(obs[:, 0], kind="stable")
                keep[order[np.linspace(0, n - 1, 6, dtype=int)]] = True
            st_sub = sg.SyntheticTrack(st.track_id, st.domain, st.epoch, obs[keep].copy(), st.edges, st.labels)
        else:
            st_sub = st
        tr = st_sub.cleaned()
        idx = np.flatnonzero(~tr.pos_outlier)
        if len(idx) < 4:
            idx = np.arange(min(len(tr.rel_t), 4))
        if len(idx) > max_len:
            idx = idx[np.linspace(0, len(idx) - 1, max_len, dtype=int)]
        t_obs = tr.rel_t[idx].astype(np.float64)
        if len(t_obs) > 1:
            raw_d = np.diff(t_obs)
            clipped_gt_300 += int((raw_d > 300.0).sum())
            max_raw_dt = max(max_raw_dt, float(raw_d.max()))
        grid, _ = ns.extract_track_grid_features(tr, max_frames=max_len)
        if len(grid):
            pos = np.clip(np.searchsorted(grid, t_obs), 0, len(grid) - 1)
            prev_pos = np.clip(pos - 1, 0, len(grid) - 1)
            nearest = np.where(np.abs(grid[prev_pos] - t_obs) < np.abs(grid[pos] - t_obs), prev_pos, pos)
            uniq = int(len(np.unique(nearest)))
        else:
            uniq = 0
        total_steps += int(len(t_obs))
        total_unique_grid += uniq
        if uniq < len(t_obs):
            tracks_with_dup += 1
    return {
        "n_val": n_val,
        "drop_rate": 0.70,
        "total_input_steps": total_steps,
        "total_unique_grid_indices": total_unique_grid,
        "tracks_with_duplicate_mapping": tracks_with_dup,
        "intervals_clipped_gt_300s": clipped_gt_300,
        "max_raw_interval_s": round(max_raw_dt, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments" / "results_diagnostic_checks.json")
    args = parser.parse_args()
    t0 = time.perf_counter()

    rng = np.random.default_rng(202602)
    synth_400 = [sg.generate_track(rng, f"eval_{i:04d}", sg._draw_domain(rng)) for i in range(400)]
    clean_400 = [st.cleaned() for st in synth_400]
    raw_400 = [rca._raw_uncleaned_track(st) for st in synth_400]

    mcq_diag = _option_only_hamming_baseline(synth_400)
    seg_v9 = ns.TrajectorySegmenter(ns.DEFAULT_WEIGHTS)
    exec_dev = str(seg_v9.device)
    clean_diag, grids_c, truth_c = _identical_grid_cleaning_check(synth_400, clean_400, raw_400, seg_v9)
    seg_v9.to_cpu()
    phys_diag = _physics_overlap_and_order(clean_400, grids_c, truth_c)
    stress_diag = _stress_grid_lengths(synth_400)
    cfc_diag = _cfc_val_drop70_mapping_stats()

    payload = {
        "hardware": {
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "execution_device": exec_dev,
            "torch": torch.__version__,
        },
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "mcq_option_only_hamming": mcq_diag,
        "physics_projection_order": phys_diag,
        "cleaning_identical_grid_subset": clean_diag,
        "stress_300_grid_lengths": stress_diag,
        "cfc_val_drop70_mapping": cfc_diag,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
