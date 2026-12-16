"""Controlled single-seed comparison: MS-TCN vs MS-TCN+BiGRU-dt vs MS-TCN+BiCfC on irregular trajectories.

Directly connects continuous-time Closed-form Continuous-time (CfC) Liquid Neural Networks
(Hasani et al., Nature Machine Intelligence 2022) to irregular-sampling trajectory segmentation,
measuring multi-head Macro-F1 / Segment-F1 across 0%/30%/50%/70% observation dropout,
test-time Delta-t sensitivity (true vs constant vs permuted dt), parameter breakdown, and latency.

Run from repository root:
    python experiments/run_cfc_irregular_benchmark.py --out experiments/results_cfc_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "training", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import neural_segmenter as ns
import synth_generator as sg


HEAD_ORDER = ("alt", "spd", "planar", "phase")
HEAD_SIZES = [len(ns.HEADS[h]) for h in HEAD_ORDER]


def _extract_irregular_sequence(
    st: sg.SyntheticTrack,
    drop_rate: float,
    rng: np.random.Generator,
    max_len: int = 160,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subsample raw observations by drop_rate and extract point-aligned kinematic features + dt."""
    obs = st.observations
    n = len(obs)
    if drop_rate > 0.0 and n > 8:
        keep = rng.random(n) >= drop_rate
        # Preserve true chronological endpoints even when synthetic observations are shuffled.
        keep[int(np.argmin(obs[:, 0]))] = True
        keep[int(np.argmax(obs[:, 0]))] = True
        if keep.sum() < 6:
            order = np.argsort(obs[:, 0], kind="stable")
            keep[order[np.linspace(0, n - 1, 6, dtype=int)]] = True
        st_sub = sg.SyntheticTrack(
            track_id=st.track_id, domain=st.domain, epoch=st.epoch,
            observations=obs[keep].copy(), edges=st.edges, labels=st.labels,
        )
    else:
        st_sub = st

    tr = st_sub.cleaned()
    valid_pos = ~tr.pos_outlier
    idx = np.flatnonzero(valid_pos)
    if len(idx) < 4:
        idx = np.arange(min(len(tr.rel_t), 4))
    if len(idx) > max_len:
        pick = np.linspace(0, len(idx) - 1, max_len, dtype=int)
        idx = idx[pick]

    t_obs = tr.rel_t[idx].astype(np.float64)
    dt = np.zeros_like(t_obs, dtype=np.float32)
    if len(t_obs) > 1:
        dt[1:] = np.clip(np.diff(t_obs), 0.1, 300.0).astype(np.float32)

    # Extract exact 86-dim physical window features evaluated at uniform grid, then nearest-align to observed timestamps
    # PLUS explicit physical point-level kinematics and dt channel so models operate directly on irregular timestamps.
    grid, grid_f = ns.extract_track_grid_features(tr, max_frames=max_len)
    if len(grid) == 0:
        feat = np.zeros((len(t_obs), ns.FEATURE_DIM + 2), dtype=np.float32)
    else:
        pos = np.clip(np.searchsorted(grid, t_obs), 0, len(grid) - 1)
        prev_pos = np.clip(pos - 1, 0, len(grid) - 1)
        choose_prev = np.abs(grid[prev_pos] - t_obs) < np.abs(grid[pos] - t_obs)
        nearest = np.where(choose_prev, prev_pos, pos)
        base_f = grid_f[nearest].astype(np.float32)
        dt_norm = np.log1p(dt / 10.0)[:, None]
        dt_scaled = (dt / 30.0)[:, None]
        feat = np.concatenate([base_f, dt_norm, dt_scaled], axis=1)

    # Align observation timestamps back to st_sub.epoch so relative-clock shifts never corrupt labels.
    clock_offset = tr.start_epoch - st_sub.epoch
    labels = st_sub.grid_labels(t_obs + clock_offset).astype(np.int64)
    return feat, (dt / 30.0).astype(np.float32), labels


def _per_frame_gn(x: torch.Tensor, norm: nn.GroupNorm) -> torch.Tensor:
    """Apply GroupNorm strictly per frame ([B*T, C]) so padding never alters valid-frame statistics."""
    bsz, ch, steps = x.shape
    return norm(x.transpose(1, 2).reshape(-1, ch)).reshape(bsz, steps, ch).transpose(1, 2)


class _PerFrameConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, 1)
        self.norm = nn.GroupNorm(8, out_ch)

    def forward(self, x: torch.Tensor, mask_b1t: torch.Tensor) -> torch.Tensor:
        return F.gelu(_per_frame_gn(self.conv(x), self.norm)) * mask_b1t


class DilatedResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask_b1t: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(_per_frame_gn(self.conv1(x), self.norm1))) * mask_b1t
        h = self.drop(F.gelu(_per_frame_gn(self.conv2(h), self.norm2))) * mask_b1t
        return (x + h) * mask_b1t


class CfCCell(nn.Module):
    """Closed-form Continuous-time (CfC-default) cell with explicit physical time step dt."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.backbone = nn.Sequential(
            nn.Linear(input_size + hidden_size, hidden_size * 2),
            nn.SiLU(),
        )
        self.ff1 = nn.Linear(hidden_size * 2, hidden_size)
        self.ff2 = nn.Linear(hidden_size * 2, hidden_size)
        self.time_a = nn.Linear(hidden_size * 2, hidden_size)
        self.time_b = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor, dt_t: torch.Tensor) -> torch.Tensor:
        z = self.backbone(torch.cat([x_t, h_prev], dim=-1))
        f1 = torch.tanh(self.ff1(z))
        f2 = torch.tanh(self.ff2(z))
        # Positive rate softplus ensures monotonic decay with positive physical dt_t
        rate = F.softplus(self.time_a(z))
        t_interp = torch.sigmoid(-rate * dt_t.unsqueeze(-1) - self.time_b(z))
        return t_interp * f1 + (1.0 - t_interp) * f2


class BiCfCLayer(nn.Module):
    """Bidirectional CfC layer consuming explicit forward/backward inter-observation dt."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.fwd = CfCCell(input_size, hidden_size)
        self.bwd = CfCCell(input_size, hidden_size)
        self.hidden_size = hidden_size

    def forward(self, x: torch.Tensor, dt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C], dt: [B, T], mask: [B, T] bool
        bsz, seq_len, _ = x.shape
        h_f = x.new_zeros((bsz, self.hidden_size))
        f_out = []
        for t in range(seq_len):
            m = mask[:, t].unsqueeze(-1)
            h_next = self.fwd(x[:, t], h_f, dt[:, t])
            h_f = torch.where(m, h_next, h_f)
            f_out.append(h_f)

        h_b = x.new_zeros((bsz, self.hidden_size))
        b_out = [None] * seq_len
        # Backward step uses dt_{t+1} strictly for valid interior steps (0 at terminal valid index L-1 and padding).
        dt_bwd = torch.zeros_like(dt)
        if seq_len > 1:
            dt_bwd[:, :-1] = torch.where(mask[:, 1:], dt[:, 1:], torch.zeros_like(dt[:, 1:]))
        for t in range(seq_len - 1, -1, -1):
            m = mask[:, t].unsqueeze(-1)
            h_next = self.bwd(x[:, t], h_b, dt_bwd[:, t])
            h_b = torch.where(m, h_next, h_b)
            b_out[t] = h_b
        return torch.cat([torch.stack(f_out, dim=1), torch.stack(b_out, dim=1)], dim=-1)


class TrajectoryBenchNet(nn.Module):
    """Unified multi-task architecture supporting MS-TCN, MS-TCN+BiGRU-dt, and MS-TCN+BiCfC."""

    def __init__(self, in_dim: int, variant: str, channels: int = 128, hidden: int = 96):
        super().__init__()
        self.variant = variant
        self.stem = _PerFrameConvBlock(in_dim, channels)
        self.tcn = nn.ModuleList([DilatedResBlock(channels, d, dropout=0.1) for d in (1, 2, 4, 8, 16)])
        if variant == "ms_tcn_only":
            # Extra per-frame TCN projection to match representation width (192)
            self.seq_layer = _PerFrameConvBlock(channels, hidden * 2)
        elif variant == "ms_tcn_bigru_dt":
            self.seq_layer = nn.GRU(channels, hidden, num_layers=1, batch_first=True, bidirectional=True)
        elif variant == "ms_tcn_bicfc":
            self.seq_layer = BiCfCLayer(channels, hidden)
        else:
            raise ValueError(f"Unknown variant: {variant}")

        feat_out = hidden * 2
        self.head_alt = nn.Linear(feat_out, HEAD_SIZES[0])
        self.head_spd = nn.Linear(feat_out, HEAD_SIZES[1])
        self.head_planar = nn.Linear(feat_out, HEAD_SIZES[2])
        self.head_phase = nn.Linear(feat_out, HEAD_SIZES[3])

    def param_breakdown(self) -> dict:
        tcn_p = seq_p = readout_p = 0
        for name, p in self.named_parameters():
            n = p.numel()
            if name.startswith("head_"):
                readout_p += n
            elif name.startswith("seq_layer"):
                seq_p += n
            else:
                tcn_p += n
        backbone_p = tcn_p + seq_p
        return {
            "tcn": tcn_p,
            "seq": seq_p,
            "backbone": backbone_p,
            "readout": readout_p,
            "total": backbone_p + readout_p,
        }

    def forward(self, x: torch.Tensor, dt: torch.Tensor, lengths: torch.Tensor) -> dict[str, torch.Tensor]:
        # x: [B, T, F], dt: [B, T], lengths: [B]
        mask = torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]
        mask_b1t = mask.unsqueeze(1).to(dtype=x.dtype)
        # Strictly mask input, stem, every dilated residual block, and sequence output.
        h = self.stem((x * mask.unsqueeze(-1)).transpose(1, 2), mask_b1t)
        for blk in self.tcn:
            h = blk(h, mask_b1t)
        if self.variant == "ms_tcn_only":
            out = self.seq_layer(h, mask_b1t).transpose(1, 2)
        elif self.variant == "ms_tcn_bigru_dt":
            ht = h.transpose(1, 2)
            packed = nn.utils.rnn.pack_padded_sequence(ht, lengths.cpu(), batch_first=True, enforce_sorted=False)
            seq_out, _ = self.seq_layer(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(seq_out, batch_first=True, total_length=x.size(1))
        else:
            ht = h.transpose(1, 2)
            out = self.seq_layer(ht, dt, mask)
        return {
            "alt": self.head_alt(out),
            "spd": self.head_spd(out),
            "planar": self.head_planar(out),
            "phase": self.head_phase(out),
        }


def _verify_padding_invariance(model: TrajectoryBenchNet, in_dim: int, device: torch.device) -> float:
    """Verify valid-frame outputs are mathematically invariant to batch padding length and tail values."""
    was_training = model.training
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(777)
    lengths = torch.tensor([23, 51, 88, 120], dtype=torch.long)
    x_short = torch.randn((4, 120, in_dim), generator=g)
    dt_short = torch.rand((4, 120), generator=g) * 2.0 + 0.05
    # Extend to T=160 and inject large garbage values into ALL padded positions >= L
    x_long = torch.full((4, 160, in_dim), 99.0)
    dt_long = torch.full((4, 160), 77.0)
    for b, L in enumerate(lengths.tolist()):
        x_long[b, :L] = x_short[b, :L]
        dt_long[b, :L] = dt_short[b, :L]
        x_short[b, L:] = -88.0
        dt_short[b, L:] = 55.0
    with torch.inference_mode():
        o1 = model(x_short.to(device), dt_short.to(device), lengths.to(device))
        o2 = model(x_long.to(device), dt_long.to(device), lengths.to(device))
    max_diff = 0.0
    for h in HEAD_ORDER:
        for b, L in enumerate(lengths.tolist()):
            d = float((o1[h][b, :L] - o2[h][b, :L]).abs().max().item())
            if d > max_diff:
                max_diff = d
    if was_training:
        model.train()
    if max_diff >= 1e-4:
        raise RuntimeError(f"Padding invariance check failed for {model.variant}: max_diff={max_diff}")
    return max_diff


def _pack_samples(samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    return [
        (torch.from_numpy(f), torch.from_numpy(d), torch.from_numpy(y))
        for f, d, y in samples
    ]


def _make_batches(items, batch_size: int, shuffle: bool, rng: np.random.Generator):
    order = rng.permutation(len(items)) if shuffle else np.arange(len(items))
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        fs = [items[i][0] for i in idxs]
        ds = [items[i][1] for i in idxs]
        ys = [items[i][2] for i in idxs]
        lengths = torch.tensor([len(f) for f in fs], dtype=torch.long)
        x_pad = nn.utils.rnn.pad_sequence(fs, batch_first=True)
        d_pad = nn.utils.rnn.pad_sequence(ds, batch_first=True)
        y_pad = nn.utils.rnn.pad_sequence(ys, batch_first=True, padding_value=-100)
        yield x_pad, d_pad, y_pad, lengths


def _seg_f1_pair(yp: np.ndarray, yt: np.ndarray, iou_thr: float = 0.5) -> tuple[int, int]:
    def spans(a):
        out, s = [], 0
        for i in range(1, len(a) + 1):
            if i == len(a) or a[i] != a[s]:
                out.append((int(a[s]), s, i))
                s = i
        return out
    ps, ts = spans(yp), spans(yt)
    used, matched = set(), 0
    for pl, pa, pb in ps:
        bj, bi = -1, 0.0
        for j, (tl, ta, tb) in enumerate(ts):
            if j in used or tl != pl:
                continue
            inter = max(0, min(pb, tb) - max(pa, ta))
            union = max(pb, tb) - min(pa, ta)
            iou = inter / union if union > 0 else 0.0
            if iou >= iou_thr and iou > bi:
                bi, bj = iou, j
        if bj >= 0:
            used.add(bj)
            matched += 1
    return matched, len(ps) + len(ts)


def _evaluate(
    model: TrajectoryBenchNet,
    items,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    *,
    dt_mode: str = "true",
    const_dt_val: float = 0.5,
) -> dict:
    model.eval()
    confs = {h: np.zeros((HEAD_SIZES[i], HEAD_SIZES[i]), dtype=np.int64) for i, h in enumerate(HEAD_ORDER)}
    seg_m = {h: 0 for h in HEAD_ORDER}
    seg_t = {h: 0 for h in HEAD_ORDER}
    rng = np.random.default_rng(12345)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for x, d, y, lengths in _make_batches(items, 64, False, rng):
            x = x.to(device)
            d = d.to(device)
            lengths = lengths.to(device)
            idx_grid = torch.arange(d.size(1), device=device)[None, :]
            valid_step = (idx_grid < lengths[:, None]) & (idx_grid > 0)
            if dt_mode in ("constant_both", "constant_gate_only", "constant_input_only"):
                d_const = torch.where(valid_step, torch.full_like(d, const_dt_val), d)
                if dt_mode in ("constant_both", "constant_input_only"):
                    x = x.clone()
                    x[:, :, -1] = torch.where(valid_step, d_const, x[:, :, -1])
                    x[:, :, -2] = torch.where(valid_step, torch.log1p(d_const * 3.0), x[:, :, -2])
                if dt_mode in ("constant_both", "constant_gate_only"):
                    d = d_const
            elif dt_mode == "permuted":
                d = d.clone()
                x = x.clone()
                for b in range(len(lengths)):
                    L = int(lengths[b])
                    if L > 2:
                        perm = torch.randperm(L - 1, device=device) + 1
                        d[b, 1:L] = d[b, perm]
                        x[b, 1:L, -1] = d[b, 1:L]
                        x[b, 1:L, -2] = torch.log1p(d[b, 1:L] * 3.0)
            xn = (x - mean) / std
            logits = model(xn, d, lengths)
            y_np = y.numpy()
            len_np = lengths.cpu().numpy()
            for hi, h in enumerate(HEAD_ORDER):
                preds = logits[h].argmax(dim=-1).cpu().numpy()
                for bi, L in enumerate(len_np):
                    yp = preds[bi, :L]
                    yt = y_np[bi, :L, hi]
                    np.add.at(confs[h], (yt, yp), 1)
                    m, tot = _seg_f1_pair(yp, yt)
                    seg_m[h] += m
                    seg_t[h] += tot
    if device.type == "cuda":
        torch.cuda.synchronize()
    lat_ms = 1000.0 * (time.perf_counter() - t0) / max(len(items), 1)

    res = {}
    mf1s, sf1s = [], []
    for hi, h in enumerate(HEAD_ORDER):
        c = confs[h]
        acc = float(np.trace(c)) / max(int(c.sum()), 1)
        f1s = [2.0 * float(c[k, k]) / float(c[:, k].sum() + c[k, :].sum())
               for k in range(HEAD_SIZES[hi]) if c[k, :].sum() > 0]
        mf1 = float(np.mean(f1s)) if f1s else 0.0
        sf1 = 2.0 * seg_m[h] / max(seg_t[h], 1)
        res[h] = {"accuracy": round(acc, 4), "macro_f1": round(mf1, 4), "segment_f1": round(sf1, 4)}
        mf1s.append(mf1)
        sf1s.append(sf1)
    res["avg_macro_f1"] = round(float(np.mean(mf1s)), 4)
    res["avg_segment_f1"] = round(float(np.mean(sf1s)), 4)
    res["latency_ms_per_track"] = round(lat_ms, 3)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-train", type=int, default=3200)
    parser.add_argument("--n-val", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/results_cfc_benchmark.json")
    args = parser.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[CFC-BENCH] Device={dev_name} | train={args.n_train} val={args.n_val} epochs={args.epochs} seed={args.seed}", flush=True)

    # Generate independent train and val synthetic track pools
    t_gen = time.perf_counter()
    rng_tr = np.random.default_rng(args.seed * 100 + 1)
    rng_va = np.random.default_rng(args.seed * 100 + 2)
    train_raw = []
    for i in range(args.n_train):
        st = sg.generate_track(rng_tr, f"tr_{i:05d}", sg._draw_domain(rng_tr))
        drop_r = float(rng_tr.uniform(0.0, 0.55))
        train_raw.append(_extract_irregular_sequence(st, drop_r, rng_tr, max_len=160))

    val_tracks = [sg.generate_track(rng_va, f"va_{i:04d}", sg._draw_domain(rng_va)) for i in range(args.n_val)]
    val_sets = {}
    mean_dts = {}
    for rate in (0.0, 0.30, 0.50, 0.70):
        rng_r = np.random.default_rng(args.seed * 1000 + int(rate * 100))
        raw_r = [_extract_irregular_sequence(st, rate, rng_r, max_len=160) for st in val_tracks]
        val_sets[f"{int(rate*100)}pct"] = _pack_samples(raw_r)
        all_dt = np.concatenate([d[1:] * 30.0 for _, d, _ in raw_r if len(d) > 1])
        mean_dts[f"{int(rate*100)}pct"] = {
            "mean_dt_s": round(float(all_dt.mean()), 2),
            "median_dt_s": round(float(np.median(all_dt)), 2),
            "p90_dt_s": round(float(np.percentile(all_dt, 90)), 2),
        }
    train_items = _pack_samples(train_raw)
    gen_s = round(time.perf_counter() - t_gen, 2)
    print(f"[CFC-BENCH] Data generated in {gen_s}s | val dt stats: {mean_dts}", flush=True)

    # Train-only normalization statistics
    all_f = torch.cat([x for x, _, _ in train_items], dim=0)
    mean = all_f.mean(dim=0).to(device)
    std = all_f.std(dim=0).clamp_min(1e-4).to(device)
    in_dim = all_f.shape[1]
    del all_f

    variants = ("ms_tcn_only", "ms_tcn_bigru_dt", "ms_tcn_bicfc")
    results = {}
    for variant in variants:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        model = TrajectoryBenchNet(in_dim, variant, channels=128, hidden=96).to(device)
        pad_diff = _verify_padding_invariance(model, in_dim, device)
        params = model.param_breakdown()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

        best_score = -1.0
        best_state = None
        best_ep = 0
        history = []
        t_tr = time.perf_counter()
        rng_ep = np.random.default_rng(args.seed)
        for ep in range(1, args.epochs + 1):
            model.train()
            ep_loss = 0.0
            steps = 0
            for x, d, y, lengths in _make_batches(train_items, args.batch_size, True, rng_ep):
                x, d, y, lengths = x.to(device), d.to(device), y.to(device), lengths.to(device)
                xn = (x - mean) / std
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(xn, d, lengths)
                    loss = sum(
                        F.cross_entropy(out[h].reshape(-1, HEAD_SIZES[hi]), y[:, :, hi].reshape(-1), ignore_index=-100)
                        for hi, h in enumerate(HEAD_ORDER)
                    ) / 4.0
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
                steps += 1
            sched.step()
            # Model selection on 30% missing validation set (realistic moderate irregularity)
            val30 = _evaluate(model, val_sets["30pct"], mean, std, device)
            sc = val30["avg_macro_f1"]
            history.append({"epoch": ep, "train_loss": round(ep_loss / max(steps, 1), 4), "val30_macro_f1": sc})
            if sc > best_score:
                best_score = sc
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [{variant}] ep {ep:02d}/{args.epochs} loss={ep_loss/max(steps,1):.4f} val30_mf1={sc:.4f}", flush=True)

        train_s = round(time.perf_counter() - t_tr, 2)
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        eval_drop = {}
        for tag, ds in val_sets.items():
            eval_drop[tag] = _evaluate(model, ds, mean, std, device, dt_mode="true")

        # Delta-t sensitivity probes on 70% missing rate (strictly masked; disentangling input vs gate)
        const_val = mean_dts["70pct"]["mean_dt_s"] / 30.0
        dt_probe_70 = {
            "true_dt": eval_drop["70pct"]["avg_macro_f1"],
            "constant_dt": _evaluate(model, val_sets["70pct"], mean, std, device, dt_mode="constant_both", const_dt_val=const_val)["avg_macro_f1"],
            "constant_input_only": _evaluate(model, val_sets["70pct"], mean, std, device, dt_mode="constant_input_only", const_dt_val=const_val)["avg_macro_f1"],
            "constant_gate_only": _evaluate(model, val_sets["70pct"], mean, std, device, dt_mode="constant_gate_only", const_dt_val=const_val)["avg_macro_f1"],
            "permuted_dt": _evaluate(model, val_sets["70pct"], mean, std, device, dt_mode="permuted")["avg_macro_f1"],
        }
        results[variant] = {
            "params": params,
            "padding_invariance_max_abs_diff": round(pad_diff, 8),
            "train_seconds": train_s,
            "best_epoch": best_ep,
            "history": history,
            "dropout_eval": eval_drop,
            "dt_sensitivity_70pct": dt_probe_70,
        }
        print(f"[DONE {variant}] params={params['total']} train={train_s}s | "
              f"0%={eval_drop['0pct']['avg_macro_f1']} 30%={eval_drop['30pct']['avg_macro_f1']} "
              f"50%={eval_drop['50pct']['avg_macro_f1']} 70%={eval_drop['70pct']['avg_macro_f1']} | dt70={dt_probe_70}", flush=True)

    payload = {
        "protocol": {
            "single_seed": args.seed,
            "n_train": args.n_train,
            "n_val": args.n_val,
            "max_len": 160,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "train_dropout_range": [0.0, 0.55],
            "val_dropout_rates": [0.0, 0.30, 0.50, 0.70],
            "selection_split": "30pct",
            "hardware": {"device": dev_name, "execution_device": str(device), "torch": torch.__version__},
            "data_gen_seconds": gen_s,
            "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        },
        "val_dt_stats": mean_dts,
        "models": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ALL DONE] Saved {args.out} in {payload['protocol']['total_wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
