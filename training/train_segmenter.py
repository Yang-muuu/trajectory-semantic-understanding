"""Train the offline B01 segmenter on packed synthetic trajectories."""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
if __package__:
    from .synth_generator import CACHE_NAME, DATA_VERSION, DEFAULT_N_TRAIN, DEFAULT_N_VAL, generate_dataset
else:
    from synth_generator import CACHE_NAME, DATA_VERSION, DEFAULT_N_TRAIN, DEFAULT_N_VAL, generate_dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neural_segmenter import (
    DECODE_CONFIG, FEATURE_DIM, HEADS, TrajectorySemanticNet,
    _decode_head_segments, _viterbi_paths,
)

DEFAULT_DATA = ROOT / "datasets_synth" / CACHE_NAME
DEFAULT_OUTPUT = ROOT / "training" / "traj_sem_net_v9.pt"
DEFAULT_DILATIONS = (1, 2, 4, 8, 16, 32, 64)


def training_statistics(split):
    """Compute train-only moments and gently rebalance rare but confusable classes."""
    total = torch.zeros(FEATURE_DIM, dtype=torch.float64)
    squares = torch.zeros_like(total)
    for chunk in split["features"].split(16384):
        x = chunk.double()
        total += x.sum(0)
        squares += x.square().sum(0)
    mean = total / len(split["features"])
    std = (squares/len(split["features"]) - mean.square()).clamp_min(0.).sqrt()
    std = torch.where(std > 1e-4, std, 1.)
    weights = []
    for j, (head, names) in enumerate(HEADS.items()):
        counts = torch.bincount(split["labels"][:,j].long(), minlength=len(names)).float()
        weight = (counts.mean() / counts.clamp_min(1.)).sqrt().clamp(.65, 1.8)
        if head in ("alt", "spd"):
            weight[3:5].clamp_(max=1.15)
        elif head == "planar":
            weight[9].clamp_(max=1.05)
        weights.append(weight)
    return mean.float(), std.float(), weights


def batches(split, size, rng=None):
    """Length-bucket shuffled training tracks; use stable length order for validation."""
    offsets = split["offsets"].numpy()
    lengths = np.diff(offsets)
    indices = np.arange(len(lengths)) if rng is None else rng.permutation(len(lengths))
    pool = len(indices) if rng is None else size*12
    groups = []
    for start in range(0,len(indices),pool):
        local = indices[start:start+pool]
        local = local[np.argsort(lengths[local], kind="stable")]
        groups.extend(local[j:j+size] for j in range(0,len(local),size))
    if rng is not None:
        rng.shuffle(groups)
    for rows in groups:
        cuts = [slice(offsets[i],offsets[i+1]) for i in rows]
        features = pad_sequence([split["features"][s] for s in cuts], batch_first=True)
        targets = pad_sequence([split["labels"][s] for s in cuts], batch_first=True, padding_value=255)
        yield features, targets, torch.from_numpy(lengths[rows]), split["spans"].numpy()[rows]


def multitask_loss(predictions, targets, weights):
    """Supervise four heads and both embedding resolutions on unpadded frames."""
    mask = targets[:,:,0] != 255
    edges = mask[:,1:] & mask[:,:-1]
    loss = 0.
    codes = []
    for j, (head, names) in enumerate(HEADS.items()):
        logits = predictions[head].float()
        label = targets[:,:,j]
        loss = loss + F.cross_entropy(logits.transpose(1,2), label, weight=weights[j],
                                      label_smoothing=.03, ignore_index=255)
        diff = torch.diff(logits, dim=1).abs().mean(-1)
        same = edges & (label[:, 1:] == label[:, :-1])
        loss = loss + .015*(diff*same).sum()/same.sum().clamp_min(1)
        codes.append(F.one_hot(label.masked_fill(~mask, 0), len(names)))
    code = torch.cat(codes, dim=-1)
    width = code.size(-1)
    similarity = (predictions["embedding"][:, :, :width]*code).sum(-1)/math.sqrt(len(HEADS))
    mix = F.normalize((code * mask[:, :, None]).sum(dim=1).float(), dim=-1)
    pooled_similarity = (predictions["track_embedding"][:, :width] * mix).sum(-1)
    return loss/len(HEADS) + .04*((1.-similarity)*mask).sum()/mask.sum() + .03*(1.-pooled_similarity).mean()


def _segment_matches(segments, grid, truth, names):
    """Count one-to-one same-label interval matches with at least 50% time IoU."""
    breaks = np.r_[0, np.flatnonzero(np.diff(truth)) + 1, len(truth)]
    edges = np.r_[grid[0], (grid[:-1] + grid[1:]) * .5, grid[-1]]
    truth_names = [names[c] for c in truth[breaks[:-1]]]
    matched = set()
    for segment in segments:
        start, end = segment["start_rel_t"], segment["end_rel_t"]
        for j, (label, a, b) in enumerate(zip(truth_names, edges[breaks[:-1]], edges[breaks[1:]])):
            if label != segment["label"] or j in matched:
                continue
            intersection = min(b, end) - max(a, start)
            union = max(b, end) - min(a, start)
            if intersection >= .5 * union:
                matched.add(j)
                break
    exact = [segment["label"] for segment in segments] == truth_names
    return len(matched), len(segments) + len(truth_names), exact


@torch.inference_mode()
def evaluate(model, split, size, mean, std):
    """Measure frame scores and segment scores using the production decoder."""
    model.eval()
    conf = {h: np.zeros((len(c),len(c)),np.int64) for h,c in HEADS.items()}
    exact = dict.fromkeys(HEADS, 0)
    matched = dict.fromkeys(HEADS, 0)
    possible = dict.fromkeys(HEADS, 0)
    for x, y, lengths, spans in batches(split, size):
        features = (x.to(mean.device, dtype=torch.float32)-mean)/std
        with torch.autocast(mean.device.type, enabled=mean.is_cuda, dtype=torch.float16):
            out = model(features, lengths)
        lengths = lengths.numpy()
        grids = [np.linspace(a,b,n) for (a,b),n in zip(spans,lengths)]
        for j,(head,names) in enumerate(HEADS.items()):
            p = out[head].float().softmax(-1).cpu().numpy()
            y_head = y[:,:,j].numpy()
            ok = y_head != 255
            k = len(names)
            pairs = y_head[ok].astype(np.int64)*k+p.argmax(-1)[ok]
            conf[head] += np.bincount(pairs,minlength=k*k).reshape(k,k)
            paths = _viterbi_paths(p, lengths, DECODE_CONFIG["stay_bonus"])
            for i,(grid,n) in enumerate(zip(grids,lengths)):
                truth = y_head[i,:n]
                segments = _decode_head_segments(paths[i, :n], p[i, :n], grid, head, DECODE_CONFIG)
                hits, count, sequence_match = _segment_matches(segments, grid, truth, names)
                matched[head] += hits
                possible[head] += count
                exact[head] += sequence_match
    metrics = {}
    for head, cm in conf.items():
        tp = cm.diagonal()
        denom = cm.sum(0)+cm.sum(1)
        metrics[head] = {"accuracy": float(tp.sum()/cm.sum()),
                         "macro_f1": float(np.mean(2*tp/np.maximum(1,denom))),
                         "segment_f1": 2*matched[head]/max(1, possible[head]),
                         "sequence_accuracy": exact[head]/len(split["spans"])}
    return metrics


def train(data_path, weights_path, epochs, batch_size, lr, seed=42, device=None,
          n_train=DEFAULT_N_TRAIN, n_val=DEFAULT_N_VAL, *, channels=384, dilations=DEFAULT_DILATIONS,
          gru_hidden=192, gru_layers=2, workers=6, out_meta=None):
    """Cache synthetic data if needed, then retain the best four-head validation checkpoint."""
    if epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("epochs, batch size, and learning rate must be positive")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data_path = Path(data_path)
    if not data_path.exists() and data_path.name == CACHE_NAME:
        print(f"Generating {n_train:,} train and {n_val:,} validation tracks in {data_path.parent}", flush=True)
        generate_dataset(n_train, n_val, seed, data_path.parent, workers=workers)
    data = torch.load(data_path, map_location="cpu", weights_only=True, mmap=True)
    if data.get("version") != DATA_VERSION or data["feature_dim"] != FEATURE_DIM or data["classes"] != HEADS:
        raise ValueError(f"Expected v{DATA_VERSION} tensors. Regenerate with training/synth_generator.py.")
    mean, std, weights = training_statistics(data["train"])
    mean, std = mean.to(device), std.to(device)
    weights = [w.to(device) for w in weights]
    model = TrajectorySemanticNet(channels=channels, dilations=dilations, gru_hidden=gru_hidden,
                                  gru_layers=gru_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    steps_per_epoch = math.ceil(len(data["train"]["spans"]) / batch_size)

    def lr_factor(step):
        # Ramp up over the first epoch, then cosine decay to 5% of the peak.
        if step < steps_per_epoch:
            return .1 + .9 * (step + 1) / steps_per_epoch
        progress = (step + 1 - steps_per_epoch) / (max(1, epochs - 1) * steps_per_epoch)
        return .05 + .475 * (1. + math.cos(math.pi * min(progress, 1.)))

    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    weights_path = Path(weights_path)
    weights_path.parent.mkdir(parents=True,exist_ok=True)
    best = -1.
    best_epoch, best_metrics = None, None
    for epoch in range(1,epochs+1):
        model.train()
        total = torch.zeros((),device=device)
        epoch_lr = opt.param_groups[0]["lr"]
        for steps, (x, y, lengths, _) in enumerate(batches(data["train"], batch_size, rng), 1):
            features = (x.to(device,dtype=torch.float32)-mean)/std
            targets = y.to(device,dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,enabled=device.type=="cuda",dtype=torch.float16):
                pred = model(features,lengths)
                loss = multitask_loss(pred,targets,weights)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt)
            scaler.update()
            schedule.step()
            total += loss.detach()
        metrics = evaluate(model,data["val"],batch_size,mean,std)
        score = float(np.mean([m["macro_f1"] for m in metrics.values()]))
        print(json.dumps(dict(epoch=epoch, loss=total.item()/steps, lr=epoch_lr, score=score, metrics=metrics)), flush=True)
        if score > best:
            best, best_epoch, best_metrics = score, epoch, metrics
            checkpoint = dict(version=9, arch=model.arch_config(), classes=HEADS,
                              model_state_dict=model.state_dict(), feat_mean=mean.cpu(), feat_std=std.cpu(),
                              feature_dim=FEATURE_DIM, config=dict(DECODE_CONFIG, classes=HEADS, seed=seed,
                                                                   epoch=epoch, validation=metrics,
                                                                   data_version=DATA_VERSION))
            with tempfile.NamedTemporaryFile(dir=weights_path.parent, suffix=".pt.tmp", delete=False) as f:
                temp = Path(f.name)
            try:
                torch.save(checkpoint, temp)
                temp.replace(weights_path)
            finally:
                temp.unlink(missing_ok=True)
    if out_meta is not None:
        out_meta = Path(out_meta)
        out_meta.parent.mkdir(parents=True, exist_ok=True)
        report = dict(arch=model.arch_config(), best_epoch=best_epoch, best_macro_f1=best,
                      best_validation=best_metrics, final_epoch=epochs, final_validation=metrics)
        out_meta.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return best


def main():
    """Parse training CLI options and report validation metrics each epoch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--n-train", type=int, default=DEFAULT_N_TRAIN, help="train tracks when creating the cache")
    parser.add_argument("--n-val", type=int, default=DEFAULT_N_VAL, help="validation tracks when creating the cache")
    parser.add_argument("--weights", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--channels", type=int, default=384)
    parser.add_argument("--dilations", default=",".join(map(str, DEFAULT_DILATIONS)),
                        type=lambda value: tuple(int(d) for d in value.split(",")))
    parser.add_argument("--gru-hidden", type=int, default=192)
    parser.add_argument("--gru-layers", type=int, default=2)
    parser.add_argument("--workers", type=int, default=6, help="processes used when generating missing data")
    parser.add_argument("--out-meta", type=Path, help="write best and final validation metrics as JSON")
    parser.add_argument("--device", choices=["cpu","cuda"])
    args = parser.parse_args()
    train(args.data, args.weights, args.epochs, args.batch_size, args.lr, args.seed, args.device,
          args.n_train, args.n_val, channels=args.channels, dilations=args.dilations,
          gru_hidden=args.gru_hidden, gru_layers=args.gru_layers, workers=args.workers, out_meta=args.out_meta)


if __name__ == "__main__":
    main()
