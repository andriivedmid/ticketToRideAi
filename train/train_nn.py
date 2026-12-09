#!/usr/bin/env python3
"""Train a policy/value MLP on self-play data from src/train/selfplay.mjs.

    python3 -m pip install torch numpy
    python3 train/train_nn.py --data data/selfplay.jsonl.gz --epochs 20 --export data/model.json

The exported JSON is the format understood by src/ai/nn.js, so a trained model
can be used by the browser bot:

    const model = modelFromJSON(await (await fetch("data/model.json")).text());
    const brain = nnEvaluator(model);
    mctsAction(state, { priors: brain.priors, evaluator: brain.value });

This is intentionally a *small* supervised bootstrap. A full AlphaZero-style
loop would use MCTS visit counts as policy targets and iterate training,
self-play and evaluation.
"""

import argparse
import base64
import gzip
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/selfplay.jsonl.gz")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--val", type=float, default=0.1, help="validation fraction")
    p.add_argument("--export", default="", help="write JSON weights here")
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=0, help="cap number of decisions loaded")
    return p.parse_args()


def load_dataset(path, limit=0):
    meta = None
    obs, masks, actions, zs = [], [], [], []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") == "meta":
                meta = rec
                continue
            obs.append(np.frombuffer(base64.b64decode(rec["obs"]), dtype=np.float32).copy())
            masks.append(np.frombuffer(base64.b64decode(rec["mask"]), dtype=np.uint8).copy())
            actions.append(int(rec["action"]))
            zs.append(float(rec["z"]))
            if limit and len(obs) >= limit:
                break

    if not obs:
        raise SystemExit(f"no decisions found in {path}")
    if meta and len(obs[0]) != meta["obsSize"]:
        raise SystemExit(f"observation size mismatch: {len(obs[0])} vs {meta['obsSize']}")

    return meta, (
        torch.from_numpy(np.stack(obs)),
        torch.from_numpy(np.stack(masks).astype(np.float32)),
        torch.tensor(actions, dtype=torch.long),
        torch.tensor(zs, dtype=torch.float32),
    )


class PolicyValueNet(nn.Module):
    def __init__(self, obs_size, action_count, hidden):
        super().__init__()
        self.fc1 = nn.Linear(obs_size, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.policy = nn.Linear(hidden, action_count)
        self.value = nn.Linear(hidden, 1)

    def trunk(self, x):
        x = F.relu(self.fc1(x))
        return F.relu(self.fc2(x))

    def forward(self, x):
        h = self.trunk(x)
        return self.policy(h), torch.tanh(self.value(h)).squeeze(-1)


def masked_logits(logits, mask):
    return logits.masked_fill(mask <= 0, -1e9)


@torch.no_grad()
def evaluate(model, obs, mask, act, z, batch):
    model.eval()
    correct = 0
    total = 0
    vse = 0.0
    for i in range(0, len(obs), batch):
        o = obs[i:i + batch]
        m = mask[i:i + batch]
        a = act[i:i + batch]
        t = z[i:i + batch]
        logits, value = model(o)
        pred = masked_logits(logits, m).argmax(dim=1)
        correct += int((pred == a).sum())
        vse += float(F.mse_loss(value, t, reduction="sum"))
        total += len(a)
    return correct / max(1, total), vse / max(1, total)


def export_json(model, obs_size, action_count, hidden, path):
    def t(x):
        return np.round(x.detach().cpu().numpy().astype(np.float32), 5).tolist()

    payload = {
        "format": "ttr-policy-value-mlp-v1",
        "obsSize": obs_size,
        "actionCount": action_count,
        "hidden": hidden,
        "layers": [
            {"w": t(model.fc1.weight), "b": t(model.fc1.bias)},
            {"w": t(model.fc2.weight), "b": t(model.fc2.bias)},
        ],
        "policy": {"w": t(model.policy.weight), "b": t(model.policy.bias)},
        "value": {"w": t(model.value.weight), "b": t(model.value.bias)},
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    return os.path.getsize(path)


def main():
    args = parse_args()
    meta, (obs, mask, act, z) = load_dataset(args.data, args.limit)
    n = len(obs)
    print(f"loaded {n} decisions · obs {obs.shape[1]} · actions {int(mask.shape[1])}")
    if meta:
        print(f"source: {meta.get('players')} players, encoding {meta.get('encoding')}")

    perm = torch.randperm(n)
    obs, mask, act, z = obs[perm], mask[perm], act[perm], z[perm]
    n_val = max(1, int(n * args.val)) if n > 20 else 0
    if n_val:
        val = (obs[:n_val], mask[:n_val], act[:n_val], z[:n_val])
        obs, mask, act, z = obs[n_val:], mask[n_val:], act[n_val:], z[n_val:]

    device = torch.device(args.device)
    model = PolicyValueNet(obs.shape[1], mask.shape[1], args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    batch = args.batch

    obs, mask, act, z = obs.to(device), mask.to(device), act.to(device), z.to(device)
    if n_val:
        val = tuple(x.to(device) for x in val)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(obs), device=device)
        total_loss = 0.0
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            logits, value = model(obs[idx])
            m = mask[idx]
            loss_p = F.cross_entropy(masked_logits(logits, m), act[idx])
            loss_v = F.mse_loss(value, z[idx])
            loss = loss_p + loss_v
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total_loss += float(loss) * len(idx)

        msg = f"epoch {epoch:3d}  loss {total_loss / len(obs):.4f}"
        if n_val:
            acc, vse = evaluate(model, *val, batch)
            msg += f"  val_acc {acc * 100:5.1f}%  val_vmse {vse:.3f}"
        print(msg)

    acc, vse = evaluate(model, obs, mask, act, z, batch)
    print(f"train policy acc {acc * 100:.1f}% · value mse {vse:.3f}")

    if args.export:
        size = export_json(model, obs.shape[1], mask.shape[1], args.hidden, args.export)
        print(f"exported {args.export} ({size / 1024 / 1024:.1f} MB)")
        print("serve it next to index.html, or drop it into data/model.json")


if __name__ == "__main__":
    main()
