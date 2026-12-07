import argparse
import json
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models import DIPATFormer


def load_development(path, cohort):
    columns = ['Age', 'Gender'] if cohort == 'mimic' else ['Age', 'Gender', 'Weight', 'BMI']
    stats = {}
    with h5py.File(path) as file:
        group = file['Subset']
        wave = group['Signals'][:, :2, :].astype('float32').transpose(2, 1, 0)
        targets = np.column_stack([group[key][:].reshape(-1) for key in ('SBP', 'DBP')]).astype('float32')
        covariates = []
        if 'Gender' in columns:
            lookup = {}
            for ref in group['Gender'][:].reshape(-1):
                key = h5py.h5r.get_name(ref, file.id)
                if key not in lookup:
                    label = ''.join(chr(int(c)) for c in file[ref][:].reshape(-1)).strip().upper()
                    lookup[key] = float(label in ('F', 'FEMALE', '0', '0.0'))
            gender = [lookup[h5py.h5r.get_name(ref, file.id)] for ref in group['Gender'][:].reshape(-1)]
        for col in columns:
            if col == 'Gender':
                covariates.append(gender)
                continue
            values = group[col][:].reshape(-1).astype('float32')
            mean = float(values.mean())
            sd = max(float(values.std()), 1e-6)
            stats[col] = [mean, sd]
            covariates.append((values - mean) / sd)
    scalars = np.column_stack(covariates).astype('float32')
    if not np.isfinite(scalars).all() or not np.isfinite(targets).all():
        raise ValueError('Check cohort selection, demographic fields and pressure labels.')
    return TensorDataset(*(torch.from_numpy(a) for a in (wave, scalars, targets))), stats, columns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cohort', choices=['mimic','vitaldb'], required=True)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/full.json')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=6)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--accum', type=int, default=4)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    dataset, stats, columns = load_development(args.train, args.cohort)
    perm = np.random.default_rng(args.seed).permutation(len(dataset))
    n_val = len(perm) // 10
    if n_val == 0:
        raise ValueError('Provide at least 10 development windows.')
    val_ds = Subset(dataset, perm[:n_val])
    tr_loader = DataLoader(Subset(dataset, perm[n_val:]), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128)
    config = json.loads(args.config.read_text())
    model = DIPATFormer(scalar_dim=len(columns), **config).to(device)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'run.json').write_text(json.dumps(dict(model=config, columns=columns, stats=stats,
        seed=args.seed, epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
        accumulation=args.accum), indent=2))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    crit = nn.L1Loss()

    best_val, wait = 1e9, 0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train(); opt.zero_grad(); tr_loss = 0.0
        for step, (x, sc, y) in enumerate(tr_loader):
            x, sc, y = x.to(device, non_blocking=True), sc.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = crit(model(x, sc), y) / args.accum
            loss.backward()
            if (step + 1) % args.accum == 0 or (step + 1) == len(tr_loader):
                opt.step(); opt.zero_grad()
            tr_loss += loss.item() * args.accum
        sched.step()

        model.eval(); val_loss = 0.0
        with torch.no_grad():
            for x, sc, y in val_loader:
                x, sc, y = x.to(device, non_blocking=True), sc.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    val_loss += crit(model(x, sc), y).item() * len(x)
        val_loss /= len(val_ds)
        print(f'Ep {ep:03d}/{args.epochs} | tr={tr_loss/len(tr_loader):.4f} | val={val_loss:.4f} | {time.time()-t0:.1f}s', flush=True)
        if val_loss < best_val:
            best_val = val_loss; wait = 0
            torch.save(model.state_dict(), args.out / 'best_checkpoint.pth')
        else:
            wait += 1
            if wait >= args.patience:
                print(f'Early stopping at ep {ep}', flush=True); break



if __name__ == '__main__':
    main()
