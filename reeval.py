"""保存済みのランを、hard 出力の温度を較正してから評価し直す (温度較正を入れる前のランの比較用).

usage: python reeval.py RUN_DIR [RUN_DIR ...]
各 RUN_DIR の best.pt を読み、summary.json の val_hard_bpc を較正後の値に更新する (元の値は val_hard_bpc_raw に残す)。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from gm_tasks import build_task
from train import build_model, calibrate_hard_scale, evaluate, memory_ablation


def reeval(run: Path, device: str) -> dict:
    info = json.loads((run / 'info.json').read_text())
    a = info['args']
    args = argparse.Namespace(batch=a['batch'], ctx=a['ctx'], eval_batches=a['eval_batches'])
    task = build_task(info['task'])
    model = build_model(info['config'], task.vocab_size, a['ctx']).to(device)
    ck = torch.load(run / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ck['model'])
    raw_bpc, acc = evaluate(model, task, args, hard=True, device=device)
    scale = calibrate_hard_scale(model, task, args, device)
    bpc, _ = evaluate(model, task, args, hard=True, device=device, scale=scale)
    summary = json.loads((run / 'summary.json').read_text()) if (run / 'summary.json').exists() else {}
    summary.update(val_hard_bpc=bpc, val_hard_bpc_raw=raw_bpc, val_hard_acc=acc, hard_scale=scale,
                   best_step=ck['step'])
    abl = memory_ablation(model, task, args, device, scale=scale)
    if abl is not None:
        summary['hard_bpc_no_memory'], summary['hard_acc_no_memory'] = abl
        summary['memory_contribution_bpc'] = abl[0] - bpc
    (run / 'summary.json').write_text(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    for r in args.runs:
        s = reeval(Path(r), args.device)
        print(f"{Path(r).name:32s} hard {s['val_hard_bpc_raw']:7.3f} -> {s['val_hard_bpc']:6.3f} bpc "
              f"(scale {s['hard_scale']:.3f}, acc {s['val_hard_acc']:.3f}, "
              f"memory {s.get('memory_contribution_bpc', float('nan')):+.3f})", flush=True)


if __name__ == '__main__':
    main()
