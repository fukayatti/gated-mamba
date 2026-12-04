"""Logic SSM (と比較用の Logic Mixer) の学習スクリプト. CPU / Colab GPU 両対応.

例:
    python train.py --preset small --task shakespeare --steps 1500          # ローカル CPU の従来条件
    python train.py --preset full  --task shakespeare --steps 20000 --out /content/drive/MyDrive/gated-mamba/runs/full
    python train.py --preset copy  --task selective_copy --steps 3000

盛り込んだ対策:
  - 忘却ゲート LUT6 (independent) + 多時間スケール初期化 / 状態ビット拡張      (記憶を使えない問題)
  - 学習率 warmup + cosine 減衰 / 温度学習 / ゲート配分をブロック側へ / 規模拡大 (性能が低い問題)
  - 後半で soft → hard_st に切替える 2 段階学習 + hard 指標で best を保存        (回路化での劣化)
  - --binarize: 学習中から状態・ブロック出力を 0/1 にする (straight-through, BitNet 的)
  - --selection hard_st: 最初から回路と同じゲート選択で学習
  - hard の bpc は hard 出力に合わせて温度を較正してから測る (argmax = 回路の出力は不変)
  - --out 配下へ定期チェックポイント、同じ --out で再実行すると途中から再開      (Colab の切断対策)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

import logic_ssm
from logic_ssm import LogicSSMLM, LogicSSMLMConfig
from gm_tasks import TASKS, Shakespeare, build_task

LN2 = math.log(2)

# 出力層は「1 クラスあたり group_factor 本のゲート」を GroupSum で数える
PRESETS = {
    # ローカル CPU で回してきた従来条件 (SSM v2, 約 1,900 ゲート)
    'small': dict(kind='ssm', d_emb=32, d_channels=96, state_width=48, n_blocks=2, shift=3,
                  head=[650, 585]),
    # 全部盛り: 忘却ゲート LUT6 + 多時間スケール初期化, 温度学習, ブロック側に寄せたゲート配分
    'full': dict(kind='ssm', d_emb=64, d_channels=256, state_width=128, n_blocks=4, shift=3,
                 f_n_inputs=6, f_parameterization='independent', f_init='multiscale',
                 learn_tau=True, group_factor=16),
    # 比較用: full と同じで忘却ゲートだけ LUT2 (LUT6 の効果を切り分ける)
    'full_lut2': dict(kind='ssm', d_emb=64, d_channels=256, state_width=128, n_blocks=4, shift=3,
                      f_init='multiscale', learn_tau=True, group_factor=16),
    # 回路化対策つき (LUT2 版、速いので条件比較用)
    'lut2_ste': dict(kind='ssm', d_emb=64, d_channels=256, state_width=128, n_blocks=4, shift=3,
                     f_init='multiscale', learn_tau=True, group_factor=16, binarize='block'),
    'lut2_ste_hardst': dict(kind='ssm', d_emb=64, d_channels=256, state_width=128, n_blocks=4, shift=3,
                            f_init='multiscale', learn_tau=True, group_factor=16, binarize='block',
                            selection='hard_st'),
    # 回路化対策つき LUT6 忘却ゲート版
    'lut6_ste_hardst': dict(kind='ssm', d_emb=64, d_channels=256, state_width=128, n_blocks=4, shift=3,
                            f_n_inputs=6, f_parameterization='independent', f_init='multiscale',
                            learn_tau=True, group_factor=16, binarize='block', selection='hard_st'),
    # 幅 2 倍 (約 7,700 ゲート): 頭打ちが容量不足かを確かめる
    'wide_lut6_ste_hardst': dict(kind='ssm', d_emb=64, d_channels=512, state_width=256, n_blocks=4, shift=3,
                                 f_n_inputs=6, f_parameterization='independent', f_init='multiscale',
                                 learn_tau=True, group_factor=16, binarize='block', selection='hard_st'),
    # 比較用: 同程度の規模の Toeplitz Mixer (固定窓の畳み込み、再帰なし)
    'mixer_full': dict(kind='mixer', d_emb=64, d_channels=256, channel_hidden=256, n_blocks=4, token_kernels=(3, 8, 16, 32),
                       group_factor=16),
    # 選択的コピー用の小型版
    'copy': dict(kind='ssm', d_emb=16, d_channels=128, state_width=64, n_blocks=2, shift=3,
                 f_n_inputs=6, f_parameterization='independent', f_init='multiscale',
                 learn_tau=True, group_factor=16),
    'copy_lut2': dict(kind='ssm', d_emb=16, d_channels=128, state_width=64, n_blocks=2, shift=3,
                      f_init='multiscale', learn_tau=True, group_factor=16),
    # 記憶テスト (recall_k*) 用: 回路そのものを学習する設定 + 位置情報 (何番目を答えるかを知るため)
    'mem_lut6': dict(kind='ssm', d_emb=16, d_channels=128, state_width=64, n_blocks=2, shift=3,
                     f_n_inputs=6, f_parameterization='independent', f_init='multiscale',
                     learn_tau=True, group_factor=16, binarize='block', selection='hard_st',
                     positional='learned_bits'),
    'mem_lut2': dict(kind='ssm', d_emb=16, d_channels=128, state_width=64, n_blocks=2, shift=3,
                     f_init='multiscale', learn_tau=True, group_factor=16, binarize='block',
                     selection='hard_st', positional='learned_bits'),
    'mem_mixer': dict(kind='mixer', d_emb=16, d_channels=128, channel_hidden=128, n_blocks=2,
                      token_kernels=(3, 8, 16, 32), group_factor=16, selection='hard_st'),
    'copy_mixer': dict(kind='mixer', d_emb=16, d_channels=128, channel_hidden=128, n_blocks=2, token_kernels=(3, 8, 16, 32),
                       group_factor=16),
}


def resolve_config(args) -> dict:
    """プリセットにコマンドラインの上書き (--selection / --binarize) を反映した設定."""
    p = dict(PRESETS[args.preset])
    if args.selection != 'preset':
        p['selection'] = args.selection
    if args.binarize != 'preset':
        if p['kind'] != 'ssm':
            raise SystemExit('--binarize は SSM プリセット専用です')
        p['binarize'] = args.binarize
    return p


def build_model(p: dict, vocab_size: int, ctx: int):
    p = dict(p)
    kind = p.pop('kind')
    head = p.pop('head', None) or [vocab_size * p.pop('group_factor')]
    p.pop('group_factor', None)
    if kind == 'ssm':
        return LogicSSMLM(LogicSSMLMConfig(vocab_size=vocab_size, context_len=ctx, m_layer_sizes=head, **p))
    from griffith_logic.models.logic_seq_mixer_lm import LogicSeqMixerLM, LogicSeqMixerLMConfig
    return LogicSeqMixerLM(LogicSeqMixerLMConfig(vocab_size=vocab_size, context_len=ctx, m_layer_sizes=head, **p))


def count_gates(model) -> int:
    from griffith_logic.layers.lut import LutLayer
    return sum(m.out_dim for m in model.modules() if isinstance(m, LutLayer))


def switch_to_hard_st(model) -> int:
    """softmax パラメータ化の LUT 層を hard_st 学習へ切替える (independent は hard_st 非対応なので据え置き)."""
    from griffith_logic.layers.lut import LutLayer
    n = 0
    for m in model.modules():
        if isinstance(m, LutLayer) and m.parameterization in ('softmax', 'warp'):
            m.selection = 'hard_st'
            n += 1
    return n


def lr_lambda(step: int, warmup: int, total: int, min_frac: float) -> float:
    if step < warmup:
        return (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * prog))


def masked_metrics(logits, y, mask):
    lg = logits[mask]
    t = y[mask]
    loss = F.cross_entropy(lg, t)
    acc = (lg.argmax(-1) == t).float().mean()
    return loss, acc


@torch.no_grad()
def calibrate_hard_scale(model, task, args, device, n_batches: int = 5) -> float:
    """hard 出力 (整数の票数) に掛ける温度を、学習データ上の交差エントロピー最小で選ぶ.

    正のスカラー倍なので argmax (= 回路が出す文字) は変わらない。確率としての較正だけ。
    """
    was_training = model.training
    model.eval()
    gen = torch.Generator().manual_seed(999)
    logits, targets = [], []
    for _ in range(n_batches):
        x, y, mask = task.get_batch('train', args.batch, args.ctx, gen)
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        logits.append(model(x)[mask].float())
        targets.append(y[mask])
    model.train(was_training)
    lg, t = torch.cat(logits), torch.cat(targets)
    scales = torch.logspace(-2, 1.5, 71).tolist()
    losses = [F.cross_entropy(lg * s, t).item() for s in scales]
    return scales[min(range(len(scales)), key=losses.__getitem__)]


@torch.no_grad()
def evaluate(model, task, args, hard: bool, device, scale: float = 1.0):
    was_training = model.training
    model.train(not hard)  # Griffith の規約: soft / hard は self.training で切替
    gen = torch.Generator().manual_seed(1234)
    tot_loss = tot_acc = 0.0
    for _ in range(args.eval_batches):
        x, y, mask = task.get_batch('val', args.batch, args.ctx, gen)
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        loss, acc = masked_metrics(model(x) * scale, y, mask)
        tot_loss += loss.item()
        tot_acc += acc.item()
    model.train(was_training)
    return tot_loss / args.eval_batches / LN2, tot_acc / args.eval_batches


@torch.no_grad()
def memory_ablation(model, task, args, device, scale: float = 1.0):
    """前ステップの状態を無視させた (s_t = (1-f_t) u_t) ときの hard 指標. 記憶の寄与を測る."""
    if not isinstance(model, LogicSSMLM):
        return None
    orig = logic_ssm.selective_scan
    logic_ssm.selective_scan = lambda f, u, s0=None: (1.0 - f) * u
    try:
        return evaluate(model, task, args, hard=True, device=device, scale=scale)
    finally:
        logic_ssm.selective_scan = orig


@torch.no_grad()
def sample(model, task, device, n=400, ctx=128, seed=0, scale: float = 1.0):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    ids = [task.chars.index('\n')]
    for _ in range(n):
        x = torch.tensor([ids[-ctx:]], device=device)
        probs = torch.softmax(model(x)[0, -1].float().cpu() * scale, -1)
        ids.append(torch.multinomial(probs, 1, generator=g).item())
    return task.decode(ids[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', choices=list(PRESETS), default='small')
    ap.add_argument('--task', choices=TASKS, default='shakespeare')
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--ctx', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-2)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--min-lr-frac', type=float, default=0.05)
    ap.add_argument('--switch-frac', type=float, default=0.0,
                    help='>0 なら全体のこの割合のステップで soft → hard_st に切替 (例 0.7)')
    ap.add_argument('--eval-every', type=int, default=250)
    ap.add_argument('--eval-batches', type=int, default=20)
    ap.add_argument('--out', default=None, help='保存先 (既定 runs/<preset>_<task>_s<seed>)。同じ場所で再実行すると再開')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--threads', type=int, default=0, help='CPU スレッド数 (0 = torch の既定)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--selection', choices=['preset', 'soft', 'hard_st'], default='preset',
                    help='LUT のゲート選択 (preset = プリセットの値)。hard_st は最初から回路と同じ選択で学習')
    ap.add_argument('--binarize', choices=['preset', 'none', 'state', 'block'], default='preset',
                    help='学習中から 0/1 にする範囲 (SSM のみ, preset = プリセットの値)')
    args = ap.parse_args()

    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    task = build_task(args.task)
    out = Path(args.out or f'runs/{args.preset}_{args.task}_s{args.seed}')
    out.mkdir(parents=True, exist_ok=True)

    cfg = resolve_config(args)
    model = build_model(cfg, task.vocab_size, args.ctx).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, args.warmup, args.steps, args.min_lr_frac))
    switch_step = int(args.steps * args.switch_frac) if args.switch_frac > 0 else None

    start, log, best = 0, [], float('inf')
    if (out / 'last.pt').exists():
        ck = torch.load(out / 'last.pt', map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        start, log, best = ck['step'], ck['log'], ck['best']
        if switch_step is not None and start >= switch_step:
            switch_to_hard_st(model)
        print(f'resumed from step {start}', flush=True)

    info = dict(preset=args.preset, task=args.task, device=device, gates=count_gates(model),
                params=sum(p.numel() for p in model.parameters()), config=cfg,
                args=vars(args))
    (out / 'info.json').write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps(info, default=str), flush=True)

    gen = torch.Generator().manual_seed(args.seed * 1_000_003 + start)  # 再開後も別のバッチ列になる
    t0 = time.time()
    model.train()
    for step in range(start + 1, args.steps + 1):
        if switch_step is not None and step == switch_step + 1:
            n = switch_to_hard_st(model)
            print(json.dumps(dict(event='switch_to_hard_st', step=step, layers=n)), flush=True)
        x, y, mask = task.get_batch('train', args.batch, args.ctx, gen)
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        loss, _ = masked_metrics(model(x), y, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            soft_bpc, soft_acc = evaluate(model, task, args, hard=False, device=device)
            hard_raw_bpc, hard_acc = evaluate(model, task, args, hard=True, device=device)
            scale = calibrate_hard_scale(model, task, args, device)
            hard_bpc, _ = evaluate(model, task, args, hard=True, device=device, scale=scale)
            rec = dict(step=step, lr=sched.get_last_lr()[0], train_bpc=loss.item() / LN2,
                       val_soft_bpc=soft_bpc, val_hard_bpc=hard_bpc, val_hard_bpc_raw=hard_raw_bpc,
                       hard_scale=scale, val_soft_acc=soft_acc, val_hard_acc=hard_acc,
                       sec_per_step=(time.time() - t0) / (step - start))
            if getattr(model, 'log_tau_scale', None) is not None:
                rec['tau_scale'] = model.log_tau_scale.exp().item()
            log.append(rec)
            print(json.dumps(rec), flush=True)
            if hard_bpc < best:
                best = hard_bpc
                torch.save(dict(model=model.state_dict(), step=step, rec=rec, hard_scale=scale), out / 'best.pt')
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            step=step, log=log, best=best), out / 'last.pt')
            (out / 'log.json').write_text(json.dumps(log, indent=1))

    # 最終報告は hard 指標が最良だった時点のモデルで行う
    ck = torch.load(out / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ck['model'])
    scale = ck.get('hard_scale', 1.0)
    summary = dict(best_step=ck['step'], hard_scale=scale, **{k: ck['rec'][k] for k in
                   ('val_soft_bpc', 'val_hard_bpc', 'val_soft_acc', 'val_hard_acc')})
    abl = memory_ablation(model, task, args, device, scale=scale)
    if abl is not None:
        summary['hard_bpc_no_memory'], summary['hard_acc_no_memory'] = abl
        summary['memory_contribution_bpc'] = abl[0] - summary['val_hard_bpc']
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(dict(summary=summary)), flush=True)
    if isinstance(task, Shakespeare):
        txt = sample(model, task, device, ctx=args.ctx, scale=scale)
        (out / 'sample_hard.txt').write_text(txt)
        print(f'--- sample (hard, best) ---\n{txt}', flush=True)


if __name__ == '__main__':
    main()
