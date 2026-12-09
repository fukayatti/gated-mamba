"""UCI-HAR でストリーミング行動認識を学習・評価する (論理ゲート SSM と浮動小数点の比較モデル).

例:
    python train_har.py --preset har_lut6 --steps 3000                       # 論理ゲート SSM (Colab 推奨)
    python train_har.py --preset gru --steps 3000                            # 浮動小数点 GRU (比較用)

評価 (論理ゲートモデルはすべて hard = 回路で評価):
  1. window_acc     公式の 2.56 秒窓をゼロ状態から流し、最後のサンプルでの判定の正解率 (既存手法との比較用)
  2. early_acc      窓の途中 (0.32 / 0.64 / 1.28 / 2.56 秒) で判定した場合の正解率
  3. stream_acc     テストの連続区間 (中央値 15 秒) を状態をリセットせず流し、各時刻の判定の正解率 (最初の 1.28 秒を除く)
  4. switch_latency 同じ被験者の別の行動の区間をつなげたストリームで、切り替わってから判定が追いつく (以後 0.5 秒正しい) までの秒数
  5. *_smooth       判定を「直近 0.5 秒の多数決」にした場合 (回路ではクラスごとのカウンタで実現できる)。比較モデルにも同じ処理をする
  6. 回路の大きさ   ゲート数・状態ビット数 / 比較モデルはパラメータ数と 8bit 量子化時のサイズ
  論理ゲートモデルは診断用に soft (連続緩和) での窓の正解率も出す
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import logic_ssm
from gm_har import HAR, HZ, LABELS
from logic_ssm import LogicSSMLM, LogicSSMLMConfig

_LOGIC_COMMON = dict(shift=3, f_init='multiscale', learn_tau=True, binarize='block', selection='hard_st')
PRESETS = {
    # 論理ゲート SSM (回路そのものを学習する設定)。group_factor = 1 クラスあたりの出力ゲート数
    'har_lut6': dict(kind='ssm', d_channels=128, state_width=64, n_blocks=2, group_factor=32,
                     f_n_inputs=6, f_parameterization='independent', **_LOGIC_COMMON),
    'har_lut2': dict(kind='ssm', d_channels=128, state_width=64, n_blocks=2, group_factor=32, **_LOGIC_COMMON),
    'har_lut6_tiny': dict(kind='ssm', d_channels=64, state_width=32, n_blocks=2, group_factor=16,
                          f_n_inputs=6, f_parameterization='independent', **_LOGIC_COMMON),
    # --- 改善案 (har_lut6 から 1 か所ずつ変える) ---
    # とびとびの過去 (1〜32 サンプル前 = 0.02〜0.64 秒前) を入力に足す: 歩調の周期のような特徴を作りやすくする
    'har_taps': dict(kind='ssm', d_channels=128, state_width=64, n_blocks=2, group_factor=32,
                     f_n_inputs=6, f_parameterization='independent', **{**_LOGIC_COMMON, 'shift': 0},
                     taps=(1, 2, 4, 8, 16, 32)),
    # 大きくする (約 3 倍のゲート。それでも 8bit の GRU より小さい)
    'har_wide': dict(kind='ssm', d_channels=256, state_width=128, n_blocks=3, group_factor=64,
                     f_n_inputs=6, f_parameterization='independent', **_LOGIC_COMMON),
    # 入力を細かくする (センサー値 8 段階 → 16 段階): 重力の向きの細かい違い (座る / 立つ) を拾いやすくする
    'har_bits16': dict(kind='ssm', d_channels=128, state_width=64, n_blocks=2, group_factor=32,
                       f_n_inputs=6, f_parameterization='independent', n_thresholds=16, **_LOGIC_COMMON),
    # 診断用: soft (連続緩和) で学習する。soft の正解率が高ければ「回路そのものを学習する方法」が、
    # soft でも低ければ構造が限界になっているとわかる (回路での正解率は崩れる可能性が高い)
    'har_soft': dict(kind='ssm', d_channels=128, state_width=64, n_blocks=2, group_factor=32,
                     f_n_inputs=6, f_parameterization='independent',
                     **{**_LOGIC_COMMON, 'binarize': 'none', 'selection': 'soft'}),
    # 浮動小数点の比較モデル (TinyML で現実的な相手)。入力は標準化した生信号 9ch
    'gru': dict(kind='gru', hidden=64),
    'gru_small': dict(kind='gru', hidden=32),
}


class GRUClassifier(nn.Module):
    """比較用: 1 層 GRU + 線形層。1 サンプルずつ流せる (状態は hidden 個の実数)."""

    def __init__(self, in_dim: int, hidden: int, n_classes: int):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_classes)

    def forward(self, x):
        return self.out(self.gru(x)[0])


def make_data(preset: str, seed: int = 0) -> HAR:
    """プリセットに合わせた入力の段階数で HAR を読む."""
    return HAR(seed=seed, n_thresholds=PRESETS[preset].get('n_thresholds', 8))


def build_model(p: dict, data: HAR):
    p = dict(p)
    kind = p.pop('kind')
    p.pop('n_thresholds', None)
    if kind == 'gru':
        return GRUClassifier(data.in_raw, p['hidden'], data.n_classes), 'raw'
    gf = p.pop('group_factor')
    cfg = LogicSSMLMConfig(vocab_size=data.n_classes, in_bits=data.in_bits, m_layer_sizes=[data.n_classes * gf], **p)
    return LogicSSMLM(cfg), 'bits'


def size_report(model) -> dict:
    if isinstance(model, LogicSSMLM):
        from griffith_logic.layers.lut import LutLayer
        cfg = model.config
        gates = sum(m.out_dim for m in model.modules() if isinstance(m, LutLayer))
        history = max(cfg.taps) if cfg.taps else cfg.shift
        state_bits = cfg.n_blocks * cfg.state_width * (1 + history)  # 状態 s + 過去 history サンプル分のシフトレジスタ
        return dict(gates=gates, state_bits=state_bits, state_bytes=math.ceil(state_bits / 8))
    n = sum(p.numel() for p in model.parameters())
    hidden = model.gru.hidden_size
    return dict(params=n, int8_kb=round(n / 1024, 1), state_floats=hidden)


def logits_of(model, x, scale=1.0):
    return model(x) * scale


SMOOTH = HZ // 2  # 多数決をとる長さ (0.5 秒)
EVAL_BATCH = 64   # 評価・較正で一度に流す窓の数 (har_wide + LUT6 で 1024 本を一度に流すと T4 の 15GB を超えた)


def smooth_preds(pred: torch.Tensor, n_classes: int, k: int = SMOOTH) -> torch.Tensor:
    """(..., T) の判定を「直近 k サンプルの多数決」にする (因果的: 未来は見ない)."""
    oh = F.one_hot(pred, n_classes).float()
    cs = oh.cumsum(-2)
    past = torch.cat([torch.zeros_like(cs[..., :k, :]), cs[..., :-k, :]], dim=-2) if cs.shape[-2] > k else torch.zeros_like(cs)
    return (cs - past).argmax(-1)


def latency(ok: np.ndarray, hold: int = HZ // 2):
    run = np.convolve(ok.astype(int), np.ones(hold, int), 'valid') == hold
    return int(np.argmax(run)) / HZ if run.any() else None


@torch.no_grad()
def evaluate(model, data: HAR, split: str, inp: str, device, scale=1.0, batch=None, full=False):
    """split の評価指標. full=True でストリーム・切り替えの指標も計算する (テスト用)."""
    model.eval()
    batch = batch or EVAL_BATCH
    idx = 0 if inp == 'bits' else 1
    C = data.n_classes
    checkpoints = [16, 32, 64, 128]
    correct = {c: 0 for c in checkpoints}
    n = smooth_hit = soft_hit = 0
    loss_sum = 0.0
    for b in data.window_batches(split, batch):
        x, y = b[idx].to(device), b[2].to(device)
        lg = logits_of(model, x, scale)
        pred = lg.argmax(-1)
        loss_sum += F.cross_entropy(lg[:, -1], y, reduction='sum').item()
        for c in checkpoints:
            correct[c] += (pred[:, c - 1] == y).sum().item()
        smooth_hit += (smooth_preds(pred, C)[:, -1] == y).sum().item()
        if isinstance(model, LogicSSMLM):  # 診断用: soft (連続緩和) での判定
            model.train()
            soft_hit += (model(x)[:, -1].argmax(-1) == y).sum().item()
            model.eval()
        n += len(y)
    res = dict(window_acc=correct[128] / n, window_acc_smooth=smooth_hit / n, window_loss=loss_sum / n,
               early_acc={f'{c / HZ:.2f}s': correct[c] / n for c in checkpoints})
    if isinstance(model, LogicSSMLM):
        res['soft_window_acc'] = soft_hit / n
    if not full:
        return res

    # 連続区間をリセットせずに流す (並列スキャンと逐次処理は回路でビット一致することをテストで確認済み)
    for tag, post in (('', lambda p: p), ('_smooth', lambda p: smooth_preds(p, C))):
        hit = tot = 0
        for sg in data.segments[split]:
            x = torch.from_numpy(sg.bits if inp == 'bits' else sg.raw)[None].to(device)
            pred = post(logits_of(model, x, scale)[0].argmax(-1)).cpu().numpy()
            hit += (pred[64:] == sg.label).sum()
            tot += max(0, len(pred) - 64)
        res[f'stream_acc{tag}'] = hit / tot

        # 以後 0.5 秒正しい判定が続いたら「追いついた」とみなす
        lat, missed = [], 0
        for bits, raw, labels, cut in data.transition_streams(split):
            x = torch.from_numpy(bits if inp == 'bits' else raw)[None].to(device)
            pred = post(logits_of(model, x, scale)[0].argmax(-1)).cpu().numpy()
            t = latency((pred == labels)[cut:])
            if t is None:
                missed += 1
            else:
                lat.append(t)
        res[f'switch_latency_median_s{tag}'] = float(np.median(lat)) if lat else None
        res[f'switch_latency_p90_s{tag}'] = float(np.percentile(lat, 90)) if lat else None
        res[f'switch_missed{tag}'] = missed
    res['switch_streams'] = len(data.transition_streams(split))
    return res


@torch.no_grad()
def calibrate_scale(model, data: HAR, inp: str, device) -> float:
    """回路の整数票数に掛ける温度を訓練窓で選ぶ (正のスカラー倍なので判定 = argmax は不変)."""
    if not isinstance(model, LogicSSMLM):
        return 1.0
    model.eval()
    x, r, y = data.windows['train']
    gen = np.random.default_rng(0).choice(len(y), size=min(1024, len(y)), replace=False)
    # 一度に流すと幅の広いモデル (LUT6) で GPU メモリが溢れるので小分けにする
    lg = torch.cat([model(torch.from_numpy(x[gen[a:a + EVAL_BATCH]]).to(device))[:, -1].float()
                    for a in range(0, len(gen), EVAL_BATCH)])
    t = torch.from_numpy(y[gen]).to(device)
    scales = torch.logspace(-2, 1.5, 71).tolist()
    losses = [F.cross_entropy(lg * s, t).item() for s in scales]
    return scales[int(np.argmin(losses))]


@torch.no_grad()
def memory_ablation(model, data: HAR, device, scale) -> float | None:
    """前ステップの状態を無視させた (s_t = (1-f_t) u_t) ときのテスト窓正解率."""
    if not isinstance(model, LogicSSMLM):
        return None
    orig = logic_ssm.selective_scan
    logic_ssm.selective_scan = lambda f, u, s0=None: (1.0 - f) * u
    try:
        return evaluate(model, data, 'test', 'bits', device, scale)['window_acc']
    finally:
        logic_ssm.selective_scan = orig


def set_hardness(model: LogicSSMLM, p: float, gen: torch.Generator | None = None) -> None:
    """各層を確率 p で「回路と同じ計算」(hard_st ゲート選択 / 0/1 化) に、残りを soft にする.

    p=0 で全部 soft、p=1 で全部回路と同じ。--harden-steps で p を 0 → 1 に上げていく (徐々に硬くする)。
    """
    from griffith_logic.layers.lut import LutLayer

    def coin() -> bool:
        return bool(torch.rand((), generator=gen) < p)

    for m in model.modules():
        if isinstance(m, LutLayer) and m.parameterization in ('softmax', 'warp'):
            m.selection = 'hard_st' if coin() else 'soft'
    for blk in model.blocks:
        blk.bin_state = coin()
        blk.bin_block = coin()
    model.bin_input = coin()


def load_run_model(run_dir: str, device):
    """保存済みラン (info.json + best.pt) のモデルを読む. 教師や初期値に使う."""
    info = json.loads((Path(run_dir) / 'info.json').read_text())

    class _Shape:  # データを読まずにモデルの形だけ決める
        in_bits, in_raw, n_classes = info.get('in_bits', 72), 9, len(LABELS)
    model, inp = build_model(PRESETS[info['preset']], _Shape)
    model.load_state_dict(torch.load(Path(run_dir) / 'best.pt', map_location=device, weights_only=False)['model'])
    return model.to(device), inp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', choices=list(PRESETS), default='har_lut6')
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--ctx', type=int, default=256, help='学習ストリームの長さ (サンプル数, 50Hz)')
    ap.add_argument('--switch-prob', type=float, default=0.5, help='学習ストリームに行動の切り替わりを入れる確率')
    ap.add_argument('--burn-in', type=int, default=16, help='各ストリームの最初の何サンプルを損失から外すか')
    ap.add_argument('--lr', type=float, default=None, help='既定: 論理 1e-2 / GRU 3e-3')
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--eval-every', type=int, default=250)
    ap.add_argument('--out', default=None)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--seed', type=int, default=0)
    # soft で学んだ性能を回路へ移す方法 (組み合わせ可)
    ap.add_argument('--init-from', default=None,
                    help='このラン (例 runs/har/har_soft_s0) の best.pt の重みから始める (同じ構造のプリセットどうし)')
    ap.add_argument('--teacher', default=None,
                    help='このランのモデルを soft で動かした予測を教師にして蒸留する')
    ap.add_argument('--kd-alpha', type=float, default=0.7, help='蒸留の損失の重み (残りは正解ラベル)')
    ap.add_argument('--kd-temp', type=float, default=2.0, help='蒸留の温度')
    ap.add_argument('--harden-steps', type=int, default=0,
                    help='>0 なら soft から始め、このステップ数で各層を回路の計算にする確率を 0 → 1 に上げる')
    args = ap.parse_args()

    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    torch.manual_seed(args.seed)
    data = make_data(args.preset, args.seed)
    model, inp = build_model(PRESETS[args.preset], data)
    model = model.to(device)
    if args.init_from:
        src = torch.load(Path(args.init_from) / 'best.pt', map_location=device, weights_only=False)['model']
        model.load_state_dict(src)
        if getattr(model, 'log_tau_scale', None) is not None:
            # soft で学習した温度は soft の出力用で、回路の整数票数に掛けると極端に過信して損失が爆発する
            # (1 本目の fromsoft で学習の損失が 3〜5 になった)。回路の出力に合わせて較正し直してから始める
            s0 = calibrate_scale(model, data, inp, device)
            with torch.no_grad():
                model.log_tau_scale.fill_(math.log(s0))
            print(f'initialized from {args.init_from} (output temperature recalibrated for the circuit: {s0:.3f})',
                  flush=True)
        else:
            print(f'initialized from {args.init_from}', flush=True)
    teacher = None
    if args.teacher:
        teacher, t_inp = load_run_model(args.teacher, device)
        assert t_inp == inp, '教師と生徒の入力の種類が違う'
        teacher.train()  # 教師は soft (連続緩和) で動かす
        for p_ in teacher.parameters():
            p_.requires_grad_(False)
        print(f'teacher: {args.teacher}', flush=True)
    if args.harden_steps and not isinstance(model, LogicSSMLM):
        raise SystemExit('--harden-steps は論理ゲートモデル専用です')
    hard_gen = torch.Generator().manual_seed(args.seed + 7)
    lr = args.lr or (1e-2 if inp == 'bits' else 3e-3)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * (
        0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    out = Path(args.out or f'runs/har/{args.preset}_s{args.seed}')
    out.mkdir(parents=True, exist_ok=True)

    start, log, best = 0, [], -1.0
    if (out / 'last.pt').exists():
        ck = torch.load(out / 'last.pt', map_location=device, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        start, log, best = ck['step'], ck['log'], ck['best']
        print(f'resumed from step {start}', flush=True)
    info = dict(preset=args.preset, device=device, config=PRESETS[args.preset], args=vars(args),
                val_subjects=data.val_subjects, in_bits=data.in_bits, **size_report(model))
    (out / 'info.json').write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps(info, default=str), flush=True)

    gen = torch.Generator().manual_seed(args.seed * 1_000_003 + start)
    t0 = time.time()
    for step in range(start + 1, args.steps + 1):
        model.train()
        xb, rb, yb = data.train_batch(args.batch, args.ctx, gen, args.switch_prob)
        x = (xb if inp == 'bits' else rb).to(device)
        y = yb.to(device)
        y[:, :args.burn_in] = -1
        if args.harden_steps:
            set_hardness(model, min(1.0, step / args.harden_steps), hard_gen)
        lg = model(x)
        loss = F.cross_entropy(lg.reshape(-1, data.n_classes), y.reshape(-1), ignore_index=-1)
        if teacher is not None:
            with torch.no_grad():
                t_lg = teacher(x)
            valid = y >= 0
            T = args.kd_temp
            kd = F.kl_div(F.log_softmax(lg[valid] / T, -1), F.softmax(t_lg[valid] / T, -1),
                          reduction='batchmean') * T * T
            loss = (1 - args.kd_alpha) * loss + args.kd_alpha * kd
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            scale = calibrate_scale(model, data, inp, device)
            val = evaluate(model, data, 'val', inp, device, scale)
            rec = dict(step=step, lr=sched.get_last_lr()[0], train_loss=loss.item(),
                       val_window_acc=val['window_acc'], val_window_acc_smooth=val['window_acc_smooth'],
                       val_soft_window_acc=val.get('soft_window_acc'), val_early_acc=val['early_acc'],
                       sec_per_step=(time.time() - t0) / (step - start))
            log.append(rec)
            print(json.dumps(rec), flush=True)
            if val['window_acc'] > best:  # モデル選択は検証用の被験者で行う (テストは最後に 1 回だけ)
                best = val['window_acc']
                torch.save(dict(model=model.state_dict(), step=step, scale=scale), out / 'best.pt')
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            step=step, log=log, best=best), out / 'last.pt')
            (out / 'log.json').write_text(json.dumps(log, indent=1))

    ck = torch.load(out / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ck['model'])
    test = evaluate(model, data, 'test', inp, device, ck['scale'], full=True)
    summary = dict(best_step=ck['step'], val_window_acc=best, **{f'test_{k}': v for k, v in test.items()},
                   **size_report(model))
    abl = memory_ablation(model, data, device, ck['scale'])
    if abl is not None:
        summary['test_window_acc_no_memory'] = abl
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(dict(summary=summary), default=float), flush=True)


if __name__ == '__main__':
    main()
