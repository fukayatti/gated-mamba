"""Logic Selective SSM の基本性質のテスト (CPU で数十秒)."""
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gm_tasks import SelectiveCopy  # noqa: E402
from logic_ssm import LogicSSMLM, LogicSSMLMConfig, selective_scan, sequential_scan  # noqa: E402

LUT6_F = dict(f_n_inputs=6, f_parameterization='independent', f_init='multiscale', learn_tau=True)


def test_scan_soft_matches_sequential():
    torch.manual_seed(0)
    f, u = torch.rand(4, 64, 8), torch.rand(4, 64, 8)
    assert torch.allclose(selective_scan(f, u), sequential_scan(f, u), atol=1e-5)


def test_scan_hard_is_bit_exact():
    torch.manual_seed(0)
    f, u = (torch.rand(4, 64, 8) > 0.5).float(), (torch.rand(4, 64, 8) > 0.5).float()
    s = selective_scan(f, u)
    assert torch.equal(s, sequential_scan(f, u))
    assert set(s.unique().tolist()) <= {0.0, 1.0}


@pytest.mark.parametrize('extra', [{}, LUT6_F], ids=['lut2', 'lut6_f'])
def test_model_hard_parallel_equals_streaming(extra):
    torch.manual_seed(0)
    m = LogicSSMLM(LogicSSMLMConfig(shift=3, **extra)).eval()
    x = torch.randint(0, 65, (2, 40))
    with torch.no_grad():
        a = m(x)
        m.set_sequential(True)
        b = m(x)
    assert torch.equal(a, b)


def test_model_is_causal():
    torch.manual_seed(0)
    m = LogicSSMLM(LogicSSMLMConfig(shift=3, **LUT6_F)).eval()
    x = torch.randint(0, 65, (2, 40))
    with torch.no_grad():
        assert torch.equal(m(x)[:, :20], m(x[:, :20]))


def test_multiscale_init_orders_keep_rates():
    torch.manual_seed(0)
    m = LogicSSMLM(LogicSSMLMConfig(shift=3, **LUT6_F)).eval()
    fs = []
    m.blocks[0].f_gate.register_forward_hook(lambda mod, i, o: fs.append(o))
    with torch.no_grad():
        m(torch.randint(0, 65, (8, 64)))
    f = fs[0].reshape(-1, m.config.state_width)
    long_, mid, short = (f[:, g::3].mean().item() for g in range(3))
    assert long_ > mid > short


def test_selective_copy_batch():
    task = SelectiveCopy(n_data=8, k=8)
    x, y, mask = task.get_batch('train', 16, 64, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == mask.shape == (16, 64)
    assert (x[:, :56] >= 2).sum(1).eq(8).all()          # データ記号はちょうど 8 個
    assert (x[:, 56:] == 1).all()                        # 末尾 8 個はマーカー
    data_in_order = x[:, :56][x[:, :56] >= 2].reshape(16, 8)
    assert torch.equal(y[:, 56:], data_in_order)         # 正解は出現順のデータ
    assert mask.sum() == 16 * 8


@pytest.mark.parametrize('preset,task', [('small', 'shakespeare'), ('copy_lut2', 'selective_copy'), ('lut6_ste_hardst', 'shakespeare')])
def test_train_smoke_and_resume(tmp_path, preset, task):
    common = [sys.executable, 'train.py', '--preset', preset, '--task', task, '--eval-every', '2',
              '--eval-batches', '1', '--batch', '4', '--ctx', '32', '--warmup', '1', '--switch-frac', '0.5',
              '--out', str(tmp_path / 'run')]
    subprocess.run(common + ['--steps', '2'], cwd=ROOT, check=True, capture_output=True)
    r = subprocess.run(common + ['--steps', '4'], cwd=ROOT, check=True, capture_output=True, text=True)
    assert 'resumed from step 2' in r.stdout
    assert (tmp_path / 'run' / 'summary.json').exists()


@pytest.mark.parametrize('level', ['state', 'block'])
def test_binarize_makes_training_forward_binary_and_keeps_gradients(level):
    torch.manual_seed(0)
    m = LogicSSMLM(LogicSSMLMConfig(shift=3, binarize=level, **LUT6_F)).train()
    seen = {}
    blk = m.blocks[0]
    orig = blk.forward

    def spy(x):
        import logic_ssm
        scan = logic_ssm.selective_scan

        def capture(f, u, s0=None):
            seen['f'], seen['u'] = f, u
            return scan(f, u, s0)
        logic_ssm.selective_scan = capture
        try:
            return orig(x)
        finally:
            logic_ssm.selective_scan = scan
    blk.forward = spy
    x = torch.randint(0, 65, (2, 32))
    m(x).sum().backward()
    for k in ('f', 'u'):
        assert set(seen[k].unique().tolist()) <= {0.0, 1.0}, k
    grads = [p.grad for p in blk.f_gate.parameters()]
    assert all(g is not None and g.abs().sum() > 0 for g in grads)  # straight-through で勾配が届く


def test_hard_st_with_lut6_forget_gate_builds():
    m = LogicSSMLM(LogicSSMLMConfig(shift=3, selection='hard_st', binarize='block', **LUT6_F))
    assert m.blocks[0].f_gate.layers[0].selection == 'soft'
    assert m.blocks[0].u_gate.layers[0].selection == 'hard_st'


def test_learned_tau_is_not_applied_in_hard_mode():
    torch.manual_seed(0)
    m = LogicSSMLM(LogicSSMLMConfig(learn_tau=True))
    with torch.no_grad():
        m.log_tau_scale.fill_(3.0)
    m.eval()
    x = torch.randint(0, 65, (2, 16))
    with torch.no_grad():
        logits = m(x)
    assert torch.equal(logits, logits.round())  # hard は整数の票数のまま (温度を掛けていない)


@pytest.mark.parametrize('k', [1, 2, 8])
def test_recall_tasks(k):
    from gm_tasks import build_task
    task = build_task(f'recall_k{k}')
    x, y, mask = task.get_batch('train', 8, 64, torch.Generator().manual_seed(0))
    L = 64 - k
    assert (x[:, :L] >= 2).sum(1).eq(k).all()
    assert (x[:, L:] == 1).all()
    assert torch.equal(y[:, L:], x[:, :L][x[:, :L] >= 2].reshape(8, k))
    assert mask.sum() == 8 * k


@pytest.mark.parametrize('preset,task', [('mem_lut6', 'recall_k2'), ('mem_mixer', 'recall_k1'),
                                         ('wide_lut6_ste_hardst', 'shakespeare')])
def test_new_presets_train(tmp_path, preset, task):
    r = subprocess.run([sys.executable, 'train.py', '--preset', preset, '--task', task, '--steps', '2',
                        '--eval-every', '2', '--eval-batches', '1', '--batch', '4', '--ctx', '32',
                        '--warmup', '1', '--out', str(tmp_path / 'run')],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:]
    assert (tmp_path / 'run' / 'summary.json').exists()


def test_stitch_segments_rebuilds_continuous_signal():
    import numpy as np
    from gm_har import HOP, WINDOW, stitch_segments
    rng = np.random.default_rng(0)
    sig = rng.normal(size=(9, HOP * 6)).astype(np.float32)          # 1 本の連続記録
    wins = np.stack([sig[:, i * HOP:i * HOP + WINDOW] for i in range(5)])
    other = rng.normal(size=(2, 9, WINDOW)).astype(np.float32)       # つながらない窓 (別の記録)
    x = np.concatenate([wins, other])
    y = np.array([3] * 5 + [3, 1])
    s = np.array([7] * 7)
    segs = stitch_segments(x, y, s)
    assert len(segs) == 3
    assert np.array_equal(segs[0][0], sig)                           # 5 窓 → 元の連続信号に戻る
    assert [g[1] for g in segs] == [3, 3, 1]


def test_bit_input_model_streams_bit_exact():
    torch.manual_seed(0)
    m = LogicSSMLM(LogicSSMLMConfig(vocab_size=6, in_bits=72, d_channels=64, state_width=32,
                                    m_layer_sizes=[96], binarize='block', selection='hard_st', **LUT6_F)).eval()
    x = (torch.rand(2, 50, 72) > 0.5).float()
    with torch.no_grad():
        a = m(x)
        m.set_sequential(True)
        b = m(x)
    assert a.shape == (2, 50, 6) and torch.equal(a, b)


def test_smooth_preds_is_causal_majority():
    from train_har import smooth_preds
    pred = torch.tensor([[0, 0, 1, 1, 1, 2, 1, 1]])
    out = smooth_preds(pred, 3, k=3)
    # 各時刻で直近 3 つの多数決 (同数のときは番号の小さいクラス)
    assert out.tolist() == [[0, 0, 0, 1, 1, 1, 1, 1]]
    # 未来を見ていない: 後ろを書き換えても前の出力は変わらない
    pred2 = pred.clone(); pred2[0, 6:] = 2
    assert torch.equal(smooth_preds(pred2, 3, k=3)[:, :6], out[:, :6])


def test_taps_model_is_causal_and_streams_bit_exact():
    torch.manual_seed(0)
    m = LogicSSMLM(LogicSSMLMConfig(vocab_size=6, in_bits=72, d_channels=64, state_width=32, m_layer_sizes=[96],
                                    taps=(1, 2, 4, 8, 16, 32), binarize='block', selection='hard_st', **LUT6_F)).eval()
    x = (torch.rand(2, 80, 72) > 0.5).float()
    with torch.no_grad():
        a = m(x)
        assert torch.equal(a[:, :40], m(x[:, :40]))     # 因果的
        m.set_sequential(True)
        assert torch.equal(a, m(x))                      # 逐次処理とビット一致


def test_set_hardness_extremes():
    from train_har import set_hardness
    m = LogicSSMLM(LogicSSMLMConfig(vocab_size=6, in_bits=72, d_channels=64, state_width=32, m_layer_sizes=[96],
                                    binarize='block', selection='hard_st', **LUT6_F))
    softmax_layers = [l for l in m.modules() if type(l).__name__ == 'LutLayer' and l.parameterization == 'softmax']
    set_hardness(m, 0.0)
    assert all(l.selection == 'soft' for l in softmax_layers)
    assert not m.bin_input and not any(b.bin_state or b.bin_block for b in m.blocks)
    set_hardness(m, 1.0)
    assert all(l.selection == 'hard_st' for l in softmax_layers)
    assert m.bin_input and all(b.bin_state and b.bin_block for b in m.blocks)
    # p=1 なら学習時の順伝播が回路 (eval) と一致する
    x = (torch.rand(2, 30, 72) > 0.5).float()
    m.train()
    with torch.no_grad():
        a = m(x)
        m.eval()
        b = m(x)
    assert torch.equal(a.argmax(-1), b.argmax(-1))
