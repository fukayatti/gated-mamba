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


@pytest.mark.parametrize('preset,task', [('small', 'shakespeare'), ('copy_lut2', 'selective_copy')])
def test_train_smoke_and_resume(tmp_path, preset, task):
    common = [sys.executable, 'train.py', '--preset', preset, '--task', task, '--eval-every', '2',
              '--eval-batches', '1', '--batch', '4', '--ctx', '32', '--warmup', '1', '--switch-frac', '0.5',
              '--out', str(tmp_path / 'run')]
    subprocess.run(common + ['--steps', '2'], cwd=ROOT, check=True, capture_output=True)
    r = subprocess.run(common + ['--steps', '4'], cwd=ROOT, check=True, capture_output=True, text=True)
    assert 'resumed from step 2' in r.stdout
    assert (tmp_path / 'run' / 'summary.json').exists()
