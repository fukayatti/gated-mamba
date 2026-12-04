"""UCI-HAR (スマホの加速度・ジャイロによる行動認識) をストリーミング検知のタスクとして扱う.

UCI-HAR の窓 (2.56 秒 = 50Hz × 128 サンプル) は被験者ごとの連続記録を 50% ずつ重ねて切り出したもので、
ファイル内でほぼ時間順に並んでいる。隣り合う窓の「後半 == 次の前半」をたどって**連続した区間**を復元し、
1 サンプル (1/50 秒) ずつモデルに流し込む「リアルタイム風」の評価を行う。

- 区間は 1 つの行動だけを含む (データセットが行動の切り替わりの時間帯を除いているため)
- 切り替わりは「同じ被験者の別の行動の区間をつなげる」ことで模擬する (つなぎ目は本物の動作の移行ではない)
- 実数のセンサー値は、訓練データの分位点で決めた閾値による温度計符号 (0/1 ビット) にしてから入力する
- 公式の分割 (訓練 21 人 / テスト 9 人) を守り、モデル選択用の検証には訓練側の被験者の一部を使う
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

LABELS = ('walking', 'upstairs', 'downstairs', 'sitting', 'standing', 'laying')
LABELS_JA = ('歩く', '階段を上る', '階段を下る', '座る', '立つ', '横になる')
HZ = 50
WINDOW = 128
HOP = 64


@dataclass
class Segment:
    """1 つの行動の連続した記録 (L, bits) と、そのラベル・被験者."""
    bits: np.ndarray      # (L, C*T) float32 の 0/1 (論理ゲートモデル用)
    raw: np.ndarray       # (L, C) 訓練データの平均・標準偏差で正規化した実数 (浮動小数点の比較モデル用)
    label: int
    subject: int


def stitch_segments(x: np.ndarray, y: np.ndarray, s: np.ndarray) -> list[tuple[np.ndarray, int, int]]:
    """隣接窓の重なりが一致する範囲をつなげて、連続区間 (C, L) を復元する."""
    cont = (s[1:] == s[:-1]) & (y[1:] == y[:-1]) & np.isclose(x[:-1, :, HOP:], x[1:, :, :HOP], atol=1e-6).all(axis=(1, 2))
    starts = np.r_[0, np.where(~cont)[0] + 1]
    ends = np.r_[starts[1:], len(x)]
    segs = []
    for a, b in zip(starts, ends):
        sig = np.concatenate([x[a]] + [x[i][:, HOP:] for i in range(a + 1, b)], axis=1)
        segs.append((sig, int(y[a]), int(s[a])))
    return segs


class HAR:
    """UCI-HAR をビット列の時系列として提供する.

    Args:
        n_thresholds: 1 チャネルあたりの温度計ビット数 (入力は 9 × n_thresholds ビット / サンプル)
        val_subjects: 訓練側の被験者のうち、モデル選択 (検証) に回す人数
    """

    n_classes = len(LABELS)

    def __init__(self, root: str = 'data/uci-har', n_thresholds: int = 8, val_subjects: int = 4, seed: int = 0):
        from griffith_logic.datasets.har import fit_thermometer_thresholds, load_uci_har

        xtr, ytr, xte, yte, str_, ste = load_uci_har(root=root, return_subjects=True)
        self.thresholds = fit_thermometer_thresholds(xtr, n_thresholds)  # 訓練データだけから決める
        self.in_bits = xtr.shape[1] * n_thresholds
        self.in_raw = xtr.shape[1]
        self.mean = xtr.mean(axis=(0, 2), keepdims=True)
        self.std = xtr.std(axis=(0, 2), keepdims=True) + 1e-6

        subjects = np.unique(str_)
        rng = np.random.default_rng(seed)
        val_ids = set(rng.choice(subjects, size=val_subjects, replace=False).tolist())
        is_val = np.isin(str_, list(val_ids))

        self.windows = {
            'train': (self.encode(xtr[~is_val]), self.normalize(xtr[~is_val]), ytr[~is_val]),
            'val': (self.encode(xtr[is_val]), self.normalize(xtr[is_val]), ytr[is_val]),
            'test': (self.encode(xte), self.normalize(xte), yte),
        }
        self.segments = {
            'train': self._segments(xtr[~is_val], ytr[~is_val], str_[~is_val]),
            'val': self._segments(xtr[is_val], ytr[is_val], str_[is_val]),
            'test': self._segments(xte, yte, ste),
        }
        self.val_subjects = sorted(val_ids)

    def encode(self, x: np.ndarray) -> np.ndarray:
        """(N, C, L) 実数 → (N, L, C*T) の 0/1 (時刻ごとに 1 本のビット列)."""
        from griffith_logic.datasets.har import thermometer_encode

        b = thermometer_encode(x, thresholds=self.thresholds)          # (N, C, L, T)
        return b.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1).astype(np.float32)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """(N, C, L) 実数 → (N, L, C) の標準化した実数."""
        return ((x - self.mean) / self.std).transpose(0, 2, 1).astype(np.float32)

    def _segments(self, x, y, s) -> list[Segment]:
        return [Segment(self.encode(sig[None])[0], self.normalize(sig[None])[0], lab, sub)
                for sig, lab, sub in stitch_segments(x, y, s)]

    # ---- 学習用バッチ -------------------------------------------------------------------

    def train_batch(self, B: int, T: int, gen: torch.Generator, switch_prob: float = 0.5):
        """長さ T のストリームを B 本作る. 返り値は (bits (B,T,in_bits), raw (B,T,in_raw), labels (B,T)).

        switch_prob の確率で、同じ被験者の別の行動の区間を途中からつなげる (切り替わりの模擬)。
        区間が T より短いときの埋め草の位置はラベル -1 (損失・評価から外す)。
        """
        segs = self.segments['train']
        by_subject: dict[int, list[Segment]] = {}
        for sg in segs:
            by_subject.setdefault(sg.subject, []).append(sg)
        xs = np.zeros((B, T, self.in_bits), np.float32)
        rs = np.zeros((B, T, self.in_raw), np.float32)
        ys = np.zeros((B, T), np.int64)
        for i in range(B):
            sg = segs[int(torch.randint(len(segs), (1,), generator=gen))]
            parts = [sg]
            if float(torch.rand((), generator=gen)) < switch_prob:
                others = [o for o in by_subject[sg.subject] if o.label != sg.label]
                if others:
                    parts.append(others[int(torch.randint(len(others), (1,), generator=gen))])
            stream = np.concatenate([p.bits for p in parts])
            raw = np.concatenate([p.raw for p in parts])
            labels = np.concatenate([np.full(len(p.bits), p.label) for p in parts])
            if len(parts) == 2:
                # つなぎ目がストリームの中ほどに来るように切り出す
                cut = len(parts[0].bits)
                lo = max(0, cut - T + 16)
                hi = min(cut - 16, len(stream) - T)
                start = int(torch.randint(lo, max(lo, hi) + 1, (1,), generator=gen)) if hi >= lo else max(0, cut - T // 2)
            else:
                start = int(torch.randint(0, max(1, len(stream) - T + 1), (1,), generator=gen))
            piece, lab = stream[start:start + T], labels[start:start + T]
            n = len(piece)
            xs[i, :n], rs[i, :n], ys[i, :n] = piece, raw[start:start + T], lab
            ys[i, n:] = -1
        return torch.from_numpy(xs), torch.from_numpy(rs), torch.from_numpy(ys)

    # ---- 評価用 -------------------------------------------------------------------------

    def window_batches(self, split: str, B: int):
        """公式の窓 (128 サンプル) をそのまま返す. 各窓はゼロ状態から流し始める."""
        x, r, y = self.windows[split]
        for a in range(0, len(x), B):
            yield torch.from_numpy(x[a:a + B]), torch.from_numpy(r[a:a + B]), torch.from_numpy(y[a:a + B])

    def transition_streams(self, split: str, max_streams: int | None = None):
        """同じ被験者の区間を記録順に 2 つずつつなげたストリーム (行動が変わる組だけ).

        Returns: list of (bits (L, in_bits), raw (L, in_raw), labels (L,), cut)  cut = 切り替わりの時刻
        """
        out = []
        segs = self.segments[split]
        for a, b in zip(segs[:-1], segs[1:]):
            if a.subject == b.subject and a.label != b.label:
                bits = np.concatenate([a.bits, b.bits])
                raw = np.concatenate([a.raw, b.raw])
                labels = np.concatenate([np.full(len(a.bits), a.label), np.full(len(b.bits), b.label)])
                out.append((bits, raw, labels, len(a.bits)))
        return out[:max_streams] if max_streams else out
