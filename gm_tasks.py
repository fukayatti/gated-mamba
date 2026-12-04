"""学習タスク: Tiny Shakespeare 文字 LM と、記憶だけを測る選択的コピー (Mamba 論文の Selective Copying).

どちらも get_batch(split, B, T, gen) -> (x, y, mask) を返す。
  x: (B, T) 入力トークン / y: (B, T) 正解 / mask: (B, T) bool  損失・正解率を取る位置
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import torch

SHAKESPEARE_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'


class Shakespeare:
    """文字レベル LM。90% を学習、10% を検証に使う (nanoGPT と同じ分割)."""

    def __init__(self, path: str | Path = 'data/tinyshakespeare.txt') -> None:
        path = Path(path)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(SHAKESPEARE_URL, path)
        text = path.read_text()
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        stoi = {c: i for i, c in enumerate(self.chars)}
        data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        n = int(0.9 * len(data))
        self.splits = {'train': data[:n], 'val': data[n:]}

    def get_batch(self, split: str, B: int, T: int, gen: torch.Generator):
        data = self.splits[split]
        ix = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
        x = torch.stack([data[i:i + T] for i in ix])
        y = torch.stack([data[i + 1:i + T + 1] for i in ix])
        return x, y, torch.ones_like(x, dtype=torch.bool)

    def decode(self, ids) -> str:
        return ''.join(self.chars[i] for i in ids)


class SelectiveCopy:
    """選択的コピー: 長さ T-k のノイズ列に k 個のデータ記号がランダムな位置に散らばり、
    続く k 個のマーカー位置で、そのデータ記号を出現順に答える。

    語彙: 0 = 空白(ノイズ), 1 = マーカー, 2.. = データ記号。
    データの位置がランダムなので、固定窓の畳み込みやシフトだけでは解けず、
    「データ記号を見たときだけ状態に書き込み、それ以外は保持する」選択的な記憶が必要になる。
    正解率はマーカー位置 (k 個) だけで測る。
    """

    def __init__(self, n_data: int = 8, k: int = 8) -> None:
        self.n_data = n_data
        self.k = k
        self.vocab_size = 2 + n_data

    def get_batch(self, split: str, B: int, T: int, gen: torch.Generator):
        k, L = self.k, T - self.k
        assert L >= k, f'T={T} は 2k={2 * k} 以上にする'
        # データ記号を置く位置: 前半 L 個から k 個を選び昇順に
        pos = torch.argsort(torch.rand(B, L, generator=gen), dim=1)[:, :k].sort(dim=1).values
        data = torch.randint(2, 2 + self.n_data, (B, k), generator=gen)
        x = torch.zeros(B, T, dtype=torch.long)
        x.scatter_(1, pos, data)
        x[:, L:] = 1
        y = torch.zeros_like(x)
        y[:, L:] = data
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask[:, L:] = True
        return x, y, mask


# 記憶テストの段階: 覚える記号の数 k を 1 → 2 → 8 と増やす。
#   k=1: ノイズの中の 1 記号を最後に答える。「記号のときだけ書き込み、ノイズでは保持」のラッチ 1 つで解ける最低限の確認
#   k=8: Mamba 論文の選択的コピー。何番目を答えるかを知るため位置情報 (positional) が要る
TASKS = ['shakespeare', 'selective_copy', 'recall_k1', 'recall_k2', 'recall_k8']


def build_task(name: str):
    if name == 'shakespeare':
        return Shakespeare()
    if name == 'selective_copy':
        return SelectiveCopy()
    if name.startswith('recall_k'):
        return SelectiveCopy(n_data=8, k=int(name.removeprefix('recall_k')))
    raise ValueError(name)
