"""Logic Selective SSM — Mamba 風の選択的状態空間モデルを論理ゲートだけで作る PoC.

核となる再帰 (Mamba の h_t = Ā(x_t) h_{t-1} + B̄(x_t) x_t を {0,1} に落としたもの):

    f_t = F(x_t)          # 忘却/保持ゲート。x_t だけに依存 (= "selective")
    u_t = U(x_t)          # 書き込み候補。x_t だけに依存
    s_t = MUX(f_t, s_{t-1}, u_t) = f_t * s_{t-1} + (1 - f_t) * u_t

ゲートが s_{t-1} に依存しないので、ステップ t の更新は線形写像 (a, b) = (f_t, (1-f_t) u_t)
であり、合成 (a2,b2)∘(a1,b1) = (a1 a2, a2 b1 + b2) が結合的 → 並列プレフィックススキャンで
O(log T) 段で全時刻を計算できる (学習が速い)。

hard (eval) では f, u ∈ {0,1} なので a = f, b = AND(NOT f, u) もビットで、合成も
AND/MUX だけで閉じる。つまりスキャンそのものがゲート回路になり、推論時は
1 ステップ = MUX 1 段・状態は S ビット固定のストリーミング回路になる (KV キャッシュ不要)。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from griffith_logic.group_sum import GroupSum
from griffith_logic.models.logic_seq_mixer import LearnedPositionBits, _soft_and, _soft_xor
from griffith_logic.models.rddlgn import LogicEmbedding, LutStack


def selective_scan(f: torch.Tensor, u: torch.Tensor, s0: torch.Tensor | None = None) -> torch.Tensor:
    """s_t = f_t*s_{t-1} + (1-f_t)*u_t を Hillis–Steele 並列スキャンで計算する.

    f, u: (B, T, S) in [0,1]. s0: (B, S) 初期状態 (既定 0). 返り値 s: (B, T, S).
    """
    a = f
    b = (1.0 - f) * u
    if s0 is not None:
        b = b.clone()
        b[:, 0] = b[:, 0] + a[:, 0] * s0
    T = f.shape[1]
    step = 1
    while step < T:
        a_prev = torch.ones_like(a)
        b_prev = torch.zeros_like(b)
        a_prev[:, step:] = a[:, :-step]
        b_prev[:, step:] = b[:, :-step]
        # (a,b) ∘ (a_prev,b_prev): 先に prev を適用してから現在を適用
        b = a * b_prev + b
        a = a * a_prev
        step *= 2
    return b


def sequential_scan(f: torch.Tensor, u: torch.Tensor, s0: torch.Tensor | None = None) -> torch.Tensor:
    """検証用: 1 ステップずつの逐次再帰 (ストリーミング推論と同じ計算)."""
    B, T, S = f.shape
    s = f.new_zeros(B, S) if s0 is None else s0
    out = []
    for t in range(T):
        s = f[:, t] * s + (1.0 - f[:, t]) * u[:, t]
        out.append(s)
    return torch.stack(out, dim=1)


def binarize_ste(x: torch.Tensor) -> torch.Tensor:
    """順伝播は 0/1 にしきい値処理し、逆伝播は勾配をそのまま通す (straight-through estimator).

    BitNet と同じく「学習中から本番 (回路) と同じ離散値で順伝播する」ための部品。
    入力がすでに {0,1} なら恒等写像なので、hard (eval) の回路には影響しない。
    """
    return x + ((x > 0.5).to(x.dtype) - x).detach()


@dataclass
class LogicSSMLMConfig:
    vocab_size: int = 65                # 出力クラス数 (LM では語彙、分類ではクラス数)
    in_bits: int = 0                    # >0 なら埋め込みを使わず、時刻ごとの 0/1 ビット列 (B, T, in_bits) を直接入力する
    d_emb: int = 32
    context_len: int = 64
    d_channels: int = 96
    state_width: int = 48       # S: 状態ビット数 (= channel_mix_in の半分)
    n_blocks: int = 2
    m_layer_sizes: list[int] = field(default_factory=lambda: [650, 585])
    positional: str = 'none'    # 'learned_bits' | 'none' (SSM は再帰で位置を知れる)
    n_pos_bits: int = 16
    n_inputs: int = 2
    parameterization: str = 'softmax'   # 全体の LUT パラメータ化 ('softmax' | 'independent')
    # 忘却ゲート f だけ別設定にできる (None = 全体と同じ)。
    # LUT6 + 'independent' なら「普段は保持・特定パターンでだけ書き込み」(保持率 最大63/64) を表現できる。
    f_n_inputs: int | None = None
    f_parameterization: str | None = None
    f_depth: int = 1
    learn_tau: bool = False             # soft 出力の温度を学習 (hard では使わず、train.py が hard 出力で較正する)
    # 学習中の順伝播を回路と同じ 0/1 にする範囲 (逆伝播は straight-through):
    #   'none'  — 従来どおり連続値
    #   'state' — 忘却ゲート f と書き込み候補 u (= 再帰の状態 s も 0/1 になる)
    #   'block' — state に加え、埋め込み・ブロックの入出力 (z, channel_mix_out) も 0/1
    binarize: str = 'none'
    selection: str = 'soft'     # 'soft' | 'hard_st' | 'gumbel_st' (学習時のゲート選択。回路は同一)
    f_init: str = 'randn'       # 'randn' | 'multiscale' (忘却ゲートを保持寄りの時間スケールに分けて初期化)
    f_init_scale: float = 2.0
    shift: int = 0              # Mamba の causal conv1d 相当: 過去 shift トークン分の v を連結 (回路ではシフトレジスタ)
    # taps を指定すると shift の代わりに「とびとびの過去」(例 (1, 2, 4, 8, 16, 32) サンプル前) の v を連結する。
    # 回路では最大遅延ぶんのシフトレジスタ (S × max(taps) ビット) になる
    taps: tuple[int, ...] = ()
    tau: float = 1.0
    gumbel: bool = True


class LogicSSMBlock(nn.Module):
    """Mamba ブロックの論理版.

        x ─ channel_mix_in ─┬─ z (S) ───────────────────────┐
                            └─ v (S) ─┬─ F → f ┐             AND ─ channel_mix_out ─ XOR(x) ─ out
                                      └─ U → u ┴─ scan → s ─┘
    """

    def __init__(self, cfg: LogicSSMLMConfig, lut_kwargs: dict) -> None:
        super().__init__()
        S = cfg.state_width
        self.channel_mix_in = LutStack(cfg.d_channels, [2 * S], **lut_kwargs)
        self.delays = tuple(cfg.taps) if cfg.taps else tuple(range(1, cfg.shift + 1))
        assert all(d >= 1 for d in self.delays), self.delays
        gate_in = S * (1 + len(self.delays))
        f_kwargs = dict(lut_kwargs)
        if cfg.f_n_inputs is not None:
            f_kwargs['n_inputs'] = cfg.f_n_inputs
        if cfg.f_parameterization is not None:
            f_kwargs['parameterization'] = cfg.f_parameterization
        if f_kwargs['parameterization'] not in ('softmax', 'warp'):
            # hard_st は softmax/warp 専用。independent の忘却ゲートは soft 選択のまま
            # (binarize='state' 以上なら順伝播では結局 0/1 になる)
            f_kwargs['selection'] = 'soft'
        self.f_gate = LutStack(gate_in, [S] * cfg.f_depth, **f_kwargs)
        self.u_gate = LutStack(gate_in, [S], **lut_kwargs)
        if cfg.f_init == 'multiscale':
            self._multiscale_init(cfg.f_init_scale)
        self.channel_mix_out = LutStack(S, [cfg.d_channels], **lut_kwargs)
        self.use_sequential = False  # True で逐次再帰 (ストリーミング検証用)
        assert cfg.binarize in ('none', 'state', 'block'), cfg.binarize
        self.bin_state = cfg.binarize in ('state', 'block')
        self.bin_block = cfg.binarize == 'block'

    @torch.no_grad()
    def _multiscale_init(self, scale: float) -> None:
        """忘却ゲートをチャネルごとに 3 つの時間スケールへ寄せる (Mamba の Δ 初期化の論理版).

        16 ゲート ID は op = 8*P00 + 4*P01 + 2*P10 + P11。
          15 = 定数 1 (常に保持: 長期) / 7 = OR (3/4 保持: 中期) / 3 = A 素通し (1/2 保持: 短期)
        LUT6 等 (independent) では各エントリのロジットに +1.5s / +0.75s / 0 を足す
        (s=2 で hard 保持率 ≈ 0.999 / 0.93 / 0.5)。多段の場合は最終段に掛ける。
        """
        layer = self.f_gate.layers[-1]
        w = layer.weights
        if w.shape[-1] == 16 and layer.parameterization == 'softmax':
            for g, op in enumerate((15, 7, 3)):
                w[g::3, op] += scale
        elif layer.parameterization == 'independent':
            for g, b in enumerate((1.5 * scale, 0.75 * scale, 0.0)):
                w[g::3] += b
        else:
            raise ValueError(f'multiscale 初期化は 16ゲートモードか independent のみ: {layer.parameterization}')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.channel_mix_in(x.reshape(B * T, D))
        z, v = h.chunk(2, dim=-1)
        v = v.reshape(B, T, -1)
        if self.delays:
            # 因果的トークンシフト: [v_t, v_{t-1}, ..., v_{t-k}] (足りない分は 0)
            v = torch.cat([v] + [nn.functional.pad(v, (0, 0, k, 0))[:, :T] for k in self.delays], dim=-1)
        v = v.reshape(B * T, -1)
        f = self.f_gate(v).reshape(B, T, -1)
        u = self.u_gate(v).reshape(B, T, -1)
        if self.bin_state:
            f, u = binarize_ste(f), binarize_ste(u)
        scan = sequential_scan if self.use_sequential else selective_scan
        s = scan(f, u)
        z = z.reshape(B, T, -1)
        if self.bin_block:
            z = binarize_ste(z)
        y = _soft_and(z, s)
        out = self.channel_mix_out(y.reshape(B * T, -1)).reshape(B, T, D)
        if self.bin_block:
            out = binarize_ste(out)
        return _soft_xor(x, out)


class LogicSSMLM(nn.Module):
    """LogicSeqMixerLM と同じ埋め込み/head を持ち、ブロックだけ Logic SSM に替えた文字 LM."""

    def __init__(self, cfg: LogicSSMLMConfig) -> None:
        super().__init__()
        self.config = cfg
        lut_kwargs = dict(n_inputs=cfg.n_inputs, gumbel=cfg.gumbel, selection=cfg.selection,
                          parameterization=cfg.parameterization)
        self.embedding = LogicEmbedding(cfg.vocab_size, cfg.d_emb) if not cfg.in_bits else None
        in_w = cfg.in_bits or cfg.d_emb
        self.pos = (LearnedPositionBits(cfg.context_len + 2, cfg.n_pos_bits)
                    if cfg.positional == 'learned_bits' else None)
        pos_w = cfg.n_pos_bits if self.pos is not None else 0
        self.embed_proj = LutStack(in_w + pos_w, [cfg.d_channels], **lut_kwargs)
        self.blocks = nn.ModuleList([LogicSSMBlock(cfg, lut_kwargs) for _ in range(cfg.n_blocks)])
        self.head = LutStack(cfg.d_channels, list(cfg.m_layer_sizes), **lut_kwargs)
        self.group_sum = GroupSum(k=cfg.vocab_size, tau=cfg.tau)
        self.log_tau_scale = nn.Parameter(torch.zeros(())) if cfg.learn_tau else None
        # 入口 (埋め込み / embed_proj 出力) の 0/1 化。ブロックの bin_state / bin_block と同じく、
        # 学習中に切り替えられるよう属性で持つ (train_har.py の --harden-steps が使う)
        self.bin_input = cfg.binarize == 'block'

    def set_sequential(self, flag: bool) -> None:
        for blk in self.blocks:
            blk.use_sequential = flag

    def count_gates(self) -> int:
        from griffith_logic.layers.lut import LutLayer
        return sum(m.out_dim for m in self.modules() if isinstance(m, LutLayer))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape[:2]
        emb = self.embedding(x) if self.embedding is not None else x  # in_bits モードでは x がそのまま 0/1 ビット
        if self.pos is not None:
            emb = torch.cat([emb, self.pos(T).unsqueeze(0).expand(B, -1, -1)], dim=-1)
        if self.bin_input:
            emb = binarize_ste(emb)
        h = self.embed_proj(emb.reshape(B * T, -1)).reshape(B, T, -1)
        if self.bin_input:
            h = binarize_ste(h)
        for blk in self.blocks:
            h = blk(h)
        m = self.head(h.reshape(B * T, -1))
        logits = self.group_sum(m)
        if self.log_tau_scale is not None and self.training:
            # 学習した温度は soft 出力用。hard の整数票数に掛けると過信して損失が爆発するので、
            # hard では掛けず train.py が hard 出力に合わせて較正する (正のスカラー倍なので argmax は不変)
            logits = logits * self.log_tau_scale.exp()
        return logits.reshape(B, T, self.config.vocab_size)
