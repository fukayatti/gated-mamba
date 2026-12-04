# gated-mamba

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fukayatti/gated-mamba/blob/main/colab/gated_mamba_colab.ipynb)

Mamba 風の選択的状態空間モデル (SSM) を、[Griffith](https://github.com/tsukushi-gate/Griffith) の
微分可能な論理ゲート (LUT) **だけ**で作る研究用の概念実証。

```
f_t = F(x_t), u_t = U(x_t)          # 忘却ゲートと書き込み候補は「今の入力だけ」から LUT で計算
s_t = MUX(f_t, s_{t-1}, u_t)        # = f_t·s_{t-1} + (1-f_t)·u_t
```

- ゲートが前の状態に依存しないので、学習時は**並列プレフィックススキャン**で全時刻を O(log T) 段で計算できる
- 推論時 (hard) は MUX / AND / XOR だけの回路になり、**状態は固定ビット数・KV キャッシュ不要のストリーミング処理**になる
- 並列スキャンと 1 ステップずつの逐次再帰は hard でビット単位に一致する (`tests/`)

## ブロック構成

```
x ─ channel_mix_in ─┬─ z ───────────────────────────────────┐
                    └─ v ─ shift(過去3トークン) ─┬─ F → f ┐   AND ─ channel_mix_out ─ XOR(x) ─ out
                                                 └─ U → u ┴─ scan → s ┘
```

`shift` は Mamba の causal conv1d に相当し、回路ではシフトレジスタになる。

## ファイル

| ファイル | 中身 |
|---|---|
| `logic_ssm.py` | Logic Selective SSM 本体 (並列スキャン、LUT6 忘却ゲート、多時間スケール初期化、温度学習) |
| `gm_tasks.py` | Tiny Shakespeare 文字 LM と、記憶だけを測る選択的コピー |
| `train.py` | 学習 (プリセット、warmup + cosine LR、soft→hard_st 切替、学習中の 0/1 化、hard の温度較正、best 保存、途中再開、CPU/GPU) |
| `reeval.py` | 保存済みランを hard の温度を較正し直して再評価 |
| `colab/gated_mamba_colab.ipynb` | Colab 用ノートブック (実験 A〜C: 規模拡大と回路化対策) |
| `colab/next_experiments.ipynb` | 次の実験 D1〜D3 (Mixer の公平な比較 / 記憶テスト / 幅 2 倍) |
| `gm_har.py` / `train_har.py` | UCI-HAR のストリーミング行動認識 (連続区間の復元、切り替わりの模擬、浮動小数点 GRU との比較) |
| `colab/har_experiments.ipynb` | 行動認識の学習・比較・リアルタイム検知のデモ |
| `tests/` | スキャンの等価性・因果性・タスク生成・学習の再開のテスト |

## 使い方

### ローカル (CPU)

`pyproject.toml` で torch を CPU 版に固定している (NVIDIA / CUDA 系パッケージは入れない)。

```bash
uv sync
uv run pytest -q
uv run python train.py --preset small --task shakespeare --steps 1500
uv run python train.py --preset copy --task selective_copy --steps 3000   # LUT6 は CPU だと重い
```

### Colab (GPU)

上のバッジから開き、ランタイムを GPU にして上から実行する。結果は Google Drive の
`MyDrive/gated-mamba/runs/` に保存され、切断後に同じセルを再実行すると途中から再開する。

## これまでの結果 (ローカル CPU, Tiny Shakespeare, 1,500 ステップ, 約 1,900 ゲート)

val bpc (低いほど良い)。参考: 一様分布 6.02 / ユニグラム 4.83 / バイグラム 3.58。

| モデル | soft | hard (回路) | 記憶の寄与 |
|---|---|---|---|
| Toeplitz Mixer (Griffith `LogicSeqMixerLM`) | 3.53 | 3.85 | – |
| Logic SSM + shift (2 seeds) | 3.55 | 3.87 | 0.035 |
| 〃 + hard_st 学習 (2 seeds) | 3.66 | 3.89 | 0.31 |
| 〃 + soft→hard_st 2 段階 (1000 で切替, 2 seeds) | 3.71 | 3.88 | ≈0.02 |

「記憶の寄与」は前ステップの状態を無視させたときの hard bpc の悪化幅。

わかっていること:
- 回路化 (soft → hard) で約 0.3 bpc 劣化する。hard_st 学習で 0.2 程度まで縮むが、学習が遅くなる
- 通常の学習ではモデルが再帰的な記憶をほとんど使わない。2 入力 LUT の忘却ゲートは保持率 3/4 (≈4 ステップ) 以上を
  選択的に表現できないのが一因と考え、LUT6 の忘却ゲート (保持率 最大 63/64) を導入した
- 1,900 ゲート規模ではバイグラムを下回れていない

## Colab (T4) での規模拡大 (4,368 ゲート, 10,000 ステップ, 文脈 128)

- soft は **2.84 bpc** (LUT6 忘却ゲート) / 2.89 (LUT2) まで下がり、バイグラムを大きく下回った
- 一方 hard (回路) は学習が進むほど壊れた (正解率 14% → 5%)。soft で学習するとモデルが 0/1 の中間値に
  情報を載せるようになり、規模 (4 ブロック) を上げると回路化での劣化が致命的になる
- 対策として、BitNet と同じく学習中から回路と同じ離散値で順伝播する `--binarize` (straight-through) と
  `--selection hard_st` を追加した。あわせて、soft 用に学習した温度を hard に掛けていた評価の不具合を直し、
  hard の bpc は hard 出力に合わせて温度を較正してから測るようにした


### 回路そのものを学習する (実験 C)

学習中の順伝播を回路と同じにする (`--selection hard_st` でゲート選択を argmax に、`--binarize block` で
状態・ブロック出力を 0/1 に。逆伝播は straight-through)。BitNet と同じ発想。

| モデル (4,368 ゲート) | hard bpc (回路) | 記憶の寄与 | soft と hard の差 |
|---|---|---|---|
| Toeplitz Mixer (soft で学習) | 3.74 | – | 0.64 |
| SSM (soft で学習) | 4.72 | ≈0 | 崩壊 |
| SSM + 0/1 化 + hard_st, 忘却ゲート LUT2 | 3.64 | 0.35 | 0 |
| SSM + 0/1 化 + hard_st, 忘却ゲート LUT6 | **3.63** | **0.48** | 0 |

- 回路化での劣化がゼロになり、SSM の回路が初めて Mixer を上回った。論理ゲートの SSM が実際に記憶を使っている
- 4,000 ステップ前後で頭打ち。バイグラム (3.58) にはまだ届かない
- 次: Mixer も hard_st で学習した公平な比較、記憶テスト、幅 2 倍 (`colab/next_experiments.ipynb`)

## ストリーミング検知 (UCI-HAR)

言語モデルと同じ論理 SSM ブロックを、マイコンでの即時検知に向けて評価する。スマホの加速度・ジャイロ (9ch, 50Hz) を
温度計符号で 72 ビット / サンプルにし、1 サンプルずつ流し込んで 6 種類の行動を判定する。

- UCI-HAR の窓は 50% 重なりで時間順に並んでいるので、隣接窓をつないで連続区間 (中央値 15 秒) を復元し、状態をリセットせずに流す
- 区間の中で行動は変わらない (データセットが切り替わりの時間帯を除いている) ので、切り替わりは同じ被験者の区間をつなげて模擬する
- 論理 SSM (`har_lut6`) は 1,088 ゲート・状態 64 バイト。比較相手は浮動小数点 GRU (14,790 パラメータ)

## 今後の候補

- 浮動小数点の教師モデルからの蒸留
- 回路 (hard) の bpc を直接報酬にした進化戦略による仕上げ
  ([Evolution Strategies at Scale, arXiv:2509.24372](https://arxiv.org/abs/2509.24372)、Griffith の `EGGROLLOptimizer`)
- 状態を多ビットのカウンタにする

## ライセンス

MIT。依存する [Griffith](https://github.com/tsukushi-gate/Griffith) は Apache-2.0。
