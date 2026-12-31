# flexpyequate

[![PyPI](https://img.shields.io/pypi/v/flexpyequate)](https://pypi.org/project/flexpyequate/)
[![Python](https://img.shields.io/pypi/pyversions/flexpyequate)](https://pypi.org/project/flexpyequate/)
[![CI](https://github.com/takuizum/flexpyequate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/takuizum/flexpyequate/actions/workflows/ci.yml)
[![Docs](https://github.com/takuizum/flexpyequate/actions/workflows/docs.yml/badge.svg?branch=main)](https://takuizum.github.io/flexpyequate/ja/)
[![License](https://img.shields.io/pypi/l/flexpyequate)](https://github.com/takuizum/flexpyequate/blob/main/LICENSE)

[English](https://github.com/takuizum/flexpyequate/blob/main/README.md) | 日本語

flexpyequate は、テスト得点の等化を行う Python ライブラリです。2 つのテスト版の得点分布から、X 版の得点を
Y 版の尺度に対応づける関数を求めます。

- **R と数値照合済み**: すべての手法を R `equate`・`kequate`・`SNSequate`・`betafunctions`、および公刊された式の
  独立実装と数値で比較しています。R にない少数の機能は、理論値とシミュレーションのデータで確かめています
  （[精度と検証](https://takuizum.github.io/flexpyequate/ja/accuracy/)）。
- **軽量**: 依存は NumPy・SciPy・pandas のみです。
- **範囲**: 得点分布にもとづく観測得点等化。項目パラメータを使う等化（IRT 真値等化・観測得点等化、
  尺度のリンキング）は [flexpyirt](https://github.com/takuizum/flexpyirt) にあります。

> 開発中（0.x）。1.0.0 までは公開 API が変わることがあります。

**ドキュメント: <https://takuizum.github.io/flexpyequate/ja/>**

## インストール

Python 3.12 以降。

```bash
pip install flexpyequate  # または: uv add flexpyequate
```

## 基本的な使い方

2 つの版を等価群が受けたとします。版ごとに得点分布を作り、X 版を Y 版に等化します。

```python
import flexpyequate as fe

# 等価群が受けた 2 つの版の、得点 0..4 の度数。
x = fe.ScoreDistribution.from_frequencies(scores=range(5), frequencies=[4, 6, 6, 3, 1])
y = fe.ScoreDistribution.from_frequencies(scores=range(5), frequencies=[2, 4, 6, 4, 4])

result = fe.equate(x, y, method="equipercentile")
print(result.table)
#    score   equated
# 0    0.0  0.500000
# 1    1.0  1.666667
# 2    2.0  2.750000
# 3    3.0  3.875000
# 4    4.0  4.375000

result.transform([1.5, 2.5])  # とりうる得点の間の得点: 2.1667, 3.5
result.moments  # X、Y、等化後得点の平均・標準偏差・歪度・尖度
```

**標準誤差**は、指定すれば結果に入ります。解析的な標準誤差とブートストラップ標準誤差があります。

```python
linear = fe.equate(x, y, method="linear", standard_error="analytic")
linear.slope, linear.intercept  # 1.1183, 0.4667
print(linear.table)
#    score   equated       see
# 0    0.0  0.466700  0.469429
# 1    1.0  1.584958  0.397961
# 2    2.0  2.703216  0.413284
# 3    3.0  3.821474  0.507600
# 4    4.0  4.939732  0.647251
```

**カーネル等化**には、対数線形モデルで事前平滑化した分布を渡します。

```python
smooth_x = fe.presmooth(x, degree=2)  # x^1 と x^2 の項を持つ対数線形モデル
smooth_y = fe.presmooth(y, degree=2)
kernel = fe.kernel_equate(smooth_x, smooth_y)  # ガウスカーネル、ペナルティによるバンド幅
print(kernel.table)
#    score   equated       see
# 0    0.0  0.318299  0.446333
# 1    1.0  1.642881  0.508739
# 2    2.0  2.827185  0.464431
# 3    3.0  3.791399  0.399364
# 4    4.0  4.476717  0.273583
kernel.bandwidth_x, kernel.bandwidth_y  # 0.5083, 0.4859
```

ほかのデザインでは `BivariateScoreDistribution` を使います。同じ受検者が両方の版を受けた単一群では 1 つ、
アンカーテストつき非等価群では 2 つ渡します。[ユーザーガイド](https://takuizum.github.io/flexpyequate/ja/guide/) では、デザインと手法を
1 つずつ、データを使って説明しています。

## できること

| | 内容 | ガイド |
|---|---|---|
| **デザイン** | 等価群、単一群、アンカーテストつき非等価群（内部アンカー・外部アンカー）。カーネル等化ではカウンターバランスと、アンカーテストの代わりに共変量を使うデザインも | [得点分布](https://takuizum.github.io/flexpyequate/ja/guide/#2-得点分布)、[等価群](https://takuizum.github.io/flexpyequate/ja/guide/#3-等価群)、[単一群](https://takuizum.github.io/flexpyequate/ja/guide/#5-単一群)、[アンカーテスト](https://takuizum.github.io/flexpyequate/ja/guide/#6-アンカーテストつき非等価群) |
| **等化の手法** | 平均等化、線形等化、等パーセンタイル等化。Tucker 法、Levine 法、Braun–Holland 法、連鎖線形等化。頻度推定法、連鎖等パーセンタイル等化 | [等価群](https://takuizum.github.io/flexpyequate/ja/guide/#3-等価群)、[アンカーテスト](https://takuizum.github.io/flexpyequate/ja/guide/#6-アンカーテストつき非等価群) |
| **小さい標本** | 名目重み平均等化、円弧等化、恒等関数との平均 | [小さい標本](https://takuizum.github.io/flexpyequate/ja/guide/#小さい標本向けの手法) |
| **事前平滑化** | 1 つまたは 2 つの得点の多項式対数線形モデル（適合度の統計量とモデルの選択つき）。4 母数ベータ二項モデル | [対数線形モデル](https://takuizum.github.io/flexpyequate/ja/guide/#8-対数線形モデルによる事前平滑化)、[ベータ二項モデル](https://takuizum.github.io/flexpyequate/ja/guide/#4-母数ベータ二項モデル) |
| **カーネル等化** | ガウス、ロジスティック、一様の各カーネルを 6 つのデザインで。バンド幅はペナルティ、経験則、二重平滑化、交差検証で選ぶか、値を指定する。標準誤差、線形版、モーメントの相対誤差 | [カーネル等化](https://takuizum.github.io/flexpyequate/ja/guide/#9-カーネル等化)、[共変量](https://takuizum.github.io/flexpyequate/ja/guide/#アンカーテストの代わりに共変量を使う) |
| **標準誤差** | 等化の解析的な標準誤差（デルタ法）とブートストラップ標準誤差。ブートストラップの偏りと RMSE | [標準誤差](https://takuizum.github.io/flexpyequate/ja/guide/#7-等化の標準誤差) |
| **評価** | 2 つの手法の差の標準誤差、母集団不変性、等化関数の平均と連鎖 | [評価](https://takuizum.github.io/flexpyequate/ja/guide/#11-等化関数の評価) |
| **ベイズ・ノンパラメトリック等化** | 独立なディリクレ過程。Gibbs サンプラーで当てはめる潜在変数の混合モデル（等価群） | [ベイズ・ノンパラメトリック等化](https://takuizum.github.io/flexpyequate/ja/guide/#10-ベイズノンパラメトリック等化) |

[機能一覧](https://takuizum.github.io/flexpyequate/ja/features/) に、各機能の詳細、照合先、未対応の機能をまとめています。

関連パッケージが 2 つあります。[flexpyirt](https://pypi.org/project/flexpyirt/) は項目反応理論
（IRT による等化と尺度のリンキングを含む）、[flexpyctt](https://pypi.org/project/flexpyctt/) は
古典的テスト理論のライブラリです。flexpyequate はどちらにも依存しません。

## ドキュメント

- [ユーザーガイド](https://takuizum.github.io/flexpyequate/ja/guide/) — 得点分布、デザインと手法、標準誤差、事前平滑化、カーネル等化、結果の読み方
- [機能一覧](https://takuizum.github.io/flexpyequate/ja/features/) — flexpyequate でできることを分野ごとに
- [理論](https://takuizum.github.io/flexpyequate/ja/theory/) — 各手法とその標準誤差の定義と式の要約
- [API リファレンス](https://takuizum.github.io/flexpyequate/ja/reference/) — 公開しているクラスと関数、その引数
- [精度と検証](https://takuizum.github.io/flexpyequate/ja/accuracy/) — R との照合の方法、許容誤差、R パッケージとの既知の違い
- [R ユーザーのために](https://takuizum.github.io/flexpyequate/ja/r-users/) — `equate`・`kequate`・`SNSequate`・`betafunctions` の関数・引数と
  flexpyequate の対応

## 引用

研究で flexpyequate を使ったときは、使ったバージョンとともに引用してください。APA 形式と BibTeX の例は
[flexpyequate の引用](https://takuizum.github.io/flexpyequate/ja/citation/) にあります。

## フィードバック

バグの報告と質問は [GitHub Issues](https://github.com/takuizum/flexpyequate/issues) で受けつけています。

## ライセンス

MIT
