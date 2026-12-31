# 機能一覧

[English](features.md) | 日本語

flexpyequate でできることを分野ごとにまとめる。右端の列は各機能を何と照合したかを示す。照合先は R の
パッケージ、文献の式を独立に書き起こした R の実装、または（R に比べる相手がない機能では）理論値と人工データである
（[精度と検証](accuracy.ja.md) を参照）。使い方は [ユーザーガイド](guide.ja.md)、引数は
[API リファレンス](reference.ja.md) を参照。

## 得点分布とデザイン

| 機能 | 内容 | 照合先 |
|---|---|---|
| 得点分布 | `ScoreDistribution` と `BivariateScoreDistribution`。受検者ごとの得点、または度数表から作る。得点は等間隔で、間隔は任意。モーメント、Kolen & Brennan (2014) の定義によるパーセンタイル順位とパーセンタイル | R `equate` |
| 等価群 | 版ごとに 1 つ、計 2 つの得点分布 | R `equate` |
| 単一群 | 2 つの版の 2 変量分布 1 つ | R `equate` |
| アンカーテストつき非等価群 | 版とアンカーの 2 変量分布 2 つ。内部アンカーと外部アンカー | R `equate` |
| カウンターバランス、アンカーテストの代わりに共変量を使うデザイン | カーネル等化のみ（下記） | R `kequate` |

## 等化の手法

| 機能 | 内容 | 照合先 |
|---|---|---|
| 平均等化と線形等化 | `equate(x, y, method="mean")`、`method="linear"`。標準偏差は母集団の式と標本の式（`ddof`） | R `equate` |
| 等パーセンタイル等化 | `method="equipercentile"`。度数 0 の得点がある分布、間隔が 1 でない得点にも対応 | R `equate`、独立な R 実装 |
| アンカーテストを使う線形の手法 | `"tucker"`、`"levine_observed"`、`"levine_true"`、`"braun_holland"`、`"chained_linear"`。合成母集団の重み | R `equate`、独立な R 実装 |
| アンカーテストを使う等パーセンタイルの手法 | `"frequency_estimation"`（事後層化）と `"chained_equipercentile"`。事前平滑化した同時分布も渡せる | R `equate`、独立な R 実装 |
| 名目重み平均等化 | `"nominal_weights"` または `NominalWeights(...)`（Babcock, Albano & Raymond, 2012） | R `equate`、独立な R 実装 |
| 円弧等化 | `"circle_arc"` または `CircleArc(...)`（Livingston & Kim, 2009）。すべてのデザインで使える。簡易の弧と対称の弧、端点は得点範囲の端または指定、アンカーテストがあるときの中間点は 6 つの手法から選ぶ | R `equate`、独立な R 実装、論文の数値例 |
| 恒等関数との平均 | `identity_weight`。Kim, von Davier & Haberman (2008) の合成関数。すべての手法で使える | R `equate` |
| とりうる得点の間の得点 | `transform()`（定義できる結果すべて） | R `equate` |

## 事前平滑化

| 機能 | 内容 | 照合先 |
|---|---|---|
| 対数線形モデル | `presmooth()`。1 つの得点の多項式モデルと、2 つの得点の同時分布のモデル（交差項つき） | R `glm`、`equate` |
| 指示項 | 特定の得点や得点の集合のための項（`indicators`）、共変量の水準のための項（`additional_terms`） | R `glm`、`equate` |
| 適合度の統計量 | 尤度比・ピアソン・Freeman–Tukey のカイ二乗、AIC、BIC、CAIC、Freeman–Tukey 残差 | R `glm`、`equate`、`kequate` |
| モデルの選択 | `compare_presmoothing()` と `select_presmoothing()`。AIC、BIC、CAIC、逐次の尤度比検定 | R `glm`、`equate`、人工データ |
| 2 変量モデルの点検 | `conditional_moments()`。一方の得点を与えたときのもう一方のモーメント（観測値と当てはめた値） | R `kequate` |
| 4 母数ベータ二項モデル | `presmooth_beta_binomial()`。モーメント法（Hanson, 1991）。4 つのモーメントで妥当な解がないときは 3 つのモーメント。Lord の k は直接、または信頼性係数から与える | R `betafunctions`、`SNSequate`、理論値 |

## カーネル等化

| 機能 | 内容 | 照合先 |
|---|---|---|
| デザイン | `kernel_equate()`。等価群、単一群、カウンターバランス、アンカーテスト（連鎖と事後層化） | R `kequate`、`SNSequate`、独立な R 実装 |
| アンカーテストの代わりに共変量 | `design="covariates"`（Wiberg & Bränberg, 2015） | R `kequate`、独立な R 実装 |
| カーネル | ガウス、ロジスティック、一様（Lee & von Davier, 2011）。すべてのデザインで使える | R `kequate`、`SNSequate`、独立な R 実装 |
| バンド幅 | von Davier, Holland & Thayer (2004) のペナルティ（1 項または 2 項）、値の指定、ガウスカーネルでは経験則、二重平滑化、1 個抜きの基準（R `kequate` の交差検証）も選べる | R `kequate`、`SNSequate`、独立な R 実装 |
| 標準誤差 | すべてのデザインの等化の標準誤差。事前平滑化の有無を問わない | R `kequate`、有限差分による独立な R 実装 |
| 線形版と差 | 線形のカーネル等化。2 つのカーネル等化関数の差の標準誤差 | R `kequate` |
| 診断 | 最初の 10 個のモーメントの相対誤差（PRE） | R `kequate` |

## 標準誤差と評価

| 機能 | 内容 | 照合先 |
|---|---|---|
| 解析的な標準誤差 | `equate(..., standard_error="analytic")`。平均、線形、Tucker、Levine、連鎖線形、Braun–Holland の各等化はデルタ法（分布によらない式、または正規性を仮定した `"analytic_normal"`）。等価群の等パーセンタイル等化は Lord (1982) の式 | R `equate`、独立な R 実装 |
| 小さい標本向けの手法の解析的な標準誤差 | 名目重み、円弧等化、`identity_weight` | 理論値と人工データ（R にはない） |
| ブートストラップ標準誤差 | `standard_error=Bootstrap(...)`。`equate()` のすべての手法で使える | R `equate`（統計的な一致）、解析的な値 |
| ブートストラップの偏りと RMSE | `Bootstrap(criterion=...)` | R `equate` |
| 2 つの手法の差 | `standard_error_of_difference()`。モーメントに依存する手法と等価群の等パーセンタイル等化はデルタ法（Moses & Zhang, 2011）、任意の組はブートストラップ | 理論値と人工データ、R `equate`（ブートストラップ） |
| 母集団不変性 | `population_invariance()`。Dorans & Holland (2000) の RMSD と REMSD | R で書き起こした式、論文の閉じた式 |
| 平均と連鎖 | `average_equatings()`、`compose_equatings()` | R `equate` |

## ベイズ・ノンパラメトリック等化

どちらも等価群のデザインで使う。

| 機能 | 内容 | 照合先 |
|---|---|---|
| 独立なディリクレ過程 | `dirichlet_process_equate()`（Karabatsos & Walker, 2009）。等化後得点の事後平均、中央値、信用区間を数値積分で求める。基準分布は正規分布、または各得点をその区間に広げた分布 | 理論値と人工データ（R に実装がない） |
| 潜在変数の混合モデル | `latent_equate()`（Varas, González & Quintana, 2020）。得点の背後に正規分布のディリクレ過程混合を置き、Gibbs サンプラーで当てはめる。等化後得点、標準誤差、収束の診断 | 理論値と人工データ（R に実装がない） |

## 未対応

- 項目パラメータが要る等化（IRT の真値等化・観測得点等化、尺度のリンキング）。
  [flexpyirt](https://github.com/takuizum/flexpyirt) を使う。
- 等パーセンタイル等化関数の 3 次スプラインによる事後平滑化。
- カーネル等化の Epanechnikov カーネルと適応的カーネル。
- アンカーテストを使う等パーセンタイルの手法（頻度推定と連鎖等パーセンタイル等化）と、単一群デザインの
  等パーセンタイル等化の解析的な標準誤差。ブートストラップは使える。
- 2 母数ベータ二項モデルと、強真値モデルにもとづく分類の一貫性の指標。
- 共変量つきのベイズ・ノンパラメトリックモデル（González, Barrientos & Quintana, 2015）と、
  Karabatsos & Walker (2009) の 2 変量 Bernstein 多項式モデル。等価群以外のデザインのベイズ・ノンパラメトリック等化。
- 素点から尺度得点への変換（尺度化）の表。
- 図。ライブラリは配列と DataFrame を返し、描画はしない。

## 関連パッケージ

- [flexpyirt](https://pypi.org/project/flexpyirt/): 項目反応理論。IRT による等化と尺度のリンキングを含む。
- [flexpyctt](https://pypi.org/project/flexpyctt/): モデルの当てはめが要らない古典的テスト理論の分析。

flexpyequate はどちらにも依存しない。
