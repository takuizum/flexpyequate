# flexpyequate

[English](https://github.com/takuizum/flexpyequate/blob/main/README.md) | 日本語

テスト得点分布の等化を行う Python ライブラリです。2 つのテスト版の得点分布から、X 版の得点を Y 版の
尺度に対応づける関数を求めます。

- **R と数値照合済み**: すべての手法を R `equate`・`kequate`・`SNSequate`・`betafunctions`、および公刊された式の独立実装と
  数値で比較しています。R にない少数の機能は、理論値とシミュレーションのデータで確かめています。
- **軽量**: 依存は NumPy・SciPy・pandas のみです。
- **範囲**: 得点分布にもとづく観測得点等化。項目パラメータを使う等化（IRT 真値等化・観測得点等化、
  尺度のリンキング）は [flexpyirt](https://github.com/takuizum/flexpyirt) にあります。

**ドキュメント: <https://takuizum.github.io/flexpyequate/ja/>**
（[ユーザーガイド](https://takuizum.github.io/flexpyequate/ja/guide/)、
[API リファレンス](https://takuizum.github.io/flexpyequate/ja/reference/)）

> 開発中（0.x）。1.0.0 までは公開 API が変わることがあります。

## 機能

| 機能 | 内容 | 照合先 |
|---|---|---|
| 得点分布 | 素点または度数表から作る `ScoreDistribution` と `BivariateScoreDistribution`。等間隔なら刻み幅は任意。モーメント、パーセンタイル順位とパーセンタイル（Kolen & Brennan, 2014） | R `equate` |
| デザイン | 等価群（2 つの分布）、単一群（1 つの 2 変量分布）、アンカーテストつき非等価群（2 つの 2 変量分布） | R `equate` |
| 平均等化・線形等化 | `equate(x, y, method="mean")`、`method="linear"`（標準偏差は母集団形または標本形） | R `equate` |
| 等パーセンタイル等化 | `equate(x, y, method="equipercentile")`。Kolen & Brennan (2014) のパーセンタイル順位の定義に従い、度数 0 の得点を含む分布にも対応 | R `equate`、教科書の式の独立 R 実装 |
| アンカーテストを使う線形等化 | `equate(xa, ya, method=...)`。`"tucker"`、`"levine_observed"`、`"levine_true"`（内部・外部アンカー）、`"braun_holland"`、`"chained_linear"`。合成母集団の重みを指定可能 | R `equate`、教科書の式の独立 R 実装 |
| アンカーテストを使う等パーセンタイル等化 | `equate(xa, ya, method="frequency_estimation")`（事後層化。合成母集団の重みを指定可能）と `method="chained_equipercentile"`。事前平滑化した同時分布も渡せる | R `equate`、教科書の式の独立 R 実装 |
| 対数線形モデルによる事前平滑化 | `presmooth()`: 1 つの得点、または 2 つの得点の同時分布（交差項つき）に対する多項式対数線形モデル。特定の得点への指示変数の項。尤度比・Pearson・Freeman–Tukey のカイ二乗、AIC、BIC、CAIC、Freeman–Tukey 残差。`compare_presmoothing()` と `select_presmoothing()` で、当てはめたモデルを比べ、AIC・BIC・CAIC・尤度比検定で 1 つを選ぶ。同時分布の `conditional_moments()` で 2 変量モデルを確かめる | R `glm`、`equate`、`kequate` |
| 強真値モデルによる事前平滑化 | `presmooth_beta_binomial()`: 正答数得点に対する 4 母数ベータ二項モデル。モーメント法で推定（Hanson, 1991）。4 つのモーメントから有効な解が得られないときは 3 つのモーメントを合わせる。Lord の k は直接、または信頼性から指定 | R `betafunctions`、`SNSequate`、理論値 |
| カーネル等化 | `kernel_equate()`。等価群、単一群、カウンターバランス、アンカーテストつきデザイン（連鎖・事後層化）。ガウスカーネル、von Davier, Holland & Thayer (2004) のペナルティによるバンド幅選択または指定、等化の標準誤差（事前平滑化あり・なし）、線形版、2 つの等化関数の差の標準誤差（`standard_error_of_difference()`）、相対誤差（PRE） | R `kequate`、`SNSequate`、独立 R 実装 |
| 他のカーネルとバンド幅の選び方 | すべてのデザインで `kernel_equate(..., kernel="logistic")` と `kernel="uniform"`（Lee & von Davier, 2011）、標準誤差つき。ガウスカーネルでは `bandwidth_method="rule_of_thumb"`、`"double_smoothing"`、`"cross_validation"`（`kequate` の 1 個抜き基準） | R `kequate`、`SNSequate`、独立 R 実装 |
| 共変量つきのカーネル等化 | `kernel_equate(xc, yc, design="covariates")`: アンカーテストのない非等価群で、代わりに共変量の組み合わせを使う（Wiberg & Bränberg, 2015）。標準誤差つき、すべてのカーネルで使える。`presmooth(..., additional_terms=...)`: 共変量の水準の指示変数や交互作用を含む対数線形モデル | R `kequate`（`"NEC"`）、`glm`。有限差分による標準誤差を持つ独立した R 実装 |
| 等化の標準誤差 | `equate(..., standard_error="analytic")`: 平均・線形・Tucker・Levine・連鎖線形・Braun–Holland 等化のデルタ法（分布を仮定しない版、または `"analytic_normal"`）、等価群の等パーセンタイル等化の Lord (1982) の式。`standard_error=Bootstrap(rng=..., n_replications=...)` はすべての手法で使える | R `equate`（解析的）、独立 R 実装。ブートストラップは `equate::bootstrap` および解析的な値との統計的な一致 |
| 小標本向けの手法 | `equate(xa, ya, method="nominal_weights")`（名目重み平均等化。Babcock, Albano & Raymond, 2012）。すべてのデザインで `method="circle_arc"` または `method=CircleArc(...)`（円弧等化。Livingston & Kim, 2009）: 単純化版と対称版、端点は得点の範囲または指定、アンカーテストがあるときの中間点は名目重み・Tucker・Levine・Braun–Holland・連鎖の各手法から。`identity_weight` はどの等化関数も恒等関数と平均する（Kim, von Davier & Haberman, 2008 の synthetic function）。標準誤差は解析的なもの（デルタ法）とブートストラップ | R `equate`、公刊された式を書き下した独立 R 実装。ブートストラップは `equate::bootstrap` との統計的な一致。解析的な標準誤差は閉じた式、独立な数値的デルタ法、シミュレーション |
| 等化関数の評価 | `standard_error_of_difference(x, y, methods=(a, b))`: 同じデータでの 2 つの手法の差の標準誤差（モーメントに依存する手法と、等価群の等パーセンタイル等化ではデルタ法。Moses & Zhang, 2011。どの組でもブートストラップが使える）。`Bootstrap(criterion=...)`: ブートストラップの偏りと RMSE。`population_invariance()`: Dorans & Holland (2000) の RMSD と REMSD。`average_equatings()` と `compose_equatings()`: 等化関数の重みつき平均と連鎖 | R `equate`（ブートストラップ、平均、連鎖）。Dorans & Holland の式を R に書き下したもの。解析的な SEED は R に照合先がなく、セル確率についての数値的なデルタ法、シミュレーション、ブートストラップと照合 |
| ベイズ・ノンパラメトリック等化 | `dirichlet_process_equate()`: 2 つの得点分布に独立なディリクレ過程の事前分布を置く（Karabatsos & Walker, 2009）。等化後得点の事後平均・事後中央値・信用区間を数値積分で計算する。基準分布は正規分布か、各得点をその区間に広げた分布。`latent_equate()`: Varas, González & Quintana (2020) の潜在変数モデル。得点の背後にディリクレ過程による正規混合を置き、Gibbs サンプラーで当てはめる。離散の等化後得点、標準誤差、収束診断 | CRAN の R に実装がない。理論値（サンプラーの条件つき分布と数値的な正規化、サンプラーの同時分布のテスト、事後分布とシミュレーション、線形等化・等パーセンタイル等化になる極限）と、人工データでの既知の分布の回復 |

## インストール

Python 3.12 以降。

```bash
pip install flexpyequate  # または: uv add flexpyequate
```

## 例

```python
import flexpyequate as fe

# 等価な 2 群が受けた 2 つの版の、得点 0..4 の度数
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

result.transform([1.5, 2.5])  # とりうる得点の間の値も等化できる
result.moments  # X・Y・等化後得点の平均、標準偏差、歪度、尖度

linear = fe.equate(x, y, method="linear")
linear.slope, linear.intercept
```

受検者ごとの得点から作る場合と、同じ受検者が両方の版を受けた単一群の場合:

```python
x = fe.ScoreDistribution.from_scores(x_scores, score_range=(0, 40))
y = fe.ScoreDistribution.from_scores(y_scores, score_range=(0, 40))
xy = fe.BivariateScoreDistribution.from_scores(x_scores, y_scores, x_range=(0, 40), y_range=(0, 40))
fe.equate(xy, method="equipercentile")  # 2 つの周辺分布を等化する
```

アンカーテストつき非等価群（各群が 1 つの版とアンカーを受ける）:

```python
xa = fe.BivariateScoreDistribution.from_scores(x_total, x_anchor, x_range=(0, 36), y_range=(0, 12))
ya = fe.BivariateScoreDistribution.from_scores(y_total, y_anchor, x_range=(0, 36), y_range=(0, 12))

tucker = fe.equate(xa, ya, method="tucker")  # 重みは標本サイズに比例
tucker.slope, tucker.intercept
tucker.details.synthetic_moments  # 合成母集団での X・Y の平均と標準偏差

fe.equate(xa, ya, method=fe.LevineObserved(anchor="internal"), synthetic_weight=1.0)
fe.equate(xa, ya, method="chained_linear")

fe.equate(xa, ya, method="frequency_estimation")
fe.equate(xa, ya, method="chained_equipercentile")

# 事前平滑化した同時分布を使う場合:
xa_smooth = fe.presmooth(xa, degree=(6, 6), cross_terms=[(1, 1)]).distribution
ya_smooth = fe.presmooth(ya, degree=(6, 6), cross_terms=[(1, 1)]).distribution
fe.equate(xa_smooth, ya_smooth, method="frequency_estimation")
```

小さい標本向け: 名目重み平均等化、円弧等化、恒等関数との平均:

```python
fe.equate(xa, ya, method="nominal_weights")  # テストの長さは得点の範囲から
fe.equate(xa, ya, method=fe.NominalWeights(n_items_x=36, n_items_y=36, n_items_anchor=12))

arc = fe.equate(x, y, method="circle_arc")  # 得点の範囲の両端を通る弧
arc.details.low_point, arc.details.midpoint, arc.details.high_point
# 手法のオプションはオブジェクトで渡す。"circle_arc" は fe.CircleArc() の短縮形
fe.equate(x, y, method=fe.CircleArc(arc="symmetric", low_point=(8, 8)))  # 下端を当て推量の得点に
fe.equate(xa, ya, method=fe.CircleArc(midpoint="chained_linear"))

fe.equate(xa, ya, method="tucker", identity_weight=0.5)  # Tucker と恒等関数の中間
fe.equate(x, y, method="circle_arc", standard_error="analytic").table  # 端点では 0
bootstrap = fe.Bootstrap(rng=1, n_replications=1000)
fe.equate(x, y, method="circle_arc", standard_error=bootstrap).table
```

評価: 手法の差、偏り、母集団不変性、平均と連鎖:

```python
# 同じデータでの 2 つの手法の差と、その標準誤差（SEED）
fe.standard_error_of_difference(xa, ya, methods=("tucker", "chained_linear"))
fe.standard_error_of_difference(x, y, methods=("linear", "equipercentile"))
# どの手法の組でも: 同じブートストラップ標本を両方の手法で等化する
bootstrap = fe.Bootstrap(rng=1, n_replications=1000)
fe.standard_error_of_difference(
    xa, ya, methods=("frequency_estimation", "chained_equipercentile"), standard_error=bootstrap
)

# 規準の関数に対するブートストラップの偏りと RMSE
criterion = fe.equate(x, y, method="equipercentile").equated
checked = fe.Bootstrap(rng=1, n_replications=1000, criterion=criterion)
linear = fe.equate(x, y, method="linear", standard_error=checked)
linear.bootstrap_bias, linear.bootstrap_rmse

# 母集団不変性: 全体の等化関数と、部分集団（x_1, y_1, ...）の等化関数
total = fe.equate(x, y, method="linear")
groups = [fe.equate(x_1, y_1, method="linear"), fe.equate(x_2, y_2, method="linear")]
invariance = fe.population_invariance(total, groups)
invariance.rmsd, invariance.remsd

# 等化関数の重みつき平均
average = fe.average_equatings(
    [fe.equate(x, y, method="linear"), fe.equate(x, y, method="equipercentile")],
    weights=[0.5, 0.5],
)
# 別の版を通る連鎖: X から Y、Y から Z
chain = fe.compose_equatings(
    [fe.equate(x, y, method="linear"), fe.equate(y, z, method="equipercentile")]
)
average.table, chain.table
chain.transform([10.5, 20.25])
```

事前平滑化とカーネル等化:

```python
smooth_x = fe.presmooth(x, degree=6)  # x^1..x^6 を項とする対数線形モデル
smooth_y = fe.presmooth(y, degree=6)
smooth_x.distribution  # 平滑化後の ScoreDistribution
smooth_x.fit_statistics  # 尤度比、Pearson、Freeman-Tukey、AIC、BIC、CAIC など

# 次数の選択と、適合の診断
models = [fe.presmooth(x, degree=d) for d in range(1, 9)]
# モデルごとに 1 行: カイ二乗、AIC、BIC、CAIC、1 つ前のモデルに対する検定
fe.compare_presmoothing(models)
# "bic"、"caic"、"likelihood_ratio" も選べる
chosen = fe.select_presmoothing(models, criterion="aic")
chosen.index, chosen.model
smooth_x.freeman_tukey_residuals
# 項を足す: 0 点に 1 つ、5・10・15 点が共有する項を 1 つ
fe.presmooth(x, degree=4, indicators=[0, (5, 10, 15)])

fe.equate(smooth_x.distribution, smooth_y.distribution, method="equipercentile")

# 4 母数ベータ二項モデル（正答数得点 0..K）
beta_x = fe.presmooth_beta_binomial(x)  # lord_k=...、reliability=... も指定できる
beta_y = fe.presmooth_beta_binomial(y)
beta_x.alpha, beta_x.beta, beta_x.lower, beta_x.upper, beta_x.n_moments_fitted
fe.equate(beta_x.distribution, beta_y.distribution, method="equipercentile")

kernel = fe.kernel_equate(smooth_x, smooth_y)  # ガウスカーネル、ペナルティによるバンド幅
kernel.table  # score, equated, see（等化の標準誤差）
kernel.bandwidth_x, kernel.bandwidth_y
kernel.percent_relative_error  # 1〜10 次のモーメント

# 他のデザインでは、事前平滑化した同時分布を渡す。
xa_fit = fe.presmooth(xa, degree=(4, 3), cross_terms=[(1, 1)])
ya_fit = fe.presmooth(ya, degree=(4, 3), cross_terms=[(1, 1)])
# アンカー得点ごとの X の積率（観測と当てはめ）
xa_fit.observed.conditional_moments(given="y")
xa_fit.distribution.conditional_moments(given="y")
chained = fe.kernel_equate(xa_fit, ya_fit, design="chained")
post = fe.kernel_equate(xa_fit, ya_fit, design="post_stratification")
linear = fe.kernel_equate(xa_fit, ya_fit, design="post_stratification", linear=True)
# カーネル等化と線形等化の差と、その標準誤差
post.standard_error_of_difference(linear)
chained.standard_error_of_difference(post)
fe.kernel_equate(fe.presmooth(xy, degree=(4, 4)))  # 単一群

# アンカーテストの代わりに共変量を使う: xc と yc の 2 番目の変数は、共変量の値の組み合わせの
# 番号。terms_x と terms_y は対数線形モデルの共変量の項（名前 -> セルごとの値の配列）。
xc_fit = fe.presmooth(xc, degree=(4, 0), cross_terms=(), additional_terms=terms_x)
yc_fit = fe.presmooth(yc, degree=(4, 0), cross_terms=(), additional_terms=terms_y)
fe.kernel_equate(xc_fit, yc_fit, design="covariates")

# ベイズ・ノンパラメトリック等化（等価群）
idp = fe.dirichlet_process_equate(
    x,
    y,
    precision_x=5.0,
    precision_y=5.0,
    base_x=fe.NormalBase.from_distribution(x),
    base_y=fe.NormalBase.from_distribution(y),
)
idp.table  # score, equated（事後平均）, median, lower, upper
latent = fe.latent_equate(x, y, rng=1)  # Gibbs サンプラー。x と y の得点の数は同じ
latent.table  # score, equated, see, latent_equated, latent_see, latent_lower, latent_upper, ...
```

## R との一致についての注意

- R `equate` は分散を N − 1 で割ります。flexpyequate の既定は Kolen & Brennan の母集団形です。
  `ddof=1` を指定すると `equate` の線形等化と一致します。
- R `equate` の `type = "mean"` は得点に 2 つの得点範囲の比を掛けます。flexpyequate の平均等化は常に
  傾き 1 です（得点範囲が同じ版どうしでは両者は一致します）。
- X 版の得点のパーセンタイル順位がちょうど 0 または 100 のとき、flexpyequate は Kolen & Brennan の
  定義どおり Y 版の上側・下側パーセンタイルの平均を返します。`equate` は Y 版の得点範囲の端を返します。
  両者が異なるのは、Y 版の最低点（または最高点）付近を取った受検者がいないときだけです。

- Braun–Holland 法と頻度推定法で、R `equate` は 2 つの群を度数のまま混ぜます。そのため標本サイズが異なると、
  第 1 群の重みが w でなく wN₁ / (wN₁ + (1 − w)N₂) になります。flexpyequate は Kolen & Brennan と同じく
  w そのものを使います。`equate` を再現するには、その実質的な重みを `synthetic_weight` に渡します。
- R `kequate` は連続化に使う分散に N / (N − 1) を掛けます。flexpyequate は von Davier, Holland &
  Thayer (2004) および `SNSequate` と同じく、得点分布そのものの分散を使います。等化後得点の差は標本が
  大きいほど小さくなります（照合に使った例では 600 人で 1e-3 程度、数千人で 1e-5 以下）。
- カウンターバランスデザインで、R `kequate` の重みは 1 つです。その標準誤差が等化関数と対応するのは
  重みが 1/2 のときだけです。flexpyequate は重みを 2 つ持ち（`counterbalance_weights`）、標準誤差は
  どの重みでも成り立ちます。
- `kernel_equate()` は同書のペナルティの 2 つの項を両方使ってバンド幅を選びます（`penalty_weight=1`）。
  `kequate` の既定は第 1 項のみです（`penalty_weight=0` で再現できます）。
- `presmooth()` の BIC は −2 log L + p log N、CAIC は −2 log L + p (1 + log N) です。N は受検者数で、p は
  切片を含めて数えます（Liu & Kolen, 2019。同論文は罰則を尤度比カイ二乗に足す形で書きますが、違いは定数で、
  選ばれるモデルは同じです）。`equate` が載せる R の Poisson
  `glm` の `BIC()` は、N の代わりに可能な得点の数を使うので、2 つは違うモデルを選ぶことがあります。
  `select_presmoothing()` の尤度比の規則は `equate` と同じです。`significance_level` は検定 1 つずつの
  水準（既定 0.05）で、`equate` の既定は、検定全体で水準が 0.05 になるように下げた水準です。
- R `equate` の円弧等化は、中間点が端点を結ぶ直線から大きく離れていると端点を通らない曲線を返し、
  中間点がちょうどその直線の上にあると（単純化版では）X 版の得点そのものを返します。flexpyequate は
  前者ではエラーにし、後者では直線を返します。下端を得点尺度の下端以外にしたとき、それより下の得点は
  Livingston & Kim (2009) に従って下端と取りうる最低点を結ぶ直線で等化します（上端も同様に取りうる
  最高点と結びます）。`equate` は 2 つの端点を結ぶ直線を延長します。名目重みについて、`equate` は最高点の比を使い、
  flexpyequate は項目数の比（`NominalWeights`）を使います。正答数得点では両者は一致します。
- `standard_error_of_difference()` は、等パーセンタイル等化には得点の確率についてのデルタ法
  （Moses & Zhang, 2011）を使います。`equate(..., standard_error="analytic")` は R `equate` と同じ
  Lord (1982) の式を使い、こちらが少し大きいので、等パーセンタイル等化と恒等関数の差の標準誤差は
  それとぴったりは一致しません。
- R `equate::bootstrap` は、規準を指定したときだけ偏りと RMSE を返します。flexpyequate は、規準が
  なければ標本全体から推定した関数を規準にします。`equate::composite` は合計が 1 でない重みも
  受けつけます。`average_equatings()` は合計が 1 であることを求め、対称な重みはありません。
- 共変量つきのデザインで、R `kequate`（`"NEC"`）には合成母集団の重みの引数がなく、w = 1/2 を使います。
  flexpyequate の既定は事後層化と同じ N₁ / (N₁ + N₂) です（`synthetic_weight=0.5` で `kequate` を再現
  します）。
- `SNSequate::BB.smooth(nparm = 4)` は分散を除数 N − 1 で計算し、`presmooth_beta_binomial()` は N で
  計算するので、母数がわずかにずれます（受験者 4000 人で 2e-4）。`betafunctions::HB.beta.tp.fit` は、
  真の得点の上下限が [0, 1] の外に出ても 4 モーメントの解を返します。flexpyequate はそのとき、
  `BB.smooth` と同じく 3 つのモーメントを合わせます（Hanson, 1991）。

- ベイズ・ノンパラメトリックの 2 つのモデルは CRAN に対応する実装がないので（`SNSequate::BNP.eq` は中身のない
  スタブ）、理論値と人工データだけで確かめている。論文とは次の点が違う。`dirichlet_process_equate()` は
  等化後得点の事後分布を数値積分で求める。Karabatsos & Walker (2009) が示すのは標本抽出の手順で、事後分布の
  連続部分が抜けている。`latent_equate()` は、サンプラーの 3 つのステップで、Varas, González & Quintana
  (2020) の付録に印刷されている式ではなく、モデルの条件つき分布を使う。両端のしきい値は無限大とし、既定では
  得点をその区間の中点に置く（`position="left"` で印刷どおりの式になる）。
## 参考文献

- Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.). Springer.
- von Davier, A. A., Holland, P. W., & Thayer, D. T. (2004). *The kernel method of test equating*.
  Springer.
- Holland, P. W., & Thayer, D. T. (2000). Univariate and bivariate loglinear models for discrete
  test score distributions. *Journal of Educational and Behavioral Statistics, 25*, 133–183.
- Hanson, B. A. (1991). *Method of moments estimates for the four-parameter beta compound
  binomial model and the calculation of classification consistency indexes* (ACT Research
  Report 91-5). American College Testing.
- Lord, F. M. (1965). A strong true-score theory, with applications. *Psychometrika, 30*(3),
  239–270.
- Babcock, B., Albano, A., & Raymond, M. (2012). Nominal weights mean equating: A method for
  very small samples. *Educational and Psychological Measurement, 72*, 608–628.
- Kim, S., von Davier, A. A., & Haberman, S. (2008). Small-sample equating using a synthetic
  linking function. *Journal of Educational Measurement, 45*, 325–342.
- Livingston, S. A., & Kim, S. (2009). The circle-arc method for equating in small samples.
  *Journal of Educational Measurement, 46*, 330–343.
- Dorans, N. J., & Holland, P. W. (2000). Population invariance and the equatability of tests:
  Basic theory and the linear case. *Journal of Educational Measurement, 37*(4), 281–306.
- Moses, T., & Zhang, W. (2011). Standard errors of equating differences: Prior developments,
  extensions, and simulations. *Journal of Educational and Behavioral Statistics, 36*(6),
  779–803.
- Wiberg, M., & Bränberg, K. (2015). Kernel equating under the non-equivalent groups with
  covariates design. *Applied Psychological Measurement, 39*(5), 349–361.
- Karabatsos, G., & Walker, S. G. (2009). A Bayesian nonparametric approach to test equating.
  *Psychometrika, 74*(2), 211–232.
- Varas, I. M., González, J., & Quintana, F. A. (2020). A Bayesian nonparametric latent approach
  for score distributions in test equating. *Journal of Educational and Behavioral Statistics,
  45*(6), 639–666.
- Albano, A. D. (2016). equate: An R package for observed-score linking and equating. *Journal of
  Statistical Software, 74*(8).
- Andersson, B., Bränberg, K., & Wiberg, M. (2013). Performing the kernel method of test equating
  with the package kequate. *Journal of Statistical Software, 55*(6).
- González, J. (2014). SNSequate: Standard and nonstandard statistical models and methods for test
  equating. *Journal of Statistical Software, 59*(7).

## ライセンス

MIT
