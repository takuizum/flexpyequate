# API リファレンス

[English](reference.md) | 日本語

flexpyequate の公開 API（`from flexpyequate import ...` で使えるもの）の一覧。使い方の流れは
[ユーザーガイド](guide.ja.md) を参照。各関数の docstring にも同じ内容と、対応する式・出典がある
（`help(flexpyequate.equate)` など）。

公開関数の引数は、最初の 1〜2 個を除いてキーワード専用（`*` の後ろ）。ライブラリが返す配列は `float64` の
`numpy.ndarray` で、分布や結果が保持している配列は書き込み不可である。

- 得点分布: [`ScoreDistribution`](#scoredistribution), [`BivariateScoreDistribution`](#bivariatescoredistribution)
- 等化: [`equate`](#equate), [`EquatingResult`](#equatingresult), 手法のオブジェクト（[`CircleArc`](#circlearc), [`NominalWeights`](#nominalweights), [`LevineObserved`](#levineobserved), [`LevineTrue`](#levinetrue)）, [`Bootstrap`](#bootstrap), [手法が使った値](#details-of-the-methods)
- 等化関数の評価: [`standard_error_of_difference`](#standard_error_of_difference), [`population_invariance`](#population_invariance), [`PopulationInvariance`](#populationinvariance), [`average_equatings`](#average_equatings), [`compose_equatings`](#compose_equatings), [`CompositeEquatingResult`](#compositeequatingresult)
- 事前平滑化: [`presmooth`](#presmooth), [`LoglinearResult`](#loglinearresult), [`compare_presmoothing`](#compare_presmoothing), [`select_presmoothing`](#select_presmoothing), [`PresmoothingSelection`](#presmoothingselection), [`presmooth_beta_binomial`](#presmooth_beta_binomial), [`BetaBinomialResult`](#betabinomialresult)
- カーネル等化: [`kernel_equate`](#kernel_equate), [`KernelEquatingResult`](#kernelequatingresult), [`penalty_bandwidth`](#penalty_bandwidth)
- ベイズ・ノンパラメトリック等化: [`dirichlet_process_equate`](#dirichlet_process_equate), [`DirichletProcessEquatingResult`](#dirichletprocessequatingresult), [`NormalBase`](#normalbase), [`UniformMixtureBase`](#uniformmixturebase), [`latent_equate`](#latent_equate), [`LatentEquatingResult`](#latentequatingresult), [`LatentPrior`](#latentprior)
- 例外と警告: [`flexpyequate.errors`](#flexpyequateerrors)
- バージョン: [`__version__`](#__version__)

---

## 得点分布

### `ScoreDistribution`

```text
ScoreDistribution(scores, frequencies)
ScoreDistribution.from_frequencies(*, scores, frequencies) -> ScoreDistribution
ScoreDistribution.from_scores(values, *, scores=None, score_range=None, increment=1.0) -> ScoreDistribution
```

1 つのテスト版の、とりうる得点ごとの度数。パーセンタイル順位とパーセンタイルの関数は Kolen & Brennan
(2014, 2 章) に従う。

| 引数 | 型 | 説明 |
|---|---|---|
| `scores` | 形 `(n_scores,)` の配列 | とりうる得点。2 つ以上で、狭義に増加し、等間隔であること。誰も取らなかった得点も度数 0 で含める |
| `frequencies` | 形 `(n_scores,)` の配列 | とりうる得点ごとの非負の度数。整数でなくてよい（事前平滑化した分布） |

**`from_frequencies`** は度数表から分布を作る（`scores` は `range(41)` などの反復可能オブジェクトでよい）。

**`from_scores`** は受検者ごとの観測得点を集計する。

| 引数 | 型 | 説明 |
|---|---|---|
| `values` | 形 `(n_examinees,)` の配列 | 観測得点。欠測値は扱えないので、先に除いておく |
| `scores` | 配列、省略可 | とりうる得点。これか `score_range` の一方だけを指定する |
| `score_range` | `(low, high)`、省略可 | 最低点と最高点。とりうる得点は `increment` 間隔になる。`scores` も `score_range` も指定しないと、観測された範囲を使う |
| `increment` | float、既定 `1.0` | `scores` を指定しないときの、とりうる得点の間隔 |

**例外**: `ScoreDistributionError`。得点が等間隔でない・増加していない、度数が負または有限でない、度数が
すべて 0、得点範囲が刻み幅の倍数でない、（`from_scores`）観測得点がとりうる得点でない場合。

| 属性 | 型 | 説明 |
|---|---|---|
| `scores` | 配列 | とりうる得点 |
| `frequencies` | 配列 | とりうる得点ごとの度数 |
| `n_scores` | int | とりうる得点の数 |
| `increment` | float | 隣り合うとりうる得点の間隔 $\delta$ |
| `n` | float | 総度数（標本サイズ） |
| `probabilities` | 配列 | とりうる得点ごとの相対度数 |
| `cumulative` | 配列 | とりうる得点ごとの累積割合 $F(x_j)$ |
| `mean` | float | 平均 |
| `skewness` | float | 歪度（母集団形） |
| `kurtosis` | float | 尖度（母集団形。正規分布で 3） |

| メソッド | 戻り値 | 説明 |
|---|---|---|
| `variance(*, ddof=0)` | float | 分散。`ddof=0` は Kolen & Brennan と同じ母集団形（$N$ で割る）、`ddof=1` は R `equate` と同じ標本形（$N - 1$ で割る）。それ以外の値は `ScoreDistributionError` |
| `sd(*, ddof=0)` | float | 標準偏差（`variance` の平方根） |
| `percentile_rank(values)` | 配列 | 得点のパーセンタイル順位（0〜100）。とりうる得点の間の値でもよい |
| `percentile(ranks)` | 配列 | パーセンタイル順位（0〜100）に対応する得点。`percentile_rank` の逆関数。0〜100 の外の順位は `ScoreDistributionError` |
| `to_frame()` | `pandas.DataFrame` | とりうる得点ごとに 1 行: `score`, `frequency`, `probability`, `cumulative`, `percentile_rank` |

とりうる得点 $x_j$ は $[x_j - \delta/2,\ x_j + \delta/2)$ 上で一様とみなす。$x$ に最も近いとりうる得点を
$x^*$ とすると、

$$
P(x) = 100\Bigl\{F(x^* - \delta) + \frac{x - (x^* - \delta/2)}{\delta}
       \bigl[F(x^*) - F(x^* - \delta)\bigr]\Bigr\}
$$

であり、$x_1 - \delta/2$ より下では 0、$x_J + \delta/2$ 以上では 100 になる。`percentile` は Kolen &
Brennan の上側・下側パーセンタイルの平均を返す。両者が異なるのは、度数 0 のために $F$ が平らなところ
だけである。値は $x_1 - \delta/2$ から $x_J + \delta/2$ の間になる。

**照合先**: R `equate`（パーセンタイル順位は `equate::px`）。

### `BivariateScoreDistribution`

```text
BivariateScoreDistribution(x_scores, y_scores, frequencies)
BivariateScoreDistribution.from_frequencies(*, x_scores, y_scores, frequencies) -> BivariateScoreDistribution
BivariateScoreDistribution.from_scores(x_values, y_values, *, x_scores=None, y_scores=None,
    x_range=None, y_range=None, x_increment=1.0, y_increment=1.0) -> BivariateScoreDistribution
```

同じ受検者の 2 つの得点の同時度数。単一群での X 版と Y 版、またはアンカーテストを使うデザインでの
1 つの版（第 1 変数）とアンカー（第 2 変数）を表す。

| 引数 | 型 | 説明 |
|---|---|---|
| `x_scores` | 形 `(n_x_scores,)` の配列 | 第 1 変数のとりうる得点。等間隔で増加すること |
| `y_scores` | 形 `(n_y_scores,)` の配列 | 第 2 変数のとりうる得点 |
| `frequencies` | 形 `(n_x_scores, n_y_scores)` の配列 | 非負の同時度数。行が第 1 変数、列が第 2 変数の得点 |

**`from_frequencies`** は 2 元の度数表から同時分布を作る。

**`from_scores`** は対になった観測得点（受検者ごとに 1 組）をクロス集計する。

| 引数 | 型 | 説明 |
|---|---|---|
| `x_values`、`y_values` | 形 `(n_examinees,)` の配列 | 2 つの変数の観測得点。受検者の順序をそろえる |
| `x_scores`、`y_scores` | 配列、省略可 | 各変数のとりうる得点 |
| `x_range`、`y_range` | `(low, high)`、省略可 | 各変数の最低点と最高点。とりうる得点を指定しないときに使う。どちらも指定しないと、観測された範囲を使う |
| `x_increment`、`y_increment` | float、既定 `1.0` | とりうる得点を明示しないときの間隔 |

**例外**: `ScoreDistributionError`。得点や度数が正しくない、度数がすべて 0、`from_scores` の 2 つの配列の
長さが違う、観測得点がとりうる得点でない場合。

| 属性 | 型 | 説明 |
|---|---|---|
| `x_scores`、`y_scores` | 配列 | 2 つの変数のとりうる得点 |
| `frequencies` | 配列 | 同時度数。形は `(n_x_scores, n_y_scores)` |
| `n` | float | 総度数（受検者数） |
| `probabilities` | 配列 | 同時相対度数 |
| `x`、`y` | `ScoreDistribution` | 第 1 変数・第 2 変数の周辺分布 |
| `correlation` | float | 2 つの得点の Pearson の相関係数 |

| メソッド | 戻り値 | 説明 |
|---|---|---|
| `covariance(*, ddof=0)` | float | 2 つの得点の共分散（`ddof=0` は母集団形、`ddof=1` は標本形） |
| `conditional_moments(*, given)` | `pandas.DataFrame` | 一方の得点の値ごとの、もう一方の得点のモーメント。`given` は `"x"` または `"y"`（下記） |
| `to_frame()` | `pandas.DataFrame` | 縦持ち。得点の組ごとに 1 行: `x_score`, `y_score`, `frequency`, `probability` |

**`conditional_moments(given="y")`** は、とりうる得点 $y_k$ ごとに、第 1 変数の条件つき分布
$p_{j|k} = p_{jk} / \sum_{j'} p_{j'k}$ の総度数 `n` と

$$
\mu_k = \sum_j p_{j|k}\, x_j, \qquad \sigma_k^2 = \sum_j p_{j|k} (x_j - \mu_k)^2, \qquad
\sum_j p_{j|k} (x_j - \mu_k)^3 / \sigma_k^3, \qquad \sum_j p_{j|k} (x_j - \mu_k)^4 / \sigma_k^4 .
$$

を返す（`mean`、`variance`、`skewness`、`kurtosis`。尖度は正規分布で 3）。得点ごとに 1 行で、インデックスは
`y_score`。`given="x"` は、$x_j$ ごとの第 2 変数について同じものを返す（インデックスは `x_score`）。
`n` が 0 のところではモーメントは NaN、条件つき分散が 0 のところでは歪度と尖度が NaN になる。観測した
同時分布と事前平滑化した同時分布でこのモーメントを比べると、2 変量の対数線形モデルの当てはまりがわかる
（von Davier, Holland & Thayer, 2004）。**照合先**: R `kequate::cdist`。

---

## 等化

### `equate`

```text
equate(x, y=None, *, method="equipercentile", design=None, ddof=0, synthetic_weight=None,
       standard_error=None, identity_weight=None) -> EquatingResult
```

得点分布から、X 版を Y 版の尺度に等化する（Kolen & Brennan, 2014）。データ収集デザインは入力から
決まる。

- `ScoreDistribution` が 2 つ: 等価群。
- `BivariateScoreDistribution` が 1 つ: 単一群。その 2 つの周辺分布を等化する。
- `BivariateScoreDistribution` が 2 つ: アンカーテストつき非等価群。1 つめは X 版を受けた母集団での
  X 版とアンカー、2 つめは Y 版を受けた母集団での Y 版とアンカー。どちらもアンカーが第 2 変数である。

| 引数 | 型 | 説明 |
|---|---|---|
| `x` | `ScoreDistribution` / `BivariateScoreDistribution` | X 版の分布（等価群）、X 版と Y 版の同時分布（単一群）、または X 版とアンカーの同時分布（非等価群） |
| `y` | `ScoreDistribution` / `BivariateScoreDistribution`、省略可 | 独立で等価な群による Y 版の分布、またはもう一方の母集団での Y 版とアンカーの同時分布。単一群では省略する |
| `method` | str または手法のオブジェクト、既定 `"equipercentile"` | 等価群と単一群では `"identity"`、`"mean"`、`"linear"`、`"equipercentile"`。非等価群では `"tucker"`、`"braun_holland"`、`"chained_linear"`、`"frequency_estimation"`、`"chained_equipercentile"`、`"nominal_weights"`。`"circle_arc"` はどのデザインでも使える。オプションのある手法はオブジェクトで指定する: [`LevineObserved`](#levineobserved) と [`LevineTrue`](#levinetrue)（非等価群）、[`NominalWeights`](#nominalweights)、[`CircleArc`](#circlearc)。`"nominal_weights"` と `"circle_arc"` は `NominalWeights()` と `CircleArc()` の短縮形 |
| `design` | `"equivalent_groups"` / `"single_group"` / `"nonequivalent_groups"`、省略可 | データ収集デザイン。入力から決まるので指定しなくてよい。指定するときは入力と合っていなければならない |
| `ddof` | `0` / `1`、既定 `0` | 線形の手法で使う分散・共分散の自由度の補正。0 は Kolen & Brennan と同じ母集団形、1 は R `equate` と同じ標本形。Braun–Holland 法は常に合成分布のモーメントを使う |
| `synthetic_weight` | float、省略可 | X 版を受けた母集団の重み $w_1$（0 以上 1 以下）。Tucker 法、Levine の観測得点法、Braun–Holland 法、頻度推定法、名目重み平均等化で使う（円弧の中間点を求めるときも）。既定は標本サイズに比例する重み $w_1 = N_1 / (N_1 + N_2)$。ほかの手法では無視される |
| `standard_error` | `"analytic"` / `"analytic_normal"` / [`Bootstrap`](#bootstrap)、省略可 | X 版のとりうる得点での等化の標準誤差を求める。既定では求めない |
| `identity_weight` | float、省略可 | 恒等関数の重み $w_I$（0 以上 1 以下）。結果は、手法の等化関数と恒等関数の平均 $(1 - w_I)\,e_Y(x) + w_I\,x$ になる。既定では平均しない |

**0.2.0 から非推奨、0.3.0 で削除**: 引数 `anchor`、`n_replications`、`rng`、文字列 `"levine_observed"` と
`"levine_true"` に `anchor=` を添える書き方、`standard_error="bootstrap"`。まだ使えるが
`DeprecationWarning` が出る。`method=LevineObserved(anchor=...)`、`method=LevineTrue(anchor=...)`、
`standard_error=Bootstrap(rng=..., n_replications=...)` を使う。古い書き方と新しい書き方を同時に指定すると
`SpecificationError` になる。

**等価群と単一群の手法。** $P$ は X のパーセンタイル順位関数（割合）、$Q^{-1}$ は Y のパーセンタイル
関数。

| `method` | 等化関数 |
|---|---|
| `"identity"` | $e_Y(x) = x$ |
| `"mean"` | $e_Y(x) = x - \mu_X + \mu_Y$ |
| `"linear"` | $e_Y(x) = \dfrac{\sigma_Y}{\sigma_X}(x - \mu_X) + \mu_Y$ |
| `"equipercentile"` | $e_Y(x) = Q^{-1}(P(x))$ |

**アンカーテストつき非等価群の手法。** 母集団 1 が X とアンカー V を、母集団 2 が Y と V を受ける。
`"tucker"`、`LevineObserved`、`"braun_holland"` は、重み $w_1$ と $w_2 = 1 - w_1$ の合成母集団で
線形等化を行う。

$$
l_Y(x) = \frac{\sigma_s(Y)}{\sigma_s(X)}\,[x - \mu_s(X)] + \mu_s(Y) .
$$

Tucker 法と Levine の観測得点法では、合成母集団のモーメントは次のとおり。

$$
\begin{aligned}
\mu_s(X) &= \mu_1(X) - w_2 \gamma_1 [\mu_1(V) - \mu_2(V)] \\
\mu_s(Y) &= \mu_2(Y) + w_1 \gamma_2 [\mu_1(V) - \mu_2(V)] \\
\sigma_s^2(X) &= \sigma_1^2(X) - w_2 \gamma_1^2 [\sigma_1^2(V) - \sigma_2^2(V)]
                 + w_1 w_2 \gamma_1^2 [\mu_1(V) - \mu_2(V)]^2 \\
\sigma_s^2(Y) &= \sigma_2^2(Y) + w_1 \gamma_2^2 [\sigma_1^2(V) - \sigma_2^2(V)]
                 + w_1 w_2 \gamma_2^2 [\mu_1(V) - \mu_2(V)]^2
\end{aligned}
$$

$\gamma_1$ は次の表のとおり（$\gamma_2$ は母集団 2 の Y と V から同じように求める）。

| 手法 | $\gamma_1$ |
|---|---|
| Tucker | $\sigma_1(X, V) / \sigma_1^2(V)$ |
| Levine、内部アンカー | $\sigma_1^2(X) / \sigma_1(X, V)$ |
| Levine、外部アンカー | $[\sigma_1^2(X) + \sigma_1(X, V)] / [\sigma_1^2(V) + \sigma_1(X, V)]$ |

Braun–Holland 法は、頻度推定法の分布 $f_s(x) = w_1 f_1(x) + w_2 \sum_v f_1(x \mid v) h_2(v)$ と
$g_s(y) = w_1 \sum_v g_2(y \mid v) h_1(v) + w_2 g_2(y)$ から合成母集団の平均と標準偏差を求める。
そのほかの手法は次のとおり。

| `method` | 等化関数 |
|---|---|
| `LevineTrue` | $l_Y(x) = \dfrac{\gamma_2}{\gamma_1}[x - \mu_1(X)] + \mu_2(Y) + \gamma_2 [\mu_1(V) - \mu_2(V)]$ |
| `"chained_linear"` | $l_Y(x) = \mu_2(Y) + \dfrac{\sigma_2(Y)}{\sigma_2(V)} \Bigl[\mu_1(V) + \dfrac{\sigma_1(V)}{\sigma_1(X)}(x - \mu_1(X)) - \mu_2(V)\Bigr]$ |
| `"frequency_estimation"` | $e_Y(x) = Q_s^{-1}(P_s(x))$。$f_s$ と $g_s$ のパーセンタイル順位関数を使う |
| `"chained_equipercentile"` | $e_Y(x) = Q_2^{-1}\bigl(H_2(H_1^{-1}(P_1(x)))\bigr)$。母集団 1 で X をアンカーに、母集団 2 でアンカーを Y に等化する |

等パーセンタイルの手法を平滑化するには、事前平滑化した同時分布（[`presmooth`](#presmooth)）を渡す。

**小さい標本向けの手法。** `"nominal_weights"`（非等価群。Babcock, Albano & Raymond, 2012）は、合成母集団
での平均等化 $e_Y(x) = x - \mu_s(X) + \mu_s(Y)$ である。合成母集団の平均は上の式で、Tucker 法の $\gamma$ を、
X 版・Y 版・アンカーの項目数の比に置き換える。

$$
\gamma_1 = \frac{K_X}{K_V}, \qquad \gamma_2 = \frac{K_Y}{K_V} .
$$

`"circle_arc"`（どのデザインでも。Livingston & Kim, 2009）は、下端の点 $(x_L, y_L)$、上端の点
$(x_H, y_H)$、中間点 $(x_M, y_M)$ を通る円弧を等化関数にする。両端を通る直線を
$\ell(x) = y_L + \frac{y_H - y_L}{x_H - x_L}(x - x_L)$ とすると、対称版の円弧は 3 点を通る円

$$
e_Y(x) = y_c \pm \sqrt{r^2 - (x - x_c)^2},
$$

であり、簡易版の円弧は、$(x_L, 0)$、$(x_M, y_M^*)$、$(x_H, 0)$ を通る円を $\ell$ に足したものである
（$y_M^* = y_M - \ell(x_M)$）。

$$
e_Y(x) = \ell(x) + y_c^* \pm \sqrt{r^{*2} - (x - x_c^*)^2}, \qquad x_c^* = \frac{x_L + x_H}{2},
$$

$$
y_c^* = \frac{x_L^2 (x_H - x_M) - (x_M^2 + y_M^{*2})(x_H - x_L) + x_H^2 (x_M - x_L)}
             {2\,y_M^* (x_L - x_H)}, \qquad
r^* = \sqrt{(x_c^* - x_L)^2 + y_c^{*2}} .
$$

符号は $y_M - \ell(x_M)$ の符号である。中間点が $\ell$ の上にあるときは、結果は $\ell$ になる。両端の点の
既定は、とりうる得点の最小と最大である。中間点は、等価群と単一群では $(\mu_X, \mu_Y)$。アンカーテストが
あるときは、`CircleArc(midpoint=...)` で指定した手法が与える: `"nominal_weights"`、`"tucker"`、
`LevineObserved`、`"braun_holland"` では $(\mu_s(X), \mu_s(Y))$、`"chained_mean"` では
$(\mu_1(X),\ \mu_2(Y) + \mu_1(V) - \mu_2(V))$、`"chained_linear"` では
$(\mu_1(X),\ \mu_2(Y) + \frac{\sigma_2(Y)}{\sigma_2(V)}[\mu_1(V) - \mu_2(V)])$。

`identity_weight` $w_I$ は、どの手法の等化関数も恒等関数と平均する（Kim, von Davier & Haberman, 2008 の
synthetic function）。

$$
e_Y^{\mathrm{syn}}(x) = (1 - w_I)\,e_Y(x) + w_I\,x .
$$

**標準誤差**（`standard_error`）:

- `"analytic"`: 分布を仮定しないデルタ法。線形の手法は標本の平均・分散・共分散の関数であり、それらの
  標本共分散には観測された分布の 3 次・4 次の中心モーメントを使う（Kolen, 1985; Zu & Yuan, 2012）。
  等価群の線形等化では Braun & Holland (1982) の式になる。Braun–Holland 法は 2 つの同時分布のセル確率で
  微分する。等価群の等パーセンタイル等化は Lord (1982) の式を使う。
- `"analytic_normal"`: 同じ方法で、モーメントの標本共分散を（2 変量）正規分布のもとでの値にする。
  モーメントだけで決まる手法で使える。
- [`Bootstrap(rng=..., n_replications=1000)`](#bootstrap): 各標本から $N$ 人を復元抽出し（同時分布では
  セルを再抽出するので、2 つの得点の従属性は保たれる）、`n_replications` 個の標本をそれぞれ等化して、
  等化後得点の標準偏差（$B - 1$ で割る）をとる。

| 手法（デザイン） | `"analytic"` | `"analytic_normal"` | `Bootstrap(...)` |
|---|---|---|---|
| identity | 0 | 0 | 0 |
| mean、linear（等価群） | あり | あり | あり |
| mean、linear（単一群） | あり | あり | あり |
| equipercentile（等価群） | あり（Lord） | なし | あり |
| equipercentile（単一群） | なし | なし | あり |
| tucker、levine_observed、levine_true | あり | あり | あり |
| chained_linear | あり | あり | あり |
| braun_holland | あり | なし | あり |
| frequency_estimation | なし | なし | あり |
| chained_equipercentile | なし | なし | あり |
| nominal_weights | あり | あり | あり |
| circle_arc | あり | あり（`midpoint="braun_holland"` を除く） | あり |
| `identity_weight` をつけた手法 | その手法にあれば | その手法にあれば | あり |

解析的な式に入れる分散・共分散は `ddof` に従い、3 次・4 次のモーメントは常に $N$ で割る。3 つの選択肢は
どれも度数を観測値として扱う。事前平滑化した分布では、モデルを当てはめたことを考慮せず（ブートストラップは
平滑化後の分布から抽出し、当てはめ直さない）、総度数を標本サイズとして扱う。

名目重み平均等化は標本平均の 1 次式なので（定数 $c = w_2\gamma_1 + w_1\gamma_2$）、分散は近似なしに求まり、
どの得点でも同じである。

$$
\mathrm{SE}^2 = \frac{\sigma_1^2(X) - 2c\,\sigma_1(X, V) + c^2\sigma_1^2(V)}{N_1}
+ \frac{\sigma_2^2(Y) - 2c\,\sigma_2(Y, V) + c^2\sigma_2^2(V)}{N_2} .
$$

円弧がデータによるのは中間点だけなので、標準誤差は、中間点の共分散と、円弧を中間点で微分したものから
求まる。両端の点は固定なので、そこでは 0 になる。`identity_weight` をつけると、恒等関数は推定しないので、
どの手法の標準誤差も $1 - w_I$ 倍になる。

**戻り値**: [`EquatingResult`](#equatingresult)

**例外**: `SpecificationError`。入力が対応するデザインに合わない、手法がデザインに属さない、必要な引数が
ない、手法が割り算に使う分散や共分散が正でない、指定した解析的な標準誤差がその手法にない、`design` が
入力と合わない、円弧が 3 点を通れない、非推奨の引数とその代わりの引数を同時に指定した場合。

**警告**: 上の非推奨の引数には `DeprecationWarning`。

**警告**: `SparseDataWarning`。Braun–Holland 法と頻度推定法で、一方の母集団でしか観測されなかった
アンカー得点があるとき。ブートストラップで、等化できずに除かれた標本があるとき。

**照合先**: R `equate::equate` の `type = "mean"`、`"linear"`、`"equipercentile"`。アンカーテストでは
`method = "tucker"`、`"levine"`、`"braun/holland"`、`"chained"`、`"frequency estimation"`。`equate` に
解析的な標準誤差があるもの（等価群の線形等化と等パーセンタイル等化、Tucker、Levine の観測得点法、
連鎖線形）はその値。ブートストラップは `equate::bootstrap`（2 つのモンテカルロ推定値の統計的な比較）。
等パーセンタイル等化、アンカーテストを使う手法、解析的な標準誤差は、公刊された式の独立した R 実装とも
照合している。名目重み平均等化と円弧等化は、`equate::equate` の `method = "nominal weights"` と
`type = "circle-arc"`、および公刊された式を R で書いたもの。恒等関数との平均は `equate::composite`。
この 3 つの解析的な標準誤差は R にない。flexpyequate の値は、閉じた式、独立した数値的なデルタ法、
シミュレーションと照合している。

### `EquatingResult`

X 版から Y 版の尺度への等化関数。[`equate`](#equate) が返す。

| 属性 | 型 | 説明 |
|---|---|---|
| `method` | str | 等化手法の名前（オブジェクトを渡したときも `"levine_observed"`、`"circle_arc"` など） |
| `method_options` | 手法のオブジェクト / `None` | 手法を指定したオブジェクト: [`CircleArc`](#circlearc)、[`NominalWeights`](#nominalweights)、[`LevineObserved`](#levineobserved)、[`LevineTrue`](#levinetrue)（`"circle_arc"` と `"nominal_weights"` では、それが表すオブジェクト）。オプションのない手法では `None` |
| `details` | 手法が使った値のオブジェクト / `None` | 既定値をデータから決めたあとで手法が使った値。手法ごとのクラスに入る（[手法が使った値](#details-of-the-methods)）。そうした値のない手法では `None` |
| `identity_weight` | float / `None` | 恒等関数と平均したときの、恒等関数の重み $w_I$。このとき `equated`、`slope`、`intercept`、`transform` は平均した関数のもの |
| `design` | str | `"equivalent_groups"`、`"single_group"`、`"nonequivalent_groups"` のいずれか |
| `x`、`y` | `ScoreDistribution` | 等化した X 版と Y 版の分布。単一群では周辺分布。非等価群では、X 版を受けた母集団での X 版と、Y 版を受けた母集団での Y 版。頻度推定法では合成母集団での X と Y の分布（総度数は $N_1 + N_2$） |
| `scores` | 配列 | X 版のとりうる得点 |
| `equated` | 配列 | X 版のとりうる得点に対応する Y 版の値 $e_Y(x_j)$ |
| `slope`、`intercept` | float / `None` | 線形の手法（identity、mean、名目重み平均等化を含む）での $e_Y(x) = \mathrm{intercept} + \mathrm{slope}\,x$ の係数。等パーセンタイルの手法と円弧等化では `None` |
| `ddof` | int | 線形の手法の分散・共分散に使った自由度の補正 |
| `see` | 配列 / `None` | `standard_error` を指定したときの、X 版のとりうる得点ごとの等化の標準誤差 |
| `standard_error_method` | str / `None` | `see` の求め方: `"analytic"`、`"analytic_normal"`、`"bootstrap"`。標準誤差を計算していないときは `None` |
| `n_replications` | int / `None` | ブートストラップ: `see` のもとになった標本の数（等化できなかった標本は除く） |
| `bootstrap_mean` | 配列 / `None` | ブートストラップ: 標本にわたる等化後得点の平均。`equated` との差が等化関数の偏りの推定値になる |
| `bootstrap_bias` | 配列 / `None` | ブートストラップ: `bootstrap_mean` から [`Bootstrap`](#bootstrap) の規準（既定では `equated`）を引いたもの |
| `bootstrap_rmse` | 配列 / `None` | ブートストラップ: 規準に対する平均二乗誤差の平方根 $\sqrt{\frac{1}{B}\sum_b [\hat e_b(x) - \mathrm{criterion}(x)]^2}$。$\sqrt{\mathrm{bias}^2 + \frac{B - 1}{B}\,\mathrm{see}^2}$ に等しい |

| メンバー | 戻り値 | 説明 |
|---|---|---|
| `table`（プロパティ） | `pandas.DataFrame` | 換算表: `score`（X 版）と `equated`（Y 版での対応値）。標準誤差を求めたときは `see` も |
| `moments`（プロパティ） | `pandas.DataFrame` | 行 `x`・`y`・`equated`、列 `mean`・`sd`・`skewness`・`kurtosis`（母集団形）。`equated` の行は $e_Y(X)$ のモーメントで、$e_Y(X)$ は $x_j$ の相対度数で値 $e_Y(x_j)$ をとる |
| `transform(values)` | 配列 | X 版の任意の得点（とりうる得点の間の値でもよい）に対応する Y 版の値。形は `values` と同じ。得点範囲の外の得点も受けつける。`slope` を持つ手法は直線をそのまま延ばす。等パーセンタイルの手法は、パーセンタイル順位 0 または 100 に対応する値、つまりその順位での Y 版の上側・下側パーセンタイルの平均を返す（Y 版の最低または最高のとりうる得点に観測があれば Y 版の得点範囲の端、なければ観測のない範囲の中央。R `equate` は得点範囲の端を返す） |

**0.2.0 から非推奨、0.3.0 で削除**: 結果の属性 `synthetic_weight`、`anchor`、`gamma`、`synthetic_moments`、
`anchor_distributions`。いまは `details` の属性である。結果から読むこともまだできるが、
`DeprecationWarning` が出る。結果の属性 `standard_error` も同じ扱いである。この属性には値ではなく計算方法の
名前が入っていた。いまは `standard_error_method` である（値は `see` にある）。

### `LevineObserved`

```text
LevineObserved(*, anchor)
```

Levine の観測得点法による線形等化（式は [`equate`](#equate)）。`equate` の `method` か、
[`CircleArc`](#circlearc) の `midpoint` に渡す。

| 引数 | 型 | 説明 |
|---|---|---|
| `anchor` | `"internal"` / `"external"` | アンカー項目が合計得点に含まれるなら `"internal"`、アンカーを別に採点するなら `"external"`。2 つで $\gamma$ が違うので、既定値はない |

**例外**: `SpecificationError`。`anchor` が 2 つの選択肢のどちらでもない場合。

### `LevineTrue`

```text
LevineTrue(*, anchor)
```

Levine の真値法による線形等化（式は [`equate`](#equate)）。`equate` の `method` に渡す。`anchor` は
[`LevineObserved`](#levineobserved) と同じ。

### `NominalWeights`

```text
NominalWeights(*, n_items_x=None, n_items_y=None, n_items_anchor=None)
```

名目重み平均等化（Babcock, Albano & Raymond, 2012。式は [`equate`](#equate)）。`equate` の `method` か、
[`CircleArc`](#circlearc) の `midpoint` に渡す。`method="nominal_weights"` は `NominalWeights()` の短縮形。

| 引数 | 型 | 説明 |
|---|---|---|
| `n_items_x`, `n_items_y`, `n_items_anchor` | float、省略可 | X 版、Y 版、アンカーの項目数 $K_X$、$K_Y$、$K_V$。3 つとも指定するか、どれも指定しない。既定は、それぞれの尺度の得点の刻みの数（とりうる得点の最大 − 最小）/ 増分で、正答数得点では項目数になる |

Babcock, Albano & Raymond (2012) は内部アンカーについてこの方法を書いており、$K_X$ と $K_Y$ はアンカー項目も
含めた版の全項目を数える。外部アンカーは扱っていない。

**例外**: `SpecificationError`。3 つのうち一部だけを指定した、または正の有限な数でないものがある場合。

### `CircleArc`

```text
CircleArc(*, arc="simplified", midpoint=None, low_point=None, high_point=None)
```

円弧等化（Livingston & Kim, 2009。式は [`equate`](#equate)）。`equate` の `method` に渡す。
`method="circle_arc"` は `CircleArc()` の短縮形。

| 引数 | 型 | 説明 |
|---|---|---|
| `arc` | `"simplified"` / `"symmetric"`、既定 `"simplified"` | 簡易版の円弧（両端を通る直線に円弧を足したもの。Livingston & Kim, 2009 が提案する形）か、対称版の円弧（3 点を通る円。Kim & Livingston, 2010） |
| `midpoint` | str / `NominalWeights` / `LevineObserved`、省略可 | アンカーテストがあるとき（そのときは必須で、それ以外では指定できない）: X 版の平均を等化する手法。`"nominal_weights"`、`"tucker"`、`"braun_holland"`、`"chained_mean"`、`"chained_linear"`、項目数を指定した [`NominalWeights`](#nominalweights)、または [`LevineObserved`](#levineobserved)。Livingston & Kim (2009) は `"chained_linear"` を提案している |
| `low_point`, `high_point` | `(float, float)`、省略可 | 両端の点（X 版の得点、Y 版の得点）。既定は、2 つの版のとりうる得点の最小どうしと最大どうし。Livingston & Kim (2009) は下端を**意味のある**最低点とし、多肢選択のテストでは当て推量で期待される得点を勧めている。たとえば各版が 4 肢選択 40 項目なら `low_point=(10, 10)` |

下端の点が尺度の下端でないとき、それより下の得点は、とりうる得点の最小と下端の点を結ぶ直線で等化する
（Livingston & Kim, 2009）。上端の点が尺度の上端でないとき、それより上の得点は、上端の点ととりうる得点の
最大を結ぶ直線で等化する。

**例外**: `SpecificationError`。`arc` や `midpoint` が選択肢にない、端点が有限な数の組でない、X 版の尺度で
下端の点が上端の点より下にない場合。

### `Bootstrap`

```text
Bootstrap(*, rng, n_replications=1000, criterion=None)
```

等化のブートストラップ標準誤差（Kolen & Brennan, 2014）。[`equate`](#equate) の `standard_error` に渡す。
反復ごとに、各標本から $N$ 人を復元抽出し、手順全体をやり直す。

| 引数 | 型 | 説明 |
|---|---|---|
| `rng` | `numpy.random.Generator` / int | 乱数生成器、または非負の整数のシード。結果を再現できるように、必須である |
| `n_replications` | int、既定 `1000` | ブートストラップ標本の数（2 以上） |
| `criterion` | 配列、省略可 | 結果の `bootstrap_bias` と `bootstrap_rmse` の規準にする等化関数。X 版のとりうる得点ごとに 1 つの値。既定では、標本全体から推定した関数 |

[`standard_error_of_difference`](#standard_error_of_difference) の `standard_error` にも渡せる。そこでは
`criterion` は使われない。

**例外**: `SpecificationError`。`rng` が生成器でも非負の整数でもない、`n_replications` が 2 以上の整数でない、
`criterion` が有限の数の 1 次元配列でない場合。`criterion` の長さがとりうる得点の数と違うときは `equate` が出す。

**照合**: 偏りと RMSE は `equate::bootstrap(crit = )` と照合している。R 自身の反復から計算すると丸め誤差の
範囲で一致し、flexpyequate の標本では統計的に一致する。

<a id="details-of-the-methods"></a>

### 手法が使った値

`EquatingResult.details` は、次のクラスのどれかのオブジェクトである。`synthetic_moments` は、合成母集団での
X と Y の平均と標準偏差の `pandas.DataFrame`（行 `x`・`y`、列 `mean`・`sd`）で、2 つのオブジェクトを比べる
ときには使われない。

#### `TuckerDetails`

| 属性 | 型 | 説明 |
|---|---|---|
| `synthetic_weight` | float | 合成母集団での、X 版を受けた母集団の重み $w_1$ |
| `gamma` | `(float, float)` | 回帰係数 $(\gamma_1, \gamma_2)$ |
| `synthetic_moments` | `pandas.DataFrame` / `None` | 上のとおり。円弧の中間点を求めるだけのときは `None` |

#### `LevineObservedDetails`

| 属性 | 型 | 説明 |
|---|---|---|
| `anchor` | str | `"internal"` または `"external"` |
| `synthetic_weight` | float | X 版を受けた母集団の重み $w_1$ |
| `gamma` | `(float, float)` | Levine の方法の $(\gamma_1, \gamma_2)$ |
| `synthetic_moments` | `pandas.DataFrame` / `None` | 上のとおり。円弧の中間点では `None` |

#### `LevineTrueDetails`

| 属性 | 型 | 説明 |
|---|---|---|
| `anchor` | str | `"internal"` または `"external"` |
| `gamma` | `(float, float)` | Levine の方法の $(\gamma_1, \gamma_2)$ |

#### `BraunHollandDetails`

| 属性 | 型 | 説明 |
|---|---|---|
| `synthetic_weight` | float | X 版を受けた母集団の重み $w_1$ |
| `synthetic_moments` | `pandas.DataFrame` / `None` | 上のとおり。円弧の中間点では `None` |

#### `FrequencyEstimationDetails`

| 属性 | 型 | 説明 |
|---|---|---|
| `synthetic_weight` | float | X 版を受けた母集団の重み $w_1$ |
| `synthetic_moments` | `pandas.DataFrame` | 上のとおり |

#### `ChainedEquipercentileDetails`

| 属性 | 型 | 説明 |
|---|---|---|
| `anchor_distributions` | `ScoreDistribution` の組 | X を受けた母集団と Y を受けた母集団でのアンカーの分布 |

#### `NominalWeightsDetails`

| 属性 | 型 | 説明 |
|---|---|---|
| `n_items_x`, `n_items_y`, `n_items_anchor` | float | X 版、Y 版、アンカーの項目数。指定した値か、3 つの尺度の得点の刻みの数 |
| `synthetic_weight` | float | X 版を受けた母集団の重み $w_1$ |
| `gamma` | `(float, float)` | $(\gamma_1, \gamma_2) = (K_X / K_V, K_Y / K_V)$ |
| `synthetic_moments` | `pandas.DataFrame` / `None` | 合成母集団での X と Y の平均（この手法は標準偏差を推定しないので `sd` は NaN）。円弧の中間点では `None` |

#### `CircleArcDetails`

| 属性 | 型 | 説明 |
|---|---|---|
| `arc` | str | `"simplified"` または `"symmetric"` |
| `midpoint_method` | str / `None` | アンカーテストがあるとき: 中間点を求めた手法。それ以外では `None`（中間点は平均の組） |
| `low_point`, `midpoint`, `high_point` | `(float, float)` | 円弧が通る 3 点 $(x, y)$ |
| `center` | `(float, float)` / `None` | 式の円の中心（簡易版では、両端を通る直線に足す円の中心）。中間点がその直線の上にあるときは `None` |
| `radius` | float / `None` | その円の半径。中間点が直線の上にあるときは `None` |
| `midpoint_details` | 手法が使った値のオブジェクト / `None` | 中間点を求めた手法が使った値（`NominalWeightsDetails`、`TuckerDetails`、`LevineObservedDetails`、`BraunHollandDetails`。`synthetic_moments` は `None`）。アンカーテストがないときと、連鎖による中間点では `None` |

---

## 等化関数の評価

### `standard_error_of_difference`

```text
standard_error_of_difference(x, y=None, *, methods, standard_error="analytic", design=None,
                             ddof=0, synthetic_weight=None) -> pandas.DataFrame
```

同じデータに [`equate`](#equate) の 2 つの手法を当てはめたときの、差の標準誤差（SEED。von Davier,
Holland & Thayer, 2004 がカーネル等化について定義した）。

$$
\mathrm{SEED}(x) = \sqrt{\operatorname{Var}\bigl[\hat e_1(x) - \hat e_2(x)\bigr]}
= \sqrt{\operatorname{Var}[\hat e_1(x)] + \operatorname{Var}[\hat e_2(x)]
- 2 \operatorname{Cov}[\hat e_1(x), \hat e_2(x)]} .
$$

2 つの推定値は同じ標本から求めるので、SEED は 2 つの等化の標準誤差からは求められない。

| 引数 | 型 | 説明 |
|---|---|---|
| `x`、`y` | 分布 | データ。[`equate`](#equate) と同じ |
| `methods` | 2 つの手法のタプル | それぞれ文字列または手法のオブジェクト（[`equate`](#equate) の `method` と同じ）。差は 1 つめ − 2 つめ |
| `standard_error` | `"analytic"` / `"analytic_normal"` / [`Bootstrap`](#bootstrap)、既定 `"analytic"` | SEED の求め方（下記） |
| `design` | str、省略可 | データ収集デザイン。[`equate`](#equate) と同じ |
| `ddof` | int、既定 `0` | 分散と共分散の自由度の補正。両方の手法に使う |
| `synthetic_weight` | float、省略可 | 合成母集団での、X 版を受けた母集団の重み。両方の手法に使う（これを使うアンカーテストの手法） |

**戻り値**: `pandas.DataFrame`。列は `score`（X 版のとりうる得点）、`difference`
（$\hat e_1(x) - \hat e_2(x)$）、`seed`。

- `"analytic"`、`"analytic_normal"`: 差についてのデルタ法。両方の手法が、標本の平均・分散・共分散
  $\theta$ の関数でなければならない: 恒等、平均、線形、Tucker、Levine、連鎖線形、名目重み、円弧
  （中間点が Braun–Holland のものを除く）。$g_k(x) = \partial e_k(x)/\partial\theta$、
  $\Omega = \operatorname{Cov}(\hat\theta)$（`equate` の標準誤差と同じ）として、

$$
\mathrm{SEED}(x)^2 = [g_1(x) - g_2(x)]^\top\, \Omega\, [g_1(x) - g_2(x)] .
$$

- `"analytic"` で、等価群の等パーセンタイル等化を恒等・平均・線形・円弧のどれかと比べる場合
  （Moses & Zhang, 2011）: 両方の関数を 2 つの版の得点の確率で微分する。確率の共分散は、独立な
  2 つの多項標本のものである。この導関数では、$x_{j^*}$ の等パーセンタイル等化値の分散の X 版の項は
  $[F(x_{j^*-1}) + r_{j^*}/4 - p^2]/N_X$ になる（$p$ は $x_{j^*}$ のパーセンタイル順位を割合で
  表したもの、$r_{j^*}$ はその相対度数）。`equate` が等化の標準誤差に使う Lord (1982) の式では
  $p(1 - p)/N_X$ である。このため、等パーセンタイル等化と恒等関数の SEED は、その標準誤差より少し
  小さい。
- [`Bootstrap`](#bootstrap): ブートストラップ標本ごとに両方の手法で等化し、差の標準偏差（分母
  $B - 1$）を SEED とする。どの手法の組でも使える。

**例外**: `SpecificationError`。`methods` が 2 つ組でない、手法が未知またはそのデザインで使えない、
その組に解析的な SEED がない（ブートストラップを使う）場合。

**照合**: ブートストラップの SEED は、`equate::bootstrap` の差の標準偏差と照合している。これらの手法の
解析的な SEED は R にない。flexpyequate の値は、厳密に成り立つ関係（恒等関数との SEED は等化の標準誤差に
等しい）、閉じた式、全セルの確率についての独立した数値的なデルタ法、シミュレーション、ブートストラップと
照合している。

2 つのカーネル等化関数の差は
[`KernelEquatingResult.standard_error_of_difference`](#kernelequatingresult) を参照。

### `population_invariance`

```text
population_invariance(total, subgroups, *, weights=None, ddof=0) -> PopulationInvariance
```

等化関数が部分母集団にどれだけ依存するか（Dorans & Holland, 2000）。母集団 $P$ を部分母集団 $P_j$
（重み $w_j$）に分ける。$e_P$ は $P$ で求めた関数、$e_{P_j}$ は $P_j$ で求めた関数、$\sigma_{YP}$ は
$P$ での Y 版の標準偏差である。

$$
\mathrm{RMSD}(x) = \frac{\sqrt{\sum_j w_j\,[e_{P_j}(x) - e_P(x)]^2}}{\sigma_{YP}}, \qquad
\mathrm{REMSD} = \frac{\sqrt{\sum_j w_j\, E_P\{[e_{P_j}(X) - e_P(X)]^2\}}}{\sigma_{YP}},
$$

$E_P$ は $P$ での X 版の分布についての平均である。関数がどの部分母集団でも同じなら、どちらも 0 に
なる。（Dorans & Holland は Y を X に対応づけ、X の標準偏差で割っている。）

| 引数 | 型 | 説明 |
|---|---|---|
| `total` | [`EquatingResult`](#equatingresult) / [`KernelEquatingResult`](#kernelequatingresult) | 母集団全体で求めた関数（等価群または単一群）。その `x` が $E_P$ の分布で、`y` から $\sigma_{YP}$ を求める |
| `subgroups` | 結果の列 | 部分母集団で求めた関数。X 版のとりうる得点は `total` と同じ |
| `weights` | 配列、省略可 | 重み $w_j$。非負で合計 1。既定では、部分集団の X 版の受験者数に比例する |
| `ddof` | int、既定 `0` | $\sigma_{YP}$ の自由度の補正。0 または 1 |

**戻り値**: [`PopulationInvariance`](#populationinvariance)。

**例外**: `SpecificationError`。結果が等価群・単一群のものでない、とりうる得点が違う、部分集団が
ない、重みが上の条件を満たさない場合。

**照合**: `equate` の等化結果（平均・線形・等パーセンタイル。部分集団 2 つと 3 つ）の上で式を R に
書き下したものと、傾きが同じ線形関数についての Dorans & Holland の閉じた式。

### `PopulationInvariance`

[`population_invariance`](#population_invariance) が返す。

| 属性 | 型 | 説明 |
|---|---|---|
| `scores` | 配列 | X 版のとりうる得点 |
| `rmsd` | 配列 | とりうる得点ごとの $\mathrm{RMSD}(x)$。母集団全体での Y 版の標準偏差を単位とする |
| `remsd` | float | $\mathrm{REMSD}$。単位は同じ |
| `weights` | 配列 | 部分母集団の重み $w_j$ |
| `differences` | 配列、形 `(n_subgroups, n_scores)` | $e_{P_j}(x) - e_P(x)$。Y 版の得点の単位 |
| `sd_y` | float | $\sigma_{YP}$ |
| `table`（プロパティ） | `pandas.DataFrame` | 列 `score` と `rmsd` |

### `average_equatings`

```text
average_equatings(functions, *, weights=None) -> CompositeEquatingResult
```

X 版から Y 版への等化関数の重みつき平均（Albano, 2016）。

$$
\mathrm{avg}_Y(x) = \sum_h w_h\, e_h(x), \qquad w_h \ge 0, \quad \sum_h w_h = 1
$$

線形関数の平均は線形である。一般には平均は対称でない。X から Y への平均の逆関数は、Y から X への
関数の平均にならない。

| 引数 | 型 | 説明 |
|---|---|---|
| `functions` | [`EquatingResult`](#equatingresult)・[`KernelEquatingResult`](#kernelequatingresult)・[`CompositeEquatingResult`](#compositeequatingresult) の列 | X 版と Y 版のとりうる得点がそれぞれ同じ関数 |
| `weights` | 配列、省略可 | 関数ごとの非負の重み。合計 1。既定は等しい重み |

**戻り値**: [`CompositeEquatingResult`](#compositeequatingresult)（`kind="average"`）。

**例外**: `SpecificationError`。`functions` が空、等化の結果でないものを含む、とりうる得点が違う、
重みが上の条件を満たさない場合。

**照合**: `equate::composite`。恒等関数との平均は `equate(..., identity_weight=...)` に等しい。

### `compose_equatings`

```text
compose_equatings(links) -> CompositeEquatingResult
```

中間の版を通る等化関数の連鎖。$e_1$ は X から $Y_1$ へ、$e_2$ は $Y_1$ から $Y_2$ へ、と続く。

$$
\mathrm{chain}(x) = e_L\bigl(\cdots e_2(e_1(x)) \cdots\bigr) .
$$

それぞれのリンクは、前のリンクの等化後得点で評価する（`transform`）。線形関数の連鎖は線形である。
2 つのリンクでは傾きが $b_2 b_1$、切片が $c_2 + b_2 c_1$ になる。

| 引数 | 型 | 説明 |
|---|---|---|
| `links` | [`EquatingResult`](#equatingresult)・[`KernelEquatingResult`](#kernelequatingresult)・[`CompositeEquatingResult`](#compositeequatingresult) の列 | 2 つ以上の関数。適用する順に並べる。各リンクの Y 版のとりうる得点は、次のリンクの X 版のとりうる得点でなければならない |

**戻り値**: [`CompositeEquatingResult`](#compositeequatingresult)（`kind="chain"`）。

**例外**: `SpecificationError`。リンクが 2 つ未満、等化の結果でないものを含む、隣り合うリンクの
得点尺度が合わない場合。

**照合**: R `equate`。ある等化の等化後得点を次の等化で変換する（`equate(scores, y = equating)`）。
線形、等パーセンタイル、その混合の、リンク 2 つと 3 つの連鎖。

### `CompositeEquatingResult`

等化関数の重みつき平均または連鎖。[`average_equatings`](#average_equatings) と
[`compose_equatings`](#compose_equatings) が返す。

| 属性 | 型 | 説明 |
|---|---|---|
| `kind` | str | `"average"` または `"chain"` |
| `components` | タプル | 組み合わせた関数。与えた順 |
| `weights` | float のタプル / `None` | 平均の重み。連鎖では `None` |
| `scores` | 配列 | X 版のとりうる得点（連鎖では最初のリンクのもの） |
| `equated` | 配列 | `scores` に対応する Y 版の尺度での値（連鎖では最後のリンクのもの） |
| `slope`、`intercept` | float / `None` | すべての成分が線形のときの $e(x) = \mathrm{intercept} + \mathrm{slope}\,x$ の係数。それ以外は `None` |
| `target_scores` | 配列 | 関数の行き先の版のとりうる得点 |

| メンバー | 戻り値 | 説明 |
|---|---|---|
| `table`（プロパティ） | `pandas.DataFrame` | 列 `score` と `equated` |
| `transform(values)` | 配列 | 任意の X 版の得点に対応する値。形は `values` と同じ |

平均と連鎖の標準誤差は提供しない。

---

## 事前平滑化

### `presmooth`

```text
presmooth(distribution, *, degree=None, cross_terms=((1, 1),), indicators=(),
          additional_terms=None, max_iterations=100, tolerance=1e-12) -> LoglinearResult
```

多項式対数線形モデル（Holland & Thayer, 2000）で得点分布を事前平滑化する。最尤法（ニュートン法）で
当てはめる。度数 $n_j$ の 1 つの得点では

$$
\log m_j = \beta_0 + \sum_{i=1}^{C} \beta_i\, x_j^{\,i},
$$

2 つの得点の同時分布では

$$
\log m_{jk} = \beta_0 + \sum_{i=1}^{C_X} \beta_{Xi}\, x_j^{\,i}
              + \sum_{i=1}^{C_Y} \beta_{Yi}\, y_k^{\,i}
              + \sum_{(a, b)} \beta_{ab}\, x_j^{\,a} y_k^{\,b} .
$$

当てはめた分布は、観測された分布と総度数および 1 次から $C$ 次までのモーメントが等しい。2 変量のモデルは、
入れた交差項に対応する交差モーメント $E[X^a Y^b]$ も保つ。

| 引数 | 型 | 説明 |
|---|---|---|
| `distribution` | `ScoreDistribution` / `BivariateScoreDistribution` | 観測された分布 |
| `degree` | int / `(int, int)`、省略可 | 1 つの得点では多項式の次数 $C$（既定 6）、同時分布では $(C_X, C_Y)$（既定 `(6, 6)`）。R `equate` の `degrees`、`glm` の式の多項式の次数にあたる |
| `cross_terms` | `(int, int)` の列、既定 `((1, 1),)` | 同時分布のみ: 交差項 $x^a y^b$ のべき $(a, b)$。空の列にすると 2 つの得点が独立なモデルになる |
| `indicators` | 得点、または得点の列の列、既定 `()` | 1 つの得点のみ: 多項式では追えない得点の集合 $S$（0 点や 5 の倍数など）への指示変数の項 $\beta_S\, 1\{x_j \in S\}$。要素 1 つが項 1 つで、得点 1 つか、項を共有する複数の得点を書く。例: `[0, (5, 10, 15)]`。$S$ での当てはめた度数の合計は観測度数の合計に等しくなり、得点 1 つの項では当てはめた度数が観測度数に等しくなる |
| `additional_terms` | str から配列への対応、省略可 | 同時分布のみ: モデルに足す項 $\gamma_t\, u_{t,jk}$（Wiberg & Bränberg, 2015）。キーは項の名前、値は各セルでの項の値を並べた形 `(n_x_scores, n_y_scores)` の配列で、そのまま使う。2 番目の変数が得点でないとき（共変量の組み合わせの番号など）のためのもの: 共変量の水準の指示変数、順序のある共変量のべき、得点のべきとの積。当てはめた分布は、観測された合計 $\sum_{jk} u_{t,jk}\, n_{jk}$ を保つ。これを与えると `degree` の 2 番目を 0 にできる（2 番目の変数のべきを入れない） |
| `max_iterations` | int、既定 `100` | ニュートン法の最大反復回数 |
| `tolerance` | float、既定 `1e-12` | スコア方程式の収束判定の許容誤差（直交化した項の、観測モーメントと当てはめたモーメントの差。割合で測る） |

**戻り値**: [`LoglinearResult`](#loglinearresult)

**例外**: `SpecificationError`。次数が正の整数でない、とりうる得点の数に対して高すぎる（1 つの得点では
`n_scores - 2` 個の項まで）、交差項が正しくない、モデルのパラメータ数がセルの数に達する、指示変数の項が
正しくない場合: とりうる得点でない得点、2 つの項に入っている得点、受検者が 1 人もいない集合（項を推定
できない）、1 次従属な項、同時分布への指示変数の項。追加の項が正しくない場合: 名前から表と同じ形の配列への
対応でない、有限でない値、多項式の項と同じ名前、受検者が観測されたセルですべて 0 の項、1 つの得点への
追加の項。

**警告**: `ConvergenceWarning`。ニュートン法が `max_iterations` 回で収束しないとき。

**照合先**: R `stats::glm(family = poisson)`、`equate::presmoothing(smoothmethod = "loglinear")`。
指示変数の列（`scorefun`）をつけた場合も照合している。追加の項は、因子の項と交互作用を含む `glm` と
照合している。

### `LoglinearResult`

当てはめた多項式対数線形モデル。[`presmooth`](#presmooth) が返す。

| 属性 | 型 | 説明 |
|---|---|---|
| `distribution` | `ScoreDistribution` / `BivariateScoreDistribution` | 事前平滑化した分布。同じとりうる得点の上の、当てはめた度数。総度数は観測された総度数に等しい |
| `observed` | `ScoreDistribution` / `BivariateScoreDistribution` | 平滑化した元の分布 |
| `terms` | str のタプル | 項の名前。例: `("x^1", "x^2")`、`("x^1", "y^1", "x^1*y^1")`。指示変数の項があるときは `("x^1", "x^2", "x=0", "x in {5, 10}")` など |
| `design_matrix` | 形 `(n_cells, n_terms)` の配列 | 各セルでの多項式の項の値（切片の列はない）。べきをとる前に得点を $[-1, 1]$ に変換している。これはモデルも当てはめの結果も変えない。同時分布ではセルは行優先の順（X が遅く変わる） |
| `log_likelihood` | float | 当てはめた度数でのポアソン対数尤度 $\sum_j [n_j \log m_j - m_j - \log n_j!]$ |
| `n_iterations` | int | ニュートン法の反復回数 |
| `converged` | bool | スコア方程式が指定した許容誤差まで解けたか |
| `n_parameters` | int | 自由パラメータの数（多項式の項と切片） |
| `degrees_of_freedom` | int | 残差の自由度（セルの数からパラメータ数を引いたもの） |

| プロパティ | 戻り値 | 説明 |
|---|---|---|
| `fit_statistics` | `pandas.Series` | `likelihood_ratio`, `pearson`, `freeman_tukey`, `degrees_of_freedom`, `n_parameters`, `log_likelihood`, `aic`, `bic`, `caic` |
| `freeman_tukey_residuals` | 度数と同じ形の配列 | Freeman–Tukey 残差 $\mathrm{FT}_j = \sqrt{n_j} + \sqrt{n_j + 1} - \sqrt{4 m_j + 1}$。モデルが正しければ、およそ標準正規分布に従う。2 乗の和が `freeman_tukey` |
| `c_matrix` | 形 `(n_cells, n_terms)` の配列 | 当てはめた確率の C 行列（Holland & Thayer, 1987）。$\operatorname{Cov}(\hat r) \approx C C^\top / N$。カーネル等化が標準誤差に使う。$C C^\top$ が同じ行列ならどれでも同じ役割を果たし、列そのものは一意でない |

観測度数を $n_j$、当てはめた度数を $m_j$、ポアソン対数尤度を $\ell$、パラメータ数を $p$（項と切片）、
受検者数を $N$ とすると、適合度の統計量は次のとおり。

$$
\begin{aligned}
G^2 &= 2 \sum_j n_j \log(n_j / m_j) \\
\chi^2_{\mathrm{Pearson}} &= \sum_j (n_j - m_j)^2 / m_j \\
\chi^2_{\mathrm{FT}} &= \sum_j \bigl(\sqrt{n_j} + \sqrt{n_j + 1} - \sqrt{4 m_j + 1}\bigr)^2 \\
\mathrm{AIC} &= -2 \ell + 2 p \\
\mathrm{BIC} &= -2 \ell + p \log N \\
\mathrm{CAIC} &= -2 \ell + p\,(1 + \log N) .
\end{aligned}
$$

`aic` は、同じポアソンモデルに対する R `glm` の AIC に等しい。BIC と CAIC の標本サイズは受検者数である
（Schwarz, 1978; Bozdogan, 1987; Liu & Kolen, 2019）。R のポアソン `glm` の `BIC()` はセルの数を使う。
Liu & Kolen (2019) は罰則を $-2\ell$ ではなく $G^2$ に足す。その形は `likelihood_ratio` に罰則を足したもので、
ここの値とは、同じ観測分布のモデルすべてに共通の定数だけ違う。

### `compare_presmoothing`

```text
compare_presmoothing(models) -> pandas.DataFrame
```

同じ観測分布に当てはめた対数線形モデルを比べる。

| 引数 | 型 | 説明 |
|---|---|---|
| `models` | `LoglinearResult` の列 | [`presmooth`](#presmooth) で同じ観測分布に当てはめたモデル。例: `[presmooth(x, degree=d) for d in range(1, 9)]` |

**戻り値**: `pandas.DataFrame`。渡した順にモデルごとに 1 行（インデックス `model`、0 から）。列は
`n_parameters`、`degrees_of_freedom`、`likelihood_ratio`、`pearson`、`freeman_tukey`、`aic`、`bic`、`caic`、
`difference`、`difference_df`、`p_value`。最後の 3 つは、1 つ前のモデルに対する尤度比検定である。

$$
\Delta G^2_k = G^2_{k-1} - G^2_k, \qquad \Delta\mathrm{df}_k = p_k - p_{k-1}, \qquad
P_k = \Pr\bigl(\chi^2_{\Delta\mathrm{df}_k} > \Delta G^2_k\bigr) .
$$

1 つ前のモデルがそのモデルに含まれ（前のモデルの項が、そのモデルの項の張る空間に入る）、パラメータ数が
少ないときだけ値が入る。それ以外と、最初のモデルでは NaN。

**例外**: `SpecificationError`。`models` が空、またはモデルが同じ観測分布に当てはめたものでない場合。

**照合先**: R `stats::glm`（逸脱度、`logLik`、`AIC`、`pchisq`）、`equate::presmoothing(compare = TRUE)`。
BIC と CAIC は、R で `logLik` とパラメータ数から受検者数を使って組み立てた値と比べている。

### `select_presmoothing`

```text
select_presmoothing(models, *, criterion="aic", significance_level=0.05) -> PresmoothingSelection
```

同じ観測分布に当てはめた対数線形モデルから 1 つを選ぶ。

| 引数 | 型 | 説明 |
|---|---|---|
| `models` | `LoglinearResult` の列 | [`compare_presmoothing`](#compare_presmoothing) と同じ。`"likelihood_ratio"` では、各モデルが次のモデルに含まれ、パラメータ数が少なくなければならない |
| `criterion` | `"aic"` / `"bic"` / `"caic"` / `"likelihood_ratio"`、既定 `"aic"` | `"aic"`、`"bic"`、`"caic"`: 値が最小のモデル（同じ値なら最初のもの）。`"likelihood_ratio"`: 1 つ前のモデルより有意によい最後のモデル $\max\{k : P_k < \alpha\}$。なければ最初のモデル。これは、それより後のどの段階も有意でない最小のモデルである |
| `significance_level` | float、既定 `0.05` | `"likelihood_ratio"` のみ: 検定 1 つずつの水準 $\alpha$。R `equate` の既定は、モデルが $M$ 個のとき $1 - 0.95^{1/(M-1)}$ |

**戻り値**: [`PresmoothingSelection`](#presmoothingselection)

**例外**: `SpecificationError`。規準が未知、水準が (0, 1) にない、モデルが同じ観測分布に当てはめたものでない、
`"likelihood_ratio"` でモデルが渡した順に入れ子になっていない場合。

**照合先**: R `equate::presmoothing(choose = TRUE)` の `choosemethod = "aic"` と `"chi"`。BIC と CAIC は、
R で受検者数を使って組み立てた値による選択（`equate` 自身の BIC はセルの数を使うので、別のモデルを選ぶ
ことがある）。

### `PresmoothingSelection`

[`select_presmoothing`](#select_presmoothing) が選んだモデル。

| 属性 | 型 | 説明 |
|---|---|---|
| `index` | int | 渡した列の中での、選ばれたモデルの位置（0 から） |
| `model` | `LoglinearResult` | 選ばれたモデル `models[index]` |
| `criterion` | str | 使った規準 |
| `significance_level` | float / `None` | 尤度比検定 1 つずつの水準。ほかの規準では `None` |
| `comparison` | `pandas.DataFrame` | そのモデルたちの [`compare_presmoothing`](#compare_presmoothing) の表 |

---

### `presmooth_beta_binomial`

```python
presmooth_beta_binomial(distribution, *, lord_k=0.0, reliability=None)
```

正答数得点の分布を 4 母数ベータ二項モデルで事前平滑化する（Lord, 1965; Hanson, 1991）。$K$ 個の 2 値項目の
得点について

$$
\Pr(X = i) = \int_l^u \Pr(X = i \mid \tau, k)\,
\frac{(\tau - l)^{\alpha - 1} (u - \tau)^{\beta - 1}}{(u - l)^{\alpha + \beta - 1} B(\alpha, \beta)}\, d\tau,
$$

$$
\Pr(X = i \mid \tau, k) = p(i \mid K, \tau) - k \tau (1 - \tau)
\bigl[p(i \mid K - 2, \tau) - 2 p(i - 1 \mid K - 2, \tau) + p(i - 2 \mid K - 2, \tau)\bigr],
$$

とする。$\tau$ は正答率の真の得点、$p(\cdot \mid n, \tau)$ は二項分布の確率関数。$k = 0$ のとき条件つき
分布は二項分布になる。

母数はモーメント法で推定する（Hanson, 1991）。$\tau$ の原点まわりのモーメントは、観測得点の階乗モーメント
$\mu_{[i]x} = E[X (X - 1) \cdots (X - i + 1)]$ から求まる。

$$
\mu'_{1\tau} = \frac{\mu_{[1]x}}{K}, \qquad
\mu'_{i\tau} = \frac{\mu_{[i]x} / (K - 2)^{[i - 2]} + k\, i (i - 1)\, \mu'_{(i - 1)\tau}}
{K (K - 1) + k\, i (i - 1)}, \qquad j^{[l]} = j (j - 1) \cdots (j - l + 1) .
$$

その分散 $\mu_{2\tau}$、歪度 $\gamma_3$、尖度 $\gamma_4$ から

$$
r = \frac{6 (\gamma_4 - \gamma_3^2 - 1)}{6 + 3 \gamma_3^2 - 2 \gamma_4}, \qquad
\{\alpha, \beta\} = \frac{r}{2} \Bigl(1 \pm
\sqrt{1 - \frac{24 (r + 1)}{(r + 2)(r + 3) \gamma_4 - 3 (r - 6)(r + 1)}}\Bigr),
$$

$$
l = \mu'_{1\tau} - \alpha \sqrt{\frac{\mu_{2\tau} (\alpha + \beta + 1)}{\alpha \beta}}, \qquad
u = \mu'_{1\tau} + \beta \sqrt{\frac{\mu_{2\tau} (\alpha + \beta + 1)}{\alpha \beta}},
$$

となる。$\gamma_3 > 0$ なら大きいほうの根が $\beta$。このとき、当てはめた分布の平均、分散、歪度、尖度は
観測分布のものに等しい。

この解が存在しないか有効でないとき（$l < 0$、$u > 1$）は、3 つのモーメントを合わせる。下限 $l$ に対して、
上限と形状母数が最初の 3 つのモーメントから決まり、当てはめた真の得点分布の尖度が $\gamma_4$ にできるだけ
近くなるように $l$ を選ぶ。探索するのは、$l = 0$ の解、$u = 1$ の解、等間隔の 1001 個の $l$ で、最良の点の
まわりをさらに細かく調べる。

| 引数 | 型 | 説明 |
|---|---|---|
| `distribution` | `ScoreDistribution` | 正答数得点の分布。とりうる得点は $0, 1, \dots, K$（$K \ge 4$）でなければならない |
| `lord_k` | float、既定 `0.0` | Lord の $k$。負でない値。0 のとき条件つき分布は二項分布 |
| `reliability` | float、省略可 | 得点の信頼性 $\rho$。$(0, 1]$ の値。`lord_k` の代わりに与えると、下の式で $k$ を計算する |

$$
k = \frac{K \bigl[(K - 1) \rho\, \sigma_x^2 - K \sigma_x^2 + \mu_x (K - \mu_x)\bigr]}
{2 \bigl[\mu_x (K - \mu_x) - \rho\, \sigma_x^2\bigr]} .
$$

$\mu_x$ と $\sigma_x^2$ は観測得点の平均と分散（Hanson, 1991。誤差分散を $\sigma_x^2 (1 - \rho)$ とした
もの）。信頼性が KR-21 のとき $k$ は 0 になる。

**戻り値**: [`BetaBinomialResult`](#betabinomialresult)。その `distribution` を [`equate`](#equate) に
渡す。

**例外**: 次のとき `SpecificationError`。とりうる得点が $0, \dots, K$（$K \ge 4$）でない。`lord_k` と
`reliability` の両方を与えた、またはどちらかが範囲外。信頼性から負の $k$ が出る。真の得点の分散の推定値が
正でない（観測分散がモデルの誤差分散を超えない）。有効な解がない。当てはめた確率が負になる（$k > 0$ の
ときだけ起こりうる）。

観測得点の確率は Gauss–Jacobi 求積で計算する。この積分では厳密である。モーメントには観測比率を使う
（除数は $N$）。

**照合先**: `betafunctions::HB.beta.tp.fit`、`dBetaBinom`、`dBetacBinom`、`Lords.k`。
`SNSequate::BB.smooth(nparm = 4)`。

### `BetaBinomialResult`

当てはめた 4 母数ベータ二項モデル。[`presmooth_beta_binomial`](#presmooth_beta_binomial) が返す。

| 属性 | 型 | 説明 |
|---|---|---|
| `distribution` | `ScoreDistribution` | 事前平滑化した分布。同じとりうる得点の上の、当てはめた度数。合計は観測の合計に等しい |
| `observed` | `ScoreDistribution` | 平滑化した元の分布 |
| `n_items` | int | 項目数 $K$。とりうる最高点 |
| `alpha`、`beta` | float | 真の得点分布の形状母数 |
| `lower`、`upper` | float | 正答率の真の得点の下限と上限。$0 \le l < u \le 1$ |
| `lord_k` | float | 条件つき分布の Lord の $k$。0 は二項分布 |
| `n_moments_fitted` | int | 当てはめた分布が観測分布の最初の 4 つのモーメントを持つとき 4。4 モーメントの解が存在しないか有効でないとき 3。その解の下限がちょうど 0、または上限がちょうど 1 のときは、丸め誤差で 4 にも 3 にもなる。当てはめた分布はどちらでも同じ |
| `true_score_moments` | `pandas.Series` | 正答率の真の得点の `mean`、`variance`、`skewness`、`kurtosis`。観測モーメントから推定したもの |

| プロパティ | 戻り値 | 説明 |
|---|---|---|
| `fit_statistics` | `pandas.Series` | `likelihood_ratio`、`pearson`、`freeman_tukey`。定義は [`LoglinearResult`](#loglinearresult) と同じ。最尤法ではなくモーメント法で当てはめるので、自由度と情報量規準はない |

---

## カーネル等化

### `kernel_equate`

```text
kernel_equate(x, y=None, *, design=None, bandwidth_x=None, bandwidth_y=None,
              anchor_bandwidths=None, penalty_weight=1.0, linear=False, synthetic_weight=None,
              counterbalance_weights=(0.5, 0.5), kernel="gaussian",
              bandwidth_method="penalty") -> KernelEquatingResult
```

X 版を Y 版にカーネル等化する（von Davier, Holland & Thayer, 2004; Lee & von Davier, 2011）。得点の確率が
$r_j$（X）と $s_k$（Y）の離散分布を連続化する。

$$
F_{h_X}(x) = \sum_j r_j\, K\!\left(\frac{x - a_X x_j - (1 - a_X)\mu_X}{a_X h_X}\right),
\qquad a_X^2 = \frac{\sigma_X^2}{\sigma_X^2 + \sigma_V^2 h_X^2},
$$

$G_{h_Y}$ も同様である。$K$ はカーネルの分布関数、$\sigma_V^2$ はその分散。連続化した変数は、離散分布の
平均と分散を保つ。等化関数は

$$
e_Y(x) = G_{h_Y}^{-1}\bigl(F_{h_X}(x)\bigr) .
$$

| 引数 | 型 | 説明 |
|---|---|---|
| `x` | `ScoreDistribution` / `BivariateScoreDistribution` / `LoglinearResult` | デザインの 1 つめの入力（後述）。事前平滑化した分布を等化するには [`presmooth`](#presmooth) の結果を渡す。分布をそのまま渡すと、観測された分布として扱う |
| `y` | 同上、省略可 | デザインの 2 つめの入力。単一群では省略する |
| `design` | str、省略可 | `"equivalent_groups"` と `"single_group"` は入力から決まる。同時分布が 2 つのときは必須: `"counterbalanced"`、`"chained"`、`"post_stratification"`、`"covariates"` |
| `bandwidth_x`、`bandwidth_y` | float、省略可 | バンド幅 $h_X$ と $h_Y$。既定ではそれぞれ `bandwidth_method` で選ぶ |
| `anchor_bandwidths` | `(float または None, float または None)`、省略可 | 連鎖等化: X を受けた母集団と Y を受けた母集団でのアンカーのバンド幅。`None` の要素は `bandwidth_method` で選ぶ |
| `penalty_weight` | float、既定 `1.0` | バンド幅選択のペナルティ第 2 項の重み $K$（[`penalty_bandwidth`](#penalty_bandwidth) を参照） |
| `linear` | bool、既定 `False` | 標準偏差の 1000 倍のバンド幅を使う。そのデザインの線形等化関数（とその標準誤差）が得られる。バンド幅の指定や一様カーネルとは併用できない |
| `synthetic_weight` | float、省略可 | 事後層化と共変量: X を受けた母集団の重み $w$（0 以上 1 以下）。既定は $N_P / (N_P + N_Q)$ |
| `counterbalance_weights` | `(float, float)`、既定 `(0.5, 0.5)` | カウンターバランスデザイン: $(w_X, w_Y)$。X を先に受けた標本の、$r$ と $s$ での重み |
| `kernel` | `"gaussian"` / `"logistic"` / `"uniform"`、既定 `"gaussian"` | カーネル。標準正規分布（$\sigma_V^2 = 1$）、標準ロジスティック分布（$\pi^2/3$）、$(-1/2, 1/2)$ 上の一様分布（$1/12$）。一様カーネルでは、連続化した密度が台の外で 0 になり、バンド幅が得点の刻み幅より小さいときはとりうる得点の間でも 0 になる。等化後の得点で Y の密度が 0 のところでは `see` は `nan` |
| `bandwidth_method` | `"penalty"` / `"rule_of_thumb"` / `"double_smoothing"` / `"cross_validation"`、既定 `"penalty"` | 指定しなかったバンド幅の選び方（後述） |

**デザイン。** デザインに応じて、推定した（事前平滑化した、または観測された）確率から $r$ と $s$ が
決まる。

| `design` | 入力 | $r$ と $s$ |
|---|---|---|
| `"equivalent_groups"` | `x`、`y`: 独立な 2 つの標本での X と Y の分布 | それぞれの確率 |
| `"single_group"` | `x`: 1 つの標本での (X, Y) の同時分布 | その 2 つの周辺分布 |
| `"counterbalanced"` | `x`、`y`: X を先に受けた標本と Y を先に受けた標本での (X, Y) の同時分布。周辺分布を $r_1, s_1$ と $r_2, s_2$ とする | $r = w_X r_1 + (1 - w_X) r_2$、$s = w_Y s_1 + (1 - w_Y) s_2$ |
| `"post_stratification"` | `x`: 母集団 P での (X, アンカー) の同時分布、`y`: 母集団 Q での (Y, アンカー) の同時分布 | 合成母集団 $T = wP + (1 - w)Q$ での X と Y の分布。アンカー得点を与えたときの各版の得点分布が P と Q で同じと仮定する |
| `"covariates"` | `x`: 母集団 P での、X と共変量の値の組み合わせの番号 $l = 0, \dots, L - 1$ の同時分布、`y`: 母集団 Q での Y についての同じもの。アンカーテストはない（Wiberg & Bränberg, 2015） | $T = wP + (1 - w)Q$ での X と Y の分布。共変量を与えたときの各版の分布が P と Q で同じと仮定する: $r_j = \sum_l [w + (1 - w)\, t_{Ql}/t_{Pl}]\, p_{jl}$、$s_k = \sum_l [(1 - w) + w\, t_{Pl}/t_{Ql}]\, q_{kl}$。$t_P$、$t_Q$ は組み合わせの分布。番号はラベルで、順序と間隔は使わない |
| `"chained"` | 同じ入力 | $e_Y(x) = G_Q^{-1}\bigl(H_Q(H_P^{-1}(F_P(x)))\bigr)$。P で X をアンカーに、Q でアンカーを Y に等化する。4 つの分布を連続化する |

**バンド幅の選び方**（`bandwidth_method`）。後の 3 つはガウスカーネルで定義されている。

| 値 | 選び方 |
|---|---|
| `"penalty"` | `penalty_weight` を使った [`penalty_bandwidth`](#penalty_bandwidth)。どのカーネルでも使える |
| `"rule_of_thumb"` | $h = 9\sigma / \sqrt{100 N^{2/5} - 81}$（Andersson & von Davier, 2014）。$\sigma$ は連続化する分布の標準偏差、$N$ はその版を受けた標本の大きさ。カウンターバランスデザインでは使えない |
| `"double_smoothing"` | Häggström & Wiberg (2014) の二重平滑化の基準を最小にする。パイロットバンド幅は得点の刻み幅の 4 倍（`kequate` と同じ）で、最小値はそれより小さい範囲で探す |
| `"cross_validation"` | `kequate` の 1 個抜き基準を最小にする。各得点の確率を、ほかの得点の確率のカーネル重みつき平均で予測する。Liang & von Davier (2014) の尤度交差検証ではない |

**等化の標準誤差。** `see` は、各標本の推定確率の共分散からデルタ法（von Davier et al., 2004, 5 章）で
求める。共分散は、事前平滑化した入力では対数線形モデルから導かれるもの、そうでなければ多項分布のもので
ある。選ばれたバンド幅は、どの選び方でも固定値として扱う。

**戻り値**: [`KernelEquatingResult`](#kernelequatingresult)

**例外**: `SpecificationError`。入力がデザインに合わない、分布に分散がない、重みやバンド幅が範囲外、
選択肢どうしが合わない（ガウス以外のカーネルとペナルティ以外のバンド幅の選び方、`linear=True` と
バンド幅の指定または一様カーネル、カウンターバランスデザインでの `"rule_of_thumb"`）、（事後層化と共変量で）
アンカー得点または共変量の組み合わせの確率が一方の母集団でだけ 0 の場合。

**照合先**: R `kequate::kequate` のデザイン `"EG"`、`"SG"`、`"CB"`、`"NEAT_PSE"`、`"NEAT_CE"`、`"NEC"`
（共変量。`kequate` はここで $w = 1/2$ に固定している）。
`kernel = "logistic"` と `"uniform"`、二重平滑化・交差検証・経験則のバンド幅も照合している。
`SNSequate::ker.eq`（等価群）。有限差分による標準誤差を持つ独立した R 実装。

### `KernelEquatingResult`

X 版から Y 版の尺度へのカーネル等化関数。[`kernel_equate`](#kernel_equate) が返す。

| 属性 | 型 | 説明 |
|---|---|---|
| `design` | str | `"equivalent_groups"`、`"single_group"`、`"counterbalanced"`、`"chained"`、`"post_stratification"`、`"covariates"` のいずれか |
| `x`、`y` | `ScoreDistribution` | 連続化した得点分布。デザインで決まる得点の確率 $r$ と $s$（周辺分布、重みつきの周辺分布、または合成母集団。連鎖等化では、X を受けた母集団での X と、Y を受けた母集団での Y） |
| `scores` | 配列 | X 版のとりうる得点 |
| `equated` | 配列 | Y 版での対応値 $e_Y(x_j)$ |
| `see` | 配列 | とりうる得点ごとの等化の標準誤差 |
| `see_vectors` | 形 `(n_scores, n_columns)` の配列 | ユークリッドノルムが `see` になるベクトル。`standard_error_of_difference()` が使う |
| `bandwidth_x`、`bandwidth_y` | float | バンド幅 $h_X$ と $h_Y$ |
| `penalty_weight` | float | ペナルティでバンド幅を選んだときに使った重み $K$ |
| `kernel` | str | `"gaussian"`、`"logistic"`、`"uniform"` のいずれか |
| `bandwidth_method` | str | 指定しなかったバンド幅の選び方 |
| `x_presmoothed`、`y_presmoothed` | bool | 1 つめと 2 つめの入力が対数線形モデルから来たか（標準誤差に使う共分散が決まる）。単一群では等しい |
| `anchor_distributions` | `ScoreDistribution` の組 / `None` | 連鎖等化: X を受けた母集団と Y を受けた母集団でのアンカーの分布 |
| `anchor_bandwidths` | `(float, float)` / `None` | 連鎖等化: 2 つのアンカー分布のバンド幅 |
| `synthetic_weight` | float / `None` | 事後層化と共変量: 合成母集団での、X を受けた母集団の重み |
| `counterbalance_weights` | `(float, float)` / `None` | カウンターバランスデザイン: 1 つめの標本の、$r$ と $s$ での重み |

| メンバー | 戻り値 | 説明 |
|---|---|---|
| `table`（プロパティ） | `pandas.DataFrame` | 換算表: `score`, `equated`, `see` |
| `continuized`（プロパティ） | `pandas.DataFrame` | 各版のとりうる得点での連続化した分布: `form`, `score`, `probability`（離散）, `cdf`, `density`。`form` は `"x"` か `"y"`。連鎖等化では `"anchor_x"` と `"anchor_y"` もある |
| `percent_relative_error`（プロパティ） | `pandas.Series` | 1 次から 10 次のモーメントの相対誤差（パーセント）。添字はモーメントの次数 1..10。連鎖等化では `SpecificationError` |
| `chain_percent_relative_error`（プロパティ） | `pandas.DataFrame` | 連鎖等化: 2 つのリンクの相対誤差。列は `x_to_anchor` と `anchor_to_y`。ほかのデザインでは `SpecificationError` |
| `transform(values)` | 配列 | X 版の任意の得点に対応する Y 版の値。形は `values` と同じ。得点範囲の外の得点も、同じ連続化した分布で等化するので、対応する値が Y 版の得点範囲の外に出ることがある。得点が NaN なら NaN |
| `standard_error_of_difference(other)` | `pandas.DataFrame` | 2 つの等化関数の差の標準誤差。列は `score`、`difference`（この関数 − `other`）、`seed` |

相対誤差は、等化後得点のモーメントを Y 版のモーメントと比べる。

$$
\mathrm{PRE}(p) = 100\, \frac{\mu_p(e_Y(X)) - \mu_p(Y)}{\mu_p(Y)}, \qquad
\mu_p(e_Y(X)) = \sum_j r_j\, e_Y(x_j)^p, \quad \mu_p(Y) = \sum_k s_k\, y_k^p .
$$

**`standard_error_of_difference(other)`**。同じデータから推定した 2 つの等化関数 $e_1$ と $e_2$ について、

$$
\mathrm{SEED}(x) = \sqrt{\operatorname{Var}\bigl(e_1(x) - e_2(x)\bigr)} .
$$

`other` は**同じ入力から**計算したものでなければならない。同じ分布または事前平滑化の結果を使い、同じ
デザインか、アンカーテストを使うもう一方のデザイン（連鎖と事後層化）であること。これは配列の形以上には
確認できず、データが違えば結果に意味はない。主な使い方は、カーネル等化と線形等化（`linear=True`）、
2 組のバンド幅、連鎖等化と事後層化等化の比較である。2 つの結果で X の得点や標本変動の源が同じでないと
`SpecificationError` になる。このメソッドはバージョン 0.1 では `seed()` という名前だった。その名前もまだ
使えるが、`DeprecationWarning` が出て、0.3.0 で削除される。

### `penalty_bandwidth`

```text
penalty_bandwidth(distribution, *, penalty_weight=1.0, kernel="gaussian") -> float
```

von Davier et al. (2004, 4 章) のペナルティを最小にするバンド幅。

$$
\mathrm{PEN}(h) = \sum_j \bigl(r_j - f_h(x_j)\bigr)^2 + K \sum_j A_j (1 - B_j) .
$$

第 1 項は、とりうる得点での連続化した密度 $f_h$ を得点の確率に近づける。第 2 項は、密度がそのまわりで
U 字形になる得点を数える。$f_h'(x_j - w) < 0$ なら $A_j = 1$、$f_h'(x_j + w) > 0$ なら $B_j = 0$ で、
$w$ は得点の刻み幅の 4 分の 1 である。ペナルティは得点を刻み幅の単位で測って評価し、バンド幅は得点の
尺度で返す。最小値は刻み幅の 0.05 倍から 10 倍の範囲で探す。

| 引数 | 型 | 説明 |
|---|---|---|
| `distribution` | `ScoreDistribution` / `LoglinearResult` | 得点分布。事前平滑化の結果を渡すと、平滑化後の分布を使う |
| `penalty_weight` | float、既定 `1.0` | 第 2 項の重み $K$（`kequate` の `KPEN`、`SNSequate` の `Kp`）。0 で第 2 項を外す |
| `kernel` | `"gaussian"` / `"logistic"` / `"uniform"`、既定 `"gaussian"` | 連続化のカーネル。一様カーネルの密度は区分的に一定なので、`penalty_weight` によらず第 2 項は 0 になる |

**戻り値**: float。バンド幅 $h$。

**例外**: `SpecificationError`。`penalty_weight` が負、カーネルが未知、分布が 1 変量でない、または分散が
ない場合。

**照合先**: R `kequate`（`KPEN = 0`）、`SNSequate::bandwidth`、独立した R 実装。

---

## ベイズ・ノンパラメトリック等化

### `dirichlet_process_equate`

```python
dirichlet_process_equate(
    x, y, *, precision_x, precision_y, base_x, base_y, credible_level=0.95
)
```

2 つの分布関数に独立なディリクレ過程の事前分布を置いて、フォーム X をフォーム Y に等化する
（Karabatsos & Walker, 2009 の IDP モデル）。独立な 2 標本のためのもの。

| 引数 | 型 | 説明 |
|---|---|---|
| `x`, `y` | `ScoreDistribution` | 2 つの標本の得点分布 |
| `precision_x`, `precision_y` | float | 事前分布の精度 $m_X > 0$、$m_Y > 0$（事前の標本サイズ）。既定値なし |
| `base_x`, `base_y` | [`NormalBase`](#normalbase) または [`UniformMixtureBase`](#uniformmixturebase) | 得点の尺度の上の基準分布 $G_{0X}$、$G_{0Y}$。既定値なし |
| `credible_level` | float | 等裾の信用区間が含む確率。既定 0.95 |

[`DirichletProcessEquatingResult`](#dirichletprocessequatingresult) を返す。

事前分布を $F_X \sim \mathrm{DP}(m_X, G_{0X})$、$F_Y \sim \mathrm{DP}(m_Y, G_{0Y})$、標本サイズを
$n_X$、$n_Y$、経験分布関数を $\hat F_X$、$\hat F_Y$ とすると

$$
F_X(x) \mid \text{データ} \sim \mathrm{Beta}\bigl(a_X(x), b_X(x)\bigr), \qquad
a_X(x) = m_X G_{0X}(x) + n_X \hat F_X(x), \quad
b_X(x) = m_X [1 - G_{0X}(x)] + n_X [1 - \hat F_X(x)]
$$

で、$F_Y(y)$ も同様で独立である。等化関数は $e_Y(x) = F_Y^{-1}(F_X(x))$、
$F_Y^{-1}(u) = \inf\{y : F_Y(y) \ge u\}$ で、その事後分布関数は

$$
H_x(y) = \Pr\bigl(e_Y(x) \le y \mid \text{データ}\bigr)
= \int_0^1 \bigl[1 - I_u(a_Y(y), b_Y(y))\bigr]\, \beta\bigl(u; a_X(x), b_X(x)\bigr)\, du
$$

である。$I$ は正則化不完全ベータ関数、$\beta$ はベータ分布の密度。事後平均は
$y_{\min} + \int [1 - H_x(y)]\, dy$、分位点は $\inf\{y : H_x(y) \ge p\}$ で、どちらも数値的に計算する
（Gauss–Legendre 求積と二分法）。乱数は使わない。論文は $H_x$ の条件つきの形を与えたうえで標本抽出の手順を
示すが、その手順は分布の連続部分が抜けているので使わない。事後中央値と信用区間は論文にない。

精度が大きいと事後分布は基準分布に集中する（論文の定理 1）。基準分布が正規分布なら線形等化（標準偏差が
等しければ平均等化）に、一様分布の混合なら等パーセンタイル等化になる。精度が 0 に近いと、事後分布は
2 つの標本のベイズ流ブートストラップになる。

引数の型や範囲が正しくないとき、またはフォーム X のとりうる得点で $F_X$ が確実に 0 か 1 になるとき
（$a_X(x) = 0$ または $b_X(x) = 0$）、`SpecificationError` を出す。

### `DirichletProcessEquatingResult`

[`dirichlet_process_equate`](#dirichlet_process_equate) が返す。

| 属性 | 型 | 説明 |
|---|---|---|
| `scores` | `numpy.ndarray` | フォーム X のとりうる得点 |
| `equated` | `numpy.ndarray` | 等化後得点の事後平均（論文の点推定） |
| `median` | `numpy.ndarray` | 事後中央値。論文にはない |
| `lower`, `upper` | `numpy.ndarray` | 等裾の信用区間の両端。論文にはない |
| `table` | `pandas.DataFrame`（プロパティ） | フォーム X のとりうる得点ごとに 1 行。`score`、`equated`、`median`、`lower`、`upper` |
| `x`, `y` | `ScoreDistribution` | 2 つの標本 |
| `precision_x`, `precision_y` | float | 精度 |
| `base_x`, `base_y` | `NormalBase` または `UniformMixtureBase` | 基準分布 |
| `credible_level` | float | 信用区間が含む確率 |

| メソッド | 戻り値 | 説明 |
|---|---|---|
| `transform(values)` | `numpy.ndarray` | フォーム X の任意の得点（実数）での等化後得点の事後平均。とりうる得点では `equated` に一致する。とりうる得点のあいだで動くのは基準分布だけなので、この関数は観測された得点で跳び、パーセンタイル順位による補間ではない。$F_X$ が確実に 0 か 1 になるところでは `SpecificationError`。1 つの値につき 1 回の数値積分 |
| `posterior_cdf(score, values)` | `numpy.ndarray` | $H_x(y)$: `score`（任意の実数）の等化後得点が `values` の各値以下である事後確率 |

### `NormalBase`

```python
NormalBase(mean, sd)
NormalBase.from_distribution(distribution, *, ddof=0)
```

得点の尺度の上の正規分布 $N(\mu, \sigma^2)$ の基準分布。`sd` は正でなければならない。
`from_distribution()` は `ScoreDistribution` の平均と標準偏差を取る（分散の除数は $n$ − `ddof`）。
`cdf(values)` は分布関数を返す。

### `UniformMixtureBase`

```python
UniformMixtureBase(scores, probabilities)
UniformMixtureBase.from_distribution(distribution)
```

とりうる得点のそれぞれを、その区間の上に一様に広げた基準分布:

$$
G_0 = \sum_k g_k\, \mathrm{Uniform}\bigl(s_k - d/2,\ s_k + d/2\bigr) .
$$

$s_k$ は `scores`（狭義に増加し、増分 $d$ で等間隔）、$g_k$ は `probabilities`（負でなく、合計が 1）。
`from_distribution()` は `ScoreDistribution` のとりうる得点と相対度数を取る。`cdf(values)` は分布関数
（区分的に線形）を返す。

### `latent_equate`

```python
latent_equate(
    x, y, *, rng, prior=None, position="midpoint", n_iterations=6000, n_burn_in=3000,
    thinning=5, n_chains=3, credible_level=0.95
)
```

Varas, González & Quintana (2020) のベイズ・ノンパラメトリック潜在変数モデルで、フォーム X をフォーム Y に
等化する。等価群のためのもの。

| 引数 | 型 | 説明 |
|---|---|---|
| `x`, `y` | `ScoreDistribution` | 2 つの群の得点分布。度数は整数で、とりうる得点の数は同じ |
| `rng` | `numpy.random.Generator` または int | 乱数生成器またはシード。必須 |
| `prior` | [`LatentPrior`](#latentprior) または `None` | ハイパーパラメータ。既定は論文の値 |
| `position` | str | `"midpoint"`（既定）: フォーム X の得点を、潜在尺度の上のその区間の中点に置く。`"left"`: 左端に置く（論文に印刷されている式） |
| `n_iterations` | int | 連鎖ごとの反復数（バーンインを含む）。既定 6000 |
| `n_burn_in` | int | 連鎖の最初に捨てる反復数。既定 3000 |
| `thinning` | int | バーンインのあと、`thinning` 個ごとに 1 個を残す。既定 5 |
| `n_chains` | int | フォームごとの連鎖の数。フォーム X の連鎖 $c$ とフォーム Y の連鎖 $c$ を対にする。既定 3 |
| `credible_level` | float | 最高事後密度区間が含む確率。既定 0.95 |

[`LatentEquatingResult`](#latentequatingresult) を返す。

カテゴリ $\delta_0 < \dots < \delta_C$ を持つ得点は、連続な潜在変数の区間である:
$X = \delta_h \iff Z \in (\gamma_h, \gamma_{h+1}]$。しきい値は固定で $\gamma_k = -10 + 20k / (C + 1)$。
尤度では、両端のしきい値を $\mp\infty$ とする。$Z$ は、$N = C + 1$ 成分で打ち切ったディリクレ過程による
正規混合に従う。

$$
F_Z(z) = \sum_{k=1}^{N} p_k\, \Phi\bigl((z - \mu_k) \sqrt{s_k}\bigr), \qquad
p_k = V_k \prod_{l < k} (1 - V_l), \quad V_l \sim \mathrm{Beta}(1, M),\ V_N = 1 .
$$

事前分布は [`LatentPrior`](#latentprior) のとおり。フォームごとに、ブロック化 Gibbs サンプラー
（Ishwaran & James, 2001。論文の付録 G）で当てはめる。抽出 $t$ について
$\varphi^{(t)}(z) = F_{Z_Y}^{-1(t)}\bigl(F_{Z_X}^{(t)}(z)\bigr)$ を、フォーム X の各得点の位置
$\delta^*_h$ で評価する。位置は $(\gamma_h + \gamma_{h+1}) / 2$、`position="left"` では $\gamma_h$。
離散の等化後得点は、$\varphi^{(t)}(\delta^*_h)$ の値がいちばん多く入る区間 $(\gamma_k, \gamma_{k+1}]$ の
フォーム Y の得点で、等化の標準誤差はそれらの値の標準偏差である。

サンプラーの 3 つのステップでは、付録に印刷されている式ではなく、モデルの条件つき分布を使う。成分 $l$ の
観測数を $n_l$、その平均を $\bar z_l$、偏差平方和を $SS_l$ とすると

$$
s_l \sim \mathrm{Gamma}\Bigl(\alpha_0 + \frac{n_l}{2},\
\beta + \frac{SS_l}{2} + \frac{n_l (\bar z_l - \lambda)^2}{2 (n_l \tau + 1)}\Bigr), \qquad
\mu_l \mid s_l \sim N\Bigl(\frac{\lambda / \tau + n_l \bar z_l}{n_l + 1 / \tau},\
\frac{1}{s_l (n_l + 1 / \tau)}\Bigr),
$$

$$
M \sim \mathrm{Gamma}\Bigl(a_0 + N - 1,\ b_0 - \sum_{k < N} \log(1 - V_k)\Bigr) .
$$

2 つのフォームのとりうる得点の数が違うとき、度数が整数でないとき、引数が範囲外のとき、
`SpecificationError` を出す。どこかの得点で `r_hat` が 1.1 を超えると `ConvergenceWarning` を出す。

### `LatentEquatingResult`

[`latent_equate`](#latent_equate) が返す。

| 属性 | 型 | 説明 |
|---|---|---|
| `scores` | `numpy.ndarray` | フォーム X のとりうる得点 |
| `equated` | `numpy.ndarray` | 等化後得点（下の表の列 `equated`） |
| `see`, `latent_scores`, `latent_equated`, `latent_see`, `latent_lower`, `latent_upper`, `r_hat`, `effective_sample_size` | `numpy.ndarray` | 表のほかの列を配列にしたもの（`latent_scores` は列 `latent_score`） |
| `table` | `pandas.DataFrame`（プロパティ） | フォーム X の得点ごとに 1 行。列は下の表 |
| `draws` | 形 (連鎖, 抽出, 得点) の `numpy.ndarray` | $\varphi(\delta^*_h)$ の抽出 |
| `x_probabilities`, `y_probabilities` | `numpy.ndarray` | モデルのもとでの得点の確率の事後平均 |
| `x`, `y` | `ScoreDistribution` | 2 つの標本 |
| `prior` | `LatentPrior` | ハイパーパラメータ |
| `position` | str | `"midpoint"` または `"left"` |
| `credible_level` | float | 区間が含む確率 |
| `n_iterations`, `n_burn_in`, `thinning`, `n_chains` | int | サンプラーの設定 |

| `table` の列 | 説明 |
|---|---|
| `score` | フォーム X の得点 |
| `equated` | 抽出がいちばん多く入る区間の、フォーム Y の得点。同数のときは小さいほうの得点 |
| `see` | フォーム Y の得点の単位の、等化の標準誤差。`latent_see` に、フォーム Y の得点の増分を $20 / (C + 1)$（潜在尺度の上での 1 カテゴリの幅）で割った値を掛けたもの。論文にはない列 |
| `latent_score` | 潜在尺度の上での得点の位置 $\delta^*_h$ |
| `latent_equated` | $\varphi(\delta^*_h)$ の抽出の平均（潜在尺度）。`equated` はこれを得点の尺度に直したものではなく、抽出がいちばん多く入るカテゴリである |
| `latent_see` | 抽出の標準偏差（除数は抽出の数 − 1）。潜在尺度の上の値で、論文の等化の標準誤差 |
| `latent_lower`, `latent_upper` | 最高事後密度区間（潜在尺度）: 抽出のうち `credible_level` の割合を含む最短の区間 |
| `r_hat` | 抽出の $\hat R$。各連鎖を半分に分けて計算する（Gelman et al., 2013） |
| `effective_sample_size` | 抽出の有効標本サイズ（Gelman et al., 2013） |

接頭辞のない列は、ほかの結果と同じく得点の単位の値である。潜在尺度の列は `latent_` で始まる。得点の単位の
区間はない。`transform()` もない。モデルはとりうる得点について定義されていて、得点のあいだの値は潜在尺度の
上に位置を持たない。

### `LatentPrior`

```python
LatentPrior(
    precision_shape=3.0,
    lambda_mean=0.0,
    lambda_variance=49.0,
    tau_shape=3.0,
    tau_scale=49.0,
    beta_shape=20.0,
    beta_rate=2.0,
    mass_shape=4.0,
    mass_rate=2.0,
)
```

[`latent_equate`](#latent_equate) のハイパーパラメータ:

$$
\mu_l \mid s_l \sim N(\lambda, \tau / s_l), \quad s_l \sim \mathrm{Gamma}(\alpha_0, \beta), \quad
\lambda \sim N(q_0, Q_0), \quad \tau \sim \mathrm{IG}(w_0, W_0), \quad
\beta \sim \mathrm{Gamma}(c_0, C_0), \quad M \sim \mathrm{Gamma}(a_0, b_0) .
$$

$s_l$ は成分 $l$ の精度、$N$ の第 2 引数は分散、Gamma は形状とレート、IG（逆ガンマ）は形状と尺度。既定は
Varas, González & Quintana (2020) の値。論文は $C_0$ を、モデルの節で 2、適用例で 10 としている。`lambda_mean` 以外は
正でなければならない。

| 引数 | 記号 | 役割 |
|---|---|---|
| `precision_shape` | $\alpha_0$ | 精度 $s_l$ の形状 |
| `lambda_mean` | $q_0$ | $\lambda$ の平均 |
| `lambda_variance` | $Q_0$ | $\lambda$ の分散 |
| `tau_shape` | $w_0$ | $\tau$ の形状 |
| `tau_scale` | $W_0$ | $\tau$ の尺度 |
| `beta_shape` | $c_0$ | $\beta$ の形状 |
| `beta_rate` | $C_0$ | $\beta$ のレート |
| `mass_shape` | $a_0$ | ディリクレ過程の精度 $M$ の形状 |
| `mass_rate` | $b_0$ | $M$ のレート |

---

## `flexpyequate.errors`

例外と警告のクラス。ライブラリが意図して送出するエラーはすべて `FlexpyequateError` を、警告はすべて
`FlexpyequateWarning` を継承するので、まとめて捕捉できる。

```text
from flexpyequate import errors
```

### `FlexpyequateError`

flexpyequate が送出するすべてのエラーの基底クラス（`Exception`）。

### `ScoreDistributionError`

得点や度数が正しい得点分布にならない。例: とりうる得点が等間隔でない、度数が負、観測得点がとりうる得点で
ない、観測が 1 つもない。`FlexpyequateError` と `ValueError` を継承する。

### `SpecificationError`

呼び出しの引数どうし、または引数とデータが合わない。例: 単一群の手法に別々の分布を 2 つ渡した、手法名が
未知、とりうる得点の数に対して多項式の次数が高すぎる。`FlexpyequateError` と `ValueError` を継承する。

### `FlexpyequateWarning`

flexpyequate が出すすべての警告の基底クラス（`UserWarning`）。

### `ConvergenceWarning`

反復計算が収束基準に達する前に止まった（対数線形モデルによる事前平滑化）。`FlexpyequateWarning` を
継承する。

### `SparseDataWarning`

データが疎で計算の一部ができず、使えるデータだけで計算した。例: 2 つの母集団の一方でしか観測されなかった
アンカー得点があり、その得点を与えたときの条件つき分布を推定できない。`FlexpyequateWarning` を継承する。

---

## `__version__`

インストールされている flexpyequate のバージョン（文字列。`flexpyequate.__version__`）。

---

## 参考文献

- Albano, A. D. (2016). equate: An R package for observed-score linking and equating. *Journal of
  Statistical Software, 74*(8).
- Andersson, B., & von Davier, A. A. (2014). Improving the bandwidth selection in kernel
  equating. *Journal of Educational Measurement, 51*, 223–238.
- Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on
  Automatic Control, 19*(6), 716–723.
- Babcock, B., Albano, A., & Raymond, M. (2012). Nominal weights mean equating: A method for
  very small samples. *Educational and Psychological Measurement, 72*, 608–628.
- Bozdogan, H. (1987). Model selection and Akaike's Information Criterion (AIC): The general
  theory and its analytical extensions. *Psychometrika, 52*(3), 345–370.
- Braun, H. I., & Holland, P. W. (1982). Observed-score test equating: A mathematical analysis
  of some ETS equating procedures. In P. W. Holland & D. B. Rubin (Eds.), *Test equating*
  (pp. 9–49). Academic Press.
- Dorans, N. J., & Holland, P. W. (2000). Population invariance and the equatability of tests:
  Basic theory and the linear case. *Journal of Educational Measurement, 37*(4), 281–306.
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013).
  *Bayesian data analysis* (3rd ed.). CRC Press.
- Häggström, J., & Wiberg, M. (2014). Optimal bandwidth selection in observed-score kernel
  equating. *Journal of Educational Measurement, 51*, 201–211.
- Hanson, B. A. (1991). *Method of moments estimates for the four-parameter beta compound
  binomial model and the calculation of classification consistency indexes* (ACT Research
  Report 91-5). American College Testing.
- Holland, P. W., & Thayer, D. T. (1987). *Notes on the use of log-linear models for fitting
  discrete probability distributions* (ETS RR-87-31).
- Holland, P. W., & Thayer, D. T. (2000). Univariate and bivariate loglinear models for discrete
  test score distributions. *Journal of Educational and Behavioral Statistics, 25*, 133–183.
- Ishwaran, H., & James, L. F. (2001). Gibbs sampling methods for stick-breaking priors.
  *Journal of the American Statistical Association, 96*(453), 161–173.
- Karabatsos, G., & Walker, S. G. (2009). A Bayesian nonparametric approach to test equating.
  *Psychometrika, 74*(2), 211–232.
- Kim, S., & Livingston, S. A. (2010). Comparisons among small sample equating methods in a
  common-item design. *Journal of Educational Measurement, 47*, 286–298.
- Kim, S., von Davier, A. A., & Haberman, S. (2008). Small-sample equating using a synthetic
  linking function. *Journal of Educational Measurement, 45*, 325–342.
- Kolen, M. J. (1985). Standard errors of Tucker equating. *Applied Psychological Measurement,
  9*, 209–223.
- Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.). Springer.
- Lee, Y.-H., & von Davier, A. A. (2011). Equating through alternative kernels. In A. A. von
  Davier (Ed.), *Statistical models for test equating, scaling, and linking* (pp. 159–173).
  Springer.
- Liang, T., & von Davier, A. A. (2014). Cross-validation: An alternative bandwidth selection
  method in kernel equating. *Applied Psychological Measurement, 38*, 281–295.
- Liu, C., & Kolen, M. J. (2019). A new statistic for selecting the smoothing parameter for
  polynomial loglinear equating under the random groups design. *Journal of Educational
  Measurement, 57*(3), 458–479.
- Livingston, S. A., & Kim, S. (2009). The circle-arc method for equating in small samples.
  *Journal of Educational Measurement, 46*, 330–343.
- Lord, F. M. (1965). A strong true-score theory, with applications. *Psychometrika, 30*(3),
  239–270.
- Lord, F. M. (1982). The standard error of equipercentile equating. *Journal of Educational
  Statistics, 7*, 165–174.
- Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics, 6*(2),
  461–464.
- Moses, T., & Zhang, W. (2011). Standard errors of equating differences: Prior developments,
  extensions, and simulations. *Journal of Educational and Behavioral Statistics, 36*(6),
  779–803.
- Varas, I. M., González, J., & Quintana, F. A. (2020). A Bayesian nonparametric latent approach
  for score distributions in test equating. *Journal of Educational and Behavioral Statistics,
  45*(6), 639–666.
- von Davier, A. A., Holland, P. W., & Thayer, D. T. (2004). *The kernel method of test equating*.
  Springer.
- Wiberg, M., & Bränberg, K. (2015). Kernel equating under the non-equivalent groups with
  covariates design. *Applied Psychological Measurement, 39*(5), 349–361.
- Zu, J., & Yuan, K.-H. (2012). Standard error of linear observed-score equating for the NEAT
  design with nonnormally distributed data. *Journal of Educational Measurement, 49*, 190–213.
