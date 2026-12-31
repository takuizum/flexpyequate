# R ユーザーのために

[English](r-users.md) | 日本語

R のパッケージ `equate`・`kequate`・`SNSequate`・`betafunctions` を知っている人のために、同じ分析が
flexpyequate でどう書けるかをまとめる。載せているのは、flexpyequate の結果を照合している呼び出しだけである
（[精度と検証](accuracy.ja.md) を参照）。名前は R と同じではない。flexpyequate は Python の命名規則に従い
（`ws` でなく `synthetic_weight`）、手法のオプションはオブジェクトに入れる（`CircleArc(arc="symmetric")`）。

## 同じ分析を両方で

`ACTmath`（`equate` に含まれるデータセット）の 2 つの版の線形等化と等パーセンタイル等化、続いて、
次数 4 の対数線形モデルで事前平滑化した分布のカーネル等化:

```r
library(equate)
library(kequate)

x <- as.freqtab(ACTmath[, 1:2])
y <- as.freqtab(ACTmath[, c(1, 3)])

linear <- equate(x, y, type = "linear")
equi <- equate(x, y, type = "equipercentile")
linear$coefficients  # intercept -2.631971, slope 1.088622
equi$concordance$yx  # -0.5000, 0.9796, 1.6462, 2.2856, ...

glm_x <- glm(xcount ~ I(scale) + I(scale^2) + I(scale^3) + I(scale^4),
             family = "poisson", data = ACTmath, x = TRUE)
glm_y <- glm(ycount ~ I(scale) + I(scale^2) + I(scale^3) + I(scale^4),
             family = "poisson", data = ACTmath, x = TRUE)
kernel <- kequate("EG", 0:40, 0:40, glm_x, glm_y)
getEq(kernel)   # -0.776999, -0.166899, 0.556469, 1.416216, ...
getSee(kernel)  # 0.111502, 0.157209, 0.204693, 0.226338, ...
kernel@h        # hx 0.596403, hy 0.592346
```

```python
import flexpyequate as fe

# scores: 0..40。x_counts, y_counts: 2 つの版の度数
x = fe.ScoreDistribution.from_frequencies(scores=scores, frequencies=x_counts)
y = fe.ScoreDistribution.from_frequencies(scores=scores, frequencies=y_counts)

linear = fe.equate(x, y, method="linear", ddof=1)  # ddof=1: equate と同じく分散を N - 1 で割る
equi = fe.equate(x, y, method="equipercentile")
linear.intercept, linear.slope  # -2.631971, 1.088622
equi.equated  # 0.0000, 0.9796, 1.6462, 2.2856, ...

smooth_x = fe.presmooth(x, degree=4)
smooth_y = fe.presmooth(y, degree=4)
kernel = fe.kernel_equate(smooth_x, smooth_y, penalty_weight=0)  # kequate の既定のペナルティ
kernel.equated  # -0.776997, -0.166897, 0.556470, 1.416216, ...
kernel.see  # 0.111502, 0.157209, 0.204692, 0.226338, ...
kernel.bandwidth_x, kernel.bandwidth_y  # 0.596405, 0.592347
```

始める前に知っておくとよいことが 3 つある。

- **分散の除数は既定で N である。** `equate` は N − 1 で割る。`equate` の線形の手法を再現するには
  `ddof=1` を指定する。
- **パーセンタイル順位がちょうど 0 または 100 のところで、2 つのプログラムは違う値を返す。** 上の例の
  得点 0 がそうである（`equate` は −0.5、flexpyequate は 0.0）。Y 版の最低点付近を取った受検者がおらず、
  flexpyequate は Kolen & Brennan (2014) の定義どおり、その空いた範囲の中央を返す。
- **`kequate` は分布を連続化するとき、分散に N / (N − 1) を掛ける。** 上のカーネル等化の結果が
  丸め誤差の範囲でなく 2e-6 程度の一致になっているのはこのためである。差は標本が大きいほど小さくなる。

既知の違いはすべて [精度と検証](accuracy.ja.md#r-パッケージとの既知の違い) に挙げてある。

## 得点分布

| R（`equate`） | flexpyequate |
|---|---|
| `freqtab(x, scales = 0:20)` | `ScoreDistribution.from_scores(x, score_range=(0, 20))` |
| `as.freqtab(cbind(scores, counts))` | `ScoreDistribution.from_frequencies(scores=scores, frequencies=counts)` |
| `freqtab(data, scales = list(xs, vs))`（合計得点とアンカー） | `BivariateScoreDistribution.from_scores(total, anchor, x_range=..., y_range=...)` |
| `freqtab(data, scales = list(xs, ys), design = "sg")` | `BivariateScoreDistribution.from_scores(x, y, x_range=..., y_range=...)` |
| `mean(tab)` | `x.mean()` |
| `px(tab)`（割合） | `x.percentile_rank(scores)`（0〜100） |

## `equate` による等化

| R（`equate`） | flexpyequate |
|---|---|
| `equate(x, y, type = "mean")` | `equate(x, y, method="mean")` |
| `equate(x, y, type = "linear")` | `equate(x, y, method="linear", ddof=1)` |
| `equate(x, y, type = "equipercentile")` | `equate(x, y, method="equipercentile")` |
| `equate(xy, type = ...)`（`design = "sg"`） | `equate(xy, method=...)`（`BivariateScoreDistribution` を 1 つ渡す） |
| `type = "linear", method = "tucker"` | `method="tucker"` |
| `method = "levine", internal = TRUE` | `method=LevineObserved(anchor="internal")` |
| `method = "levine", lts = TRUE` | `method=LevineTrue(anchor=...)` |
| `method = "braun/holland"` | `method="braun_holland"` |
| `type = "linear", method = "chained"` | `method="chained_linear"` |
| `type = "equipercentile", method = "frequency estimation"` | `method="frequency_estimation"` |
| `type = "equipercentile", method = "chained"` | `method="chained_equipercentile"` |
| `type = "mean", method = "nominal weights"` | `method="nominal_weights"` または `NominalWeights(...)` |
| `ws = w` | `synthetic_weight=w` |
| `type = "circle-arc"` | `method="circle_arc"` |
| `simple = FALSE` | `method=CircleArc(arc="symmetric")` |
| `lowp = c(x, y)`, `highp = c(x, y)` | `CircleArc(low_point=(x, y), high_point=(x, y))` |
| 円弧等化で `method = "tucker"` など | `CircleArc(midpoint="tucker")` など |
| `chainmidp = "mean"` / `"linear"` | `CircleArc(midpoint="chained_mean")` / `"chained_linear"` |
| `smoothmethod = "loglinear", degrees = d` | 先に分布ごとに `presmooth()` を呼び、それから `equate()` |
| `eq$concordance$yx` | `result.equated`、または `result.table` の列 `equated` |
| `eq$coefficients` | `result.slope`, `result.intercept` |
| `equate(scores, y = eq)` | `result.transform(scores)` |

`equate` の平均等化は 2 つの得点範囲の比を掛ける。長さの違う版の参照値は `sx = 1, sy = 1` を指定して
計算しており、これが flexpyequate の傾き 1 に当たる。Braun–Holland 法と頻度推定法では、標本サイズが
異なると `equate` の `ws` は第 1 母集団の重みにならない（既知の違いを参照）。

## 事前平滑化

| R | flexpyequate |
|---|---|
| `glm(count ~ 多項式の項, family = poisson)` | `presmooth(x, degree=C)` |
| `presmoothing(tab, smoothmethod = "loglinear", degrees = d)` | `presmooth(x, degree=d).distribution` |
| `degrees = list(c(4, 4), c(1, 1))`（2 つの得点、交差項 1 つ） | `presmooth(xy, degree=(4, 4), cross_terms=[(1, 1)])` |
| `scorefun = `（指示変数の列） | `presmooth(x, degree=d, indicators=[0, (5, 10, 15)])` |
| `presmoothing(..., compare = TRUE)` | `compare_presmoothing(models)` |
| `choose = TRUE, choosemethod = "aic"` | `select_presmoothing(models, criterion="aic")` |
| `choosemethod = "chi", chip = 0.05` | `select_presmoothing(models, criterion="likelihood_ratio", significance_level=0.05)` |
| `kequate::FTres(observed, fitted)` | `result.freeman_tukey_residuals` |
| `kequate::cdist(fitted, observed, ...)` | 観測された分布と当てはめた分布のそれぞれで `distribution.conditional_moments(given="y")` |
| `SNSequate::BB.smooth(x, nparm = 4)` | `presmooth_beta_binomial(x)` |
| `betafunctions::HB.beta.tp.fit(x, n_items, k)` | `presmooth_beta_binomial(x, lord_k=k)` |
| `betafunctions::Lords.k(x, n_items, reliability)` | `presmooth_beta_binomial(x, reliability=...)` |

flexpyequate にモデル式はない。`models` は `presmooth()` の結果のリストである。たとえば
`[fe.presmooth(x, degree=d) for d in range(1, 9)]`。

## カーネル等化

`kequate()` には、当てはめた `glm` オブジェクトか、確率と計画行列と標本サイズを渡す。`kernel_equate()` には
`presmooth()` の結果（事前平滑化なしで等化するときは分布）を渡し、デザインはそこから読み取る。

| R（`kequate`） | flexpyequate |
|---|---|
| `kequate("EG", x, y, glm_x, glm_y)` | `kernel_equate(smooth_x, smooth_y)` |
| `kequate("EG", ..., smoothed = FALSE)` | `kernel_equate(x, y)`（`ScoreDistribution` を 2 つ渡す） |
| `kequate("SG", x, y, glm_xy)` | `kernel_equate(smooth_xy)` |
| `kequate("CB", ..., wcb = 0.5)` | `kernel_equate(fit_12, fit_21, design="counterbalanced", counterbalance_weights=(0.5, 0.5))` |
| `kequate("NEAT_PSE", ..., w = w)` | `kernel_equate(xa_fit, ya_fit, design="post_stratification", synthetic_weight=w)` |
| `kequate("NEAT_CE", ...)` | `kernel_equate(xa_fit, ya_fit, design="chained")` |
| `kequate("NEC", ...)` | `kernel_equate(xc_fit, yc_fit, design="covariates", synthetic_weight=0.5)` |
| `hx = , hy = ` | `bandwidth_x=`, `bandwidth_y=` |
| `hxP = , hyQ = , haP = , haQ = `（連鎖） | `bandwidth_x=`, `bandwidth_y=`, `anchor_bandwidths=(h_P, h_Q)` |
| `KPEN = 0`（既定） | `penalty_weight=0`（flexpyequate の既定は 1） |
| `kernel = "logistic"` / `"uniform"` | `kernel="logistic"` / `"uniform"` |
| `DS = TRUE` | `bandwidth_method="double_smoothing"` |
| `CV = TRUE` | `bandwidth_method="cross_validation"` |
| `getEq(k)`, `k@equating` | `result.equated`, `result.table` |
| `getSee(k)` | `result.see` |
| `k@h` | `result.bandwidth_x`, `result.bandwidth_y` |
| `k@PRE` | `result.percent_relative_error` |
| `k@equating` の線形関数と SEED | `kernel_equate(..., linear=True)` と `result.standard_error_of_difference(linear_result)` |
| `SNSequate::ker.eq(scores, kert = "gauss", ...)` | `kernel_equate(...)` |
| `SNSequate::bandwidth(scores, kert = , degree = , Kp = 1)` | `penalty_bandwidth(smooth_x)`、または `result.bandwidth_x` |

## 標準誤差と評価

| R（`equate`） | flexpyequate |
|---|---|
| `equate(..., verbose = TRUE)$concordance$se` | `equate(..., standard_error="analytic").see` |
| `bootstrap(x, y, type = , reps = 2000)` | `equate(x, y, method=..., standard_error=Bootstrap(rng=1, n_replications=2000))` |
| `bootstrap(..., crit = criterion)` | `Bootstrap(rng=1, criterion=criterion)`; `result.bootstrap_bias`, `result.bootstrap_rmse` |
| `bootstrap(x, y, args = list(2 つの手法), eqs = TRUE)` と、差の標準偏差 | `standard_error_of_difference(x, y, methods=(a, b), standard_error=Bootstrap(rng=1))` |
| `composite(list(eq1, eq2), wc = weights)` | `average_equatings([eq1, eq2], weights=weights)` |
| `composite(list(identity, eq), wc = c(w, 1 - w))` | `equate(..., identity_weight=w)` |
| `equate(equate(x, y)$concordance$yx, y = equate(y, z))` | `compose_equatings([equate(x, y), equate(y, z)])` |

2 つのプログラムのブートストラップ標準誤差の一致は統計的なもので、数値の一致ではない。乱数生成器が違うため
である。

## R にないもの

次のものは 4 つのパッケージに対応する機能がなく、理論値と人工データで確かめている。

- 名目重み平均等化、円弧等化、`identity_weight` を使うときの解析的な標準誤差
- 2 つの手法の差の解析的な標準誤差（`standard_error_of_difference()` の既定
  `standard_error="analytic"`）
- `population_invariance()`（参照値は R で式を書き起こして計算した）
- `dirichlet_process_equate()` と `latent_equate()`

## flexpyequate にないもの

R のパッケージのオプションのうち、名目重み法の線形版、`composite()` の対称な重み、`equate` の事前平滑化
モデルの表の列 CR と GM、3 次スプラインによる事後平滑化、Epanechnikov カーネルと適応的カーネルはない。
全体は [機能一覧](features.ja.md#未対応) を参照。
