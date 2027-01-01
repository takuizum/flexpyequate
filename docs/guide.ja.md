# ユーザーガイド

[English](guide.md) | 日本語

flexpyequate で得点分布を作り、等化し、結果を読む手順をまとめる。このページのコード例は上から順に 1 つの
スクリプトとして実行できる。関数ごとの引数は [API リファレンス](reference.ja.md)、定義と式は
[理論](theory.ja.md) を参照。

1. [準備とデータ](#1-準備とデータ)
2. [得点分布](#2-得点分布)
3. [等価群](#3-等価群)
4. [結果を読む](#4-結果を読む)
5. [単一群](#5-単一群)
6. [アンカーテストつき非等価群](#6-アンカーテストつき非等価群)
7. [等化の標準誤差](#7-等化の標準誤差)
8. [対数線形モデルによる事前平滑化](#8-対数線形モデルによる事前平滑化)
9. [カーネル等化](#9-カーネル等化)
10. [ベイズ・ノンパラメトリック等化](#10-ベイズノンパラメトリック等化)
11. [等化関数の評価](#11-等化関数の評価)
12. [エラーと警告](#12-エラーと警告)
13. [R パッケージとの違い](#13-r-パッケージとの違い)

## 1. 準備とデータ

flexpyequate に設定は要らない。乱数を使う関数は `rng`（`numpy.random.Generator` または整数のシード）を
受け取るので、結果を再現できる。

例にはシミュレーションで作った正答数得点を使う。データの集め方（デザイン）は 3 通りあり、それぞれに
データを用意する。

- **等価群**: 同じ母集団から無作為に分けた 2 群の一方が X 版、他方が Y 版を受ける。
- **単一群**: 同じ受検者が両方の版を受ける。
- **アンカーテストつき非等価群**: 能力が異なるかもしれない 2 群が、それぞれ 1 つの版と共通のアンカーテストを
  受ける。

```python
import warnings

import numpy as np

import flexpyequate as fe
from flexpyequate import errors

rng = np.random.default_rng(20261127)


def simulate_scores(ability, n_items, difficulty):
    """難しさが同じ n_items 項目の正答数得点。"""
    p = 1.0 / (1.0 + np.exp(-(ability - difficulty)))
    return rng.binomial(n_items, p)


# 等価群: 各版 2000 人、40 項目。Y 版のほうがやさしい。
x_scores = simulate_scores(rng.normal(0.0, 1.0, 2000), 40, 0.0)
y_scores = simulate_scores(rng.normal(0.0, 1.0, 2000), 40, -0.3)

# 単一群: 1500 人が両方の版を受ける。
ability = rng.normal(0.0, 1.0, 1500)
both_x = simulate_scores(ability, 40, 0.0)
both_y = simulate_scores(ability, 40, -0.3)

# アンカーテスト: 母集団 P が X 版、母集団 Q（能力が高い）が Y 版を受ける。
# 各版に固有の項目が 30、両群に共通のアンカー項目が 10。
ability_p = rng.normal(0.0, 1.0, 2000)
ability_q = rng.normal(0.3, 1.0, 1600)
x_unique = simulate_scores(ability_p, 30, 0.0)
x_anchor = simulate_scores(ability_p, 10, 0.0)
y_unique = simulate_scores(ability_q, 30, -0.2)
y_anchor = simulate_scores(ability_q, 10, 0.0)
```

## 2. 得点分布

等化の関数はどれも、生データではなく得点分布を受け取る。得点分布は、等間隔で増加する**とりうる得点**と、
それぞれの度数の組である。誰も取らなかった得点も、度数 0 として分布に含める。

### 1 つの得点: `ScoreDistribution`

`from_scores` は受検者ごとの得点を集計する。とりうる得点は `score_range`（最低点と最高点。間隔は
`increment` で、既定は 1）か `scores` で指定する。どちらも指定しないと観測された範囲を使うので、観測された
最低点より下と最高点より上のとりうる得点は分布に入らない。

```python
x = fe.ScoreDistribution.from_scores(x_scores, score_range=(0, 40))
y = fe.ScoreDistribution.from_scores(y_scores, score_range=(0, 40))
print(x)
# ScoreDistribution(scores=0..40 by 1, n=2000, mean=19.8150, sd=8.8167)
```

`from_frequencies` は度数表から作る。等間隔であれば、得点は整数でなくてよい。

```python
half_points = fe.ScoreDistribution.from_frequencies(
    scores=[0.0, 0.5, 1.0, 1.5, 2.0], frequencies=[3, 8, 12, 9, 4]
)
half_points.increment  # 0.5
```

欠測値は扱えない。分布を作る前に除いておく。

分布からはモーメント、パーセンタイル順位、パーセンタイルが得られる。

```python
x.n_scores, x.n  # とりうる得点の数、標本サイズ
x.mean, x.sd(), x.variance()  # 母集団形（N で割る）
x.sd(ddof=1)  # 標本形（N - 1 で割る）
x.skewness, x.kurtosis  # 尖度は正規分布で 3
x.probabilities, x.cumulative  # 相対度数と累積相対度数

x.percentile_rank([20, 20.5])  # 0〜100。とりうる得点の間の値でもよい
x.percentile([25, 50, 75])  # 逆関数: パーセンタイル順位に対応する得点
x.to_frame().head()  # score, frequency, probability, cumulative, percentile_rank
```

パーセンタイル順位は Kolen & Brennan (2014) の定義に従う。とりうる得点 $x_j$ は区間
$[x_j - \delta/2,\ x_j + \delta/2)$ を代表し（$\delta$ は得点の刻み幅）、受検者はその区間に一様に分布すると
みなす。したがって、とりうる得点でのパーセンタイル順位は、その得点より下の割合に、その得点の割合の半分を
足したものになる。`percentile` はその逆関数である。度数 0 のために累積分布が平らな区間では、その区間の
中点（Kolen & Brennan の上側・下側パーセンタイルの平均）を返す。

### 2 つの得点: `BivariateScoreDistribution`

同じ受検者に 2 つの得点があるとき、その同時分布を `BivariateScoreDistribution` で表す。単一群（X 版と
Y 版）とアンカーテスト（1 つの版とアンカー）で使う。

```python
xy = fe.BivariateScoreDistribution.from_scores(both_x, both_y, x_range=(0, 40), y_range=(0, 40))
print(xy)
# BivariateScoreDistribution(x=0..40, y=0..40, n=1500, correlation=0.8832)

xy.x, xy.y  # 2 つの周辺分布（ScoreDistribution）
xy.correlation, xy.covariance()
xy.frequencies.shape  # (41, 41): 行が X の得点、列が Y の得点
xy.to_frame().head()  # 縦持ち: x_score, y_score, frequency, probability
```

アンカーテストでは、版を第 1 変数、**アンカーを第 2 変数**にする。

```python
# 外部アンカー: アンカー項目は版の得点に含めない。
xa = fe.BivariateScoreDistribution.from_scores(x_unique, x_anchor, x_range=(0, 30), y_range=(0, 10))
ya = fe.BivariateScoreDistribution.from_scores(y_unique, y_anchor, x_range=(0, 30), y_range=(0, 10))

# 内部アンカー: アンカー項目も合計得点に含める。
xa_internal = fe.BivariateScoreDistribution.from_scores(
    x_unique + x_anchor, x_anchor, x_range=(0, 40), y_range=(0, 10)
)
ya_internal = fe.BivariateScoreDistribution.from_scores(
    y_unique + y_anchor, y_anchor, x_range=(0, 40), y_range=(0, 10)
)
```

2 元の度数表から作るときは
`BivariateScoreDistribution.from_frequencies(x_scores=..., y_scores=..., frequencies=...)` を使う。

## 3. 等価群

`equate(x, y, method=...)` は X 版を Y 版の尺度に等化する。デザインは渡したものから決まり、
`ScoreDistribution` を 2 つ渡すと等価群になる。

| `method` | 等化関数 |
|---|---|
| `"identity"` | $e_Y(x) = x$ |
| `"mean"` | $e_Y(x) = x - \mu_X + \mu_Y$ |
| `"linear"` | $e_Y(x) = \dfrac{\sigma_Y}{\sigma_X}(x - \mu_X) + \mu_Y$ |
| `"equipercentile"`（既定） | $e_Y(x) = Q^{-1}(P(x))$ |

$\mu$ と $\sigma$ は平均と標準偏差、$P$ は X 版のパーセンタイル順位関数、$Q^{-1}$ は Y 版の
パーセンタイル関数である（2 節）。

```python
mean = fe.equate(x, y, method="mean")
linear = fe.equate(x, y, method="linear")
equipercentile = fe.equate(x, y, method="equipercentile")

print(linear)
# EquatingResult(method='linear', design='equivalent_groups', slope=0.985374, intercept=2.888805, n_scores=41)
mean.slope, mean.intercept  # 傾きは 1、切片は平均の差
```

線形等化の標準偏差は、既定では Kolen & Brennan と同じ母集団形（$N$ で割る）である。`ddof=1` にすると
R `equate` と同じ標本形（$N - 1$ で割る）になる。

```python
linear_sample = fe.equate(x, y, method="linear", ddof=1)
```

## 4. 結果を読む

`equate()` は `EquatingResult` を返す。

```python
equipercentile.table.head()  # 換算表: score（X 版）と equated（Y 版での対応値）
equipercentile.scores, equipercentile.equated  # 同じ 2 列を配列で

# X 版の任意の得点を等化する。とりうる得点の間の値でもよい。
equipercentile.transform([19.5, 20.0])

# X、Y、等化後の X 得点の平均・標準偏差・歪度・尖度
print(equipercentile.moments)
#               mean        sd  skewness  kurtosis
# x        19.815000  8.816676 -0.031222  2.182716
# y        22.414000  8.687727 -0.165331  2.257228
# equated  22.413024  8.682557 -0.164098  2.253566
```

等化がうまくいっていれば、`moments` の `equated` の行は `y` の行に近い。等化後の X 版の得点が Y 版の
得点と同じように分布するということである。平均等化は平均だけ、線形等化は平均と標準偏差を合わせる。
等パーセンタイル等化は、得点が離散であることが許す範囲で分布全体を合わせる。

そのほかの属性は、結果がどう求められたかを示す。

| 属性 | 内容 |
|---|---|
| `method`、`design` | 手法と、`"equivalent_groups"`・`"single_group"`・`"nonequivalent_groups"` のいずれか |
| `x`、`y` | 等化した `ScoreDistribution` |
| `slope`、`intercept` | 線形の手法の係数。等パーセンタイルの手法では `None` |
| `ddof` | 使った `ddof` |
| `see`、`standard_error_method` | 標準誤差と、その求め方（7 節）。求めなかったときは `None` |
| `n_replications`、`bootstrap_mean`、`bootstrap_bias`、`bootstrap_rmse` | ブートストラップ標本の数と、標本全体での平均、偏り、平均二乗誤差の平方根（7 節、11 節）。ブートストラップを使わなかったときは `None` |
| `method_options` | 手法を指定したオブジェクト（`CircleArc`、`NominalWeights`、`LevineObserved`、`LevineTrue`）。オプションのない手法では `None` |
| `details` | その手法が使った値。手法ごとのオブジェクトに入る（6 節）: 合成母集団の重み、回帰係数、合成母集団でのモーメント、アンカーの分布、円弧の点。そうした値のない手法では `None` |
| `identity_weight` | 恒等関数と平均したときの、恒等関数の重み（6 節）。それ以外では `None` |

等パーセンタイル等化の `transform` は、X 版の最低のとりうる得点より刻み幅の半分を超えて低い得点に
パーセンタイル順位 0 に対応する Y 版の値を、最高のとりうる得点より刻み幅の半分以上高い得点に
パーセンタイル順位 100 に対応する値を返す。

## 5. 単一群

`BivariateScoreDistribution` を 1 つだけ渡し、`y` は渡さない。2 つの周辺分布を、等価群と同じ 4 つの手法で
等化する。

```python
single = fe.equate(xy, method="equipercentile")
single.design  # 'single_group'
single_linear = fe.equate(xy, method="linear")
single_linear.slope, single_linear.intercept
```

等化関数は、等価群の場合とまったく同じように周辺分布から計算する。同時分布が効くのは標準誤差（7 節）で
ある。2 つの得点が同じ受検者のものだからである。

## 6. アンカーテストつき非等価群

`BivariateScoreDistribution` を 2 つ渡す。1 つめは X 版を受けた母集団での X 版とアンカー、2 つめは Y 版を
受けた母集団での Y 版とアンカーである。アンカーのとりうる得点は両方で同じでなければならない。

| `method` | 種類 | `synthetic_weight` を使う |
|---|---|---|
| `"tucker"` | 線形 | はい |
| `LevineObserved(anchor=...)` | 線形 | はい |
| `LevineTrue(anchor=...)` | 線形 | いいえ |
| `"braun_holland"` | 線形 | はい |
| `"chained_linear"` | 線形 | いいえ |
| `"frequency_estimation"` | 等パーセンタイル | はい |
| `"chained_equipercentile"` | 等パーセンタイル | いいえ |
| `"nominal_weights"` または `NominalWeights(...)` | 平均（小さい標本向け） | はい |
| `"circle_arc"` または `CircleArc(...)` | 円弧（小さい標本向け） | 中間点の手法による |

オプションのない手法は文字列で指定する。オプションのある手法はオブジェクトで指定する
（`fe.LevineObserved`、`fe.LevineTrue`、`fe.NominalWeights`、`fe.CircleArc`）。`"nominal_weights"` と
`"circle_arc"` は、既定のオプションのオブジェクトの短縮形である。手法が使った値は結果の `details` に入る。

### 線形の手法

Tucker 法、Levine の観測得点法、Braun–Holland 法は、2 つの母集団を重み $w_1$（X 版を受けた母集団）と
$w_2 = 1 - w_1$ で混ぜた**合成母集団**で線形等化を行う。重みの既定は標本サイズに比例する値で、
`synthetic_weight` で $w_1$ を指定できる。

```python
tucker = fe.equate(xa, ya, method="tucker")
tucker.slope, tucker.intercept
tucker.details.synthetic_weight  # 2000 / (2000 + 1600)
tucker.details.gamma  # (gamma_1, gamma_2): 版の得点のアンカー得点への回帰係数
print(tucker.details.synthetic_moments)  # 合成母集団での X・Y の平均と標準偏差
#         mean        sd
# x  15.719047  6.693560
# y  17.697187  6.407046

# X 版を受けた母集団を合成母集団にする:
tucker_p = fe.equate(xa, ya, method="tucker", synthetic_weight=1.0)
```

Levine の方法では、アンカーが得点に含まれるかどうかを指定する必要があるので、オブジェクトで指定する:
`fe.LevineObserved(anchor=...)` と `fe.LevineTrue(anchor=...)`。アンカー項目が合計得点に含まれるとき
（第 1 変数がアンカーを含むとき）は `anchor="internal"`、アンカーを別に採点するときは
`anchor="external"` とする。

```python
levine = fe.equate(xa, ya, method=fe.LevineObserved(anchor="external"))
levine_internal = fe.equate(xa_internal, ya_internal, method=fe.LevineObserved(anchor="internal"))
levine_true = fe.equate(xa, ya, method=fe.LevineTrue(anchor="external"))
levine.method, levine.method_options  # 'levine_observed', LevineObserved(anchor='external')
```

Braun–Holland 法は、頻度推定法（後述）の合成分布から X と Y の平均と標準偏差を求めて線形等化を行う。
連鎖線形等化は、第 1 の母集団で X をアンカーに、第 2 の母集団でアンカーを Y に等化する。合成母集団は
使わない。

```python
braun_holland = fe.equate(xa, ya, method="braun_holland")
chained_linear = fe.equate(xa, ya, method="chained_linear")
```

### 等パーセンタイルの手法

頻度推定法（事後層化）は、アンカー得点を与えたときの各版の得点分布が 2 つの母集団で同じであると仮定して、
合成母集団での X と Y の分布を推定し、それらを等パーセンタイル法で等化する。連鎖等パーセンタイル等化は、
第 1 の母集団で X をアンカーに、第 2 の母集団でアンカーを Y に等化する。

```python
frequency_estimation = fe.equate(xa, ya, method="frequency_estimation")
frequency_estimation.x  # 合成母集団での X の分布
frequency_estimation.details.synthetic_moments

chained = fe.equate(xa, ya, method="chained_equipercentile")
chained.details.anchor_distributions  # 2 つの母集団でのアンカーの分布
```

頻度推定法では、結果の `x` と `y` は合成分布である（総度数は $N_1 + N_2$）。アンカーテストを使う
そのほかの手法では、X 版を受けた母集団での X 版と、Y 版を受けた母集団での Y 版である。

頻度推定法と Braun–Holland 法では、どのアンカー得点も両方の母集団で観測されている必要がある。一方の
母集団でしか観測されなかったアンカー得点があると、他方の母集団のその部分を除いて計算し、
`SparseDataWarning` を出す。同時分布を事前平滑化すれば（8 節）これは起こらない。等パーセンタイルの手法では
もともと事前平滑化するのが普通である。

### 小さい標本向けの手法

標本が小さいときは、データに細かく合わせる手法より、推定するものが少ない手法のほうがよいことがある。
そうした手法が 3 つある。

- **名目重み平均等化**（Babcock, Albano & Raymond, 2012）は、Tucker 法の平均等化で、回帰係数をテストの
  長さの比に置き換えたものである。分散も共分散も推定しない。テストの長さは得点の範囲から決めるか、
  `fe.NominalWeights(n_items_x=..., n_items_y=..., n_items_anchor=...)` で指定する。
- **円弧等化**（Livingston & Kim, 2009）は、3 つの点を通る円弧を等化関数にする。下端と上端の点はデータに
  よらない点（既定では得点の範囲の両端）で、中間点はデータから決まる点（X の平均と、その等化後の値）で
  ある。どのデザインでも使える。アンカーテストがあるときは、中間点を別の手法で求める。その手法を
  `fe.CircleArc(midpoint=...)` で指定する: `"nominal_weights"`、`"tucker"`、`"braun_holland"`、
  `"chained_mean"`、`"chained_linear"`、または `NominalWeights` か `LevineObserved` のオブジェクト。
  `arc="simplified"`（既定）と `arc="symmetric"` は、論文の 2 つの版である。
- **`identity_weight`** は、どの手法の等化関数も恒等関数と平均する: $w_I\,x + (1 - w_I)\,e_Y(x)$
  （Kim, von Davier & Haberman, 2008 の synthetic function）。

```python
nominal = fe.equate(xa, ya, method="nominal_weights")
nominal.details.n_items_x, nominal.details.n_items_y, nominal.details.n_items_anchor  # 30, 30, 10
# テストの長さが得点の範囲と違うとき:
lengths = fe.NominalWeights(n_items_x=30, n_items_y=30, n_items_anchor=10)
nominal_given = fe.equate(xa, ya, method=lengths)

arc = fe.equate(x, y, method="circle_arc")
arc.details.low_point, arc.details.midpoint, arc.details.high_point
arc.details.center, arc.details.radius
# 手法のオプションはオブジェクトで渡す: 対称版の円弧、下端を当て推量の得点に。
arc_symmetric = fe.equate(x, y, method=fe.CircleArc(arc="symmetric", low_point=(8, 8)))
# アンカーテストがあるときは、中間点を求める手法を指定する:
arc_anchor = fe.equate(xa, ya, method=fe.CircleArc(midpoint="chained_linear"))
arc_nominal = fe.equate(xa, ya, method=fe.CircleArc(midpoint=lengths))

# Tucker 法の関数と恒等関数の中間:
halfway = fe.equate(xa, ya, method="tucker", identity_weight=0.5)
halfway.slope, halfway.intercept  # 0.9786, 1.3255; Tucker: 0.9572, 2.6510
```

## 7. 等化の標準誤差

`standard_error=` を指定すると、X 版のとりうる得点ごとに等化の標準誤差を求める。`table` の列 `see` と
属性 `see` に入る。

```python
linear_se = fe.equate(x, y, method="linear", standard_error="analytic")
linear_se.table.head()  # score, equated, see
linear_se.see  # 同じものを配列で
```

選択肢は 3 つある。

- `"analytic"`: 分布を仮定しないデルタ法。線形の手法では観測された分布の 3 次・4 次のモーメントを使う。
  等価群の等パーセンタイル等化では Lord (1982) の式である。
- `"analytic_normal"`: 得点が（2 変量）正規分布に従うと仮定したデルタ法。平均・分散・共分散だけで決まる
  手法で使える。
- `fe.Bootstrap(rng=..., n_replications=1000)`: 各標本の受検者を復元抽出し、ブートストラップ標本ごとに等化して、等化後得点の標準偏差を
  とる。すべての手法で使え、`rng` が必要である。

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
| circle_arc（等価群） | あり | あり | あり |

「なし」の組み合わせを指定すると `SpecificationError` になる。

```python
normal_se = fe.equate(x, y, method="linear", standard_error="analytic_normal")
lord_se = fe.equate(x, y, method="equipercentile", standard_error="analytic")
tucker_se = fe.equate(xa, ya, method="tucker", standard_error="analytic")
single_se = fe.equate(xy, method="linear", standard_error="analytic")
```

ブートストラップはオブジェクト `fe.Bootstrap(rng=..., n_replications=...)` で指定する。`rng` は
`numpy.random.Generator` か整数のシードで、`n_replications` の既定は 1000 である。例では実行を速くする
ために回数を減らしている。

```python
boot = fe.equate(
    x, y, method="equipercentile", standard_error=fe.Bootstrap(rng=1, n_replications=200)
)
boot.see  # ブートストラップ標準誤差
# 'bootstrap' と、標準誤差のもとになった標本の数
boot.standard_error_method, boot.n_replications
boot.bootstrap_mean - boot.equated  # 等化関数の偏りの推定値

chained_boot = fe.equate(
    xa,
    ya,
    method="chained_equipercentile",
    standard_error=fe.Bootstrap(rng=np.random.default_rng(2), n_replications=200),
)
arc_se = fe.equate(x, y, method="circle_arc", standard_error="analytic")
```

同時分布では受検者（得点の組）を再抽出するので、2 つの得点の従属性は保たれる。等化できなかった
ブートストラップ標本（たとえば得点に分散がない標本）は除かれ、`SparseDataWarning` が出る。結果の
`n_replications` は実際に使った標本の数である。

3 つの選択肢はどれも、度数を観測値として扱う。事前平滑化した分布を `equate()` に渡した場合、標準誤差は
モデルを当てはめたことを考慮せず、総度数を標本サイズとして扱う。カーネル等化（9 節）の標準誤差は
事前平滑化を考慮する。

## 8. 対数線形モデルによる事前平滑化

`presmooth()` は分布に多項式対数線形モデル（Holland & Thayer, 2000）を当てはめ、当てはめた滑らかな分布を
返す。度数 $n_j$ の 1 つの得点に対し、当てはめた度数を $m_j$ とすると、モデルは次のとおり。

$$
\log m_j = \beta_0 + \sum_{i=1}^{C} \beta_i\, x_j^{\,i} .
$$

当てはめた分布は、観測された分布と総度数および 1 次から $C$ 次までのモーメントが等しい。`degree` が
$C$ である（既定 6）。

```python
smooth_x = fe.presmooth(x, degree=6)
smooth_y = fe.presmooth(y, degree=6)

smooth_x.distribution  # 平滑化後の ScoreDistribution
smooth_x.observed  # 平滑化した元の分布
smooth_x.terms  # ('x^1', 'x^2', 'x^3', 'x^4', 'x^5', 'x^6')
smooth_x.converged, smooth_x.n_iterations
print(smooth_x.fit_statistics)
# likelihood_ratio       45.554860
# pearson                45.597152
# freeman_tukey          44.287608
# degrees_of_freedom     34.000000
# n_parameters            7.000000
# log_likelihood       -133.625372
# aic                   281.250744
# bic                   320.457061
# caic                  327.457061
# dtype: float64
```

`fit_statistics` には尤度比・Pearson・Freeman–Tukey のカイ二乗とその自由度、3 つの情報量規準が入る。
対数尤度を $\ell$、母数の数を $p$（項と切片）、受検者数を $N$ として、

$$
\mathrm{AIC} = -2\ell + 2p, \qquad \mathrm{BIC} = -2\ell + p \log N, \qquad
\mathrm{CAIC} = -2\ell + p\,(1 + \log N) .
$$

### モデルを選ぶ

候補のモデルを当てはめて、`compare_presmoothing()` と `select_presmoothing()` に渡す。表はモデルごとに
1 行で、1 つ前のモデルがそのモデルに含まれるときは、1 つ前のモデルに対する検定（尤度比カイ二乗の差、
その自由度、p 値）も入る。

```python
models = [fe.presmooth(x, degree=degree) for degree in range(1, 9)]
comparison = fe.compare_presmoothing(models)  # モデルごとに 1 行
comparison[["n_parameters", "likelihood_ratio", "aic", "bic", "caic", "p_value"]]

chosen = fe.select_presmoothing(models, criterion="aic")
chosen.index, chosen.model  # 5、つまり次数 6 のモデル
# 3。BIC と CAIC は母数への罰則が大きい
fe.select_presmoothing(models, criterion="bic").index
fe.select_presmoothing(models, criterion="caic").index  # 3
# 1 つ前のモデルより有意によい最後のモデル:
stepwise = fe.select_presmoothing(models, criterion="likelihood_ratio", significance_level=0.05)
stepwise.index  # 5
```

`freeman_tukey_residuals` は、モデルが合わないところを示す。モデルが正しければ、残差はおよそ標準正規
分布に従う。多項式では追えない得点（多すぎる 0 点や、ある数の倍数など）には、**指示変数の項**を足せる。
`indicators` の要素 1 つが項 1 つで、得点 1 つか、項を共有する複数の得点を書く。自分だけの項を持つ得点
では当てはめた度数が観測度数に等しくなり、共有する項では合計が等しくなる。

```python
smooth_x.freeman_tukey_residuals  # とりうる得点ごとに 1 つ

# 0 点の項と、10・20・30 点が共有する項:
with_terms = fe.presmooth(x, degree=4, indicators=[0, (10, 20, 30)])
with_terms.terms  # ('x^1', 'x^2', 'x^3', 'x^4', 'x=0', 'x in {10, 20, 30}')
with_terms.distribution.frequencies[0], x.frequencies[0]  # 等しい
```

平滑化後の分布は `ScoreDistribution` なので、`equate()` に渡せる。

```python
smoothed_equipercentile = fe.equate(
    smooth_x.distribution, smooth_y.distribution, method="equipercentile"
)
```

### 同時分布

`BivariateScoreDistribution` では、`degree` は組 $(C_X, C_Y)$（既定 `(6, 6)`）で、`cross_terms` に
交差項 $x^a y^b$ のべき $(a, b)$ を並べる（既定 `[(1, 1)]`）。

$$
\log m_{jk} = \beta_0 + \sum_{i=1}^{C_X} \beta_{Xi}\, x_j^{\,i}
              + \sum_{i=1}^{C_Y} \beta_{Yi}\, y_k^{\,i}
              + \sum_{(a, b)} \beta_{ab}\, x_j^{\,a} y_k^{\,b} .
$$

このモデルは、2 つの周辺分布の $C_X$ 次・$C_Y$ 次までのモーメントと、交差項に対応する交差モーメント
$E[X^a Y^b]$ を保つ。項 $(1, 1)$ があれば相関が保たれる。`cross_terms` を空にすると、2 つの得点が独立な
モデルになる。

```python
xa_fit = fe.presmooth(xa, degree=(4, 3), cross_terms=[(1, 1)])
ya_fit = fe.presmooth(ya, degree=(4, 3), cross_terms=[(1, 1)])
xa_fit.terms  # ('x^1', 'x^2', 'x^3', 'x^4', 'y^1', 'y^2', 'y^3', 'x^1*y^1')
xy_fit = fe.presmooth(xy, degree=(4, 4))

# 事前平滑化した同時分布で頻度推定法と連鎖等化を行う:
smoothed_fe = fe.equate(xa_fit.distribution, ya_fit.distribution, method="frequency_estimation")
smoothed_chained = fe.equate(
    xa_fit.distribution, ya_fit.distribution, method="chained_equipercentile"
)
```

同時分布のモデルは、当てはめた分布の条件つきモーメントを観測分布のものと比べて確かめる。
`conditional_moments(given="y")` は、第 2 変数の得点ごとに、第 1 変数の度数、平均、分散、歪度、尖度を
返す。`given="x"` はその逆である。

```python
# アンカー得点ごとの X 版の得点（観測と当てはめ）:
xa_fit.observed.conditional_moments(given="y").head()
xa_fit.distribution.conditional_moments(given="y").head()
```

とりうる得点の数に対して高すぎる次数を指定すると `SpecificationError` になる。`max_iterations`（既定
100）回で収束しなかったときは `ConvergenceWarning` が出て、`converged` が `False` になる。

### 4 母数ベータ二項モデル

`presmooth_beta_binomial()` は、正答数得点を強真値モデルで平滑化する（Lord, 1965; Hanson, 1991）。
正答率の真の得点 $\tau$ は、$[0, 1]$ のなかの区間 $(l, u)$ の上で形状母数 $\alpha$、$\beta$ のベータ分布に
従い、$\tau$ を与えたときの $K$ 項目の得点は二項分布に従う。

$$
\Pr(X = i) = \int_l^u \Pr(X = i \mid \tau, k)\,
\frac{(\tau - l)^{\alpha - 1} (u - \tau)^{\beta - 1}}{(u - l)^{\alpha + \beta - 1} B(\alpha, \beta)}\, d\tau .
$$

4 つの母数はモーメント法で推定するので、当てはめた分布の平均、分散、歪度、尖度は観測分布のものに等しい。
とりうる得点は $0, 1, \dots, K$ でなければならない。

```python
beta_x = fe.presmooth_beta_binomial(x)
beta_y = fe.presmooth_beta_binomial(y)
beta_x.alpha, beta_x.beta  # 真の得点分布の形状母数
beta_x.lower, beta_x.upper  # 正答率の真の得点の下限と上限
beta_x.n_moments_fitted  # 4。4 つのモーメントを合わせられないときは 3
beta_x.true_score_moments  # 真の得点の平均、分散、歪度、尖度
beta_x.fit_statistics  # likelihood_ratio, pearson, freeman_tukey

beta_equipercentile = fe.equate(beta_x.distribution, beta_y.distribution, method="equipercentile")
```

4 つのモーメントから有効な解が得られないとき（$l < 0$ や $u > 1$ など）は、3 つのモーメントを合わせ、
尖度ができるだけ近くなるように $l$ を選ぶ。このとき `n_moments_fitted` は 3 になる。有効な解がまったく
なければ `SpecificationError` を送出する。

条件つき分布は、二項分布の代わりに、複合二項分布に対する Lord の 2 項近似にできる。Lord の $k$ を
`lord_k` で与えるか、得点の信頼性を与える（そこから $k$ を計算する）。KR-21 に等しい信頼性では $k = 0$、
それより高ければ $k > 0$ になる。それより低い信頼性は受けつけない。$k$ が大きいと、近似は一部の得点に
負の確率を与える。これも受けつけない。

```python
fe.presmooth_beta_binomial(x, lord_k=1.0)
fe.presmooth_beta_binomial(x, reliability=0.9).lord_k
```

結果は `BetaBinomialResult` で、`LoglinearResult` ではない。その `distribution` を `equate()` に渡す。
`kernel_equate()`、`compare_presmoothing()`、`select_presmoothing()` は対数線形モデルの当てはめだけを
受けつける。このモデルは最尤法で当てはめないので、`fit_statistics` に自由度と情報量規準はない。

## 9. カーネル等化

`kernel_equate()` は von Davier, Holland & Thayer (2004) のカーネル法である。離散分布をバンド幅 $h$ の
カーネルで、平均と分散を保ったまま連続化し、2 つの連続な分布関数を通じて X 版を Y 版に等化する。

$$
e_Y(x) = G_{h_Y}^{-1}\bigl(F_{h_X}(x)\bigr) .
$$

`presmooth()` の結果（`.distribution` ではなく `LoglinearResult` そのもの）を渡すと、標準誤差が当てはめた
モデルを考慮したものになる。分布をそのまま渡すこともでき、その場合は観測された分布として扱う。

```python
kernel = fe.kernel_equate(smooth_x, smooth_y)
print(kernel)
# KernelEquatingResult(design='equivalent_groups', kernel='gaussian', bandwidth_x=0.6253, bandwidth_y=0.6174, n_scores=41)

kernel.table.head()  # score, equated, see（等化の標準誤差）
kernel.bandwidth_x, kernel.bandwidth_y
kernel.transform([19.5, 20.0])
kernel.x_presmoothed, kernel.y_presmoothed  # True, True

unsmoothed = fe.kernel_equate(x, y)  # 観測された分布
```

`equate()` と違い、`kernel_equate()` は常に標準誤差（`see`）を返す。

### バンド幅

既定では、各バンド幅は von Davier et al. (2004) のペナルティを最小にする値である。ペナルティには 2 つの
項がある。第 1 項は、とりうる得点での連続化した密度を得点の確率に近づける。第 2 項（重みは
`penalty_weight`、既定 1）は、密度がそのまわりで U 字形になる得点を数える。`penalty_weight=0` で第 2 項を
外せる。`penalty_bandwidth()` は 1 つの分布のバンド幅だけを求める。

```python
fe.penalty_bandwidth(smooth_x)  # kernel.bandwidth_x と同じ値
first_term_only = fe.kernel_equate(smooth_x, smooth_y, penalty_weight=0.0)

# バンド幅を自分で指定する:
fixed = fe.kernel_equate(smooth_x, smooth_y, bandwidth_x=1.0, bandwidth_y=1.0)
```

`bandwidth_method` で、指定しなかったバンド幅の選び方を変えられる。

| `bandwidth_method` | 選び方 | カーネル |
|---|---|---|
| `"penalty"`（既定） | 上のペナルティを最小にする | すべて |
| `"rule_of_thumb"` | $h = 9\sigma / \sqrt{100 N^{2/5} - 81}$（Andersson & von Davier, 2014） | ガウス |
| `"double_smoothing"` | Häggström & Wiberg (2014) の二重平滑化の基準を最小にする | ガウス |
| `"cross_validation"` | R `kequate` の 1 個抜き基準を最小にする | ガウス |

```python
rule = fe.kernel_equate(smooth_x, smooth_y, bandwidth_method="rule_of_thumb")
double = fe.kernel_equate(smooth_x, smooth_y, bandwidth_method="double_smoothing")
cross = fe.kernel_equate(smooth_x, smooth_y, bandwidth_method="cross_validation")
rule.bandwidth_x, double.bandwidth_x, cross.bandwidth_x
```

`"rule_of_thumb"` はカウンターバランスデザインでは使えない。標準誤差は、どの選び方でも、選ばれた
バンド幅を固定値として扱う。

### カーネル

`kernel` は `"gaussian"`（既定）、`"logistic"`（標準ロジスティック分布）、`"uniform"`（$(-1/2, 1/2)$ 上の
一様分布）のいずれかである（Lee & von Davier, 2011）。

```python
logistic = fe.kernel_equate(smooth_x, smooth_y, kernel="logistic")
uniform = fe.kernel_equate(smooth_x, smooth_y, kernel="uniform")
```

一様カーネルでは、連続化した密度が台の外で 0 になり、バンド幅が得点の刻み幅より小さいときはとりうる得点の
間でも 0 になる。等化後の得点で Y 版の密度が 0 になるところでは、`see` は `nan` になる。

### 線形等化と 2 つの等化関数の差

`linear=True` はとても大きいバンド幅（標準偏差の 1000 倍）を使う。これでそのデザインの線形等化関数と
その標準誤差が得られる。バンド幅の指定や一様カーネルとは併用できない。

`standard_error_of_difference()` は、**同じ入力から**計算した 2 つの等化関数を比べ、その差と、差の標準誤差（SEED）を返す。差が
標準誤差に比べて小さければ、単純なほうの関数で足りるということである。

```python
kernel_linear = fe.kernel_equate(smooth_x, smooth_y, linear=True)
# score, difference（カーネル − 線形）, seed
kernel.standard_error_of_difference(kernel_linear).head()
```

### 診断

`percent_relative_error` は、等化後得点の 1 次から 10 次のモーメントを Y 版のモーメントと比べた相対誤差
（パーセント）である。`continuized` は、各版のとりうる得点での連続化した分布関数と密度を返す。

```python
kernel.percent_relative_error  # 添字はモーメントの次数 1..10
kernel.continuized.head()  # form, score, probability, cdf, density
```

### 他のデザイン

`kernel_equate()` は 6 つのデザインを扱う。1 変量の入力が 2 つなら等価群、同時分布が 1 つなら単一群で
ある。同時分布が 2 つのときは、デザインを指定しなければならない。

| `design` | 入力 |
|---|---|
| `"equivalent_groups"` | `x`: X 版、`y`: Y 版。独立な 2 つの標本 |
| `"single_group"` | `x`: 1 つの標本での (X, Y) の同時分布 |
| `"counterbalanced"` | `x`: X を先に受けた標本での (X, Y) の同時分布、`y`: Y を先に受けた標本での同じもの |
| `"chained"` | `x`: (X, アンカー) の同時分布、`y`: (Y, アンカー) の同時分布 |
| `"post_stratification"` | `"chained"` と同じ入力 |
| `"covariates"` | `x`: (X, 共変量の組み合わせの番号) の同時分布、`y`: Y についての同じもの。[下記](#アンカーテストの代わりに共変量を使う)を参照 |

```python
single_kernel = fe.kernel_equate(xy_fit)  # 単一群

chained_kernel = fe.kernel_equate(xa_fit, ya_fit, design="chained")
post_kernel = fe.kernel_equate(xa_fit, ya_fit, design="post_stratification")
post_kernel.synthetic_weight  # X を受けた母集団の重み。synthetic_weight= で指定できる

chained_kernel.anchor_distributions  # 2 つの母集団でのアンカーの分布
chained_kernel.anchor_bandwidths  # そのバンド幅。anchor_bandwidths= で指定できる
chained_kernel.chain_percent_relative_error.head()  # 列は x_to_anchor, anchor_to_y

# 連鎖と事後層化、カーネルと線形を比べる:
chained_kernel.standard_error_of_difference(post_kernel).head()
post_linear = fe.kernel_equate(xa_fit, ya_fit, design="post_stratification", linear=True)
post_kernel.standard_error_of_difference(post_linear).head()
```

連鎖等化にはリンクが 2 つ（X からアンカー、アンカーから Y）あるので、相対誤差は
`chain_percent_relative_error` で見る。連鎖等化で `percent_relative_error` を使うと `SpecificationError` に
なる。事後層化では、観測されたアンカー得点がすべて両方の母集団にある必要がある。事前平滑化した同時分布なら
この条件を満たす。満たさないときは `SpecificationError` になる。

カウンターバランスデザインでは、どちらの標本も両方の版を、逆の順序で受ける。X と Y の得点の確率は
2 つの標本の重みつき平均で、`counterbalance_weights=(w_X, w_Y)` は X を先に受けた標本の重みである
（既定 `(0.5, 0.5)`）。

```python
ability_1 = rng.normal(0.0, 1.0, 1000)
ability_2 = rng.normal(0.0, 1.0, 1000)
x_first = fe.BivariateScoreDistribution.from_scores(
    simulate_scores(ability_1, 40, 0.0),
    simulate_scores(ability_1, 40, -0.3),
    x_range=(0, 40),
    y_range=(0, 40),
)
y_first = fe.BivariateScoreDistribution.from_scores(
    simulate_scores(ability_2, 40, 0.0),
    simulate_scores(ability_2, 40, -0.3),
    x_range=(0, 40),
    y_range=(0, 40),
)
x_first_fit = fe.presmooth(x_first, degree=(4, 4))
y_first_fit = fe.presmooth(y_first, degree=(4, 4))

counterbalanced = fe.kernel_equate(x_first_fit, y_first_fit, design="counterbalanced")
# 各版を、その版を先に受けた標本だけから求める:
first_only = fe.kernel_equate(
    x_first_fit, y_first_fit, design="counterbalanced", counterbalance_weights=(1.0, 0.0)
)
```

### アンカーテストの代わりに共変量を使う

能力の違う 2 つの群は、得点と関係のある共変量（成績、以前のテストの得点、教育の種類など）が両方の群で
観測されていれば、アンカーテストがなくても等化できる。これが共変量つき非等価群デザインである
（Wiberg & Bränberg, 2015）。共変量を与えたときの各版の分布が 2 つの母集団で同じである、と仮定する。
事後層化の仮定で、アンカー得点の役割を共変量が担う。

入力は、アンカーテストのデザインと同じく 2 つの同時分布である。ただし 2 番目の変数は**共変量の値の
組み合わせの番号**とする。番号はラベルにすぎない。

```python
def simulate_covariates(mean_ability, n, school_shares):
    """能力、成績（1〜4、順序つき）、学校の種類（0〜2、名義）。"""
    ability = rng.normal(mean_ability, 1.0, n)
    grade = np.clip(np.round(2.5 + 0.9 * ability + rng.normal(0.0, 0.8, n)), 1, 4).astype(int)
    school = rng.choice(3, size=n, p=school_shares)
    return ability, grade, school


ability_p2, grade_p, school_p = simulate_covariates(0.0, 2000, [0.5, 0.3, 0.2])
ability_q2, grade_q, school_q = simulate_covariates(0.3, 1800, [0.3, 0.3, 0.4])
score_p = simulate_scores(ability_p2 + 0.2 * (school_p - 1), 40, 0.0)
score_q = simulate_scores(ability_q2 + 0.2 * (school_q - 1), 40, -0.3)

# 共変量の値の組み合わせごとに番号を 1 つ。2 つの標本で同じつけ方にする。
combination_p = 3 * (grade_p - 1) + school_p
combination_q = 3 * (grade_q - 1) + school_q
xc = fe.BivariateScoreDistribution.from_scores(
    score_p, combination_p, x_range=(0, 40), y_range=(0, 11)
)
yc = fe.BivariateScoreDistribution.from_scores(
    score_q, combination_q, x_range=(0, 40), y_range=(0, 11)
)
```

事前平滑化には、得点ではない 2 番目の変数のためのモデルが要る。`additional_terms=` は、同時分布の
対数線形モデルに任意の項を足す。項ごとに、各セルでの項の値を並べた配列を与える。これを与えると 2 番目の
次数を 0 にでき、番号のべきを入れずにすむ。ここでのモデルは、得点のべき 4 つ、成績のべき 2 つ、学校の
種類の指示変数、得点と成績の積、得点と学校の種類の積からなる。

```python
# 組み合わせ 0〜11 の成績と学校の種類
grade_of = np.repeat([1.0, 2.0, 3.0, 4.0], 3)
school_of = np.tile([0, 1, 2], 4)


def covariate_terms(scores):
    """モデルの項。項ごとに、形 (得点, 組み合わせ) の配列を 1 つ。"""
    score = scores[:, None] / scores.max()
    ones = np.ones((scores.size, 1))
    terms = {
        "grade": ones * grade_of,
        "grade^2": ones * grade_of**2,
        "score:grade": score * grade_of,
    }
    for level in (1, 2):
        indicator = (school_of == level).astype(float)
        terms[f"school={level}"] = ones * indicator
        terms[f"score:school={level}"] = score * indicator
    return terms


xc_fit = fe.presmooth(
    xc, degree=(4, 0), cross_terms=(), additional_terms=covariate_terms(xc.x_scores)
)
yc_fit = fe.presmooth(
    yc, degree=(4, 0), cross_terms=(), additional_terms=covariate_terms(yc.x_scores)
)
xc_fit.terms
```

```text
('x^1', 'x^2', 'x^3', 'x^4', 'grade', 'grade^2', 'score:grade', 'school=1', 'score:school=1', 'school=2', 'score:school=2')
```

```python
covariate_kernel = fe.kernel_equate(xc_fit, yc_fit, design="covariates")
covariate_kernel.synthetic_weight  # X 版を受けた母集団の重み
covariate_kernel.table.head(3)  # score、equated、see
```

ほかのデザインと同じ選択肢（カーネル、バンド幅、`linear=True`、`standard_error_of_difference()`）が
使える。一方の母集団に現れる共変量の組み合わせは、もう一方にも現れなければならない。事前平滑化をすれば
そうなる。共変量が多いと組み合わせごとの人数が少なくなるので、共変量を少なくするか、水準をまとめる。

## 10. ベイズ・ノンパラメトリック等化

等価群を、得点分布のベイズ・ノンパラメトリックモデルで等化する関数が 2 つある。どちらも、点推定だけでなく
等化後得点の事後分布を返す。CRAN の R パッケージには、どちらにも対応する実装がない。

### 独立なディリクレ過程

`dirichlet_process_equate()` は Karabatsos & Walker (2009) の IDP モデルを実装している。2 つのフォームの
分布関数に、独立なディリクレ過程の事前分布 $F_X \sim \mathrm{DP}(m_X, G_{0X})$、
$F_Y \sim \mathrm{DP}(m_Y, G_{0Y})$ を置く。基準分布 $G_0$ は分布についての事前の見込みで、精度 $m$ は
その見込みが観測何個ぶんに当たるかを表す。大きさ $n$ の標本の経験分布関数を $\hat F$ とすると

$$
F(t) \mid \text{データ} \sim \mathrm{Beta}\bigl(m G_0(t) + n \hat F(t),\;
m [1 - G_0(t)] + n [1 - \hat F(t)]\bigr)
$$

で、等化関数は $e_Y(x) = F_Y^{-1}(F_X(x))$ である。精度と基準分布に既定値はない。

```python
idp = fe.dirichlet_process_equate(
    x,
    y,
    precision_x=5.0,
    precision_y=5.0,
    base_x=fe.NormalBase.from_distribution(x),
    base_y=fe.NormalBase.from_distribution(y),
)
idp.table  # score, equated（事後平均）, median, lower, upper
idp.posterior_cdf(20.0, [18.0, 20.0, 22.0])  # Pr(得点 20 の等化後得点 <= 値 | データ)
idp.scores, idp.equated  # 配列。ほかの結果と同じ
idp.transform([20.0, 20.5])  # 任意の得点での事後平均
```

`equated` は事後平均で、論文の点推定に当たる。事後中央値と等裾の信用区間（`credible_level`、既定 0.95）は
追加したものである。乱数は使わない。等化後得点の事後分布関数 $\Pr(e_Y(x) \le y \mid \text{データ})$ を
数値積分で計算し、`posterior_cdf()` がそれを返す。この関数は、フォーム Y の観測得点で跳び、そのあいだは
連続である（連続の部分は基準分布から来る）。

`transform()` は、フォーム X の任意の得点での事後平均を返す。とりうる得点では `equated` に一致する。
とりうる得点のあいだでは、観測された分布関数は一定で、動くのは基準分布だけである。したがって、ほかの結果の
ようなパーセンタイル順位による補間ではない。この関数は観測された得点で跳び、精度が小さいとほぼ階段関数になる。
1 つの値につき 1 回の数値積分が要る（約 0.1 秒）。

`NormalBase(mean, sd)` は正規分布。`UniformMixtureBase(scores, probabilities)` は、とりうる得点のそれぞれを、
両側に増分の半分ずつの区間の上に一様に広げる。どちらにも `from_distribution()` があり、
`ScoreDistribution` のモーメントまたは相対度数を取る。精度が大きいときは、基準分布の選び方で結果が決まる
（論文の定理 1）。正規分布なら線形等化（2 つの標準偏差が等しければ平均等化）に、一様分布の混合なら
等パーセンタイル等化に近づく。精度が 0 に近いときは、2 つの標本のベイズ流ブートストラップになる。

```python
fe.dirichlet_process_equate(
    x,
    y,
    precision_x=100.0,
    precision_y=100.0,
    base_x=fe.UniformMixtureBase.from_distribution(smooth_x.distribution),
    base_y=fe.UniformMixtureBase.from_distribution(smooth_y.distribution),
    credible_level=0.9,
).table
```

フォーム X のとりうる得点について、その得点以下（またはそれより上）に受験者がおらず事前確率もないと、
そこで $F_X$ は確実に 0（または 1）になり、等化後得点が定義できない。このとき `SpecificationError` になる。
端の得点が観測されていない標本から一様分布の混合を作ると、こうなる。上の例のように事前平滑化した分布を
使うか、正規分布の基準分布を使えば、こうならない。最高点と最低点では、精度が小さくても結果は基準分布の
裾に依存する。正規分布の基準分布では、そこで信用区間がフォーム Y の得点範囲の外に伸びることがある。結果を
その範囲で切ることはしない。

### 潜在変数の混合モデル

`latent_equate()` は Varas, González & Quintana (2020) のモデルを実装している。$C + 1$ 個のカテゴリを持つ
得点を、連続な潜在変数 $Z$ の区間とみなす。しきい値は固定で、$(-10, 10)$ の上に等間隔に置く（両端の区間は
無限に伸びる）。$Z$ は、ディリクレ過程による正規分布の混合に従う（成分は $C + 1$ 個で打ち切る）。フォーム
ごとに Gibbs サンプラーで当てはめる。抽出ごとに、2 つの潜在分布のあいだの等パーセンタイル関数
$\varphi = F_{Z_Y}^{-1} \circ F_{Z_X}$ を、フォーム X の各得点の潜在尺度の上の位置で評価する。

```python
with warnings.catch_warnings():
    # 呼び出し方を示すだけの短い実行。実際には既定の設定か、それより長くする。
    warnings.simplefilter("ignore", errors.ConvergenceWarning)
    latent = fe.latent_equate(x, y, rng=1, n_iterations=300, n_burn_in=150, thinning=1, n_chains=2)

latent.table[["score", "equated", "see"]]  # 得点の単位
latent.table[["latent_score", "latent_equated", "latent_see", "latent_lower", "latent_upper"]]
latent.table[["r_hat", "effective_sample_size"]]  # 収束診断
latent.x_probabilities  # フォーム X の得点の確率（当てはめ値）
latent.draws.shape  # (連鎖, 連鎖ごとの抽出, 得点)

latent.scores, latent.equated  # 配列。ほかの結果と同じ

fe.LatentPrior(beta_rate=10.0)  # ほかのハイパーパラメータ: latent_equate(..., prior=...)
```

| 列 | 意味 |
|---|---|
| `equated` | $\varphi$ の抽出がいちばん多く入る区間の、フォーム Y の得点。同数のときは小さいほうの得点 |
| `see` | フォーム Y の得点の単位の、等化の標準誤差。`latent_see` を得点の単位に直した値（潜在尺度の上で、1 カテゴリの幅は $20 / (C + 1)$）。論文にはない列 |
| `latent_score`, `latent_equated` | 潜在尺度の上での得点の位置と、そこでの $\varphi$ の抽出の平均 |
| `latent_see` | 抽出の標準偏差（潜在尺度）。論文の等化の標準誤差 |
| `latent_lower`, `latent_upper` | $\varphi$ の最高事後密度区間（潜在尺度。`credible_level`、既定 0.95） |
| `r_hat`, `effective_sample_size` | 抽出の $\hat R$（連鎖を半分に分けて計算）と有効標本サイズ。論文にはない列 |

- 2 つのフォームのとりうる得点の数は同じでなければならない。度数は整数でなければならない。
- `rng` は必須。同じシードなら同じ結果になる。
- 既定は 3 連鎖 × 6,000 反復で、最初の 3,000 を捨て、5 個ごとに 1 個を残す。論文のシミュレーション
  （60,000、30,000、25 個ごと）より少ないので、`r_hat` と `effective_sample_size` を確かめる。どこかの得点で
  `r_hat` が 1.1 を超えると `ConvergenceWarning` が出る。41 得点、フォームあたり 2,000 人では、既定の設定で
  1 分ほどかかる。
- `position="midpoint"`（既定）は得点をその区間の中点に置く。`position="left"` は左端に置く（論文に印刷されて
  いる式）。左端では、2 つの分布が同じとき、潜在の等化後得点が 2 つの得点の境界に乗り、`equated` はほぼ
  偶然で決まる。
- 等化後得点は、得点について単調に増えるとは限らない。
- サンプラーの 3 つのステップでは、論文の付録に印刷されている式ではなく、モデルの条件つき分布を使う
  （成分の平均の分散、成分の精度の更新、ディリクレ過程の精度の更新）。
- `LatentPrior` がハイパーパラメータを持つ。既定は論文の値（論文は $C_0$、引数では `beta_rate` に 2 と 10 の
  2 つの値を挙げており、既定は 2）。引数と論文の記号の対応は[リファレンス](reference.ja.md#latentprior)にある。
- 接頭辞のない列は、ほかの結果と同じく得点の単位の値である。潜在尺度の列は `latent_` で始まる。`equated` は
  `latent_equated` を別の尺度で表したものではない。`equated` は抽出がいちばん多く入る区間の得点で、
  `latent_equated` は抽出の平均である。得点の単位の区間はない。
- 表の列は、どれも結果の配列としても読める（`latent.see`、`latent.r_hat` など。列 `latent_score` は
  `latent_scores`）。`transform()` はない。モデルはとりうる得点について定義されていて、得点のあいだの値は
  潜在尺度の上に位置を持たない。

## 11. 等化関数の評価

### 2 つの手法の差

同じデータに 2 つの手法を当てはめると、等化関数が 2 つできる。その差が標本誤差より大きいかどうかは、
差の標準誤差（SEED）で判断する。2 つの推定値は同じ標本から求めたものなので、SEED は 2 つの等化の
標準誤差からは計算できない。`standard_error_of_difference()` にデータと 2 つの手法を渡す。

```python
seed = fe.standard_error_of_difference(x, y, methods=("linear", "equipercentile"))
seed.head(3)  # score、difference（1 つめ − 2 つめ）、seed
```

```text
   score  difference      seed
0    0.0    2.013805  0.491474
1    1.0    1.811680  0.510700
2    2.0    1.744170  0.465434
```

差が SEED の 2 倍以内に収まるところでは単純なほうの手法を選ぶ、という読み方がよく使われる。

```python
unclear = np.abs(seed["difference"]) < 2 * seed["seed"]
seed["score"][unclear].to_numpy()

anchor_seed = fe.standard_error_of_difference(xa, ya, methods=("tucker", "chained_linear"))
```

既定の `standard_error="analytic"` はデルタ法である。両方の手法が平均・分散・共分散を通してデータに
依存する場合（恒等、平均、線形、Tucker、Levine、連鎖線形、名目重み、円弧）と、等価群の
等パーセンタイル等化を恒等・平均・線形・円弧のどれかと比べる場合に使える。それ以外の組では
`Bootstrap` を渡す。同じブートストラップ標本を両方の手法で等化する。

```python
boot_seed = fe.standard_error_of_difference(
    xa,
    ya,
    methods=("frequency_estimation", "chained_equipercentile"),
    standard_error=fe.Bootstrap(rng=3, n_replications=200),
)
```

等パーセンタイル等化の SEED は、得点の確率についてのデルタ法（Moses & Zhang, 2011）で求める。分散は
7 節の Lord の式より少し小さくなる。
[`standard_error_of_difference`](reference.ja.md#standard_error_of_difference) を参照。

### ブートストラップの偏りと RMSE

規準の関数を与えると、`Bootstrap` は、ブートストラップ標本が平均して規準からどれだけ離れているか
（`bootstrap_bias`）と、平均二乗誤差の平方根（`bootstrap_rmse`）も返す。規準は、X 版のとりうる得点
ごとに 1 つの値を持つ配列である。与えなければ、標本全体から推定した関数が規準になる。

```python
criterion = equipercentile.equated
checked = fe.equate(
    x,
    y,
    method="linear",
    standard_error=fe.Bootstrap(rng=4, n_replications=200, criterion=criterion),
)
checked.bootstrap_bias  # ブートストラップ標本での平均 − 規準
checked.bootstrap_rmse  # 平均二乗誤差の平方根: 偏りと標準誤差を合わせたもの
```

### 母集団不変性

等化関数は、計算に使った受験者の集団に依存しないのが望ましい。これを調べるには、全体と部分集団の
それぞれで等化し、結果を `population_invariance()` に渡す。Dorans & Holland (2000) の、得点ごとの
RMSD と全体の REMSD が返る。どちらも、全体での Y 版の標準偏差を単位とする。ここでは部分集団を
無作為に半分ずつにしたので、値は小さい。

```python
group = rng.integers(0, 2, x_scores.size), rng.integers(0, 2, y_scores.size)
subgroups = [
    fe.equate(
        fe.ScoreDistribution.from_scores(x_scores[group[0] == g], score_range=(0, 40)),
        fe.ScoreDistribution.from_scores(y_scores[group[1] == g], score_range=(0, 40)),
        method="linear",
    )
    for g in (0, 1)
]
invariance = fe.population_invariance(linear, subgroups)
invariance.remsd  # 得点の範囲全体で 1 つの値
invariance.table.head(3)  # score、rmsd
invariance.weights  # X 版での部分集団の大きさの割合
```

既定では、部分集団の重みは X 版の受験者数に比例する。ほかの重みは `weights=` で指定する。結果は
`equate()` と `kernel_equate()` のどちらのものでもよい（等価群または単一群）。

### 平均と連鎖

`average_equatings()` は、X 版から Y 版への複数の関数の重みつき平均である。`compose_equatings()` は、
中間の版を通って関数を順に適用する。どちらも `CompositeEquatingResult` を返し、`scores`、`equated`、
`table`、`transform()` が使える。すべての成分が線形のときは `slope` と `intercept` も入る。

```python
average = fe.average_equatings([linear, equipercentile], weights=[0.5, 0.5])
average.table.head(3)
```

```python
z_scores = simulate_scores(rng.normal(0.0, 1.0, 2000), 40, 0.2)
z = fe.ScoreDistribution.from_scores(z_scores, score_range=(0, 40))
chain = fe.compose_equatings([linear, fe.equate(y, z, method="equipercentile")])
chain.transform([10.5, 20.0])  # X 版の得点に対応する Z 版の得点
fe.compose_equatings([linear, fe.equate(y, z, method="mean")]).slope
```

平均の重みは非負で、合計は 1 である。平均と連鎖の標準誤差は提供しない。

## 12. エラーと警告

例外と警告のクラスは `flexpyequate.errors` にある。

| クラス | 発生する場面 |
|---|---|
| `ScoreDistributionError` | 得点や度数が正しい分布にならない。得点が等間隔でない、度数が負、観測された得点がとりうる得点でない、観測が 1 つもない |
| `SpecificationError` | 引数どうし、または引数とデータが合わない。デザインに合わない手法、未知の選択肢、手法のオプションの指定漏れ、高すぎる次数、存在しない解析的な標準誤差 |
| `SparseDataWarning` | 計算の一部を、使えるデータだけで行った。一方の母集団でしか観測されなかったアンカー得点、等化できなかったブートストラップ標本 |
| `ConvergenceWarning` | 対数線形モデルによる事前平滑化が収束する前に止まった。または、`latent_equate()` の `r_hat` がどこかの得点で 1.1 を超えた |

エラーはすべて `FlexpyequateError` を、警告はすべて `FlexpyequateWarning` を継承する。2 つのエラー
クラスは `ValueError` でもある。

```python
try:
    fe.ScoreDistribution.from_frequencies(scores=[0, 1, 3], frequencies=[1, 2, 3])
except errors.ScoreDistributionError as error:
    print(error)
# scores must be equally spaced.

try:
    fe.equate(xy, method="equipercentile", standard_error="analytic")
except errors.SpecificationError as error:
    print(error)
# standard_error="analytic" is not available for method='equipercentile' with single group: Lord's (1982) formula assumes two independent samples. Use the bootstrap, standard_error=Bootstrap(rng=...).
```

データが疎なときの警告の小さな例を示す。第 2 の母集団にはアンカーで 0 点を取った人がいない。

```python
sparse_x = fe.BivariateScoreDistribution.from_frequencies(
    x_scores=range(3), y_scores=range(3), frequencies=[[2, 1, 0], [1, 3, 1], [0, 1, 2]]
)
sparse_y = fe.BivariateScoreDistribution.from_frequencies(
    x_scores=range(3), y_scores=range(3), frequencies=[[0, 2, 0], [0, 3, 2], [0, 1, 3]]
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fe.equate(sparse_x, sparse_y, method="frequency_estimation")
print(caught[0].category.__name__)
# SparseDataWarning
```

## 13. R パッケージとの違い

flexpyequate は R `equate`・`kequate`・`SNSequate`・`betafunctions` と照合しているが、これらのパッケージが公刊された式と
異なるところでは、公刊された式に従う。R の関数・引数と flexpyequate の対応は
[R ユーザーのために](r-users.ja.md) に、違いの全体と実測した大きさは
[精度と検証](accuracy.ja.md#r-パッケージとの既知の違い) にまとめてある。R の結果を再現するには次のようにする。

- **分散。** R `equate` は分散を $N - 1$ で割る。flexpyequate の既定は Kolen & Brennan の母集団形である。
  `ddof=1` を指定すると `equate` の線形等化と一致する。
- **平均等化。** R `equate` の `type = "mean"` は得点に 2 つの得点範囲の比を掛ける。flexpyequate の
  平均等化は常に傾き 1 である。得点範囲が同じ版どうしでは両者は一致する。
- **パーセンタイル順位 0 と 100。** X 版の得点のパーセンタイル順位がちょうど 0 または 100 のとき、
  flexpyequate は Kolen & Brennan の定義どおり Y 版の上側・下側パーセンタイルの平均を返す。`equate` は
  Y 版の得点範囲の端を返す。両者が異なるのは、Y 版の最低点（または最高点）付近を取った受検者がいない
  ときだけである。
- **合成母集団の重み。** Braun–Holland 法と頻度推定法で、R `equate` は 2 つの群を度数のまま混ぜる。
  そのため標本サイズが異なると、第 1 群の重みが $w$ でなく $wN_1 / (wN_1 + (1 - w)N_2)$ になる。
  flexpyequate は $w$ そのものを使う。`equate` を再現するには、その実質的な重みを `synthetic_weight` に
  渡す。
- **カーネル等化の分散。** R `kequate` は連続化に使う分散に $N / (N - 1)$ を掛ける。flexpyequate は
  von Davier, Holland & Thayer (2004) および `SNSequate` と同じく、得点分布そのものの分散を使う。
  等化後得点の差は標本が大きいほど小さくなる。
- **カウンターバランスデザイン。** R `kequate` の重みは 1 つで、その標準誤差が等化関数と対応するのは
  重みが 1/2 のときだけである。flexpyequate は重みを 2 つ持ち（`counterbalance_weights`）、標準誤差は
  どの重みでも成り立つ。
- **ペナルティ。** `kernel_equate()` はペナルティの 2 つの項を両方使ってバンド幅を選ぶ
  （`penalty_weight=1`）。`kequate` の既定は第 1 項のみである（`penalty_weight=0` で再現できる）。
- **BIC と CAIC。** BIC と CAIC の標本サイズは受検者数である（Liu & Kolen, 2019 と同じ）。`equate` が
  載せる R の Poisson `glm` の `BIC()` は、とりうる得点の数を使うので、2 つは違うモデルを選ぶことがある。
  `equate` の CAIC は母数を 1 つ多く数える。Liu & Kolen は罰則を尤度比カイ二乗に足し、flexpyequate は
  $-2\ell$ に足す。値は定数だけ違い、選ばれるモデルは同じである。
- **尤度比の規則。** `select_presmoothing(criterion="likelihood_ratio")` は `equate` の規則に従う。
  `significance_level` は検定 1 つずつの水準（既定 0.05）で、`equate` の既定は、検定全体で水準が 0.05 に
  なるように下げた水準である。
- **円弧。** 端点の外では、R `equate` は端点を通る直線をそのまま延ばす。flexpyequate は
  Livingston & Kim (2009) の記述どおり、端点を得点の範囲の端と結ぶ。端点が得点の範囲の端のとき（既定）は
  両者は一致する。
- **ブートストラップの偏りと RMSE。** `equate::bootstrap` は `crit` を指定したときだけ返す。
  flexpyequate は、規準がなければ標本全体から推定した関数を使う。
- **平均。** `equate::composite` は合計が 1 でない重みも受けつける。`average_equatings()` は合計が
  1 であることを求め、対称な重みはない。
- **等パーセンタイル等化の標準誤差。** `equate(..., standard_error="analytic")` は `equate` と同じ
  Lord (1982) の式である。`standard_error_of_difference()` は得点の確率についてのデルタ法を使い、
  値は少し小さくなる。
- **共変量。** `kequate("NEC", ...)` には合成母集団の重みの引数がなく、$w = 1/2$ を使う。flexpyequate の
  既定は事後層化と同じ $N_P / (N_P + N_Q)$ である。`synthetic_weight=0.5` を指定すると `kequate` を
  再現する。
- **ベータ二項モデル。** `SNSequate::BB.smooth(nparm = 4)` は分散を除数 $N - 1$ で計算し、
  `presmooth_beta_binomial()` は $N$ で計算するので、母数がわずかにずれる（受験者 4000 人で 2e-4）。
  `betafunctions::HB.beta.tp.fit` は、上下限が $[0, 1]$ の外に出ても 4 モーメントの解を返す。
  flexpyequate はそのとき、`BB.smooth` と同じく 3 つのモーメントを合わせる。`betafunctions::Lords.k` も
  除数 $N - 1$ を使う。

## 参考文献

- Andersson, B., & von Davier, A. A. (2014). Improving the bandwidth selection in kernel
  equating. *Journal of Educational Measurement, 51*, 223–238.
- Babcock, B., Albano, A., & Raymond, M. (2012). Nominal weights mean equating: A method for
  very small samples. *Educational and Psychological Measurement, 72*, 608–628.
- Dorans, N. J., & Holland, P. W. (2000). Population invariance and the equatability of tests:
  Basic theory and the linear case. *Journal of Educational Measurement, 37*(4), 281–306.
- Häggström, J., & Wiberg, M. (2014). Optimal bandwidth selection in observed-score kernel
  equating. *Journal of Educational Measurement, 51*, 201–211.
- Hanson, B. A. (1991). *Method of moments estimates for the four-parameter beta compound
  binomial model and the calculation of classification consistency indexes* (ACT Research
  Report 91-5). American College Testing.
- Holland, P. W., & Thayer, D. T. (2000). Univariate and bivariate loglinear models for discrete
  test score distributions. *Journal of Educational and Behavioral Statistics, 25*, 133–183.
- Kim, S., von Davier, A. A., & Haberman, S. (2008). Small-sample equating using a synthetic
  linking function. *Journal of Educational Measurement, 45*, 325–342.
- Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.). Springer.
- Lee, Y.-H., & von Davier, A. A. (2011). Equating through alternative kernels. In A. A. von
  Davier (Ed.), *Statistical models for test equating, scaling, and linking* (pp. 159–173).
  Springer.
- Liu, C., & Kolen, M. J. (2019). A new statistic for selecting the smoothing parameter for
  polynomial loglinear equating under the random groups design. *Journal of Educational
  Measurement, 57*(3), 458–479.
- Livingston, S. A., & Kim, S. (2009). The circle-arc method for equating in small samples.
  *Journal of Educational Measurement, 46*, 330–343.
- Lord, F. M. (1965). A strong true-score theory, with applications. *Psychometrika, 30*(3),
  239–270.
- Lord, F. M. (1982). The standard error of equipercentile equating. *Journal of Educational
  Statistics, 7*, 165–174.
- Moses, T., & Zhang, W. (2011). Standard errors of equating differences: Prior developments,
  extensions, and simulations. *Journal of Educational and Behavioral Statistics, 36*(6),
  779–803.
- von Davier, A. A., Holland, P. W., & Thayer, D. T. (2004). *The kernel method of test equating*.
  Springer.
- Karabatsos, G., & Walker, S. G. (2009). A Bayesian nonparametric approach to test equating.
  *Psychometrika, 74*(2), 211–232.
- Varas, I. M., González, J., & Quintana, F. A. (2020). A Bayesian nonparametric latent approach
  for score distributions in test equating. *Journal of Educational and Behavioral Statistics,
  45*(6), 639–666.
- Ishwaran, H., & James, L. F. (2001). Gibbs sampling methods for stick-breaking priors.
  *Journal of the American Statistical Association, 96*(453), 161–173.
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013).
  *Bayesian data analysis* (3rd ed.). CRC Press.
- Wiberg, M., & Bränberg, K. (2015). Kernel equating under the non-equivalent groups with
  covariates design. *Applied Psychological Measurement, 39*(5), 349–361.
