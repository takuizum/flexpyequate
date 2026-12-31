# 理論

[English](theory.md) | 日本語

flexpyequate の背後にある定義を手短にまとめる。等化関数とは何か、各手法がそれをどう計算するか、標準誤差が
どこから来るかを述べる。各節の終わりに、コードを示す [ユーザーガイド](guide.ja.md) の節を挙げる。
くわしい説明は末尾の文献を参照（Kolen & Brennan, 2014; von Davier, Holland & Thayer, 2004）。

1. [得点分布とパーセンタイル順位](#1-得点分布とパーセンタイル順位)
2. [平均等化、線形等化、等パーセンタイル等化](#2-平均等化線形等化等パーセンタイル等化)
3. [アンカーテストを使う線形の手法](#3-アンカーテストを使う線形の手法)
4. [アンカーテストを使う等パーセンタイルの手法](#4-アンカーテストを使う等パーセンタイルの手法)
5. [小さい標本向けの手法](#5-小さい標本向けの手法)
6. [対数線形モデルによる事前平滑化](#6-対数線形モデルによる事前平滑化)
7. [4 母数ベータ二項モデル](#7-4-母数ベータ二項モデル)
8. [カーネル等化](#8-カーネル等化)
9. [等化の標準誤差](#9-等化の標準誤差)
10. [等化関数の評価](#10-等化関数の評価)
11. [ベイズ・ノンパラメトリック等化](#11-ベイズノンパラメトリック等化)

**記法。** X 版のとりうる得点を $x_j$, $j = 1, \dots, J$ とし、間隔 $\delta$ で等間隔に並ぶとする。Y 版の
とりうる得点は $y_k$, $k = 1, \dots, K$。$n_j$ は $x_j$ の度数、$N = \sum_j n_j$ は標本サイズ、
$r_j = n_j / N$ と $s_k$ は X と Y の得点の確率、$F$ と $G$ はその累積分布関数、$\mu_X$ と $\sigma_X^2$ は
X の平均と分散である。等化関数 $e_Y(x)$ は X 版の得点を Y 版の尺度に対応づける。

## 1. 得点分布とパーセンタイル順位

モーメントは、標本の式（除数 $N - 1$）を指定しないかぎり、母集団の式
$\sigma_X^2 = \sum_j r_j (x_j - \mu_X)^2$ を使う。

離散の得点は、区間 $[x_j - \delta/2,\ x_j + \delta/2)$ に一様に広がっているとみなす
（Kolen & Brennan, 2014, 2 章）。$x$ に最も近いとりうる得点を $x^*$ とすると、$x$ の
**パーセンタイル順位**（割合で書く）は、$x_1 - \delta/2$ と $x_J + \delta/2$ の間で

$$P(x) = F(x^* - \delta) + \frac{x - (x^* - \delta/2)}{\delta}\,\bigl[F(x^*) - F(x^* - \delta)\bigr]$$

であり、それより下では 0、上では 1 である。**パーセンタイル**はその逆関数である。度数 0 の得点が続いて
$F$ が平らになるところでは逆関数が 1 つに決まらないので、2 つの版を定義する。

$$P^{-1}_U(p) = x^*_U - \frac{\delta}{2} + \delta\,\frac{p - F(x^*_U - \delta)}{F(x^*_U) - F(x^*_U - \delta)},
\qquad x^*_U = \min\{x_j : F(x_j) > p\},$$

$$P^{-1}_L(p) = x^*_L + \frac{\delta}{2} + \delta\,\frac{p - F(x^*_L)}{F(x^*_L + \delta) - F(x^*_L)},
\qquad x^*_L = \max\{x_j : F(x_j) < p\},$$

$P^{-1}(p) = \tfrac12\,[P^{-1}_U(p) + P^{-1}_L(p)]$ とし、これは平らな部分の中央になる。

ガイド: [得点分布](guide.ja.md#2-得点分布)。

## 2. 平均等化、線形等化、等パーセンタイル等化

等価群の場合と、単一群の 2 つの周辺分布の場合（Kolen & Brennan, 2014, 2 章）:

$$\text{mean:}\quad e_Y(x) = x - \mu_X + \mu_Y, \qquad
\text{linear:}\quad e_Y(x) = \frac{\sigma_Y}{\sigma_X}(x - \mu_X) + \mu_Y,$$

$$\text{equipercentile:}\quad e_Y(x) = Q^{-1}\bigl(P(x)\bigr),$$

上から平均等化（mean）、線形等化（linear）、等パーセンタイル等化（equipercentile）である。$P$ は X の
パーセンタイル順位の関数、$Q^{-1}$ は 1 節の Y のパーセンタイルの関数である。等パーセンタイル等化の
等化後得点は $[y_1 - \delta_Y/2,\ y_K + \delta_Y/2]$ に入る。

ガイド: [等価群](guide.ja.md#3-等価群)、[単一群](guide.ja.md#5-単一群)。

## 3. アンカーテストを使う線形の手法

母集団 1 が X 版とアンカー V を、母集団 2 が Y 版と V を受ける（Kolen & Brennan, 2014, 4 章）。
Tucker 法と Levine 観測得点法は、**合成母集団** $T = w_1 P_1 + w_2 P_2$, $w_1 + w_2 = 1$ の上で
線形等化を行う。合成母集団では

$$\mu_s(X) = \mu_1(X) - w_2 \gamma_1 [\mu_1(V) - \mu_2(V)], \qquad
\mu_s(Y) = \mu_2(Y) + w_1 \gamma_2 [\mu_1(V) - \mu_2(V)],$$

$$\sigma_s^2(X) = \sigma_1^2(X) - w_2 \gamma_1^2 [\sigma_1^2(V) - \sigma_2^2(V)] + w_1 w_2 \gamma_1^2 [\mu_1(V) - \mu_2(V)]^2,$$

$$\sigma_s^2(Y) = \sigma_2^2(Y) + w_1 \gamma_2^2 [\sigma_1^2(V) - \sigma_2^2(V)] + w_1 w_2 \gamma_2^2 [\mu_1(V) - \mu_2(V)]^2 .$$

である。手法の違いは $\gamma_1$ にある（$\gamma_2$ は母集団 2 の Y と V から同じように作る）。

| 手法 | $\gamma_1$ |
|---|---|
| Tucker | $\sigma_1(X, V) / \sigma_1^2(V)$ |
| Levine、内部アンカー | $\sigma_1^2(X) / \sigma_1(X, V)$ |
| Levine、外部アンカー | $[\sigma_1^2(X) + \sigma_1(X, V)] / [\sigma_1^2(V) + \sigma_1(X, V)]$ |

Levine 真値法と連鎖線形等化は合成母集団を使わない。

$$e_Y(x) = \frac{\gamma_2}{\gamma_1}[x - \mu_1(X)] + \mu_2(Y) + \gamma_2[\mu_1(V) - \mu_2(V)],$$

$$e_Y(x) = \mu_2(Y) + \frac{\sigma_2(Y)}{\sigma_2(V)}\Bigl[\mu_1(V) + \frac{\sigma_1(V)}{\sigma_1(X)}(x - \mu_1(X)) - \mu_2(V)\Bigr].$$

Braun–Holland 法は、4 節の合成分布の平均と標準偏差を使う線形等化である。

ガイド: [線形の手法](guide.ja.md#線形の手法)。

## 4. アンカーテストを使う等パーセンタイルの手法

**頻度推定法**（Kolen & Brennan, 2014, 5 章）は、アンカーの得点を与えたときの版の得点の分布が、2 つの
母集団で同じだと仮定する。その条件つき分布を $f_1(x \mid v)$ と $g_2(y \mid v)$、アンカーの分布を
$h_1$, $h_2$ とすると、合成分布は

$$f_s(x) = w_1 f_1(x) + w_2 \sum_v f_1(x \mid v)\, h_2(v), \qquad
g_s(y) = w_1 \sum_v g_2(y \mid v)\, h_1(v) + w_2\, g_2(y),$$

であり、等化関数はこの 2 つのあいだの等パーセンタイル関数である。

**連鎖等パーセンタイル**等化は、母集団 1 で X をアンカーに等化し、母集団 2 でアンカーを Y に等化する。

$$e_Y(x) = Q_2^{-1}\Bigl(H_2\bigl(H_1^{-1}(P_1(x))\bigr)\Bigr),$$

$P_1$, $H_1$ は母集団 1 での X と V のパーセンタイル順位の関数、$H_2$, $Q_2$ は母集団 2 での V と Y の
それである。

ガイド: [等パーセンタイルの手法](guide.ja.md#等パーセンタイルの手法)。

## 5. 小さい標本向けの手法

**名目重み平均等化**（Babcock, Albano & Raymond, 2012）は、3 節の合成母集団での平均等化で、回帰係数を
テストの長さの比に置き換えたものである。$\gamma_1 = K_X / K_V$、$\gamma_2 = K_Y / K_V$ とし、$K_X$、
$K_Y$、$K_V$ は 2 つの版とアンカーの項目数である。分散も共分散も推定しない。

$$e_Y(x) = x - \mu_s(X) + \mu_s(Y).$$

**円弧等化**（Livingston & Kim, 2009）は、3 つの点を通る円弧を等化関数にする。下端の点 $(x_L, y_L)$ と
上端の点 $(x_H, y_H)$ はデータによらず、中間点 $(x_M, y_M)$ はデータから推定する（等価群では
$(\mu_X, \mu_Y)$）。2 つの端点を通る直線を $\ell(x)$ とすると、*簡易の*弧は、その直線に、
$(x_L, 0)$、$(x_M, y_M^*)$、$(x_H, 0)$ を通る弧を足したものである（$y_M^* = y_M - \ell(x_M)$）。

$$e_Y(x) = \ell(x) + y_c^* \pm \sqrt{r^{*2} - (x - x_c^*)^2},$$

$(x_c^*, y_c^*)$ と $r^*$ はその円の中心と半径で、符号は $y_M^*$ の符号である。*対称な*弧は、3 つの点
そのものを通る円 $e_Y(x) = y_c \pm \sqrt{r^2 - (x - x_c)^2}$ である（名前は Kim & Livingston, 2010 による）。

**恒等関数との平均**（Kim, von Davier & Haberman, 2008 の合成関数）: 任意の等化関数 $e_Y$ に対して
$e(x) = w_I\, x + (1 - w_I)\, e_Y(x)$。

ガイド: [小さい標本向けの手法](guide.ja.md#小さい標本向けの手法)。

## 6. 対数線形モデルによる事前平滑化

1 つの得点の度数に対する多項式の対数線形モデル（Holland & Thayer, 2000）

$$\log(N r_j) = \beta_0 + \sum_{i=1}^{C} \beta_i\, x_j^{\,i},$$

と、2 つの得点の同時分布に対する、交差項 $(a, b)$ つきのモデル

$$\log(N p_{jk}) = \beta_0 + \sum_{i=1}^{C_X} \beta_{Xi}\, x_j^{\,i} + \sum_{i=1}^{C_Y} \beta_{Yi}\, y_k^{\,i}
+ \sum_{(a,b)} \beta_{ab}\, x_j^{\,a} y_k^{\,b},$$

を最尤法で当てはめる。当てはめた分布は、最初の $C$ 個のモーメント（と、交差項に対応する交差モーメント
$E[X^a Y^b]$）が観測された分布と同じになる。得点の集合 $S$ に対する指示項 $\beta_S\, 1\{x_j \in S\}$ を
入れると、$S$ の上の当てはめた度数の合計が観測された合計に等しくなる。

観測度数を $n_j$、当てはめた度数を $m_j$、対数尤度を $\ell$、母数の数（切片を含む）を $p$ とすると、
Freeman–Tukey 残差と情報量規準は

$$\mathrm{FT}_j = \sqrt{n_j} + \sqrt{n_j + 1} - \sqrt{4 m_j + 1},$$

$$\mathrm{AIC} = -2\ell + 2p, \qquad \mathrm{BIC} = -2\ell + p \log N, \qquad
\mathrm{CAIC} = -2\ell + p\,(1 + \log N),$$

である。$N$ は受検者数である（Liu & Kolen, 2019）。

カーネル等化の標準誤差に必要な、当てはめた確率の共分散行列は、Holland & Thayer (1987) の C 行列を使って
$C C^\top / N$ と書ける。

ガイド: [対数線形モデルによる事前平滑化](guide.ja.md#8-対数線形モデルによる事前平滑化)。

## 7. 4 母数ベータ二項モデル

$K$ 項目の正答数得点に対する強真値モデルである（Lord, 1965。Hanson, 1991 の記述による）。正答率の
真の得点 $\tau$ は、区間 $(l, u)$, $0 \le l < u \le 1$ の上のベータ分布に従う。

$$\Pr(X = i) = \int_l^u \Pr(X = i \mid \tau, k)\, g(\tau \mid \alpha, \beta, l, u)\, d\tau,
\qquad
g(\tau \mid \alpha, \beta, l, u) =
\frac{(\tau - l)^{\alpha - 1} (u - \tau)^{\beta - 1}}{(u - l)^{\alpha + \beta - 1} B(\alpha, \beta)},$$

$\tau$ を与えたときの得点は、複合二項分布に対する Lord の 2 項近似に従う。Lord の $k$ が 0 のときは
二項分布である。4 つの母数はモーメント法で推定する。真の得点の最初の 4 つのモーメントは観測得点の
階乗モーメントから求まり、それを再現するように $\alpha$、$\beta$、$l$、$u$ を選ぶ。その解が有効でない
とき（上下限が $[0, 1]$ の外に出るなど）は、3 つのモーメントを合わせ、尖度ができるだけ近くなるように
下限を選ぶ。

ガイド: [4 母数ベータ二項モデル](guide.ja.md#4-母数ベータ二項モデル)。

## 8. カーネル等化

カーネル等化（von Davier, Holland & Thayer, 2004）は 5 つの段階からなる。事前平滑化、デザインに応じた
得点の確率 $r$ と $s$ の推定、連続化、等化、等化の標準誤差である。

**連続化。** 分布関数 $K$、密度 $k$、分散 $\sigma_V^2$ のカーネル（ガウスカーネルでは $\Phi$、$\phi$、1）と
バンド幅 $h_X > 0$ を使い、$a_X^2 = \sigma_X^2 / (\sigma_X^2 + \sigma_V^2 h_X^2)$ として

$$F_{h}(x) = \sum_j r_j\, K\bigl(R_{jX}(x)\bigr), \qquad
R_{jX}(x) = \frac{x - a_X x_j - (1 - a_X)\mu_X}{a_X h_X}.$$

とする。連続化した分布の平均と分散は、どのバンド幅でも離散の分布と同じである。ロジスティックカーネルは
$K(z) = 1 / (1 + e^{-z})$、$\sigma_V^2 = \pi^2 / 3$、一様カーネルは $(-1/2, 1/2)$ の上の一様分布で
$\sigma_V^2 = 1/12$ である（Lee & von Davier, 2011）。

**バンド幅。** 既定では、バンド幅は

$$\mathrm{PEN}(h) = \sum_j \bigl(r_j - f_h(x_j)\bigr)^2 + \kappa \sum_j A_j (1 - B_j),$$

を最小にする値である。$f_h$ は $F_h$ の密度で、第 2 項は、そのまわりで密度が U 字形になる得点を数える。
$\kappa$ は `penalty_weight` である。

**等化。** $e_Y(x) = G_{h_Y}^{-1}\bigl(F_{h_X}(x)\bigr)$。バンド幅を大きくすると、線形等化の関数に
近づく。

**デザイン。** どのデザインでも、$r$ と $s$ は推定した同時確率の関数である。単一群では 2 つの周辺分布、
カウンターバランスデザインでは 2 つの標本の周辺分布の重みつき平均である。事後層化では、
$T = wP + (1 - w)Q$、アンカーの周辺分布を $t_P$, $t_Q$ として

$$r_j = \sum_l \Bigl[w + (1 - w)\frac{t_{Ql}}{t_{Pl}}\Bigr] p_{jl}, \qquad
s_k = \sum_l \Bigl[(1 - w) + w\frac{t_{Pl}}{t_{Ql}}\Bigr] q_{kl}.$$

である。共変量を使うデザイン（Wiberg & Bränberg, 2015）は、アンカーの得点を共変量の値の組み合わせに
置き換えた同じ式である。連鎖等化は 4 つの分布を連続化する。$P$ での X とアンカー（$F_P$, $H_P$）、
$Q$ でのアンカーと Y（$H_Q$, $G_Q$）である。

$$e_Y(x) = G_Q^{-1}\Bigl(H_Q\bigl(H_P^{-1}(F_P(x))\bigr)\Bigr).$$

**標準誤差。** デルタ法により、等化の標準誤差はベクトルのノルム
$\mathrm{SEE}_Y(x) = \lVert J_{e_Y}(x)\, J_{DF}\, C \rVert$ になる。$J_{e_Y}$ は等化関数の $r$ と $s$ に
ついての微分、$J_{DF}$ はデザイン関数のヤコビ行列、$C$ は独立な標本ごとの C 行列である。同じデータから
推定した 2 つの等化関数の差の標準誤差は、それぞれのベクトルの差のノルムである。**モーメントの相対誤差**は、
等化後得点の最初の 10 個のモーメントを Y のモーメントと比べる:
$\mathrm{PRE}(p) = 100\,[\mu_p(e_Y(X)) - \mu_p(Y)] / \mu_p(Y)$。

ガイド: [カーネル等化](guide.ja.md#9-カーネル等化)。

## 9. 等化の標準誤差

**デルタ法。** 平均等化、線形等化、アンカーテストを使う線形の手法は、標本の平均・分散・共分散 $\theta$ の
関数 $e_Y(x) = c(\theta) + b(\theta)\, x$ なので、

$$\mathrm{SE}[\hat e_Y(x)]^2 = g(x)^\top \Omega\, g(x), \qquad g(x) = \nabla c + x\,\nabla b,
\qquad \Omega = \operatorname{Cov}(\hat\theta)$$

となる（Kolen & Brennan, 2014, 7 章）。$\Omega$ は、分布を仮定しない標本モーメントの共分散行列か、
正規性を仮定したものである。等価群の線形等化では、前者は Braun & Holland (1982) の式

$$\mathrm{SE}^2 = \sigma_Y^2\Bigl\{\frac{1}{N_X} + \frac{1}{N_Y}
+ \Bigl[\frac{\mathrm{sk}(X)}{N_X} + \frac{\mathrm{sk}(Y)}{N_Y}\Bigr] z
+ \Bigl[\frac{\mathrm{ku}(X) - 1}{4N_X} + \frac{\mathrm{ku}(Y) - 1}{4N_Y}\Bigr] z^2\Bigr\},
\qquad z = \frac{x - \mu_X}{\sigma_X},$$

になり（sk は歪度、ku は尖度）、後者は $\sigma_Y^2 (1/N_X + 1/N_Y)(1 + z^2/2)$ になる。Braun–Holland 法は、
2 つの同時分布のセル確率について微分する。

**等価群の等パーセンタイル等化**（Lord, 1982）。$p = P(x)$、$y^*_U = \min\{y_k : G(y_k) > p\}$、
$G_0 = G(y^*_U - \delta_Y)$、$g = G(y^*_U) - G_0$ として

$$\mathrm{SE}^2 = \frac{\delta_Y^2}{g^2}\Bigl\{\frac{p(1 - p)}{N_X}
+ \frac{1}{N_Y}\Bigl[G_0 - p^2 + \frac{(p - G_0)^2}{g}\Bigr]\Bigr\}.$$

**ブートストラップ。** 1 回ごとに、それぞれの標本から標本サイズと同じ数の受検者を復元抽出し（同時分布では
セルを抽出するので、2 つの得点の依存関係は保たれる）、同じ手法で等化する。標準誤差は、等化後得点の
反復についての標準偏差である。

ガイド: [等化の標準誤差](guide.ja.md#7-等化の標準誤差)。

## 10. 等化関数の評価

**偏りと RMSE。** ブートストラップの反復 $b = 1, \dots, B$ の等化後得点を $\hat e_b(x)$、その平均を
$\bar e(x)$、規準の関数を $e^c(x)$ として

$$\mathrm{bias}(x) = \bar e(x) - e^c(x), \qquad
\mathrm{RMSE}(x) = \sqrt{\frac{1}{B} \sum_b \bigl[\hat e_b(x) - e^c(x)\bigr]^2}.$$

**2 つの手法の差。** 同じ標本から推定した 2 つの等化関数について、両方の計算に使う統計量を $\delta$、
その共分散行列を $\Sigma_\delta$ とすると（Moses & Zhang, 2011）

$$\mathrm{SEED}(x)^2 = \Bigl[\frac{\partial e_1(x)}{\partial \delta} -
\frac{\partial e_2(x)}{\partial \delta}\Bigr] \Sigma_\delta
\Bigl[\frac{\partial e_1(x)}{\partial \delta} - \frac{\partial e_2(x)}{\partial \delta}\Bigr]^\top .$$

**母集団不変性**（Dorans & Holland, 2000）。母集団 $P$ を、重み $w_j$ の部分母集団 $P_j$ に分ける。
$e_P$ は $P$ で計算した等化関数、$e_{P_j}$ は $P_j$ で計算した等化関数である。$P$ での Y の標準偏差を
$\sigma_{YP}$ として

$$\mathrm{RMSD}(x) = \frac{\sqrt{\sum_j w_j\,[e_{P_j}(x) - e_P(x)]^2}}{\sigma_{YP}}, \qquad
\mathrm{REMSD} = \frac{\sqrt{\sum_j w_j\, E_P\{[e_{P_j}(X) - e_P(X)]^2\}}}{\sigma_{YP}},$$

$E_P$ は $P$ での X の分布についての平均である。

ガイド: [等化関数の評価](guide.ja.md#11-等化関数の評価)。

## 11. ベイズ・ノンパラメトリック等化

**独立なディリクレ過程**（Karabatsos & Walker, 2009）。2 つの分布関数に、独立な事前分布
$F_X \sim \mathrm{DP}(m_X, G_{0X})$ と $F_Y \sim \mathrm{DP}(m_Y, G_{0Y})$ を置く。$m$ は精度、$G_0$ は
基準分布である。経験分布関数が $\hat F$ の $n$ 個の得点を与えると、ある点での $F$ の値はベータ分布に従う。
$F_X(x) \sim \mathrm{Beta}(a_X(x), b_X(x))$ で、

$$a_X(x) = m_X G_{0X}(x) + n_X \hat F_X(x), \qquad
b_X(x) = m_X [1 - G_{0X}(x)] + n_X [1 - \hat F_X(x)],$$

である（Y も同様）。等化関数は $e_Y(x) = F_Y^{-1}(F_X(x))$ で、得点 $x$ でのその事後分布関数は

$$H_x(y) = \Pr\bigl(e_Y(x) \le y \mid \text{data}\bigr)
= \int_0^1 \bigl[1 - I_u(a_Y(y), b_Y(y))\bigr]\, \beta\bigl(u; a_X(x), b_X(x)\bigr)\, du,$$

である。$I$ は正則化不完全ベータ関数、$\beta(\cdot\,; a, b)$ はベータ分布の密度である。flexpyequate は、
事後平均、中央値、信用区間を $H_x$ から数値積分で求める。

**潜在変数の混合モデル**（Varas, González & Quintana, 2020）。$C + 1$ 個のカテゴリを持つ得点を、連続な
潜在変数 $Z$ が入る区間とみなす。しきい値は固定である。$Z$ は、ディリクレ過程による正規分布の混合に従う
（成分は $C + 1$ 個で打ち切る）。

$$Z_i \mid K_i \sim N(\mu_{K_i}, 1 / s_{K_i}), \qquad \Pr(K_i = l) = p_l, \qquad
p_k = V_k \prod_{l < k} (1 - V_l), \quad V_l \sim \mathrm{Beta}(1, M),$$

成分の平均と精度、および $M$ に事前分布を置く。モデルは、版ごとにブロック化 Gibbs サンプラー
（Ishwaran & James, 2001）で当てはめる。抽出ごとに、2 つの潜在分布のあいだの等パーセンタイル関数
$\varphi = F_{Z_Y}^{-1} \circ F_{Z_X}$ を、X 版の各得点の潜在尺度の上の位置で評価する。等化後得点は、
その値がいちばん多く入る区間の Y 版の得点であり、標準誤差はその値の標準偏差である。

ガイド: [ベイズ・ノンパラメトリック等化](guide.ja.md#10-ベイズノンパラメトリック等化)。

## 参考文献

- Babcock, B., Albano, A., & Raymond, M. (2012). Nominal weights mean equating: A method for
  very small samples. *Educational and Psychological Measurement, 72*, 608–628.
- Braun, H. I., & Holland, P. W. (1982). Observed-score test equating: A mathematical analysis
  of some ETS equating procedures. In P. W. Holland & D. B. Rubin (Eds.), *Test equating*
  (pp. 9–49). Academic Press.
- Dorans, N. J., & Holland, P. W. (2000). Population invariance and the equatability of tests:
  Basic theory and the linear case. *Journal of Educational Measurement, 37*(4), 281–306.
- Hanson, B. A. (1991). *Method of moments estimates for the four-parameter beta compound
  binomial model and the calculation of classification consistency indexes* (ACT Research
  Report 91-5). American College Testing.
- Holland, P. W., & Thayer, D. T. (1987). *Notes on the use of log-linear models for fitting
  discrete probability distributions* (ETS RR-87-31).
- Holland, P. W., & Thayer, D. T. (2000). Univariate and bivariate loglinear models for discrete
  test score distributions. *Journal of Educational and Behavioral Statistics, 25*, 133–183.
- Karabatsos, G., & Walker, S. G. (2009). A Bayesian nonparametric approach to test equating.
  *Psychometrika, 74*(2), 211–232.
- Kim, S., & Livingston, S. A. (2010). Comparisons among small sample equating methods in a
  common-item design. *Journal of Educational Measurement, 47*, 286–298.
- Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.).
  Springer.
- Livingston, S. A., & Kim, S. (2009). The circle-arc method for equating in small samples.
  *Journal of Educational Measurement, 46*, 330–343.
- Varas, I. M., González, J., & Quintana, F. A. (2020). A Bayesian nonparametric latent approach
  for score distributions in test equating. *Journal of Educational and Behavioral Statistics,
  45*(6), 639–666.
- von Davier, A. A., Holland, P. W., & Thayer, D. T. (2004). *The kernel method of test
  equating*. Springer.
- Wiberg, M., & Bränberg, K. (2015). Kernel equating under the non-equivalent groups with
  covariates design. *Applied Psychological Measurement, 39*(5), 349–361.

このページで引用したその他の論文は [ユーザーガイド](guide.ja.md#参考文献) に挙げてある。
