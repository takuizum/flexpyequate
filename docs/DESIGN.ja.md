# flexpyequate 設計（DESIGN）

[English](DESIGN.md) | 日本語

> 状態: ドラフト v0.13（2026-12-31）。マイルストーン E1〜E7 は実装し、R と照合済み（§7）。E8（§4.10）、
> E9（§4.11）、E10（§4.12）、E11 の共変量つきのデザイン（§4.13）、E12 のベータ二項モデル（§4.14）も同じ。
> E8 の解析的な標準誤差、E10 の解析的な SEED、E13 の 2 つのベイズ・ノンパラメトリックモデル（§4.15、§4.16）は
> R に照合先がなく、理論値と人工データで検証した（§7）。決めたことは「決定」と書く。

## 1. 目的と対象外

### 目的
- **得点分布**の等化。2 つのテスト版 X・Y の得点分布から、X 版の得点を Y 版の尺度に対応づける関数
  $e_Y(x)$ を求める。
- Kolen & Brennan (2014) の観測得点等化と、von Davier, Holland & Thayer (2004) のカーネル等化を扱う。
  どの手法も公刊された式から実装し、R（`equate`・`kequate`・`SNSequate`）と数値照合する。R に照合先が
  ないものは理論値で検証する（原則 1）。
- 軽い配布物にする。依存は NumPy・SciPy・pandas のみ。

### 対象外
- **項目パラメータが必要なもの**。IRT 真値等化・観測得点等化、尺度のリンキング、素点から尺度得点への
  換算表は flexpyirt に残す。flexpyequate は flexpyirt も JAX も import しない（issue #87 の決定）。
- 項目レベルのデータ。入力は常に得点分布（またはその元になる得点）。
- R パッケージの引数名やオブジェクト構造の再現。

### 原則（flexpyirt と共通）
1. 正しさ > 速さ > 機能の多さ。手法は検証のテストが通って初めて「完成」とし、README には検証済みの
   手法だけを載せる。

   **決定**（オーナー、2026-12-30）: 検証には 2 種類ある。
   - *R 照合*: R の参照値との数値照合。その量について R（`equate`・`kequate`・`SNSequate`）に
     照合先があるときは、必ずこれを行う。
   - *理論値・人工データ*: R に照合先がない機能でも、理論値（閉じた式、既知の特殊ケースや極限、
     文献の数値例）や人工データ（同じ量の独立な計算、既知の母集団からのシミュレーション）でテスト
     できるなら実装してよい。

   変わらない点: 文献を入手できず式を確定できないものを、推測で書かない。どちらの種類の検証で完成と
   したかは、§7 のケース表に手法ごとに書く。README には検証済みの手法を載せ、検証の種類は書かない。
2. 数式から実装する。コードは §4 の式から書き、R パッケージは参照値としてのみ使う。R パッケージが
   公刊された式と異なる場合は §7 に記録し、公刊された式を優先する。
3. 内部は配列に対する純粋関数、検証と DataFrame は公開層で扱う。

## 2. データ収集デザイン

| デザイン | データ | コンテナ |
|---|---|---|
| 等価群（EG） | 標本 1 から X、独立な標本 2 から Y | `ScoreDistribution` を 2 つ |
| 単一群（SG） | 同じ受検者から X と Y | `BivariateScoreDistribution` を 1 つ |
| カウンターバランス（CB） | 版の順序を入れ替えた 2 つの SG 標本 | (X, Y) の `BivariateScoreDistribution` を 2 つ。X を先に受けた標本、Y を先に受けた標本の順（カーネル等化、E6） |
| アンカーテストつき非等価群（NEAT） | 母集団 P から (X, A)、母集団 Q から (Y, A) | `BivariateScoreDistribution` を 2 つ。アンカーは 2 番目の変数（E4・E5。カーネル等化 E6） |

NEAT には 2 系統の手法があり、どちらも実装する計画である。**連鎖**等化（P 上で X → A、Q 上で A → Y）と、
**事後層化**（合成母集団 $T = wP + (1 - w)Q$。Tucker、Levine、Braun–Holland、頻度推定、カーネル等化の PSE）。

## 3. 記法

| 記号 | 意味 |
|---|---|
| $x_j,\ j = 1..J$; $y_k,\ k = 1..K$ | X・Y のとりうる得点（等間隔、刻み幅 $\delta$） |
| $n_j$, $N = \sum_j n_j$ | $x_j$ の度数、標本サイズ |
| $r_j = n_j / N$, $s_k$ | X・Y の得点確率 |
| $F$, $G$ | X・Y の離散累積分布 |
| $\mu_X, \sigma_X^2$ | X の平均と分散 |
| $e_Y(x)$ | 等化関数（X から Y の尺度へ） |

## 4. 手法

式の出典は著者・年・章で示す。式番号はまだ書いていない。書籍と突き合わせて確認してから追記する。

### 4.1 得点分布（E1）

`ScoreDistribution` は、等間隔のとりうる得点と、その度数（非負。整数でなくてもよい）を持つ。モーメントは
`ddof=1` を指定しない限り母集団形 $\sigma_X^2 = \sum_j r_j (x_j - \mu_X)^2$ を使う。

**パーセンタイル順位**（Kolen & Brennan, 2014, 2 章。ここでは割合で書く。公開メソッドは同書と同じ
0〜100 の尺度を使う）。離散得点は $[x_j - \delta/2,\, x_j + \delta/2)$ 上の一様分布とみなす。$x$ に最も
近いとりうる得点を $x^*$（中間は切り上げ）とすると、

$$P(x) = F(x^* - \delta) + \frac{x - (x^* - \delta/2)}{\delta}\,\bigl[F(x^*) - F(x^* - \delta)\bigr]$$

（$x_1 - \delta/2 \le x < x_J + \delta/2$）。それより下では $P = 0$、上では $P = 1$。

**パーセンタイル**（逆関数。Kolen & Brennan, 2014, 2 章）。割合 $p$ に対して、

$$P^{-1}_U(p) = x^*_U - \frac{\delta}{2} + \delta\,\frac{p - F(x^*_U - \delta)}{F(x^*_U) - F(x^*_U - \delta)},
\qquad x^*_U = \min\{x_j : F(x_j) > p\},$$

$$P^{-1}_L(p) = x^*_L + \frac{\delta}{2} + \delta\,\frac{p - F(x^*_L)}{F(x^*_L + \delta) - F(x^*_L)},
\qquad x^*_L = \max\{x_j : F(x_j) < p\},$$

ただし $P^{-1}_U(1) = x_J + \delta/2$、$P^{-1}_L(0) = x_1 - \delta/2$ とし、
$P^{-1}(p) = \tfrac12\,[P^{-1}_U(p) + P^{-1}_L(p)]$。両者が異なるのは、度数 0 が続いて $F$ が平らになる
ところだけで、そのとき平均は平らな区間の中点になる。

**決定**: 度数は整数でなくてもよい。事前平滑化した分布も同じコンテナで渡すため。

**決定**（丸め誤差）: $F$ が平らなところで逆関数は跳ぶので、厳密な計算で平らな区間の高さに等しい $p$ の
扱いが、最後の桁で決まってはならない。高さとの差が相対 $10^{-13}$ 以内で、かつ隣の $F$ の段差の $10^{-4}$
以内の $p$ は、その高さに置き換える。対象は平らな区間だけである（ほかでは $P^{-1}$ は連続）。2 つ目の条件は、
事前平滑化した分布の薄い裾を変えないためにある。異なる割合を取り違えうるのは $N_X N_Y$ が約
$5 \times 10^{12}$ を超えるときだけである。解析的標準誤差とデルタ法も同じ規則を使う。テストは有理数の計算と
比べる。R `equate` は小数 10 桁への丸めでこの問題を避けている（§7）。

### 4.2 恒等・平均・線形等化（E1）

- 恒等: $e_Y(x) = x$。
- 平均（Kolen & Brennan, 2014, 2 章）: $e_Y(x) = x - \mu_X + \mu_Y$。
- 線形（2 章）: $e_Y(x) = \dfrac{\sigma_Y}{\sigma_X}(x - \mu_X) + \mu_Y$。

SG データでは 2 つの周辺分布に同じ式を使う（X と Y の従属性が効くのは標準誤差だけ。§4.8）。

**決定**: 既定は母集団分散（`ddof=0`）。Kolen & Brennan の式がそうであるため。`ddof=1` は $N - 1$ で
割る R `equate` を再現する（§7）。

### 4.3 等パーセンタイル等化（E1）

$$e_Y(x) = Q^{-1}\bigl(P(x)\bigr)$$

（Kolen & Brennan, 2014, 2 章）。$P$ は X のパーセンタイル順位関数、$Q^{-1}$ は Y のパーセンタイル関数
（§4.1）。等化後得点は $[y_1 - \delta_Y/2,\ y_K + \delta_Y/2]$ に入る。

### 4.4 対数線形モデルによる事前平滑化（E2）

得点度数に対する多項式対数線形モデル（Holland & Thayer, 2000）:

$$\log(N r_j) = \beta_0 + \sum_{i=1}^{C} \beta_i\, x_j^{\,i},$$

2 変量分布では

$$\log(N p_{jk}) = \beta_0 + \sum_{i=1}^{C_X} \beta_{Xi}\, x_j^{\,i} + \sum_{i=1}^{C_Y} \beta_{Yi}\, y_k^{\,i}
+ \sum_{(a,b)} \beta_{ab}\, x_j^{\,a} y_k^{\,b}.$$

最尤法（ポアソン尤度 = 多項尤度）をニュートン法で解く。あてはめた分布は、観測分布の 1〜$C$ 次の標本
モーメントを再現する（交差項を入れた場合は交差モーメント $E[X^aY^b]$ も）。これは単体テストにしている。

**決定**: あてはめの前に計画行列を正規直交化する（中心化・尺度調整したべき乗の QR 分解）。あてはめた
度数は基底によらない。一方、40〜100 点までの得点の素のべき乗を 6〜10 次まで使うと、ニュートン法には
条件が悪すぎる。そのため係数は素のべき乗の基底では報告しない。結果は、あてはめた分布、計画行列、
適合度統計量（ポアソン対数尤度、尤度比 $G^2$、Pearson $\chi^2$、Freeman–Tukey $\chi^2$、AIC、自由度）を
公開する。BIC は当面入れない。R の `BIC()` はポアソン `glm` のセル数を標本サイズとして使い、等化の文献は
受検者数を使うが、どちらを選ぶにしても照合できる参照値がないためである。

$\sqrt{N}(\hat r - r)$ の漸近共分散は、Holland & Thayer (1987) の「C 行列」を使って $C C^\top$ と書ける。
$B$ を計画行列（切片の列なし）とし、$M = (D_{\sqrt r} - \sqrt r\, r^\top) B = QR$ とすると、

$$C = D_{\sqrt r}\, Q, \qquad \operatorname{Cov}(\hat r) = \tfrac1N\, C C^\top .$$

事前平滑化をしない場合（飽和モデル）は $C = D_{\sqrt r} - r \sqrt r^\top$ で、多項分布の共分散
$D_r - r r^\top$ になる。

**決定**: 対数尤度は、あてはめた度数の $\log$ からではなく $\log m_j = \beta_0 + B_j \beta$ から計算する。
データから遠いところで $m_j$ は 0 にアンダーフローしうるが、$\log m_j$ は有限のままだからである。度数 0 の
セルの Pearson カイ二乗への寄与は $m_j$ とする。それでも有限でない規準は `select_presmoothing` でエラーにし、
選ばない。

### 4.5 カーネル等化（EG は E3、他のデザインと SEED は E6）

5 つの段階からなる（von Davier, Holland & Thayer, 2004）。事前平滑化（§4.4）、デザイン関数による得点確率
$r, s$ の推定、連続化、等化、等化の標準誤差。

**連続化**（ガウスカーネル。4 章）。バンド幅 $h_X > 0$、$a_X^2 = \sigma_X^2 / (\sigma_X^2 + h_X^2)$ として、

$$F_{h}(x) = \sum_j r_j\, \Phi\bigl(R_{jX}(x)\bigr), \qquad
R_{jX}(x) = \frac{x - a_X x_j - (1 - a_X)\mu_X}{a_X h_X},$$

$$f_{h}(x) = \frac{1}{a_X h_X} \sum_j r_j\, \phi\bigl(R_{jX}(x)\bigr).$$

連続化した変数は、どの $h_X$ でも平均 $\mu_X$・分散 $\sigma_X^2$ を持つ。$h_X \to \infty$ でカーネル等化
関数は線形等化関数に近づく。

**バンド幅**（4 章）: 次を最小化する。

$$\mathrm{PEN}(h) = \sum_j \bigl(r_j - f_h(x_j)\bigr)^2 + K \sum_j A_j (1 - B_j),$$

ここで $f_h'(x_j - w) < 0$ なら $A_j = 1$、$f_h'(x_j + w) > 0$ なら $B_j = 0$（$w = 1/4$）。第 2 項は密度が
U 字になっている得点の数を数える。既定は $K = 1$。

**決定**: 最小点は、$h$ の格子探索（得点の刻み幅の 0.05〜10 倍を対数等間隔に 400 点）のあと、最良の格子点の
まわりで区間つきの 1 変数最小化を行って求める。ペナルティは一般に単峰でなく、$K > 0$ では不連続になる
ためである。

**決定**: ペナルティは、得点を刻み幅 $\delta$ を単位として測って評価する（同書は整数得点を前提にして
おり、そのとき密度と確率を比べられる）。バンド幅は得点の尺度で報告する。これにより、カーネル等化は
どちらの得点尺度の線形変換に対しても同変になる（単体テスト）。

**等化**（4 章）: $e_Y(x) = G_{h_Y}^{-1}\bigl(F_{h_X}(x)\bigr)$。区間で保護したニュートン反復で機械精度まで
解く。

**決定**: 中央値より上では、$F$ と $G$ の代わりに、$K(-z)$ から計算した生存関数 $1 - F_{h_X}$ と
$1 - G_{h_Y}$ を使う。1 の近くの割合は約 $10^{-16}$ の倍数に丸められ、平均から上におよそ 7.5 標準偏差以上
離れると得点が決まらなくなるためである。同じ理由で、下の導関数の $K(R_j)$ も $K(R_j) - 1 = -K(-R_j)$ に
置き換える。確率の変化の和は 0 なので、定数は消える。これで両方の裾の精度が同じになる（得点を逆順にして
テストする）。

**等化の標準誤差**（5 章）。$J_{e_Y} = (\partial e_Y/\partial r,\, \partial e_Y/\partial s)$ として、

$$\frac{\partial e_Y(x)}{\partial r_j} = \frac{1}{G'(e_Y(x))} \frac{\partial F_h(x)}{\partial r_j}, \qquad
\frac{\partial e_Y(x)}{\partial s_k} = -\frac{1}{G'(e_Y(x))} \frac{\partial G_h(y)}{\partial s_k}\Big|_{y = e_Y(x)},$$

$$\frac{\partial F_h(x)}{\partial r_j} = \Phi\bigl(R_{jX}(x)\bigr) - M_{jX}(x)\, f_h(x), \qquad
M_{jX}(x) = \tfrac12 (x - \mu_X)(1 - a_X^2)\Bigl(\frac{x_j - \mu_X}{\sigma_X}\Bigr)^2 + (1 - a_X)\, x_j,$$

EG で標本サイズ $N$・$M$ の独立な標本の場合、

$$\mathrm{SEE}_Y(x) = \sqrt{\tfrac1N \bigl\lVert \tfrac{\partial e_Y}{\partial r}^{\!\top} C_r \bigr\rVert^2
+ \tfrac1M \bigl\lVert \tfrac{\partial e_Y}{\partial s}^{\!\top} C_s \bigr\rVert^2 } .$$

微分の式は単体テストで有限差分と照合し、SEE はパラメトリック・ブートストラップと照合している。事前
平滑化をしない場合は多項分布の共分散を使う（$C = D_{\sqrt r} - r\sqrt r^\top$、§4.4）。

**相対誤差（PRE）**（4 章）: $\mathrm{PRE}(p) = 100\,[\mu_p(e_Y(X)) - \mu_p(Y)]/\mu_p(Y)$。$p$ 次の原点
モーメント（$p = 1..10$）で、$e_Y(X)$ は確率 $r_j$ で値 $e_Y(x_j)$ をとる。

**デザイン関数**（E6。同書 2・3 章）。どのデザインでも、$r$ と $s$ は推定した同時確率の関数として与えられる。
SEE は $\lVert J_{e_Y} J_{DF}\, C \rVert$ で、$J_{DF}$ はデザイン関数のヤコビ行列、$C C^\top$ は独立な標本ごとの
推定確率の共分散（ブロックを横に並べる）。

| デザイン | $r$, $s$ |
|---|---|
| EG | 2 組の得点確率そのもの |
| SG、(X, Y) の同時分布 $P$ | $r_j = \sum_k p_{jk}$、$s_k = \sum_j p_{jk}$ |
| CB、同時分布 $P_{12}$（X が先）と $P_{21}$（Y が先）、周辺を $r_1, s_1$、$r_2, s_2$ とする | $r = w_X r_1 + (1 - w_X) r_2$、$s = w_Y s_1 + (1 - w_Y) s_2$ |
| NEAT PSE、(X, A) の $P$ と (Y, A) の $Q$、アンカーの周辺 $t_P$・$t_Q$、$T = wP + (1 - w)Q$ | $r_j = \sum_l \bigl[w + (1 - w)\tfrac{t_{Ql}}{t_{Pl}}\bigr] p_{jl}$、$s_k = \sum_l \bigl[(1 - w) + w\tfrac{t_{Pl}}{t_{Ql}}\bigr] q_{kl}$ |

PSE では

$$dr_j = \sum_l \Bigl[w + (1 - w)\frac{t_{Ql}}{t_{Pl}}\Bigr] dp_{jl}
- (1 - w)\sum_l \frac{p_{jl}\, t_{Ql}}{t_{Pl}^2}\, dt_{Pl} + (1 - w)\sum_l \frac{p_{jl}}{t_{Pl}}\, dt_{Ql},$$

$s$ も対称な形になる。

**連鎖等化（NEAT CE）**は 4 つの分布を連続化する。P での X と A（$F_P$・$H_P$）、Q での A と Y
（$H_Q$・$G_Q$）で、それぞれ別のバンド幅を持つ。

$$e_Y(x) = G_Q^{-1}\Bigl(H_Q\bigl(H_P^{-1}(F_P(x))\bigr)\Bigr).$$

$a = H_P^{-1}(F_P(x))$ とすると、連鎖律から独立な 2 つの部分が得られる。

$$\mathrm{SEE}_Y(x)^2 =
\Bigl\lVert \frac{H_Q'(a)}{G_Q'(e_Y(x))}\,\frac{1}{H_P'(a)}
\Bigl(\frac{\partial F_P(x)}{\partial r_P} J_r - \frac{\partial H_P(a)}{\partial t_P} J_t\Bigr) C_P \Bigr\rVert^2
+ \Bigl\lVert \frac{1}{G_Q'(e_Y(x))}
\Bigl(\frac{\partial H_Q(a)}{\partial t_Q} J_t - \frac{\partial G_Q(e_Y(x))}{\partial s_Q} J_s\Bigr) C_Q \Bigr\rVert^2 ,$$

$J_r$・$J_t$ はセル確率をアンカー方向・合計得点方向に足し上げる行列。相対誤差（PRE）は 2 つのリンク
（P での X → A、Q での A → Y）ごとに報告する。

**SEED**（E6）: 同じデータから推定した 2 つの等化関数の差の標準誤差は $\lVert v_1(x) - v_2(x) \rVert$。
$v(x) = J_{e}(x) J_{DF} C$ は、ノルムが SEE になるベクトル（5 章）。`KernelEquatingResult` はこのベクトルを
保持し（`see_vectors`）、`standard_error_of_difference(other)` がその差をとる。カーネルと線形（`linear=True`。`kequate` と同じく
標準偏差の 1000 倍のバンド幅）、2 通りのバンド幅、連鎖と事後層化の比較などに使う。

**決定**: 同時分布を 2 つ渡す場合はデザインを指定させる（`design="counterbalanced"`・`"chained"`・
`"post_stratification"`）。この 3 つはデータからは区別できない。等価群と単一群は入力から判断する。

**決定**: PSE の重みの既定は §4.6 の手法と同じ $w = N_P/(N_P + N_Q)$（`kequate` の既定は 0.5）。CB の
重みの既定は $(1/2, 1/2)$。

**決定**: カーネル PSE では、アンカー得点の確率が片方の母集団でだけ 0 のときはエラーにする（§4.6 のように
除外はしない）。そこではデザイン関数のヤコビ行列が定義できず、カーネル法は事前平滑化を前提にしている
ためである。

**決定**: `standard_error_of_difference()` が確認するのは確認できることだけ（デザインの系統、X の得点、`see_vectors` の列数が
同じこと）。列は各 C 行列の QR 分解に依存するので、2 つの結果は同じ事前平滑化の結果から作る必要がある。
これは文書に書くだけで、強制はしない。

### 4.6 NEAT の線形手法（E4）

母集団 1 が X とアンカー V を、母集団 2 が Y と V を受ける（Kolen & Brennan, 2014, 4 章）。各母集団を
1 つの `BivariateScoreDistribution` で表し、アンカーを 2 番目の変数にする。

**合成母集団** $T = w_1 P_1 + w_2 P_2$、$w_1 + w_2 = 1$。Tucker 法と Levine 観測得点法は $T$ の上で
線形等化を行う。$l_Y(x) = \dfrac{\sigma_s(Y)}{\sigma_s(X)}[x - \mu_s(X)] + \mu_s(Y)$ で、

$$\mu_s(X) = \mu_1(X) - w_2 \gamma_1 [\mu_1(V) - \mu_2(V)], \qquad
\mu_s(Y) = \mu_2(Y) + w_1 \gamma_2 [\mu_1(V) - \mu_2(V)],$$

$$\sigma_s^2(X) = \sigma_1^2(X) - w_2 \gamma_1^2 [\sigma_1^2(V) - \sigma_2^2(V)] + w_1 w_2 \gamma_1^2 [\mu_1(V) - \mu_2(V)]^2,$$

$$\sigma_s^2(Y) = \sigma_2^2(Y) + w_1 \gamma_2^2 [\sigma_1^2(V) - \sigma_2^2(V)] + w_1 w_2 \gamma_2^2 [\mu_1(V) - \mu_2(V)]^2 .$$

| 手法 | $\gamma_1$（$\gamma_2$ は母集団 2 の Y と V から同様に求める） |
|---|---|
| Tucker（X の V への回帰が線形で、両母集団で同じ） | $\sigma_1(X, V) / \sigma_1^2(V)$ |
| Levine、内部アンカー（古典的な同族モデル） | $\sigma_1^2(X) / \sigma_1(X, V)$ |
| Levine、外部アンカー | $[\sigma_1^2(X) + \sigma_1(X, V)] / [\sigma_1^2(V) + \sigma_1(X, V)]$ |

観測得点に適用する **Levine 真値**等化と、**連鎖線形**等化は合成母集団を使わない。

$$l_Y(x) = \frac{\gamma_2}{\gamma_1}[x - \mu_1(X)] + \mu_2(Y) + \gamma_2[\mu_1(V) - \mu_2(V)],$$

$$l_Y(x) = \mu_2(Y) + \frac{\sigma_2(Y)}{\sigma_2(V)}\Bigl[\mu_1(V) + \frac{\sigma_1(V)}{\sigma_1(X)}(x - \mu_1(X)) - \mu_2(V)\Bigr].$$

**Braun–Holland**: 頻度推定（事後層化）の分布の平均と標準偏差を使う線形等化（Kolen & Brennan, 2014,
5 章）。

$$f_s(x) = w_1 f_1(x) + w_2 \sum_v f_1(x \mid v)\, h_2(v), \qquad
g_s(y) = w_1 \sum_v g_2(y \mid v)\, h_1(v) + w_2\, g_2(y),$$

$h_1, h_2$ はアンカーの分布。同じ合成分布を E5 の頻度推定でも使う。

**決定**: 重みの既定は標本サイズに比例させる。$w_1 = N_1/(N_1 + N_2)$（`synthetic_weight=None`）。

**決定**: Levine の手法では `anchor="internal"` または `"external"` を明示させる。既定値は置かない。
選択を誤ると、警告なしに誤った答えになるためである。

**決定**: アンカー得点が片方の母集団にしか現れないとき、$f_1(x \mid v)$（または $g_2(y \mid v)$）は
推定できない。もう一方の母集団のその部分を除いて合成分布を正規化し直し、除いた確率を
`SparseDataWarning` で知らせる。同時分布を事前平滑化すればこの状況は起きない。

**決定**: `x` と `y` のとりうるアンカー得点は同じでなければならない。アンカーは両方の母集団が受ける
1 つのテストである。尺度の違うアンカーは、黙って比較せずにエラーにする。

**決定**: `ddof` は Tucker 法と Levine 観測得点法の分散・共分散に効く。$\gamma$、Levine 真値等化、連鎖線形
等化では打ち消し合う（1 つの母集団のモーメントの比であるため）。Braun–Holland 法は合成分布のモーメントを
使い、合成分布には固有の標本サイズがない。

### 4.7 NEAT の等パーセンタイル手法（E5）

Kolen & Brennan (2014, 5 章)。どちらの手法も §4.1 のパーセンタイル順位関数とパーセンタイル関数を使う。

**頻度推定**（アンカーによる事後層化）: §4.6 の合成分布 $f_s$・$g_s$ の等パーセンタイル等化。

$$e_Y(x) = Q_s^{-1}\bigl(P_s(x)\bigr).$$

**連鎖等パーセンタイル**等化: 母集団 1 で X をアンカーに、母集団 2 でアンカーを Y に等化する。

$$e_Y(x) = Q_2^{-1}\Bigl(H_2\bigl(H_1^{-1}(P_1(x))\bigr)\Bigr),$$

$P_1$・$H_1$ は母集団 1 での X・V のパーセンタイル順位関数、$H_2$・$Q_2$ は母集団 2 での V・Y のもの。
$H_2$ は、整数でないアンカー上の等化値に対して、§4.1 の連続なパーセンタイル順位関数で評価する。

事前平滑化は `equate()` のオプションにしない。事前平滑化した同時分布
（`presmooth(xa, degree=(…, …), cross_terms=…).distribution`）を渡す。

**決定**: 頻度推定では `EquatingResult.x`・`.y` を合成分布（総度数 $N_1 + N_2$）にする。等化が定義されるのが
その母集団だからで、`moments` も合成母集団を表す。連鎖等化では母集団 1 の X と母集団 2 の Y とし、2 つの
アンカー分布を `anchor_distributions` に保持して、`transform()` で任意の得点を等化できるようにする。

### 4.8 従来手法の標準誤差（E7）

`equate(..., standard_error=...)` は X の取りうる得点での等化の標準誤差を返す
（`EquatingResult.see`、`table` の `see` 列）。

**デルタ法**（`"analytic"`。Kolen, 1985; Kolen & Brennan, 2014, 7 章; Zu & Yuan, 2012）。
Braun–Holland 以外の線形手法は、標本の平均・分散・共分散 $\theta$ の関数
$e_Y(x) = c(\theta) + b(\theta)x$ なので、

$$\mathrm{SE}[\hat e_Y(x)]^2 = g(x)^\top \Omega\, g(x), \qquad g(x) = \nabla c + x\,\nabla b,
\qquad \Omega = \operatorname{Cov}(\hat\theta),$$

$\Omega$ は独立な標本ごとのブロックからなる。大きさ $N$ の標本の得点 $A, B, \dots$ と中心モーメント
$\mu$ について、

$$N\operatorname{Cov}(\bar A, \bar B) = \sigma_{AB}, \qquad
N\operatorname{Cov}(\bar A, s_{BC}) = \mu_{ABC}, \qquad
N\operatorname{Cov}(s_{AB}, s_{CD}) = \mu_{ABCD} - \sigma_{AB}\sigma_{CD},$$

これはセル比率の多項分布の共分散をモーメントに移したもので、分布の仮定を置かない。EG の線形等化では
Braun & Holland (1982) の式になる。

$$\mathrm{SE}^2 = \sigma_Y^2\Bigl\{\frac{1}{N_X} + \frac{1}{N_Y}
+ \Bigl[\frac{\mathrm{sk}(X)}{N_X} + \frac{\mathrm{sk}(Y)}{N_Y}\Bigr] z
+ \Bigl[\frac{\mathrm{ku}(X) - 1}{4N_X} + \frac{\mathrm{ku}(Y) - 1}{4N_Y}\Bigr] z^2\Bigr\},
\qquad z = \frac{x - \mu_X}{\sigma_X}.$$

勾配: 平均・線形等化では $\partial b/\partial\sigma_X^2 = -b/(2\sigma_X^2)$、
$\partial b/\partial\sigma_Y^2 = b/(2\sigma_Y^2)$、
$\nabla c = \nabla\mu_Y - b\nabla\mu_X - \mu_X\nabla b$（平均等化は $b = 1$）。Tucker 法と Levine
観測得点法では、$\Delta_\mu = \mu_1(V) - \mu_2(V)$、$\Delta_\sigma = \sigma_1^2(V) - \sigma_2^2(V)$
として（§4.6）、

$$d\mu_s(X) = d\mu_1(X) - w_2\Delta_\mu\, d\gamma_1 - w_2\gamma_1\, d\Delta_\mu, \qquad
d\mu_s(Y) = d\mu_2(Y) + w_1\Delta_\mu\, d\gamma_2 + w_1\gamma_2\, d\Delta_\mu,$$

$$d\sigma_s^2(X) = d\sigma_1^2(X) + 2\gamma_1(-w_2\Delta_\sigma + w_1w_2\Delta_\mu^2)\, d\gamma_1
- w_2\gamma_1^2\, d\Delta_\sigma + 2w_1w_2\gamma_1^2\Delta_\mu\, d\Delta_\mu,$$

$$d\sigma_s^2(Y) = d\sigma_2^2(Y) + 2\gamma_2(w_1\Delta_\sigma + w_1w_2\Delta_\mu^2)\, d\gamma_2
+ w_1\gamma_2^2\, d\Delta_\sigma + 2w_1w_2\gamma_2^2\Delta_\mu\, d\Delta_\mu,$$

$$db = \frac b2\Bigl[\frac{d\sigma_s^2(Y)}{\sigma_s^2(Y)} - \frac{d\sigma_s^2(X)}{\sigma_s^2(X)}\Bigr],
\qquad dc = d\mu_s(Y) - b\, d\mu_s(X) - \mu_s(X)\, db,$$

$d\gamma$ は $\gamma$ の定義から求める（Tucker: $\partial\gamma/\partial\sigma_{XV} =
1/\sigma_V^2$、$\partial\gamma/\partial\sigma_V^2 = -\sigma_{XV}/\sigma_V^4$。Levine 内部アンカー:
$\sigma_X^2$ について $1/\sigma_{XV}$、$\sigma_{XV}$ について $-\sigma_X^2/\sigma_{XV}^2$。Levine
外部アンカー: $\sigma_X^2$、$\sigma_{XV}$、$\sigma_V^2$ についてそれぞれ
$1/(\sigma_V^2 + \sigma_{XV})$、$(\sigma_V^2 - \sigma_X^2)/(\sigma_V^2 + \sigma_{XV})^2$、
$-(\sigma_X^2 + \sigma_{XV})/(\sigma_V^2 + \sigma_{XV})^2$）。Levine 真値等化と連鎖線形等化も §4.6 の
式から同じように微分する。合成母集団の重みは定数として扱う。

**Braun–Holland 法**は同時分布全体に依存するので、セル確率 $p_{jl}$（母集団 1 の X と V）と
$q_{kl}$（母集団 2 の Y と V）について微分する。$e = \mu_s(Y) + b\,(x - \mu_s(X))$、
$A_j = -b\,x_j - b\,(x - \mu_s(X))(x_j - \mu_s(X))^2 / (2\sigma_s^2(X))$、
$B_k = y_k + b\,(x - \mu_s(X))(y_k - \mu_s(Y))^2 / (2\sigma_s^2(Y))$、
$\bar A_l = \sum_j A_j p_{jl}$、$\bar B_l = \sum_k B_k q_{kl}$ として、

$$\frac{\partial e}{\partial p_{jl}} = A_j\Bigl[w_1 + w_2\frac{h_{2l}}{h_{1l}}\Bigr]
- w_2\frac{h_{2l}}{h_{1l}^2}\bar A_l + w_1\frac{\bar B_l}{h_{2l}}, \qquad
\frac{\partial e}{\partial q_{kl}} = B_k\Bigl[w_2 + w_1\frac{h_{1l}}{h_{2l}}\Bigr]
- w_1\frac{h_{1l}}{h_{2l}^2}\bar B_l + w_2\frac{\bar A_l}{h_{1l}},$$

分散は $\sum_{\text{標本}}[\sum p\,(\partial e)^2 - (\sum p\,\partial e)^2]/N$。

**正規理論**（`"analytic_normal"`）: 勾配は同じで、$\Omega$ を（2 変量）正規分布のもとでの値にする。
つまり 3 次モーメントは 0、$\mu_{ABCD} - \sigma_{AB}\sigma_{CD} =
\sigma_{AC}\sigma_{BD} + \sigma_{AD}\sigma_{BC}$。線形等化では EG で
$\sigma_Y^2 (1/N_X + 1/N_Y)(1 + z^2/2)$、SG で $\sigma_Y^2 (1 - \rho)[z^2(1 + \rho) + 2]/N$ になる
（Lord, 1950; Angoff, 1971。単体テストで確認）。

**等パーセンタイル等化（EG）**（Lord, 1982; Kolen & Brennan, 2014, 7 章）。$p = P(x)$（割合）、
$y^*_U = \min\{y_k : G(y_k) > p\}$、$G_0 = G(y^*_U - \delta_Y)$、$g = G(y^*_U) - G_0$ として、

$$\mathrm{SE}^2 = \frac{\delta_Y^2}{g^2}\Bigl\{\frac{p(1 - p)}{N_X}
+ \frac{1}{N_Y}\Bigl[G_0 - p^2 + \frac{(p - G_0)^2}{g}\Bigr]\Bigr\}.$$

第 2 項は $Q(y)$ のデルタ法による分散そのもの。第 1 項はパーセンタイル順位を二項比率として扱っており、
離散得点ではその分散を $f(x)/(4N_X)$ だけ大きく見積もる。したがってこの式は近似である。参照用の 3 つの
データでは、パーセンタイル順位が 2〜98 の得点で、ブートストラップ標準誤差（2000 回）と Lord の式の比は
0.87〜1.13、平均は 0.98〜1.01 だった。

**ブートストラップ**（`"bootstrap"`。Kolen & Brennan, 2014, 7 章。`equate::bootstrap` と同じ）。
`n_replications` 回の反復それぞれで、各標本から $N$ 人を復元抽出する。度数データでは、観測された
相対度数を確率とする多項分布からの抽出になる（同時分布はセルを再抽出するので、2 つの得点の従属性は
保たれる）。X の標本を先に、Y の標本を後に抽出する。各ブートストラップ標本を同じ手法で等化し、等化後
得点の標準偏差（分母 $B - 1$）を標準誤差とする。`bootstrap_mean` はその平均。

| 手法（デザイン） | `analytic` | `analytic_normal` | `bootstrap` |
|---|---|---|---|
| 恒等 | 0 | 0 | 0 |
| 平均・線形（EG） | あり（Braun & Holland, 1982） | あり | あり |
| 平均・線形（SG） | あり | あり | あり |
| 等パーセンタイル（EG） | あり（Lord, 1982） | なし | あり |
| 等パーセンタイル（SG） | なし | なし | あり |
| Tucker、Levine 観測得点、連鎖線形 | あり | あり | あり |
| Levine 真値 | あり | あり | あり |
| Braun–Holland | あり（セル確率） | なし | あり |
| 頻度推定、連鎖等パーセンタイル | なし | なし | あり |

**決定**: 標準誤差は別の関数にせず `equate()` のオプションにする（既定は `standard_error=None` で、
これまでの呼び出しは変わらない）。入力も検証済みのオプションも同じだから。

**決定**: `"analytic"` は分布を仮定しないデルタ法を指す。R `equate` はアンカーテストの手法で両方を、
EG では分布を仮定しないものだけを返す。正規理論版は別の選択肢 `"analytic_normal"` にする。

**決定**: 解析的な式に代入する分散・共分散は、等化関数と同じく `ddof` に従う。3 次・4 次モーメントは
常に $N$ で割る。`ddof=1` なら EG の線形等化で `equate` の標準誤差と完全に一致する。

**決定**: ブートストラップは `rng`（`numpy.random.Generator` か非負の整数シード）を必須にし、なければ
エラーにする。どのブートストラップ結果も再現できるようにするため。引数名は flexpyctt と同じ `rng`、
反復回数は flexpyirt と同じ `n_replications`。

**決定**: 合成母集団の重みの既定値 $N_1/(N_1 + N_2)$ はデータから一度だけ計算し、ブートストラップ標本
の間で固定する（標本サイズは変わらない）。

**決定**: 等化できないブートストラップ標本（分散のない得点、Levine 法で共分散が正でない、結果が有限で
ない）は除き、`SparseDataWarning` で数を知らせる。結果の `n_replications` は実際に使った数。使える
標本が 2 つ未満ならエラー。

**決定**: $x$ のパーセンタイル順位が 0 か 1 のところでは、Lord の標準誤差を 0 とする（`equate` と
同じ）。式が値を持たないため。

**決定**: 3 種類とも度数を観測値として扱う。事前平滑化した分布を入力にすると、解析的な式はモデルを
当てはめたことを無視し、ブートストラップは平滑化した分布から再当てはめなしに抽出する（モデルを固定
したパラメトリック・ブートストラップ）。標本サイズは度数の合計（ブートストラップでは四捨五入）。
事前平滑化を考慮した標準誤差は扱わない（下記）。カーネル等化にはある。

**決定**: Braun–Holland 法の解析的標準誤差は、一方の母集団にしかないアンカー得点があるとエラーにする
（微分が存在しない）。ブートストラップは使える。

**扱わないもの**: SG の等パーセンタイル等化、頻度推定、連鎖等パーセンタイル等化の解析的標準誤差
（文献に式はある。例: Jarjoura & Kolen, 1985; Liou & Cheng, 1995。R `equate` に照合先がないので
ブートストラップのみ）。`equate()` で事前平滑化を考慮した標準誤差（`equate::bootstrap` のように
ブートストラップ標本ごとに対数線形モデルを当てはめ直す）。`kernel_equate()` のブートストラップ標準
誤差。ブートストラップによるバイアス、RMSE、パーセンタイル区間。

### 4.9 他のカーネルとバンド幅の選び方（E7）

**カーネル**（Lee & von Davier, 2011）。分布関数 $K$、密度 $k$、平均 0、分散 $\sigma_V^2$ のカーネル
変数 $V$ を使うと、§4.5 の連続化は次のようになる。

$$F_h(x) = \sum_j r_j\, K\bigl(R_{jX}(x)\bigr), \qquad
R_{jX}(x) = \frac{x - a_X x_j - (1 - a_X)\mu_X}{a_X h_X}, \qquad
a_X^2 = \frac{\sigma_X^2}{\sigma_X^2 + \sigma_V^2 h_X^2},$$

$$f_h(x) = \frac{1}{a_X h_X}\sum_j r_j\, k\bigl(R_{jX}(x)\bigr), \qquad
f_h'(x) = \frac{1}{(a_X h_X)^2}\sum_j r_j\, k'\bigl(R_{jX}(x)\bigr),$$

SEE に使う微分は形が変わらず、
$\partial F_h(x)/\partial r_j = K(R_{jX}(x)) - M_{jX}(x) f_h(x)$（$M_{jX}$ は同じ、$a_X$ はその
カーネルのもの）。平均と分散はどのカーネルでも保たれる（単体テスト）。

| `kernel` | $K(z)$ | $k(z)$ | $k'(z)$ | $\sigma_V^2$ |
|---|---|---|---|---|
| `"gaussian"` | $\Phi(z)$ | $\phi(z)$ | $-z\phi(z)$ | 1 |
| `"logistic"` | $1/(1 + e^{-z})$ | $K(1 - K)$ | $k\,(1 - 2K)$ | $\pi^2/3$ |
| `"uniform"` | $\min\{\max(z + \tfrac12, 0), 1\}$ | $[-\tfrac12, \tfrac12)$ で 1 | 0 | $1/12$ |

§4.5 のすべてのデザイン、SEE、SEED、PRE は、カーネルを差し替えた同じコードで計算する。§4.5 の
ペナルティはそのカーネルの密度で計算する。一様カーネルでは第 2 項が 0 になる。

**決定**: ロジスティックカーネルは標準ロジスティック、一様カーネルは $(-1/2, 1/2)$ 上の一様分布とする。
Lee & von Davier の「標準」版であり、`kequate`（`slog = 1`、`bunif = 0.5`）と `SNSequate` の既定でも
ある。尺度を変えた版はバンド幅を変えた同じ連続化（$\sigma_{V1} h_1 = \sigma_{V2} h_2$）なので、尺度
パラメータは用意しない。

**決定**: 一様カーネルの密度は半開区間 $[-1/2, 1/2)$ で 1 とする。隣り合うカーネルが接するところで
二重に数えないため（R の `dunif` は両端を含む）。違いが出るのは測度 0 の集合だけ。

**決定**: 一様カーネルでは、連続化した分布の台の外と、$h$ が得点の刻み幅より小さいときの得点の間で
$F_h$ が平らになる。分位点は台の中に収め、等化後得点で Y の密度が 0 のところは SEE を `nan` にする
（デルタ法が使えない）。バンド幅を刻み幅以上にすれば隙間はできない。

**決定**: 一様カーネルでは `linear=True` を受け付けない。台が有界なので、バンド幅を大きくしても線形
関数にならない。ロジスティックカーネルでは線形になる。`kequate` は線形関数と SEED を常にガウス
カーネルで計算する。こちらでは `result.standard_error_of_difference(kernel_equate(..., linear=True))` がそれにあたる。

**決定**: 一様カーネルのペナルティは、カーネルの端が取りうる得点を通過するところで不連続に変わる。
他のカーネルと同じ探索（格子、続いて区間を限った局所探索）を使い、見つかった最良の点を返す。

**バンド幅の選び方**（`bandwidth_method`、ガウスカーネル）。ペナルティのほかに:

- `"rule_of_thumb"`（Andersson & von Davier, 2014）:
  $h = 9\sigma/\sqrt{100N^{2/5} - 81}$。実際に使う密度に対する Silverman の経験則
  $a h = 0.9\,\sigma N^{-1/5}$ を $h$ について解いたもの。
- `"double_smoothing"`（Häggström & Wiberg, 2014）。大きなバンド幅 $g$ のパイロット連続化 $f_g$ を
  未知の密度の代わりに使う。取りうる得点とその中点からなる格子 $x^*_l$（$l = 1..2J - 1$）の上で、

  $$\mathrm{DS}(h) = \sum_l \Bigl[\sum_j f_g(x_j)\,\frac{1}{a h}\phi\bigl(R_j(x^*_l)\bigr)
  - r^*_l\Bigr]^2,$$

  $r^*_l$ は取りうる得点では $r_j$、中点では $f_g(x^*_l)$。
- `"cross_validation"`: `kequate` の 1 個抜き基準。

  $$\mathrm{CV}(h) = \sum_j \bigl(r_j - \hat r_{(j)}\bigr)^2, \qquad
  \hat r_{(j)} = \frac{\sum_{i \ne j} r_i\,\phi(R_i(x_j))}{\sum_{i \ne j}\phi(R_i(x_j))}.$$

ペナルティと同じく、後の 2 つは得点を刻み幅の単位で測って計算し、§4.5 の格子探索と局所探索で最小化
する。

**決定**: 3 つの規則は `kernel_equate()` のオプション（`bandwidth_method`）にする。使ったバンド幅は
結果に入る。公開関数は増やさない。

**決定**: 経験則の $\sigma$ は連続化する分布の標準偏差（連続化の他の部分と同じ母集団形。`kequate` は
分散に $N/(N - 1)$ を掛ける）。$N$ はその版を受けた標本の大きさ: EG では $N_X$・$N_Y$、SG では $N$、
アンカーテストのデザインでは X（とそのアンカー）に母集団 P、Y（とそのアンカー）に母集団 Q の大きさ
（`kequate` と同じ）。各版が 2 つの標本で観測される CB デザインでは受け付けない。

**決定**: 二重平滑化のパイロットバンド幅は得点の刻み幅の 4 倍とし、候補はそれ未満で探す。出典は
パイロットを「大きく、主観的に選ぶ」としており、4 は `kequate` の値（探索区間の上端）。上限を置かない
と、短いテスト（参照データの 9 点のアンカー）では基準が最大のバンド幅で最小になる。

**決定**: `"cross_validation"` は `kequate` の基準（`CV = TRUE`）で、名前もそれに合わせる。標本を
無作為に 2 つに分けて繰り返す Liang & von Davier (2014) の尤度交差検証ではない。今回は原論文を入手
できず、上の式は Wallin, Häggström & Wiberg (2021) と `kequate` のソースによる。検証の限界として
ここに記す。

**決定**: SEE は、どの規則でも選んだバンド幅を固定値として扱う（同書がペナルティについてそうして
いるのと同じ）。Andersson & von Davier (2014) は、$h$ が $\hat\sigma$ に比例することを考慮した経験則
用の SEE を与えている。`kequate` のその実装（`altopt = TRUE`）はこちらで導いた微分と一致しない
（§7）ので、使える参照がなく、扱わない。

**扱わないもの**: `SNSequate` の Epanechnikov カーネルと適応カーネル。`kequate` の
`"stdgaussian"` カーネル。ロジスティック・一様カーネルの尺度パラメータ。ガウス以外のカーネルでの
バンド幅規則。Liang & von Davier (2014) の尤度交差検証。データに依存するバンド幅についての
Andersson & von Davier (2014) の SEE。CB デザインでの経験則。

### 4.10 小標本向けの手法（E8）

上の手法には標本が小さすぎるときのための 3 つの手法: 名目重み平均等化、円弧等化、恒等関数との合成
（synthetic function）。式ははじめ Albano (2016) からとり、そのあと**原論文と照合した**（2026-12-30）。
円弧等化は Livingston & Kim (2009)、その 2 つの版は Kim & Livingston (2010)、名目重み法は Babcock,
Albano & Raymond (2012)。Kim, von Davier & Haberman (2008) は入手できていない（下の「恒等関数との
合成」を参照）。論文に書かれていない点は、以下で「決定」として示す。

**名目重み平均等化**（NEAT。Babcock, Albano & Raymond, 2012。Albano, 2016 の「Nominal weights」節）。
§4.6 の合成母集団での平均等化で、Tucker 法の回帰の傾き $\gamma$ をテストの長さの比に置き換える。

$$\gamma_1 = \frac{K_X}{K_V}, \qquad \gamma_2 = \frac{K_Y}{K_V}$$

$K_X$、$K_Y$、$K_V$ は X、Y、アンカー V の項目数。§4.6 と同じ
$\mu_s(X) = \mu_1(X) - w_2\gamma_1[\mu_1(V) - \mu_2(V)]$、
$\mu_s(Y) = \mu_2(Y) + w_1\gamma_2[\mu_1(V) - \mu_2(V)]$ を使って

$$e_Y(x) = x - \mu_s(X) + \mu_s(Y).$$

分散も共分散も推定しない。全体のテストとアンカーが同じものを測り、1 項目あたりの難しさが同じで
あることを仮定している。これは Babcock et al. (2012) の式 11〜15 である。同論文が提案しているのは
平均等化の版だけで、合成母集団の重みは標本サイズに比例させることが多いとしている（§4.6 の既定）。

Babcock et al. (2012) はこの手法を**内部アンカー**について書いている。アンカー項目は両方の版に
含まれ、$K_X$ と $K_Y$ はアンカー項目を含む版全体の項目数で、付録の導出もそれを前提にしている
（全体得点とアンカー得点の共分散 / アンカー得点の分散 $\approx K_X/K_V$）。外部アンカーは扱って
いない。flexpyequate は与えられた同時分布に同じ式を当てはめるので、外部アンカーでの結果は論文の
範囲を超える。それを拒否するかどうかはオーナーの判断が要る点として残す。

**決定**: `method=NominalWeights(n_items_x=K_X, n_items_y=K_Y, n_items_anchor=K_V)`（§5）。
`method="nominal_weights"` は `NominalWeights()` の短縮形。項目数は 3 つとも渡すか、3 つとも省く。
省いたときは、それぞれ得点尺度の刻みの数 $(\text{最高点} - \text{最低点})/\delta$ とする。正答数得点
$0, 1, \dots, K$ ならこれは項目数に等しい。`ScoreDistribution` は何項目から作られたかを知らないので、
それ以外の採点方法では項目数を渡す必要がある。

**決定**: 平均等化の版だけを扱う。`equate` には線形の版（名目の $\gamma$ を入れた §4.6 の合成母集団
の標準偏差を使う）もあるが、Babcock et al. (2012) が提案したものではないので扱わない。

**円弧等化**（Livingston & Kim, 2009。Kim & Livingston, 2010。Albano, 2016 の「Circle-arc functions」
節）。Livingston & Kim (2009, pp. 334–336) が式を与えているのは下の単純化版である（$L(x)$、
$y^* = y - L(x)$、$x_c$、$y_c$、$r$、符号の規則）。3 点を通る円そのものを使う案は「可能」と述べる
だけである。「symmetric」「simplified」の名前は Kim & Livingston (2010, p. 287) によるもので、同論文は
この 2 つが Livingston & Kim (2008) の ETS 報告の「Method 1」「Method 2」に当たると述べている。下の
対称版の式は、3 点を通る円という定義からここで導いたものである。等化関数は 3 点を
通る円の弧である。あらかじめ決めておく下端 $(x_L, y_L)$ と上端 $(x_H, y_H)$、データから推定する
中間点 $(x_M, y_M)$。2 つの端点を通る直線を

$$\ell(x) = y_L + \frac{y_H - y_L}{x_H - x_L}\,(x - x_L)$$

とする。

*対称版*（symmetric）: 3 点を通る円。中心 $(x_c, y_c)$ は次の連立方程式の解。

$$2(x_L - x_H)\,x_c + 2(y_L - y_H)\,y_c = x_L^2 - x_H^2 + y_L^2 - y_H^2,$$

$$2(x_M - x_H)\,x_c + 2(y_M - y_H)\,y_c = x_M^2 - x_H^2 + y_M^2 - y_H^2,$$

半径は $r = \sqrt{(x_c - x_L)^2 + (y_c - y_L)^2}$ で、

$$e_Y(x) = y_c \pm \sqrt{r^2 - (x - x_c)^2}.$$

符号は $y_M > \ell(x_M)$ のとき $+$、$y_M < \ell(x_M)$ のとき $-$。

*単純化版*（simplified）: 直線 $\ell$ に、$(x_L, 0)$、$(x_M, y_M^*)$、$(x_H, 0)$ を通る弧を加える。
ここで $y_M^* = y_M - \ell(x_M)$。その円の中心は

$$x_c^* = \frac{x_H^2 - x_L^2}{2(x_H - x_L)}, \qquad
y_c^* = \frac{x_L^2 (x_H - x_M) - (x_M^2 + y_M^{*2})(x_H - x_L) + x_H^2 (x_M - x_L)}
{2\,y_M^* (x_L - x_H)},$$

半径は $r^* = \sqrt{(x_c^* - x_L)^2 + y_c^{*2}}$ で、

$$e_Y(x) = \ell(x) + y_c^* \pm \sqrt{r^{*2} - (x - x_c^*)^2}.$$

符号は $y_M^*$ の符号。

*中間点。* 等価群と単一群では $(\mu_X, \mu_Y)$、つまり X の平均での平均等化。アンカーテストがある
とき、Livingston & Kim (2009, p. 336) が提案するのは新版の平均での連鎖線形等化
$y_M = \mu_2(Y) + \frac{\sigma_2(Y)}{\sigma_2(V)}[\mu_1(V) - \mu_2(V)]$ で、これが
`CircleArc(midpoint="chained_linear")` である。ほかの選択肢は Albano (2016) の「Methods for the circle-arc
function」節と「Chained linear equating」節のもの。

| `midpoint` | $(x_M, y_M)$ |
|---|---|
| `"nominal_weights"`、`"tucker"`、`"levine_observed"`、`"braun_holland"` | $(\mu_s(X), \mu_s(Y))$。その手法の合成母集団での平均（§4.6 と上記） |
| `"chained_mean"` | $(\mu_1(X),\ \mu_2(Y) + \mu_1(V) - \mu_2(V))$ |
| `"chained_linear"` | $\bigl(\mu_1(X),\ \mu_2(Y) + \frac{\sigma_2(Y)}{\sigma_2(V)}[\mu_1(V) - \mu_2(V)]\bigr)$ |

**決定**: `method=CircleArc(arc=..., midpoint=..., low_point=..., high_point=...)`（§5）。
`method="circle_arc"` は `CircleArc()` の短縮形。`arc="simplified"`（既定）または `"symmetric"`。
`midpoint` は上の表の文字列か、項目数を持つ `NominalWeights` オブジェクト（`"nominal_weights"` は
`NominalWeights()` の短縮形）。単純化版は
Livingston & Kim (2009) が提案している版で、Kim & Livingston (2010) は両者の精度の差はごく小さく
単純化版がわずかに良いと報告している。`equate` の既定でもある。

**決定**: 端点を通らない弧はエラーにする。どちらの式も円の半分（$y_c \pm \sqrt{\cdot}$）をとるので、
その半円が両端点を含むのは、中間点が $\ell$ から離れすぎていないときだけである。

- 単純化版: $(x_M - x_c^*)^2 + y_M^{*2} \le (x_H - x_L)^2/4$。つまり $(x_M, y_M^*)$ が、
  $(x_L, 0)$ と $(x_H, 0)$ を結ぶ弦を直径とする円の内側にある。中心が弦の向こう側にある
  （$\pm y_c^* \le 0$）ことと同じ。
- 対称版: $\pm(y_L - y_c) \ge 0$ かつ $\pm(y_H - y_c) \ge 0$。

そうでないとき、式は端点の一方または両方を通らない曲線を返す（$x_L$ で $y_L$ でなく $2y_c - y_L$ に
なる）。論文はこの条件に触れておらず、`equate` はその曲線を返す。ここでは
`SpecificationError` を投げる（ブートストラップ標本で起きたときはその標本を除き、
`SparseDataWarning` を出す）。実際のテストデータでは中間点は $\ell$ の近くにあり、条件には十分な
余裕がある。

**決定**: 端点の既定は最低点と最高点、$(x_1, y_1)$ と $(x_J, y_K)$。
`CircleArc(low_point=(x, y), high_point=(x, y))` で変えられる。$x_L < x_M < x_H$ が必要。Livingston & Kim (2009) では、上端は
取りうる最高点、下端は「意味のある」最低点（多肢選択テストなら当て推量で期待される得点）である。
したがって**論文の推奨は `low_point=(X の当て推量の期待得点, Y の当て推量の期待得点)`** である。
下端の既定を取りうる最低点にするのは `equate` に合わせたここでの決定で、`ScoreDistribution` が
当て推量の期待得点を知らないためである。

**決定**: 下端より下の得点は、取りうる最低点 $(x_1, y_1)$ と下端を結ぶ直線で等化する。

$$e_Y(x) = y_1 + \frac{y_L - y_1}{x_L - x_1}\,(x - x_1), \qquad x < x_L.$$

これは Livingston & Kim (2009, p. 332) の定めである（弧の下端を、2 つの版の取りうる最低点を表す点と
線分で結ぶ）。上端より上の得点は、上端と取りうる最高点 $(x_J, y_K)$ を結ぶ直線で等化する。
**論文にこの場合の記述はない**（論文の上端は常に取りうる最高点である）。対称性からここで決めた。
どちらも端点で連続で、4 つの点がすべて固定なので標準誤差はそこで 0 になる。端点を得点尺度の外に
指定したときは結ぶ相手がないので、$\ell$ を延長する。`equate` は両側とも $\ell$ を延長する（§7 の
既知の違い）。

**決定**: 中間点が $\ell$ の上にあるとき（$1$ と $|y_H - y_L|$ の大きいほうの $10^{-12}$ 倍以内）は
円が退化するので、等化関数は $\ell$ そのものとする。

**決定**: 単純化版の弧は、$h = (x_H - x_L)/2$、$d = x - x_c^*$ として
$\pm\,(h^2 - d^2)\big/\bigl(\sqrt{r^{*2} - d^2} + |y_c^*|\bigr)$ で計算する。上の条件のもとでは
$r^{*2} - y_c^{*2} = h^2$ なのでこれは $y_c^* \pm \sqrt{r^{*2} - d^2}$ に等しく、大きさ
$h^2/(2|y_M^*|)$ の 2 数の引き算を避けられる。

**決定**: アンカーテストがあるとき `midpoint` に既定値はない。手法によって中間点が違うので、何を
選んだかが呼び出しに見えるようにする。Livingston & Kim (2009) の提案は `"chained_linear"` である。アンカーテストがないとき、中間点は平均の
組なので `midpoint` は受け付けない。Levine 法の中間点にはアンカーの種類が要る: `midpoint=LevineObserved(anchor=...)`（§5.1）。
`synthetic_weight` は §4.6 と同じように効く。`ddof` はどの中間点にも影響しない（分散は 1 つの母集団
の中の比としてだけ現れる）。

**恒等関数との合成**（synthetic function。Kim, von Davier & Haberman, 2008。Albano, 2016 の
「Composite functions」節の合成関数で、2 つの成分の一方を恒等関数にしたもの）。**原論文は入手できて
おらず、照合していない。** 式は二次的な記述とは一致する: Babcock et al. (2012, 式 10) の
$\mathrm{Syn} = w\,e + (1 - w)\,\mathrm{ID}$、Livingston & Kim (2009, 表 1) の「連鎖線形等化と
恒等関数の平均」。重みの向きに注意: `identity_weight` $w_I$ は恒等関数の側の重みで、Babcock et al. の
$w$ は等化関数の側の重みである（$w = 1 - w_I$）。等化関数と恒等関数の加重平均。

$$e_Y^{\,syn}(x) = (1 - w_I)\,e_Y(x) + w_I\,x, \qquad 0 \le w_I \le 1.$$

線形の手法では結果も線形で、傾きは $(1 - w_I)\,b + w_I$、切片は $(1 - w_I)\,c$。

**決定**: `identity_weight`（$w_I$）は `equate()` の引数とし、すべての手法と組み合わせられる。
こうするとブートストラップが手順全体を再抽出する。名前に「synthetic」を使わないのは、
`synthetic_weight` がすでに合成母集団の意味で使っているから。`None`（既定）は平均をとらない。
`0.0` は同じ等化後得点を返す。

**決定**: 恒等関数は §4.2 と同じ $e(x) = x$（「同じ観測得点を等価とみなす」。Babcock et al., 2012,
p. 612）。`equate` の恒等関数は 2 つの尺度の端点を通る直線で、
尺度が一致するときだけ $x$ になる。その連結（linking）の版は扱わない。

**標準誤差。** `standard_error="bootstrap"` は 3 つの手法すべてで使える（端点、項目数、
`identity_weight` はブートストラップ標本を通して固定する）。

**決定**: 解析的な標準誤差も出す。`equate` に比べる相手はなく、論文にも式はない。上の式に
§4.8 のデルタ法を当てはめて導いたもので、理論値で検証する（§7 のケース T1〜T3）。Livingston & Kim
(2009, p. 340) は、円弧等化の反復間の標準偏差が端点に近づくと 0 に減ると述べており、下の式の
振る舞いと合う。

*名目重み。* $c = w_2\gamma_1 + w_1\gamma_2$ は定数なので、等化後得点は 4 つの標本平均の 1 次式
$e_Y(x) = x - [\bar X_1 - c\,\bar V_1] + [\bar Y_2 - c\,\bar V_2]$ になる。したがって分散は（分散・
共分散を与えれば）厳密で、どの得点でも同じである。

$$\mathrm{SE}^2 = \frac{\sigma_1^2(X) - 2c\,\sigma_1(X, V) + c^2\sigma_1^2(V)}{N_1}
+ \frac{\sigma_2^2(Y) - 2c\,\sigma_2(Y, V) + c^2\sigma_2^2(V)}{N_2}.$$

*円弧等化。* 端点は固定なので、弧がデータによるのは中間点を通してだけである。

$$\mathrm{SE}[\hat e_Y(x)]^2 = g(x)^\top \operatorname{Cov}(\hat x_M, \hat y_M)\, g(x),
\qquad g(x) = \Bigl(\frac{\partial e_Y(x)}{\partial x_M},
\frac{\partial e_Y(x)}{\partial y_M}\Bigr).$$

弧の微分。2 つの端点を通る円の中心は $m + t\,n$ にある（$m$ は弦の中点、$n$ は弦の法線、$h$ は弦の
長さの半分）。点 $P$ は、パラメータが
$t = \psi(P) = (\lVert P - m\rVert^2 - h^2) / (2 (P - m)^\top n)$ の円の上にあり、
$\nabla\psi(P) = (P - C)/((P - m)^\top n)$（$C$ は中心）。等化後得点は
$\psi(x, e) = \psi(x_M, y_M)$ で決まるので、対称版では $P = (x, e_Y(x))$、$M = (x_M, y_M)$ として

$$g(x) = \frac{(P - m)^\top n}{(M - m)^\top n}\;\frac{M - C}{e_Y(x) - y_c}.$$

単純化版では、同じことが点 $(x_L, 0)$、$(x_M, y_M^*)$、$(x_H, 0)$ について成り立つ。
$s = e_Y(x) - \ell(x)$、$\ell$ の傾きを $b_\ell$ として

$$\frac{\partial e}{\partial y_M} = \frac{s}{s - y_c^*}\,\frac{y_M^* - y_c^*}{y_M^*}, \qquad
\frac{\partial e}{\partial x_M} = \frac{s}{s - y_c^*}\,\frac{x_M - x_c^*}{y_M^*}
- b_\ell\,\frac{\partial e}{\partial y_M}.$$

中間点が $\ell$ の上にあるときは、どちらも極限
$\partial e/\partial y_M = (x_H - x)(x - x_L)/[(x_H - x_M)(x_M - x_L)]$、
$\partial e/\partial x_M = -b_\ell\,\partial e/\partial y_M$ をとる。端点とその外側では $g = 0$ で、
標準誤差は 0 になる（固定した点なので当然である）。$x = x_M$ では $g = (-e_Y'(x_M), 1)$。

中間点の共分散行列:

| デザイン、`midpoint` | $\operatorname{Cov}(\hat x_M, \hat y_M)$ |
|---|---|
| 等価群 | $\operatorname{diag}(\sigma_X^2/N_X,\ \sigma_Y^2/N_Y)$ |
| 単一群 | $\frac{1}{N}\begin{pmatrix}\sigma_X^2 & \sigma_{XY}\\ \sigma_{XY} & \sigma_Y^2\end{pmatrix}$ |
| `"nominal_weights"`、`"chained_mean"` | §4.8 の $\Omega$ を使った $G\,\Omega\,G^\top$。中間点は平均の 1 次式なので厳密 |
| `"tucker"`、`"levine_observed"` | §4.8 の $d\mu_s(X)$、$d\mu_s(Y)$ を使った $G\,\Omega\,G^\top$ |
| `"chained_linear"` | $dy_M = d\mu_2(Y) + \Delta_\mu\,dk + k\,d\Delta_\mu$、$k = \sigma_2(Y)/\sigma_2(V)$ を使った $G\,\Omega\,G^\top$ |
| `"braun_holland"` | §4.8 と同じセル確率についてのデルタ法。$A_j = g_1(x)\,x_j$、$B_k = g_2(x)\,y_k$ |

`"analytic_normal"` は正規理論の $\Omega$ を使う。`"analytic"` と違う値になるのは Tucker、Levine、
連鎖線形の中間点だけで（ほかは平均だけによる）、Braun–Holland の中間点にはない。

*恒等関数との合成。* 恒等関数は推定しないので、解析的な標準誤差がある手法すべてで

$$\mathrm{SE}[(1 - w_I)\,\hat e_Y(x) + w_I x] = (1 - w_I)\,\mathrm{SE}[\hat e_Y(x)].$$

**扱わないもの**: 名目重み法の線形の版。複数のアンカーテスト。`equate` の一般線形関数
（general linear）。線形関数の平均についての Holland & Strawderman (2011) の対称な重み。恒等関数と
複数の等化関数の平均（E10 の合成関数で扱う予定）。新版の標本のほうが参照版の標本より大きいときの、
Livingston & Kim (2009, p. 337) の代わりの中間点（$y_M$ を参照版の平均とし、$x_M$ を連鎖線形等化で
求める）。これらを E8 に入れなかったのは範囲の問題で、R に照合先がないからではない。頻度推定による中間点は別の選択肢に
しない。その合成母集団の平均は `"braun_holland"` のものと同じである。

### 4.11 対数線形モデルの選択と適合の診断（E9）

§4.4 への追加。観測度数 $n_j$、当てはめた度数 $m_j$、受験者数 $N = \sum_j n_j$、セル数 $K$、母数の数 $p$
（項と切片）、Poisson 対数尤度 $\ell = \sum_j [n_j \log m_j - m_j - \log n_j!]$。

**指示変数の項。** 1 つの得点のモデルに、可能な得点の集合 $S$ に対する項 $\beta_S\, 1\{x_j \in S\}$ を
足す（Holland & Thayer, 2000: 多すぎる、または少なすぎる得点。たとえば 0 点や、ある数の倍数）。尤度方程式に
$\sum_{j \in S} m_j = \sum_{j \in S} n_j$ が加わる。1 つの得点 $S = \{x_s\}$ なら、当てはめた度数は観測度数に
一致する（$m_s = n_s$）。§4.4 の積率は保たれたままである。

**決定**: `presmooth(x, indicators=[0, (5, 10, 15)])`。要素 1 つが項 1 つで、得点 1 つか、項を共有する得点の
タプル。次は `SpecificationError` で拒否する: 可能な得点でない得点。2 つの項に入っている得点。観測度数の
合計が 0 の集合（最尤推定値が存在しない。$\beta_S \to -\infty$）。多項式の項と線形従属な項。指示変数の項は
1 つの得点のモデルだけで、同時分布（セルの指示変数）は扱わない。

**Freeman–Tukey 残差。** $\mathrm{FT}_j = \sqrt{n_j} + \sqrt{n_j + 1} - \sqrt{4 m_j + 1}$。モデルが正しければ
近似的に標準正規分布に従う（Holland & Thayer, 2000）。その 2 乗和が §4.4 の Freeman–Tukey カイ二乗である。
`LoglinearResult.freeman_tukey_residuals` は度数と同じ形の配列。

**情報量規準。**

$$\mathrm{AIC} = -2\ell + 2p, \qquad \mathrm{BIC} = -2\ell + p \log N, \qquad
\mathrm{CAIC} = -2\ell + p\,(1 + \log N)$$

（Akaike, 1974; Schwarz, 1978; Bozdogan, 1987）。したがって $\mathrm{CAIC} = \mathrm{BIC} + p$。

**決定**（オーナー、2026-12-30）: BIC と CAIC の標本サイズ $N$ は受験者数とする（Liu & Kolen, 2019 の
式 2〜4 と同じ）。R の Poisson `glm` に対する `BIC()` と、それを使う `equate` はセル数 $K$ を使う
（§7「既知の違い」）。BIC の R との照合は、R の対数尤度と母数の数から組み直して行う。標本サイズはコードの
1 か所（`_sample_size`）で決めている。

**決定**: 母数の数 $p$ は切片を含めて数える。次数 $C$ の多項式なら $p = C + 1$ で、交差項と指示変数の項
1 つにつき 1 を足す。Liu & Kolen (2019) の $C + 1$、R の `glm` の係数の数と同じである。

**決定**: 3 つの規準は $-2\ell + \text{罰則}$ の形で返す。AIC はこの形で R の `AIC()` の値になる（E2）。
Liu & Kolen (2019) は $G^2 + \text{罰則}$ の形で書く: $\mathrm{AIC} = G^2 + 2(C + 1)$、
$\mathrm{BIC} = G^2 + \log(N)(C + 1)$、$\mathrm{CAIC} = G^2 + [1 + \log(N)](C + 1)$。飽和モデルの対数尤度を
$\ell_{\mathrm{sat}} = \sum_j [n_j \log n_j - n_j - \log n_j!]$ とすると $G^2 = 2(\ell_{\mathrm{sat}} - \ell)$
なので、2 つの形の差は $-2\ell_{\mathrm{sat}}$ で、同じ観測分布のモデルならどれでも同じである。モデル間の
差と選ばれるモデルは同じで、値は違う。文献の形は、表の `likelihood_ratio` に罰則を足したものである。
多項尤度（$N$ を所与）にすると、どのモデルでも $\ell$ が定数だけ、$p$ が 1 だけ変わり、これもモデル間の差を
変えない。

**モデルの比較。** `compare_presmoothing(models)` は、同じ観測分布に当てはめたモデルを受け取り、モデルごとに
1 行を返す: $p$、残差自由度 $K - p$、$G^2$、Pearson と Freeman–Tukey のカイ二乗、AIC、BIC、CAIC、そして 1 つ前の
モデルに対する尤度比検定

$$\Delta G^2_k = G^2_{k-1} - G^2_k, \qquad \Delta\mathrm{df}_k = p_k - p_{k-1}, \qquad
P_k = \Pr\bigl(\chi^2_{\Delta\mathrm{df}_k} > \Delta G^2_k\bigr).$$

検定の列は、モデル $k - 1$ がモデル $k$ に入れ子になっていて（その計画行列の列がモデル $k$ の列の張る
空間に入る。数値的に確かめる）、$\Delta\mathrm{df}_k > 0$ のときだけ埋める。そうでなければ 3 列とも NaN。

**モデルの選択。** `select_presmoothing(models, criterion=...)`:

- `"aic"`、`"bic"`、`"caic"`: 値が最小のモデル。同じ値なら最初のもの。
- `"likelihood_ratio"`: モデルは渡した順に入れ子でなければならない。1 つ前のモデルより有意によい最後の
  モデル $\max\{k : P_k < \alpha\}$ を選び、なければ最初のモデルを選ぶ。つまり、それより後のどの段階も
  有意でない最小のモデルである（`equate` の規則）。$\alpha$ は `significance_level` で、検定 1 つずつの
  水準（既定 0.05）。

モデルは呼ぶ側が当てはめる（`[presmooth(x, degree=d) for d in range(1, 9)]`）ので、次数・交差項・指示変数の
どんな列でも比べられる。この関数は当てはめ直さない。

**条件つき積率。** 確率 $p_{jk}$ の同時分布について、
`BivariateScoreDistribution.conditional_moments(given="y")` は得点 $y_k$ ごとに、X の条件つき分布
$p_{j|k} = p_{jk} / \sum_{j'} p_{j'k}$ の度数の合計、平均 $\mu_k = \sum_j p_{j|k} x_j$、分散
$\sigma_k^2 = \sum_j p_{j|k} (x_j - \mu_k)^2$、歪度 $\sum_j p_{j|k} (x_j - \mu_k)^3 / \sigma_k^3$、尖度
$\sum_j p_{j|k} (x_j - \mu_k)^4 / \sigma_k^4$ を返す（§4.1 の定義。正規分布で 3）。`given="x"` は $x_j$ ごとの
Y について同じ。2 変量モデルは、当てはめた分布の条件つき積率を観測分布のものと比べて確かめる
（von Davier, Holland & Thayer, 2004）。度数が 0 の条件の得点は NaN。条件つき分散が 0 のときの歪度と尖度も
NaN。

扱わないもの: `equate` の表のほかの列（Cressie–Read、Goodman）を規準にすること。2 変量モデルの列の
自動生成（2 つの得点に対する `equate` の `stepup`）。同時分布のセルへの指示変数の項。`SNSequate::gof`。

### 4.12 等化関数の評価（E10）

**ブートストラップの偏りと平均 2 乗誤差の平方根。** ブートストラップの反復 $b = 1, \dots, B$ の
等化後得点を $\hat e_b(x)$（§4.8）、その平均を $\bar e(x)$、規準の関数を $e^c(x)$ とすると、

$$\mathrm{bias}(x) = \bar e(x) - e^c(x), \qquad
\mathrm{RMSE}(x) = \sqrt{\frac{1}{B} \sum_b \bigl[\hat e_b(x) - e^c(x)\bigr]^2}
= \sqrt{\mathrm{bias}(x)^2 + \frac{B - 1}{B}\,\mathrm{SE}_{boot}(x)^2} .$$

これは R `equate::bootstrap(crit = )` の値である。Albano (2016, 付録 D) は
$\mathrm{RMSE} = \sqrt{\mathrm{bias}^2 + \mathrm{SE}^2}$、標準誤差は $R$ で割る、と書いている。
パッケージは `se` を $R - 1$ で割って返し（§4.8 と同じ）、RMSE は上の式なので、恒等式には
$(B - 1)/B$ がつく。

**決定**: `Bootstrap(rng=..., criterion=...)`。`criterion` は X 版のとりうる得点ごとに 1 つの値
（別の手法の `equated`、またはシミュレーションでの真の関数）。結果には `bootstrap_mean` に加えて
`bootstrap_bias` と `bootstrap_rmse` が入る。**決定**（オーナー、2026-12-31）: 規準を指定しないときは、
標本全体から推定した関数を規準にする。このとき `bootstrap_bias` はブートストラップによる偏りの
推定値 $\bar e(x) - \hat e(x)$（Efron & Tibshirani, 1993。本文は未確認）で、2 つのフィールドは
常に入る。`equate` は `crit` がないと偏りを返さない。`equate` の得点全体の要約（`summary()`:
3 つの誤差の平均と度数で重みづけた平均）は提供しない。

**伝統的な手法の等化の差の標準誤差（SEED）。** 同じ標本から推定した 2 つの等化関数について、

$$\mathrm{SEED}(x) = \sqrt{\operatorname{Var}[\hat e_1(x) - \hat e_2(x)]}
= \sqrt{\operatorname{Var}[\hat e_1(x)] + \operatorname{Var}[\hat e_2(x)]
- 2 \operatorname{Cov}[\hat e_1(x), \hat e_2(x)]}$$

（von Davier, Holland & Thayer, 2004。カーネル等化について。§4.5）。Moses & Zhang (2011。ETS
RR-10-25 として読んだ。式 7) は、伝統的な手法について、共通の共分散行列を 1 つ使って差に
デルタ法を当てる形で与えている。2 つの関数を計算するもとになる統計量を $\delta$、その共分散行列を
$\Sigma_\delta$ として、

$$\mathrm{SEED}(x)^2 = \Bigl[\frac{\partial e_1(x)}{\partial \delta} -
\frac{\partial e_2(x)}{\partial \delta}\Bigr] \Sigma_\delta
\Bigl[\frac{\partial e_1(x)}{\partial \delta} - \frac{\partial e_2(x)}{\partial \delta}\Bigr]^\top .$$

2 つの手法が何に依存するかで、3 通りに求める。

1. *どちらもモーメントの関数*（identity、mean、linear、Tucker、Levine の観測得点法と真値法、連鎖線形、
   名目重み、円弧。Braun–Holland の中間点を除く）: $\delta$ はそのデザインの平均・分散・共分散の
   ベクトルで、勾配と $\Omega$ は §4.8 と §4.10 のもの。正規理論の $\Omega$ を使うと
   `"analytic_normal"` になる。
2. *等価群で、一方が等パーセンタイル等化*（Moses & Zhang, 2011, 表 1–2）: $\delta = (r, s)$、X と Y の
   得点の確率で、$\Sigma_r = (D_r - r r^\top)/N_X$、$\Sigma_s = (D_s - s s^\top)/N_Y$。
   $p = P(x_{j^*})$、$y_u = \min\{y_k : G(y_k) > p\}$（$e_Y(x_{j^*})$ が入る区間の得点）、$\delta_Y$ を
   Y の得点の増分として、

   $$\frac{\partial e_Y(x_{j^*})}{\partial r_j} = \frac{\delta_Y}{s_u}
   \Bigl[1\{j < j^*\} + \tfrac12\, 1\{j = j^*\}\Bigr], \qquad
   \frac{\partial e_Y(x_{j^*})}{\partial s_k} = -\frac{\delta_Y}{s_u}
   \Bigl[1\{k < u\} + \frac{p - G(y_{u-1})}{s_u}\, 1\{k = u\}\Bigr],$$

   $p$ が 0 または 1 のところでは 0。モーメントの手法は連鎖律で写す:
   $\partial\mu_X/\partial r_j = x_j$、$\partial\sigma_X^2/\partial r_j = c\,(x_j - \mu_X)^2$、
   $c = N/(N - \mathrm{ddof})$（導関数の列に定数を足しても、$\Sigma_r 1 = 0$ なので何も変わらない）。
   Moses & Zhang は線形等化の導関数を別の形で印刷している。ここで使うのは §4.8 のもので、
   モーメントの手法どうしの組では 1 と 2 が一致することを確かめる。
3. *ブートストラップ*（どの組、どのデザインでも）: ブートストラップ標本ごとに両方の手法で等化し、
   差の標準偏差（$B - 1$ で割る）を SEED とする。

等価群以外（単一群、アンカーテスト）での 1 は、このライブラリの勾配を使った同じデルタ法である。
Moses & Zhang は、自分たちの方法がそれらのデザインに拡張できると述べるだけである。理論値で検証する
（§7、T6）。

**わかったこと。** 2 の導関数を使うと、等パーセンタイル等化の分散は

$$\operatorname{Var}[\hat e_Y(x_{j^*})] \approx \frac{\delta_Y^2}{s_u^2} \Bigl\{
\frac{F(x_{j^*-1}) + r_{j^*}/4 - p^2}{N_X}
+ \frac{1}{N_Y}\Bigl[G(y_{u-1}) - p^2 + \frac{(p - G(y_{u-1}))^2}{s_u}\Bigr] \Bigr\}$$

となる。§4.8 の Lord (1982) の式と違うのは X 版の項だけで、Lord の式は $p(1 - p)$、つまり
$r_{j^*}/4$ だけ大きい。既知の母集団（7 つの得点、各版 $N = 2000$、20000 標本）からのシミュレーション
では、等化後得点の標準偏差は上の式と合い（たとえば 0.0668 に対して 0.0668）、Lord の式（0.0723）より
小さい。`equate(method="equipercentile", standard_error="analytic")` の標準誤差は Lord の式のままで、
R `equate` が返すのもこれである（§7、Q9）。そのため、等パーセンタイル等化と恒等関数の SEED は、
その標準誤差より少し小さい。**決定**（オーナー、2026-12-31）: 等化の標準誤差は、いまは Lord の式のままにする。
デルタ法に変えるかどうかは、issue #15 で決める。

**決定**: `standard_error_of_difference(x, y, methods=(m1, m2), standard_error="analytic" |
"analytic_normal" | Bootstrap(...))` は、データと 2 つの手法を受け取り、
`KernelEquatingResult.standard_error_of_difference` と同じ表（`score`、`difference`（$e_1 - e_2$）、
`seed`）を返す。2 つの結果ではなくデータを受け取るのは、`equate()` の結果が同時分布を持たないため、
また、2 つの関数が同じデータから来ていることが保証されるためである。`ddof` と `synthetic_weight` は
両方の手法に効く。`identity_weight` には対応しない。解析的に求められないもの: Braun–Holland、
頻度推定、連鎖等パーセンタイル等化、等価群以外での等パーセンタイル等化（ブートストラップを使う）。

**母集団不変性。** Dorans & Holland (2000。ETS RR-00-19 として読んだ。式 2 と 3。原論文は Y を X に
対応づけるが、ここでは X を Y に等化する）。母集団 $P$ を部分母集団 $P_j$ に分け、重みを $w_j$
（$\sum_j w_j = 1$）とする。$e_P$ は $P$ で求めた等化関数、$e_{P_j}$ は $P_j$ で求めた等化関数で、
手法は問わない。$P$ での Y の標準偏差を $\sigma_{YP}$ として、

$$\mathrm{RMSD}(x) = \frac{\sqrt{\sum_j w_j\,[e_{P_j}(x) - e_P(x)]^2}}{\sigma_{YP}}, \qquad
\mathrm{REMSD} = \frac{\sqrt{\sum_j w_j\, E_P\{[e_{P_j}(X) - e_P(X)]^2\}}}{\sigma_{YP}} .$$

$E_P$ は $P$ での X の分布についての平均である。平行な線形の場合
$e_{P_j}(x) = \mu_{YP_j} + (\sigma_{YP}/\sigma_{XP})(x - \mu_{XP_j})$（定理 2）では

$$\mathrm{RMSD}(x) = \mathrm{REMSD} = \sqrt{\sum_j w_j \Bigl[\frac{\mu_{YP_j} - \mu_{YP}}{\sigma_{YP}}
- \frac{\mu_{XP_j} - \mu_{XP}}{\sigma_{XP}}\Bigr]^2}$$

であり、部分母集団が 2 つなら $\sqrt{w_1 w_2}\,\bigl|(\mu_{YP_1} - \mu_{YP_2})/\sigma_{YP} -
(\mu_{XP_1} - \mu_{XP_2})/\sigma_{XP}\bigr|$ である。どちらもテストの理論値に使う。

**決定**: `population_invariance(total, subgroups, weights=None, ddof=0)`。`total` と `subgroups` は
`equate()` または `kernel_equate()` の結果で、X 版のとりうる得点が同じもの。$E_P$ には `total.x` を
使い、$\sigma_{YP}$ は `total.y.sd(ddof=ddof)`。**決定**（オーナー、2026-12-31）: 重みの既定は、部分集団の
X 版の受検者数に比例する値（Dorans & Holland は $w_j$ を $P$ に占める $P_j$ の割合と定義する）。
等価群と単一群だけに対応する（結果の `x` と `y` が $P$ での分布になる）。アンカーテストでは、母集団と
$\sigma_{YP}$ の選び方を von Davier, Holland & Thayer (2004b) が扱っているが、未確認なので
`SpecificationError` にする。MAXD と EMAXD、$E_{P_j}$ を使う別案は提供しない。Dorans & Holland は、
意味のある差のしきい値を与えていない。

**等化関数の重みつき平均と連鎖。** 重みつき平均（Albano, 2016, 式 31）と、中間の版を通る連鎖（合成）:

$$\mathrm{avg}_Y(x) = \sum_h w_h\, e_h(x), \qquad
\mathrm{chain}_Z(x) = e_{Z \leftarrow Y}\bigl(e_{Y \leftarrow X}(x)\bigr) .$$

線形の関数の平均は傾き $\sum_h w_h b_h$、切片 $\sum_h w_h c_h$ の線形関数、連鎖は傾き $b_2 b_1$、
切片 $c_2 + b_2 c_1$ の線形関数である。§4.10 の synthetic function は、手法と恒等関数の平均である。

**決定**: `average_equatings(functions, weights=None)` と `compose_equatings(links)` は
`CompositeEquatingResult`（`kind`、`components`、`weights`、`scores`、`equated`、`slope`、`intercept`、
`transform()`、`table`）を返す。構成要素は `equate()`、`kernel_equate()` の結果、または合成の結果。
重みは非負で合計 1（既定は等しい重み。`equate::composite` は合計を確かめない）。平均では、すべての
構成要素で X 版のとりうる得点が同じ。連鎖では、各リンクの Y 版の得点が次のリンクの X 版の得点である。
連鎖は、前のリンクの等化後得点で次のリンクを `transform()` で評価する。標準誤差はない: 構成要素は
別々のデータから来ることがあり、ブートストラップには全構成要素のデータが要る。

扱わないもの: Holland & Strawderman (2011) の対称な平均。Albano (2016, 式 32) は線形関数に対する重み
$W_h \propto w_h (1 + a_h^p)^{-1/p}$ だけを与え、$p$ の意味は原典に委ねている。原典は入手できなかった。
合成した関数の標準誤差。連鎖や平均のブートストラップ。

### 4.13 共変量つきのカーネル等化（E11）

出典。Wiberg & Bränberg (2015) は PubMed Central の全文（PMC5978600）で読んだ。下の式番号は、その版の
別行立ての式を順に数えたもので、ページ番号はない。Andersson, Bränberg & Wiberg (2013) は公刊された PDF で
読んだ。Bränberg & Wiberg (2011) は入手できず、使っていない。

**デザイン**（Wiberg & Bränberg, 2015）。X 版は母集団 $P$ からの標本で、Y 版は $Q$ からの標本で観測する。
アンカーテストはない。受験者ごとに $D$ 個の離散的な共変量のベクトルを観測する。$v_l$（$l = 1, \dots, L$）は
その値のすべての組み合わせである。$p_{jl} = P(X = x_j, V = v_l \mid P)$、
$q_{kl} = P(Y = y_k, V = v_l \mid Q)$ とし、2 つの度数表は独立な多項標本とする。目標母集団は
$T = wP + (1 - w)Q$ で、（式 2〜3）

$$
r_j = w\, r_{Pj} + (1 - w)\, r_{Qj}, \qquad s_k = w\, s_{Pk} + (1 - w)\, s_{Qk} .
$$

$r_{Pj} = \sum_l p_{jl}$ と $s_{Qk} = \sum_l q_{kl}$ は観測できる（式 4）。$V$ を与えたときの X の条件つき
分布と Y の条件つき分布が 2 つの母集団で同じであると仮定すると（事後層化の仮定で、アンカー得点を共変量に
置きかえたもの）、式 5 は

$$
r_{Qj} = \sum_l \frac{p_{jl}}{t_{Pl}}\, t_{Ql}, \qquad
s_{Pk} = \sum_l \frac{q_{kl}}{t_{Ql}}\, t_{Pl}, \qquad
t_{Pl} = \sum_j p_{jl}, \quad t_{Ql} = \sum_k q_{kl}
$$

となる。したがってデザイン関数（式 13）は、共変量の組み合わせを列とした事後層化（§4.5）のものである。

$$
r = \sum_l \Bigl[w + (1 - w)\frac{t_{Ql}}{t_{Pl}}\Bigr] p_l, \qquad
s = \sum_l \Bigl[(1 - w) + w\frac{t_{Pl}}{t_{Ql}}\Bigr] q_l .
$$

連続化、バンド幅、等化関数、標準誤差 $\lVert J_{e_Y} J_{DF} C \rVert$（式 6〜11、14〜16）は §4.5 の
ものである。論文はデザイン関数のヤコビ行列をブロックの形でしか書いていない。その成分は上の式の導関数で、
§4.5 にすでにある。論文は Gauss カーネルを使う。Andersson et al. (2013, 4.3 節) はこのデザインを
ロジスティックカーネルと一様カーネルでも実行しており、導出はカーネルに依存しない。

**事前平滑化**（式 1）: $\log p_{jl} = \alpha_P + u_{Pjl}^\top \beta_P$。$u_{Pjl}$ は既知のベクトルで、
最尤法で当てはめる。$Q$ も同様。2 つの論文の例は、得点のべき、順序のある共変量のべき、名義的な共変量の
指示変数（因子）の項、それらの積を使っている。`presmooth()` の多項式モデルで書けるのは最初の 2 つだけで
ある。

**決定**（オーナー、2026-12-31）: このデザインの入力は、アンカーテストのデザインと同じく 2 つの同時分布（またはその対数線形モデル
の当てはめ）で、2 番目の変数を**共変量の組み合わせの番号** $0, \dots, L - 1$ とする。番号のつけ方は
2 つの標本で同じにする。番号はラベルであり、順序と間隔に意味はなく、このデザインはそれらを使わない。
`kernel_equate(x, y, design="covariates", synthetic_weight=w)` が上の式を計算する。
`KernelEquatingResult.design` は `"covariates"`、`anchor_distributions` は `None`。計算は
`"post_stratification"` と同じで、名前は 2 番目の変数が何であるかを示す。カーネル、バンド幅の選び方、
`linear=True` は §4.5 と §4.9 のとおりに使える。組み合わせに番号をつけるヘルパーは足さない。受験者ごとの
入力と一緒に考える。

**決定**（オーナー、2026-12-31）: 既定は $w = N_P / (N_P + N_Q)$（事後層化と同じ）。`kequate("NEC")` には
重みの引数がなく、$w = 1/2$ を使う（§7「既知の違い」）。`synthetic_weight=0.5` でその値になる。

**決定**: 同時分布の `presmooth()` に `additional_terms` を足す。名前から、形
`(n_x_scores, n_y_scores)` の配列（各セルでの項の値）への対応である。列はそのまま（尺度を変えずに）
計画行列に加える。これを与えたときは、`degree` の 2 番目を 0 にでき（2 番目の変数のべきを入れない。
共変量の番号のべきには意味がない）、`cross_terms` を空にできる。因子の項や、それと得点のべきとの積は、
呼び出す側が作る。切片を含めた計画行列は列フルランクでなければならず、そうでなければ
`SpecificationError`（母数が識別できない）。多項式の項と同じ名前は受けつけない。

**条件**: 一方の母集団で確率が正の共変量の組み合わせは、もう一方でも確率が正でなければならない（上の式は
$t_{Pl}$ と $t_{Ql}$ で割る）。そうでなければ、事後層化と同じく `SpecificationError`。論文はこのような
セルの扱いを述べていない。事前平滑化をすれば、当てはめた確率はすべて正になる。どちらの標本でも観測されな
かった組み合わせは除く。

**決定**（オーナー、2026-12-31）: E11 では `kernel_equate()` のデザイン名を `equate()` のものと統一しない
（§5.1、§8）。名前を変えると公開 API の互換性が壊れる。また `"chained"`、`"post_stratification"`、
`"covariates"` はデザインと手法を合わせた名前で、`equate()` の名前はそうではない。統一する場合は、
非推奨の期間を置く別の変更で行う。急がない。

扱わないもの。Epanechnikov カーネルと適応カーネル（§8）。原典が入手でき次第、追加する（オーナー、
2026-12-31）: 式は Cid & von Davier (2015) のオンライン付録と
González & von Davier (2017) にあり、どちらも入手できなかった。Cid & von Davier の本文（PubMed Central、
PMC5978534 で読んだ）は、両者を言葉で説明するだけで、$a_X$ を使う連続化としてではなく、Silverman の
バンド幅を使う密度推定として適用している。共変量を使う連鎖等化、アンカーテストと共変量の併用
（Wiberg & Bränberg が今後の課題として挙げている）。`equate()` の伝統的な手法での共変量。受験者ごとの
生データの入力。

### 4.14 4 母数ベータ二項モデルによる事前平滑化（E12）

読んだ原典: Hanson (1991)、ACT Research Report 91-5 の ERIC にあるスキャン（ED344945）、式 1〜24
（報告書の 1〜8 ページ）。Hanson は Lord (1965) を述べ直しており、Lord (1965) の式 5、37、39 は Hanson の
式 3、8、4 を通して引く。Lord (1965) そのものは読んでいない。

**モデル**（式 1〜3）。$K$ 個の 2 値項目の正答数得点 $X \in \{0, \dots, K\}$ について

$$
\Pr(X = i) = \int_l^u \Pr(X = i \mid \tau, k)\, g(\tau \mid \alpha, \beta, l, u)\, d\tau,
\qquad
g(\tau \mid \alpha, \beta, l, u) =
\frac{(\tau - l)^{\alpha - 1} (u - \tau)^{\beta - 1}}{(u - l)^{\alpha + \beta - 1} B(\alpha, \beta)}
$$

とする。$\tau$ は正答率の真の得点、$\alpha, \beta > 0$、$0 \le l < u \le 1$。条件つき分布は、複合二項分布に
対する Lord の 2 項近似

$$
\Pr(X = i \mid \tau, k) = p(i \mid K, \tau)
- k \tau (1 - \tau) \bigl[p(i \mid K - 2, \tau) - 2 p(i - 1 \mid K - 2, \tau)
+ p(i - 2 \mid K - 2, \tau)\bigr]
$$

である。$p(\cdot \mid n, \tau)$ は二項分布の確率関数。$k = 0$ のとき二項分布になる（狭い意味のベータ二項
モデル）。

**信頼性から Lord の $k$ を求める**（式 5〜6）。$\mu_x$、$\sigma_x^2$ を観測得点の平均と分散、
$\sigma_e^2 = \sigma_x^2 (1 - \rho)$ を平均誤差分散として

$$
k = \frac{K \bigl[(K - 1)(\sigma_x^2 - \sigma_e^2) - K \sigma_x^2 + \mu_x (K - \mu_x)\bigr]}
{2 \bigl[\mu_x (K - \mu_x) - (\sigma_x^2 - \sigma_e^2)\bigr]} .
$$

**真の得点のモーメント**（式 7〜8）。$\mu_{[i]x} = E[X (X - 1) \cdots (X - i + 1)]$ を観測得点の階乗
モーメント、$j^{[l]} = j (j - 1) \cdots (j - l + 1)$ として、$\tau$ の原点まわりのモーメントは

$$
\mu'_{1\tau} = \frac{\mu_{[1]x}}{K}, \qquad
\mu'_{i\tau} = \frac{\mu_{[i]x} / (K - 2)^{[i - 2]} + k\, i^{[2]} \mu'_{(i - 1)\tau}}
{K (K - 1) + k\, i^{[2]}}, \quad i \ge 2 .
$$

報告書は階乗モーメントを $E[X (X + 1) \cdots (X + i - 1)]$ と印刷している。これは誤植である。$k = 0$ の
とき二項分布では $E[X^{[i]} \mid \tau] = K^{[i]} \tau^i$ で、これが式 8 になるのは下降する積のときだけで
ある。$k > 0$ でも下降する積であることは T10 のテスト（§7）で確かめる。

**4 つのモーメント**（式 9〜13）。上のモーメントから計算した $\tau$ の分散を $\mu_{2\tau}$、歪度を
$\gamma_3$、尖度を $\gamma_4$ として

$$
r = \frac{6 (\gamma_4 - \gamma_3^2 - 1)}{6 + 3 \gamma_3^2 - 2 \gamma_4}, \qquad
\{\alpha, \beta\} = \frac{r}{2} \Bigl(1 \pm
\sqrt{1 - \frac{24 (r + 1)}{(r + 2)(r + 3) \gamma_4 - 3 (r - 6)(r + 1)}}\Bigr) .
$$

$\gamma_3 > 0$ なら大きいほうの根が $\beta$、そうでなければ $\alpha$。さらに

$$
l = \mu'_{1\tau} - \alpha \sqrt{\frac{\mu_{2\tau} (\alpha + \beta + 1)}{\alpha \beta}}, \qquad
u = \mu'_{1\tau} + \beta \sqrt{\frac{\mu_{2\tau} (\alpha + \beta + 1)}{\alpha \beta}} .
$$

**決定**（実装上の決め。issue #17）。根号の中は次の形で計算する。

$$
\frac{(r + 2)^2 \gamma_3^2}{16 (r + 1) + (r + 2)^2 \gamma_3^2}
$$

これは、$\gamma_3^2$ と $\gamma_4$ の有理関数として印刷の式と同じである。[推論] ベータ分布では
$r = \alpha + \beta$ として $\gamma_3^2 = 4 (\beta - \alpha)^2 (r + 1) / [(r + 2)^2 \alpha \beta]$ で、
印刷の式は $1 - 4 \alpha \beta / r^2 = (\beta - \alpha)^2 / r^2$ に等しい。$\alpha \beta$ を消去すると上の形に
なる。この恒等式は有理数の厳密な計算で 20,000 点について確かめ、テストでも 2 つの形を比べる。理由は丸め誤差で
ある。真の得点の分布が対称（$\gamma_3 = 0$、$\alpha = \beta$）のとき、印刷の式は理論上ちょうど 0 で、1 から
1 に近い数を引く計算になる。実測では $-9 \times 10^{-16}$ から $7 \times 10^{-16}$ の値になり、負のときは解が
ないと判定していたので、同じデータが環境によって 4 モーメントで当てはまったり 3 モーメントで当てはまったり
した。上の形には桁落ちがなく、$r > -1$ では負にならないので、許容誤差は要らない。ほかの条件
（$l \ge 0$、$u \le 1$、$\alpha > 0$、$\beta > 0$）は許容誤差を置かず、厳密なままにする。その境界では
$l = 0$ または $u = 1$ の 3 モーメントの解が候補に入り、当てはめた分布は連続に変わる。変わるのは
`n_moments_fitted` だけである。
**決定**（オーナー、2026-12-31）: これは現状のままにする。4 モーメントの解が $l = 0$ または $u = 1$
ちょうどになる分布では、`n_moments_fitted` が環境によって 4 にも 3 にもなりうるが、当てはめた分布は同じで
ある（確率の差は $10^{-7}$ 未満。テストで確認）。これを止めるには許容誤差が要る。docstring とリファレンスに
そう書く。

**決定**（二項分布の近く）: 真の得点の分散が $10^{-13} \mu'_{1\tau}$ 以下のときは丸め誤差とみなし、正でないと
判定する。これがないと、二項分布を拒否するかどうかが環境によって変わった。$\alpha + \beta$ が約 1000 を超える
ときは、下の求積の節点と重みを漸化式の係数から求める（Golub & Welsch, 1969）。`scipy.special.roots_jacobi` が
重みに掛ける重み関数の積分が、オーバーフローするためである。

**3 つのモーメント**（式 14〜24）。上の解は、根が実数でないとき存在せず、$l < 0$、$u > 1$、
$\alpha \le 0$、$\beta \le 0$ のいずれかのとき無効である。そのときは、与えた $l$ のもとで最初の 3 つの
モーメントを合わせる。

$$
u = \frac{l \bigl(\mu_1'^2 \mu_2' - 2 \mu_2'^2 + \mu_1' \mu_3'\bigr)
+ \mu_1' \mu_2'^2 - 2 \mu_1'^2 \mu_3' + \mu_2' \mu_3'}
{l \bigl(2 \mu_1'^3 - 3 \mu_1' \mu_2' + \mu_3'\bigr)
+ 2 \mu_2'^2 - \mu_1'^2 \mu_2' - \mu_1' \mu_3'}
$$

（添字 $\tau$ を省いた。式 21）。$l$ と $u$ を入れかえた同じ式が、与えた $u$ に対する $l$ である（式 24）。
$\tau^* = (\tau - l) / (u - l)$ として

$$
\alpha = \frac{\mu'_{1\tau^*} (\mu'_{1\tau^*} - \mu'_{2\tau^*})}{\mu'_{2\tau^*} - \mu'^2_{1\tau^*}},
\qquad
\beta = \frac{(1 - \mu'_{1\tau^*}) (\mu'_{1\tau^*} - \mu'_{2\tau^*})}
{\mu'_{2\tau^*} - \mu'^2_{1\tau^*}}
$$

（式 23）。$l$ は、有効な解を持つ値のなかで、当てはめた真の得点分布の尖度（式 9）が $\gamma_4$ に最も近く
なるように選ぶ。Hanson は $l = 0$ の解と $u = 1$ の解を計算して良いほうを取り、そのあと $l > 0$ を格子で
探索してより良い解を探す。格子は指定されていない。

**決定**（実装上の決め。オーナーが了承、2026-12-31）: 探索は、$[0, \mu'_{1\tau})$ の等間隔の 1001 個の $l$ を評価して有効な解を持つ
ものを残し、最良の点の両隣のあいだを 201 個の値の格子で 4 回細かくする。それらの値、$l = 0$ の解、$u = 1$ の解
のうち最良のもの（尖度の差の 2 乗が最小。同点ならこの順）を返す。有効な解がなければ
`SpecificationError`。

**当てはめた分布。** 推定値を入れた式 1。被積分関数は $\tau$ の $K$ 次多項式とベータ密度の積なので、
$\lfloor K / 2 \rfloor + 1$ 個の節点の Gauss–Jacobi 求積で厳密に計算できる。これは Hanson の式 25〜41
（同じ積分の閉じた式）の代わりで、式 25〜41 は使っていない。当てはめた度数は、確率に観測の合計を掛けた
ものである。

**性質**（式から導かれ、テストする。T10）。$k = 0$ で 4 モーメントの解が有効なとき、当てはめた分布の平均、
分散、歪度、尖度は観測分布のものに等しい。3 モーメントの解では最初の 3 つが等しい。$k > 0$ でも同じ。
2 項近似は $k > 0$ のとき負の確率を与えることがある（Hanson、3 ページと 14 ページ）。

**決定**（公開 API。オーナー、2026-12-31）:

```python
fit = fe.presmooth_beta_binomial(x, lord_k=0.0)  # または reliability=0.85
fit.distribution  # 事前平滑化した ScoreDistribution。equate() に渡す
fit.alpha, fit.beta, fit.lower, fit.upper, fit.lord_k
fit.n_moments_fitted  # 4。4 モーメントの解が有効でないときは 3
fit.true_score_moments  # 正答率の真の得点の mean, variance, skewness, kurtosis
fit.fit_statistics  # likelihood_ratio, pearson, freeman_tukey
```

- とりうる得点は $0, 1, \dots, K$（$K \ge 4$。正答数得点）でなければならない。そうでなければ
  `SpecificationError`。$K$ はとりうる最高点。
- `lord_k` と `reliability` はどちらか一方。$(0, 1]$ の `reliability` は式 6 で換算する。モーメントには
  観測比率を使う（除数は $N$）。
- 真の得点の分散の推定値が正でないとき（観測分散が二項分布の誤差分散を超えない）、有効な解がないとき、
  当てはめた確率が負のとき（$k > 0$ のときだけ起こりうる。丸め誤差の範囲 $10^{-12}$ の負の値は 0 にする）は
  `SpecificationError`。負の確率を 0 に切り上げて正規化する引数は、いまは足さない（モーメントが合わなく
  なる）。
- 結果は別のクラス `BetaBinomialResult` とする。`LoglinearResult` ではない。モデルは対数線形ではなく、
  最尤法ではなくモーメント法で推定し、C 行列がないからである。したがって `kernel_equate()`、
  `compare_presmoothing()`、`select_presmoothing()` は受けつけない。自由度と情報量規準は返さない
  （それらの参照分布は最尤推定を前提にしている）。
- 標準誤差: 事前平滑化した分布を `equate()` に渡すときはいつもそうであるように、解析的な標準誤差と
  ブートストラップの標準誤差は、当てはめた度数を観測度数として扱う（§4.8）。反復ごとにモデルを当てはめ
  直すブートストラップは E12 に含めない。

扱わないもの。2 母数ベータ二項モデル（$l = 0$、$u = 1$。Hanson et al., 1994 が引く Lord & Novick, 1968）。
`SNSequate::BB.smooth(nparm = 2)` が当てはめるが、§8 の計画にない。分類の一貫性の指標（Hanson, 1991 の
後半）。信頼性の推定。2 変量の強真値モデル。

3 次スプラインによる事後平滑化（§8）は実装していない。原典が入手でき次第、追加する。手法は Kolen (1984。
Kolen & Brennan, 2014 の 3.3 節にもある）のもので、Reinsch (1967) の平滑化スプラインを使う。この 3 つは
どれも入手できなかった。読めたもの、すなわち Hanson, Zeng & Colton (1994, ACT Research Report 94-4,
3〜4 ページ) と Wang & Kolen (1994, ACT Research Report 94-2) は、手順を言葉で述べるだけで（X から Y への
平滑化スプライン、同じ母数での Y から X へのスプライン、前者と後者の逆関数の平均、両端での線形補間）、
式は 1 つも与えていない。標準誤差を使う制約、得点の範囲、補間の端点が分からない。*Equating Recipes*
（Brennan et al., 2009）はダウンロードを拒否された。

### 4.15 ベイズ・ノンパラメトリック等化: 独立なディリクレ過程（E13）

出典: Karabatsos & Walker (2009) の 2.1 節と、定理 1 およびその証明（付録 I）。論文はオーナーの側で読み、
ページの画像と突き合わせた式を受け取った。ここでは読んでいない。記述には **[論文]**（論文にある）、
**[推論]**（ここで導いたもので論文にない）、**[未記載]**（論文が述べていない）の印をつける。論文の数値例は
すべて 2 変量ベルンシュタインモデルのもので、E13 の範囲外である。IDP モデルと比べられる数値はない。
論文が等化関数の密度の出典とする Hjort & Petrone (2007) は読んでおらず、使わない。

**モデル** [論文]。独立な 2 標本の得点 $x_1, \dots, x_{n_X}$ と $y_1, \dots, y_{n_Y}$、経験分布関数
$\hat F_X$、$\hat F_Y$。事前分布は $F_X \sim \mathrm{DP}(m_X, G_{0X})$、$F_Y \sim \mathrm{DP}(m_Y, G_{0Y})$ で
独立。$m > 0$ は精度、$G_0$ は基準分布。集合 $A$ について
$F(A) \sim \mathrm{Beta}(m G_0(A),\, m[1 - G_0(A)])$。

**事後分布** [論文]。$F(A) \mid \text{データ} \sim \mathrm{Beta}\bigl(m G_0(A) + n \hat F(A),\;
m[1 - G_0(A)] + n[1 - \hat F(A)]\bigr)$。分割に対してはディリクレ分布で、事後平均は
$(m G_0 + n \hat F) / (m + n)$。[推論] 事後分布は $n$ と $\hat F$ を通してだけデータに依存するので、得点の
度数で足りる。

$$
a_X(x) = m_X G_{0X}(x) + n_X \hat F_X(x), \qquad
b_X(x) = m_X [1 - G_{0X}(x)] + n_X [1 - \hat F_X(x)]
$$

と書き、$a_Y(y)$、$b_Y(y)$ も同様とする。$F_X(x) \sim \mathrm{Beta}(a_X(x), b_X(x))$ と
$F_Y(y) \sim \mathrm{Beta}(a_Y(y), b_Y(y))$ は独立である。得点は元の尺度のまま扱う（このモデルで $[0, 1]$ に
変換するかは [未記載]。定理 1 の基準分布は得点の尺度の上にある）。

**等化関数** $e_Y(x) = F_Y^{-1}(F_X(x))$。[論文]
$\Pr\bigl(e_Y(x) > y \mid F_X, \text{データ}\bigr) = I_{F_X(x)}\bigl(a_Y(y), b_Y(y)\bigr)$。$I$ は正則化
不完全ベータ関数で、点推定はこの分布の平均である。論文はこのあと、Y の観測得点の上の点質量を使う標本抽出の
手順を示す。[推論] この手順は不完全である。$m_Y > 0$ では確率の合計が 1 に満たず、残りは $G_{0Y}$ から来る
連続部分である。同点も仮定で除かれている。上の裾確率は一般化逆関数
$F_Y^{-1}(u) = \inf\{y : F_Y(y) \ge u\}$ のもので、$e_Y(x) > y \iff F_Y(y) < F_X(x)$ となる。$F_X(x)$ に
ついて積分すると、事後分布関数

$$
H_x(y) = \Pr\bigl(e_Y(x) \le y \mid \text{データ}\bigr)
= \Pr\bigl(B_Y \ge B_X\bigr)
= \int_0^1 \bigl[1 - I_u(a_Y(y), b_Y(y))\bigr]\, \beta\bigl(u; a_X(x), b_X(x)\bigr)\, du
$$

が得られる。$B_X \sim \mathrm{Beta}(a_X(x), b_X(x))$ と $B_Y \sim \mathrm{Beta}(a_Y(y), b_Y(y))$ は独立。
$H_x$ は $y$ について非減少で右連続、Y の観測得点で跳び、ほかでは連続である。観測得点での条件つき分布の
跳びは、論文の点質量に等しい（恒等式
$I_u(a, b + 1) - I_u(a + 1, b) = \beta(u; a + 1, b + 1) / (a + b + 1)$）。これをテストする（T11）。

**決定**（オーナー、2026-12-31）: 等化関数は、論文の標本抽出の手順ではなく、$H_x$ から厳密な積分で計算する。
返すのは、事後平均（論文の点推定）と、論文にない拡張としての事後中央値と等裾の信用区間である。

$$
\bar e(x) = y_{\min} + \int_{y_{\min}}^{y_{\max}} [1 - H_x(y)]\, dy, \qquad
q_p(x) = \inf\{y : H_x(y) \ge p\} .
$$

**決定**（実装上の決め）。$u$ についての積分は、2 つのベータ分布のうち狭いほうの確率の尺度の上の
128 点 Gauss–Legendre 求積で計算する（$u = Q(p)$。被積分関数は広いほうの分布関数）。実測の誤差は
$10^{-7}$ 未満（T11）。$F_X(x)$ の平均が 1/2 を超えるところでは両方の変数を補数に置き換え、$10^{-200}$ 未満の
分位点は主要項 $I_u(a, b) \approx u^a / (a B(a, b))$ から対数の尺度で求める。0 や 1 に集中した分布
（下または上に観測がなく、事前確率もほとんどない得点）でアンダーフローしないようにするためである。
[推論] そのような得点（ふつうは最高点か最低点）では、精度をどれだけ小さくしても、事後分布は 2 つの
基準分布の裾に依存する。分位点は $y$ についての二分法で求める（$10^{-9}$ まで）。平均は、区切り点のあいだを
16 点 Gauss–Legendre 求積で積分する。区切り点は、Y のとりうる得点、$G_{0Y}$ の折れ点、$e_Y(x)$ の 13 個の
水準の分位点で、1 つの区間のなかで $H_x$ がほとんど変わらないようにする。範囲
$[y_{\min}, y_{\max}]$ は、Y の得点の範囲と $G_{0Y}$ の台の和集合。正規分布の基準分布では、$G_{0Y}$ の
$10^{-12}$ と $1 - 10^{-12}$ の分位点で切る。退化する場合: $a_Y(y) = 0$ なら $F_Y(y) = 0$（確率 1）で
$H_x(y) = 0$、$b_Y(y) = 0$ なら $H_x(y) = 1$。X のとりうる得点で $a_X(x) = 0$ または $b_X(x) = 0$ なら、
$F_X(x)$ は確率 1 で 0 か 1 になり、そこで等化関数が定義できないので `SpecificationError`。

**決定**（オーナー、2026-12-31）: この実装の 3 つの性質は、そのまま受け入れる。(1) $F_X(x)$ が確率 1 で
0 か 1 になる X の得点はエラー（`SpecificationError`）にする。たとえば、とりうる最低点か最高点が観測されて
いない標本から `UniformMixtureBase.from_distribution()` を作った場合である。(2) 最高点と最低点では結果が
基準分布の裾に依存し、正規分布の基準分布では信用区間が Y の得点範囲の外に伸びることがある。結果を
その範囲で切ることはせず、ガイドにそう書く。(3) 計算時間（41 得点で約 4 秒。精度が大きいと長くなる。§7）は
受け入れる。

**定理 1** [論文]。$m_X, m_Y \to \infty$ とし、基準分布を各手法が仮定する分布にすると、線形等化、平均等化、
パーセンタイル順位による等化（等パーセンタイル等化）は特殊ケースになる。線形等化では
$G_{0X} = N(\mu_X, \sigma_X^2)$、$G_{0Y} = N(\mu_Y, \sigma_Y^2)$。平均等化ではそれに $\sigma_X = \sigma_Y$。
等パーセンタイル等化では、とりうる得点の上の混合
$G_{0X} = \sum_k g_X(x^*_k)\, \mathrm{Uniform}(x^*_k - \tfrac12, x^*_k + \tfrac12)$（印刷されている重み
$g_X(\cdot; \varphi(\theta))$ は $g_X(x^*_k)$ と読む。[推論]）。証明が示すのは、事後分布が基準分布に集中する
ことだけである。$\mu$、$\sigma$、$g$ をどこから取るか、収束の速さ、$n$ を固定することは [未記載]。
[推論] $n$ を固定すると $E[F_X(x) \mid \text{データ}] - G_{0X}(x) = \tfrac{n}{m + n}
[\hat F_X(x) - G_{0X}(x)]$ で、事後の標準偏差は $O(m^{-1/2})$ なので、
$e_Y(x) \to G_{0Y}^{-1}(G_{0X}(x))$。基準分布を標本から決めれば（事前分布がデータに依存することになる）、
推定された古典的な等化関数が再現される。T11 はこれを `equate()` と比べる。$m \to 0$ では、事後分布は
経験分布のベイズ流ブートストラップになる。

**決定**（オーナー、2026-12-31。公開 API）。精度と基準分布に既定値を置かない（論文にない）。

```python
result = fe.dirichlet_process_equate(
    x,
    y,
    precision_x=5.0,
    precision_y=5.0,
    base_x=fe.NormalBase(mean=20.0, sd=8.0),  # または fe.NormalBase.from_distribution(x)
    base_y=fe.UniformMixtureBase.from_distribution(y),
    credible_level=0.95,
)
result.scores, result.equated  # X のとりうる得点と事後平均（§4.17）
result.table  # score, equated（事後平均）, median, lower, upper
result.transform([10.0, 10.5])  # 任意の得点での事後平均（§4.17）
result.posterior_cdf(score, values)  # H_x(y)
```

- `x`、`y`: `ScoreDistribution`（独立な 2 標本。デザインはこれだけ）。
- `NormalBase(mean, sd)`。`UniformMixtureBase(scores, probabilities)` は等間隔の得点を取り、各成分は
  得点 ± 増分の半分の上の一様分布（論文は連続する整数）。`from_distribution()` は標本のモーメント
  （`ddof`）または相対度数を取る。
- X のとりうる得点を等化する。乱数は使わない。
- [推論] 基準分布の確率が 0 の Y の得点があると $G_{0Y}$ に平らな区間ができ、一般化逆関数はその下端を
  返す。これは `equate()` の等パーセンタイル等化の約束（上側と下側のパーセンタイルの平均）と違いうる。
  T11 の比較には度数がすべて正の分布を使う。

扱わないもの: 同じ論文の 2 変量ベルンシュタイン多項式モデル（付録 II）、複数の得点での関数の同時事後分布、
独立な 2 標本以外のデザイン。

### 4.16 ベイズ・ノンパラメトリック等化: 潜在変数モデル（E13）

出典: Varas, González & Quintana (2020) の本文（OnlineFirst 版）とオンライン付録（付録 G: サンプラー）。
オーナーの側で読み、式 16〜19、付録 G の全ステップ、しきい値の記述をページの画像と突き合わせた式を
受け取った。ここでは読んでいない。[論文]、[推論]、[未記載] の印は §4.15 と同じ。

**モデル** [論文、式 2、6〜15]。等価群デザイン。X と Y を同じモデルで別々に当てはめる。カテゴリ
$\delta_0 < \dots < \delta_C$ を持つ得点は、連続な潜在変数の区間である:
$X_i = \delta_h \iff Z_i \in (\gamma_h, \gamma_{h+1}]$。しきい値は固定で、$\gamma_0 = -10$ と
$\gamma_{C+1} = 10$ のあいだで等間隔 [推論: $\gamma_k = -10 + 20k / (C + 1)$]。$Z$ は、$N = C + 1$ 成分の
打ち切りディリクレ過程による正規混合に従う。

$$
Z_i \mid K_i \sim N(\mu_{K_i}, 1 / s_{K_i}), \qquad \Pr(K_i = l) = p_l, \qquad
p_k = V_k \prod_{l < k} (1 - V_l), \quad V_l \sim \mathrm{Beta}(1, M),\ V_N = 1,
$$

$$
\mu_l \mid s_l \sim N(\lambda, \tau / s_l), \quad s_l \sim \mathrm{Gamma}(\alpha_0, \beta), \quad
\lambda \sim N(q_0, Q_0), \quad \tau \sim \mathrm{IG}(w_0, W_0), \quad
\beta \sim \mathrm{Gamma}(c_0, C_0), \quad M \sim \mathrm{Gamma}(a_0, b_0) .
$$

母数化は [未記載]。[推論] 印刷されている $\tau$、$\lambda$、$\beta$ の更新式と整合する読み方は 1 つだけで、
それを使う: $N$ の第 2 引数は分散、論文の $\sigma_l^2$ は精度（ここでは $s_l$ と書く）、Gamma は形状と
レート、IG は形状と尺度。ハイパーパラメータ [論文]: $\alpha_0 = 3$、$q_0 = 0$、$Q_0 = 49$、$w_0 = 3$、
$W_0 = 49$、$c_0 = 20$、$a_0 = 4$、$b_0 = 2$。$C_0$ はモデルの節で 2、適用例で 10。

**決定**（オーナー、2026-12-31）: 尤度、サンプラー、式 19 の区間分けでは、両端のしきい値を $\mp\infty$ と
する（論文はある箇所で $\mp\infty$、別の箇所で $\mp 10$ とする。$\mp 10$ ではカテゴリ確率の合計が 1 に
ならない）。$\mp 10$ は、得点を潜在尺度の上に置くときにだけ使う。カテゴリ数が違うテストは受けつけない
（`SpecificationError`。論文が扱っていない）。
**決定**（実装上の決め）: 既定は $C_0 = 2$。ハイパーパラメータはすべて変えられる（`LatentPrior`。引数名は §4.17）。

**サンプラー**（付録 G。Ishwaran & James, 2001 のブロック化 Gibbs サンプラー）。$n_l$ を成分 $l$ の観測数、
$\bar z_l$ をその平均、$SS_l$ をその偏差平方和とする。

1. $Z_i \sim N(\mu_{K_i}, 1 / s_{K_i})$ を $(\gamma_{h_i}, \gamma_{h_i + 1}]$ に打ち切る。[論文]
2. $\Pr(K_i = l) \propto p_l\, N(z_i \mid \mu_l, 1 / s_l)$。[論文]
3. $V_k \sim \mathrm{Beta}(1 + n_k,\ M + \sum_{l > k} n_l)$、$k < N$。$V_N = 1$。[論文]
4. 空の成分: $s_l \sim \mathrm{Gamma}(\alpha_0, \beta)$、$\mu_l \sim N(\lambda, \tau / s_l)$ [論文]。
   観測のある成分は [推論]（印刷されている式の訂正）:

$$
s_l \sim \mathrm{Gamma}\Bigl(\alpha_0 + \frac{n_l}{2},\
\beta + \frac{SS_l}{2} + \frac{n_l (\bar z_l - \lambda)^2}{2 (n_l \tau + 1)}\Bigr), \qquad
\mu_l \mid s_l \sim N\Bigl(\frac{\lambda / \tau + n_l \bar z_l}{n_l + 1 / \tau},\
\frac{1}{s_l (n_l + 1 / \tau)}\Bigr) .
$$

   論文は $\mu_l$ の分散を $\sigma_l^2 (n + 1/\tau)^{-1}$ と印刷している。これは精度で割るべきところを
   掛けている。Gamma の更新は、形状 $(n + 1)/2 + \alpha_0$、レート
   $\beta + (n - 1) s^2 / 2 + \tfrac{n}{n + 1} (\bar z - \lambda)^2 / 2$ と印刷されている。これは、$\mu$ を
   与えたときの更新（形状 $\alpha_0 + (n + 1)/2$）と、$\mu$ を積分消去した更新（レート。$n / (n + 1)$ は
   $\tau = 1$ のときだけ正しい）が混ざっている。$\mu_l$ の平均は印刷のとおり。
5. $\tau \sim \mathrm{IG}\bigl(w_0 + N/2,\ W_0 + \tfrac12 \sum_l s_l (\mu_l - \lambda)^2\bigr)$。[論文]
6. $\lambda \sim N(m, v)$、$v = (\sum_l s_l / \tau + 1 / Q_0)^{-1}$、
   $m = v\,(q_0 / Q_0 + \sum_l \mu_l s_l / \tau)$。[論文]
7. $\beta \sim \mathrm{Gamma}(c_0 + N \alpha_0,\ C_0 + \sum_l s_l)$。[論文]
8. $M \sim \mathrm{Gamma}\bigl(a_0 + N - 1,\ b_0 - \sum_{k < N} \log(1 - V_k)\bigr)$。[推論]
   論文はレートに $\log(1 - p_j)$ を印刷しているが、条件つき分布に現れるのは $V_j$ である。

ステップ 5〜7 の和は $N$ 個の成分すべてにわたる。ステップ 3〜8 の条件つき分布を数値的な正規化と照合し、
ステップ 4 と 8 の印刷の形が合わないことを示し、サンプラー全体を Geweke (2004) の同時分布のテストで
確かめる（T12）。

**抽出から等化後得点へ** [論文、式 16〜19]。抽出 $t$ について
$F_Z^{(t)}(z) = \sum_k p_k^{(t)} \Phi\bigl((z - \mu_k^{(t)}) \sqrt{s_k^{(t)}}\bigr)$、
$\varphi^{(t)} = F_{Z_Y}^{-1(t)} \circ F_{Z_X}^{(t)}$。X と Y の抽出は添字で対にする。X の得点を潜在尺度の
上の $\delta^*_h$ に置き、$Z^*_{Y,h} = \{\varphi^{(t)}(\delta^*_h)\}_t$ とする。離散の等化後得点は、これらの
値がいちばん多く入る区間の Y のカテゴリ（式 19）。SEE はその標準偏差。潜在の関数の点推定はその平均で、
95% HPD 区間をつける。

- [論文] $\delta^*_h = \Delta (\delta_h - \delta_0) + \gamma_0$、
  $\Delta = (\gamma_C - \gamma_0) / (\delta_C - \delta_0)$。これは $\gamma_h$、つまり得点 $h$ の区間の
  **左端**である。論文のシミュレーションは真の関数を**中点**で評価している。[推論] 左端では、X と Y の
  潜在分布が同じとき $\varphi(\gamma_h) = \gamma_h$ が Y の 2 つのカテゴリの境界に乗り、式 19 はほぼ
  五分五分になる（テストする。T12）。
  **決定**（オーナー、2026-12-31）: 既定は中点 $\delta^*_h = (\gamma_h + \gamma_{h+1}) / 2$（両端では有限の
  $\mp 10$ を使う）。`position="left"` で印刷どおりの形になる。
- **決定**（実装上の決め。論文では [未記載]）。混合分布の分布関数の逆関数は二分法で求める（$10^{-10}$
  まで）。式 19 の同点は小さいほうのカテゴリにする。標準偏差の除数は $T - 1$。HPD 区間は、抽出の指定の割合を
  含む最短の区間とする。等化後得点は得点について単調とは限らない。
- 論文の SEE は潜在尺度の上の値で、1 カテゴリの幅は $20 / (C + 1)$ である。**決定**（オーナー、2026-12-31。
  同じ日の前の決定、すなわち潜在尺度の `see` の横に列 `see_score` を足すという決定を置き換える）: 結果の
  `see` は、ほかの結果の `see` と同じく、Y の得点の単位の SEE とする（潜在尺度の SEE に、Y の得点の増分を
  $20 / (C + 1)$ で割った値を掛けたもの）。論文の SEE は `latent_see` に入れる。`see` は論文にない拡張である。
  2 つの尺度の量の名前は §4.17 にある。
- **決定**（オーナー、2026-12-31）: 既定は `n_iterations=6000`、`n_burn_in=3000`、`thinning=5`、`n_chains=3`
  （論文のシミュレーションは 60,000、30,000、25、3。適用例での設定と初期値は [未記載]）。普通の呼び出しが
  分ではなく数十秒で終わるように、既定を小さくした（実測は §7）。結果は、得点ごとに $\varphi(\delta^*_h)$ の
  $\hat R$（連鎖を半分に分けたもの）と有効標本サイズを報告し（Gelman et al., 2013 の 11.4〜11.5 節。
  一般に知られた形の式で、本文は未確認）、$\hat R > 1.1$ のとき `ConvergenceWarning` を出す。
  **決定**（オーナー、2026-12-31）: 本の本文は未確認のままで、この 2 つの診断を残す。論文にない拡張で、
  理論から分かる値（独立な抽出、AR(1) の系列。T12）で検証してある。警告が出たら、呼び出す側が反復数を
  増やす。初期値は
  事前分布から引き、$Z$ は区間の中点に置く。乱数は `rng` から取る。X の連鎖 $c$ と Y の連鎖 $c$ を対に
  する。

```python
result = fe.latent_equate(x, y, rng=1)  # prior=fe.LatentPrior(...), position="midpoint", ...
result.scores, result.equated  # X のとりうる得点と等化後得点（§4.17）
result.table  # score, equated, see, latent_score, latent_equated, latent_see, latent_lower,
# latent_upper, r_hat, effective_sample_size
result.x_probabilities, result.y_probabilities  # カテゴリ確率の事後平均
```

R に照合先はなく（CRAN の `SNSequate::BNP.eq` は中身のないスタブ）、論文にも数値がない。検証は、理論値、
人工データでの既知の潜在分布の回復、同じシードでの再現性による（T12）。

扱わないもの: González, Barrientos & Quintana (2015) の共変量つきのモデル、カテゴリ数が違うテスト、
等価群以外のデザイン、しきい値の推定。

### 4.17 ベイズ・ノンパラメトリックの手法の名前と結果オブジェクト

**決定**（オーナー、2026-12-31）: §4.15 と §4.16 の公開 API の不揃い 2 点を、これらを含む最初のリリースの前に、
非推奨の期間なしで直す（2 つの手法はまだリリースしていない）。以下の名前と形は実装の側が出した案で、
**確定**した（オーナー、2026-12-31）。変更は 1 点で、`LatentEquatingResult` の `see` の尺度である（下）。

**ハイパーパラメータの名前。** `LatentPrior` は論文の記号をそのまま引数名にしていて、3 組が大文字と小文字だけで
区別されていた（`q0`/`Q0`、`w0`/`W0`、`c0`/`C0`）。PEP 8 に反し、打ち間違えてもエラーにならない。新しい名前は、
その事前分布が属する母数の名前に、ハイパーパラメータの役割を続けたものにする。

| 引数 | 記号 | 事前分布 | 既定 |
|---|---|---|---|
| `precision_shape` | $\alpha_0$ | $s_l \sim \mathrm{Gamma}(\alpha_0, \beta)$ の形状 | 3 |
| `lambda_mean` | $q_0$ | $\lambda \sim N(q_0, Q_0)$ の平均 | 0 |
| `lambda_variance` | $Q_0$ | 分散 | 49 |
| `tau_shape` | $w_0$ | $\tau \sim \mathrm{IG}(w_0, W_0)$ の形状 | 3 |
| `tau_scale` | $W_0$ | 尺度 | 49 |
| `beta_shape` | $c_0$ | $\beta \sim \mathrm{Gamma}(c_0, C_0)$ の形状 | 20 |
| `beta_rate` | $C_0$ | レート | 2 |
| `mass_shape` | $a_0$ | $M \sim \mathrm{Gamma}(a_0, b_0)$ の形状 | 4 |
| `mass_rate` | $b_0$ | レート | 2 |

古い名前は残さない。この表は `LatentPrior` の docstring とリファレンスにも載せる。

**結果の形。** `EquatingResult`、`KernelEquatingResult`、`CompositeEquatingResult` は、フィールド `scores` と
`equated`、メソッド `transform()`、プロパティ `table` を持つ。§4.15 と §4.16 の 2 つの結果は、フィールド `table`
だけを持っていた。モデルが定義する範囲で、同じメンバーを持たせる。

- `DirichletProcessEquatingResult`: フィールド `scores`、`equated`（事後平均。論文の点推定）、`median`、
  `lower`、`upper`。`table` はこれらから作るプロパティで、列はこれまでと同じ。`transform(values)` は、任意の実数
  $x$ での $e_Y(x) = F_Y^{-1}(F_X(x))$ の事後平均を返す。$F_X(x)$ の事後分布は、どの実数 $x$ でも
  $a_X(x) = m_X G_{0X}(x) + n_X \hat F_X(x)$ の $\mathrm{Beta}(a_X(x), b_X(x))$ である（§4.15）。したがって
  この関数はモデルが定義していて、とりうる得点では `equated` に一致する。[推論] とりうる得点のあいだでは
  $\hat F_X$ が一定で、動くのは $G_{0X}$ だけなので、この関数は `EquatingResult` のパーセンタイル順位による
  補間ではない。X の観測された得点で跳び、精度が小さいとほぼ階段関数になる。得点範囲の外では基準分布に
  従う。$a_X(x) = 0$ または $b_X(x) = 0$ のところ（たとえば `UniformMixtureBase` の台より下）では定義できず、
  `SpecificationError` を出す。1 つの値につき 1 回の数値積分が要る（約 0.1 秒）。
- `LatentEquatingResult`: フィールド `scores`、`equated`（式 19）と、表の列ごとのフィールド。`table` は
  プロパティ。**`transform()` は持たせない**（決定）。モデルは順序のあるカテゴリについて定義されていて、
  とりうる得点のあいだの値が潜在尺度のどこに来るかは論文にない（[未記載]）。式 19 が返すのもフォーム Y の
  得点で、得点のあいだの値ではない。X のとりうる得点だけを受けつけて `equated` を引く `transform()` も
  検討したが、足さない。
- **`LatentEquatingResult` の尺度**（オーナーの決定、2026-12-31）。接頭辞のない名前は、ほかの結果と同じく
  得点の単位の値である。潜在尺度の量には接頭辞 `latent_` を付ける。

  | フィールド（`table` の列） | 尺度 | 意味 |
  |---|---|---|
  | `scores`（`score`） | 得点 | X のとりうる得点 |
  | `equated` | 得点 | 式 19 |
  | `see` | 得点 | `latent_see` に、Y の得点の増分を $20 / (C + 1)$ で割った値を掛けたもの。論文にはない |
  | `latent_scores`（`latent_score`） | 潜在 | $\delta^*_h$ |
  | `latent_equated` | 潜在 | $\varphi(\delta^*_h)$ の抽出の平均 |
  | `latent_see` | 潜在 | 抽出の標準偏差。論文の SEE |
  | `latent_lower`、`latent_upper` | 潜在 | $\varphi(\delta^*_h)$ の HPD 区間 |
  | `r_hat`、`effective_sample_size` | なし | 抽出の診断。論文にはない |

  前の名前 `see`（潜在尺度）、`see_score`、`lower`、`upper` は残さない（この手法はまだリリースしていない）。
  得点の単位の区間は足さない。[推論] 書ける形は 2 つあるが、どちらも論文にない。1 つは、式 19 が個々の抽出に
  割り当てる Y の得点の区間で、離散の得点の集合になる。もう 1 つは、潜在尺度の
  区間を `see` と同じ線形の写像で移したもので、モデルが得点のあいだの値に意味を与えていないのに、得点の
  あいだの区間を示すことになる。論文は区間を潜在尺度で報告している。`equated` と `latent_equated` は、同じ量を
  2 つの尺度で表したものではない。`equated` は抽出がいちばん多く入るカテゴリ（式 19）で、`latent_equated` は
  抽出の平均である。名前は接頭辞の規則に従っていて、この違いは docstring とリファレンスに書く。
- 変えないもの（決定。以下は可能性であって計画ではない）: `average_equatings()`、`compose_equatings()`、`population_invariance()` が
  受けつけるのは `EquatingResult`、`KernelEquatingResult` と（前の 2 つは）`CompositeEquatingResult` である。
  `DirichletProcessEquatingResult` は 3 つとも受けつけられる。必要なのは `scores`、`equated`、`transform()` と
  2 つの得点分布だけだからである。`LatentEquatingResult` は、とりうる得点だけを使うところ（平均、とりうる得点での
  母集団不変性）でしか受けつけられず、連鎖の途中のリンクにはできない。差の標準誤差とブートストラップは、どちらにも
  使えない。

## 5. 公開 API のスケッチ

```python
import flexpyequate as fe

x = fe.ScoreDistribution.from_scores(x_scores, score_range=(0, 40))
y = fe.ScoreDistribution.from_frequencies(scores=range(41), frequencies=y_counts)
xy = fe.BivariateScoreDistribution.from_scores(
    x_scores, y_scores, x_range=(0, 40), y_range=(0, 40)
)  # 単一群

result = fe.equate(x, y, method="equipercentile")  # EG
result = fe.equate(xy, method="linear")  # SG: 2 変量分布を 1 つ渡す
result.table  # DataFrame: score, equated
result.moments  # DataFrame: X・Y・等化後 X の mean, sd, skewness, kurtosis
result.transform(x_new)  # 任意の得点（整数でなくてもよい）を等化する

smooth_x = fe.presmooth(x, degree=6)  # LoglinearResult
smooth_xy = fe.presmooth(xy, degree=(4, 4), cross_terms=[(1, 1)])
smooth_x.distribution  # あてはめた度数を持つ ScoreDistribution
# モデルの選択と診断（E9、§4.11）
models = [fe.presmooth(x, degree=d) for d in range(1, 9)]
fe.compare_presmoothing(models)  # DataFrame: モデルごとに 1 行
chosen = fe.select_presmoothing(models, criterion="aic")  # "bic"、"caic"、"likelihood_ratio"
chosen.index, chosen.model, chosen.comparison
fe.presmooth(x, degree=4, indicators=[0, (5, 10, 15)])  # 指示変数の項
smooth_x.freeman_tukey_residuals
smooth_xy.distribution.conditional_moments(given="y")  # smooth_xy.observed のものと比べる
smooth_x.fit_statistics  # Series: likelihood_ratio, pearson, freeman_tukey, aic, ...
smooth_x.c_matrix  # Cov(r_hat) = C C' / N となる C

ke = fe.kernel_equate(smooth_x, smooth_y)  # ガウスカーネル、ペナルティによるバンド幅
ke = fe.kernel_equate(x, y, bandwidth_x=0.6, bandwidth_y=0.6)  # 観測分布のまま
ke.table  # DataFrame: score, equated, see
ke.continuized  # DataFrame: form, score, probability, cdf, density
ke.bandwidth_x, ke.bandwidth_y
ke.percent_relative_error
fe.penalty_bandwidth(smooth_x, penalty_weight=1.0)

sg = fe.kernel_equate(smooth_xy)  # 単一群: 同時分布を 1 つ
cb = fe.kernel_equate(smooth_12, smooth_21, design="counterbalanced")
pse = fe.kernel_equate(smooth_xa, smooth_ya, design="post_stratification", synthetic_weight=0.5)
ce = fe.kernel_equate(smooth_xa, smooth_ya, design="chained")
ce.anchor_bandwidths, ce.chain_percent_relative_error
linear = fe.kernel_equate(smooth_xa, smooth_ya, design="post_stratification", linear=True)
pse.standard_error_of_difference(linear)
ce.standard_error_of_difference(pse)  # DataFrame: score, difference, seed

# 非等価群: X 版とアンカー、Y 版とアンカー
xa = fe.BivariateScoreDistribution.from_scores(x_scores, x_anchor, x_range=(0, 36), y_range=(0, 12))
ya = fe.BivariateScoreDistribution.from_scores(y_scores, y_anchor, x_range=(0, 36), y_range=(0, 12))
tucker = fe.equate(xa, ya, method="tucker")  # w1 = N1 / (N1 + N2)
levine = fe.equate(
    xa,
    ya,
    method=fe.LevineObserved(anchor="internal"),
    synthetic_weight=1.0,
    design="nonequivalent_groups",
)
tucker.details.gamma, tucker.details.synthetic_moments, tucker.details.synthetic_weight
fe.equate(xa, ya, method="frequency_estimation")
fe.equate(xa, ya, method="chained_equipercentile")

# 等化の標準誤差（E7）。
fe.equate(x, y, method="linear", standard_error="analytic").table  # score, equated, see
fe.equate(xa, ya, method="tucker", standard_error="analytic_normal").see
boot = fe.equate(
    xa,
    ya,
    method="chained_equipercentile",
    standard_error=fe.Bootstrap(rng=20261125, n_replications=1000),
)
boot.see, boot.bootstrap_mean, boot.n_replications

# 他のカーネルとバンド幅の選び方（E7）。
fe.kernel_equate(smooth_x, smooth_y, kernel="logistic")
fe.kernel_equate(smooth_x, smooth_y, kernel="uniform", bandwidth_x=1.0, bandwidth_y=1.0)
fe.penalty_bandwidth(smooth_x, kernel="logistic")
fe.kernel_equate(smooth_x, smooth_y, bandwidth_method="double_smoothing")  # "rule_of_thumb"、
ke.kernel, ke.bandwidth_method  # "cross_validation" も
# 小標本向けの手法（E8）。オプションを持つ手法はオブジェクトで指定する。手法名の文字列は、
# 既定のオプションを持つオブジェクトの短縮形。
fe.equate(xa, ya, method="nominal_weights", standard_error="analytic")  # fe.NominalWeights()
items = fe.NominalWeights(n_items_x=36, n_items_y=36, n_items_anchor=12)
nw = fe.equate(xa, ya, method=items, synthetic_weight=1.0)
nw.method, nw.method_options, nw.details  # "nominal_weights", items, NominalWeightsDetails(...)
arc = fe.equate(x, y, method="circle_arc")  # fe.CircleArc(): 単純化版、端点は尺度の両端
arc = fe.equate(x, y, method=fe.CircleArc(arc="symmetric", low_point=(8, 8)))
arc.details.low_point, arc.details.midpoint, arc.details.high_point
arc.details.center, arc.details.radius
fe.equate(xa, ya, method=fe.CircleArc(midpoint="chained_linear"))
fe.equate(xa, ya, method=fe.CircleArc(midpoint=items))  # 名目重みによる中間点
fe.equate(xa, ya, method="tucker", identity_weight=0.5)  # 恒等関数との合成
fe.equate(x, y, method="circle_arc", standard_error=fe.Bootstrap(rng=1))
```

- **決定**（オーナー、2026-12-30）: オプションを持つ手法は frozen dataclass で指定し、オプションのない
  手法は文字列で指定する。`fe.CircleArc(arc="simplified", midpoint=None, low_point=None,
  high_point=None)` と `fe.NominalWeights(n_items_x=None, n_items_y=None, n_items_anchor=None)` は
  keyword-only で、データなしで検査できることは作る時点で検査する（`SpecificationError`）。データに
  依存することは `equate()` で検査する。理由: 手法に関係ない引数を渡せないようにし、手法を足しても
  `equate()` のシグネチャを増やさないため。複数の手法にまたがる引数（`ddof`、`synthetic_weight`、
  `anchor`、`identity_weight`、標準誤差まわりの引数）は `equate()` に残す。E1〜E7 の引数（`anchor`、
  `n_replications`、`rng`）と結果フィールドは 0.2.0 で同じ形に移す（§5.1）。
- `EquatingResult.method` は常に手法名（文字列）。`method_options` は渡された指定（`CircleArc`、
  `NominalWeights`。2 つの短縮形の文字列では、それが表すオブジェクト。オプションのない手法では
  `None`）で、既定値を解決した後の値ではない。`details` は、手法が既定値をデータから解決したあとに
  使った値を、手法ごとの frozen dataclass で持つ: `CircleArcDetails(arc, midpoint_method, low_point,
  midpoint, high_point, center, radius, midpoint_details)` と `NominalWeightsDetails(n_items_x,
  n_items_y, n_items_anchor)`。ほかの手法では `None`。`midpoint_details` は、名目重みによる中間点の
  `NominalWeightsDetails`。`identity_weight` は結果の本体に残す。E1〜E7 の結果フィールド
  （`gamma`、`synthetic_moments`、`anchor` など）は `details` に移す（§5.1）。
- データより後ろの引数はすべて keyword-only。選択肢は小文字 snake_case の `Literal` 文字列:
  `method="identity" | "mean" | "linear" | "equipercentile"`（EG・SG）と
  `"tucker" | "levine_observed" | "levine_true" | "braun_holland" | "chained_linear" |
  "frequency_estimation" | "chained_equipercentile"`（NEAT）。§4.10 の `"nominal_weights"`（NEAT）と
  `"circle_arc"`（すべてのデザイン）。
- 結果は frozen dataclass（`EquatingResult`、`LoglinearResult`、`KernelEquatingResult`）。NumPy 配列
  （読み取り専用）を持ち、DataFrame はプロパティで返す。
- エラーは `flexpyequate.errors` のクラス: `ScoreDistributionError`（得点や度数が不正）、
  `SpecificationError`（引数が矛盾）、`ConvergenceWarning`、`SparseDataWarning`。
- 名前は Python の名前にする。役に立つところでは R の名前を docstring に書く（`ddof=1` ↔ R `equate` の
  分散、`penalty_weight` ↔ `kequate` の `KPEN`）。
- `equate()` の `standard_error="analytic" | "analytic_normal" | Bootstrap(rng=..., n_replications=...)`
  （§5.1）。`kernel_equate()` の `kernel="gaussian" | "logistic" | "uniform"` と
  `bandwidth_method="penalty" | "rule_of_thumb" | "double_smoothing" | "cross_validation"`
  （§4.8、§4.9）。
- 小標本向けのオプション（§4.10）: `CircleArc(arc="simplified" | "symmetric",
  midpoint="nominal_weights" | "tucker" | "levine_observed" | "braun_holland" | "chained_mean" |
  "chained_linear" | NominalWeights(...), low_point=(x, y), high_point=(x, y))`、
  `NominalWeights(n_items_x, n_items_y, n_items_anchor)`、`equate()` の `identity_weight`。R の名前
  （`simple`、`chainmidp`、`lowp`、`highp`、`wc`）は使わない。
- 評価（§4.12）: `Bootstrap(criterion=...)` と `bootstrap_bias`・`bootstrap_rmse`、
  `standard_error_of_difference(x, y, methods=(m1, m2), standard_error=...)`、
  `population_invariance(total, subgroups, weights=None)`、`average_equatings(functions,
  weights=None)` と `compose_equatings(links)`。
- 共変量（§4.13）: 得点と共変量の組み合わせの番号の同時分布を渡す
  `kernel_equate(x, y, design="covariates", synthetic_weight=w)`。
  `presmooth(joint, degree=(6, 0), cross_terms=(), additional_terms={名前: 配列})`。
- 事前平滑化（§4.11）: `presmooth(..., indicators=[得点 | (得点, ...), ...])`、
  `compare_presmoothing(models) -> DataFrame`、`select_presmoothing(models, *,
  criterion="aic" | "bic" | "caic" | "likelihood_ratio", significance_level=0.05) ->
  PresmoothingSelection(index, model, criterion, significance_level, comparison)`（frozen dataclass）、
  `LoglinearResult.freeman_tukey_residuals`、`fit_statistics["bic"]` と `["caic"]`、
  `BivariateScoreDistribution.conditional_moments(*, given="x" | "y") -> DataFrame`。R の名前
  （`scorefun`、`stepup`、`compare`、`choose`、`choosemethod`、`chip`）は使わない。

### 5.1 E1〜E7 の手法オブジェクトと標準誤差オブジェクト（0.2.0）

**決定**（オーナー、2026-12-30）: v0.1.0 の引数と結果フィールドのうち 1 つの手法に属するものを、非推奨の期間を
置いて、上の決定と同じ形に移す。0.2.0 のシグネチャ:

```python
fe.equate(
    x, y=None, *,
    method: EquatingMethod | CircleArc | NominalWeights | LevineObserved | LevineTrue
        = "equipercentile",
    design: Design | None = None,      # "equivalent_groups" | "single_group" | "nonequivalent_groups"
    ddof: int = 0,
    synthetic_weight: float | None = None,
    standard_error: Literal["analytic", "analytic_normal"] | Bootstrap | None = None,
    identity_weight: float | None = None,
    # 0.2.0 で非推奨、0.3.0 で削除:
    anchor=None, n_replications=None, rng=None,   # standard_error="bootstrap" も
) -> EquatingResult

fe.LevineObserved(*, anchor)                 # anchor は "internal" | "external"。必須
fe.LevineTrue(*, anchor)
fe.Bootstrap(*, rng, n_replications=1000)    # rng は numpy.random.Generator | int。必須
fe.CircleArc(*, arc="simplified", midpoint=None, low_point=None, high_point=None)
    # midpoint は 6 つの文字列 | NominalWeights | LevineObserved
fe.NominalWeights(*, n_items_x=None, n_items_y=None, n_items_anchor=None)

# result.details。手法ごとの frozen dataclass（ここにない手法では None）
fe.TuckerDetails(synthetic_weight, gamma, synthetic_moments)
fe.LevineObservedDetails(anchor, synthetic_weight, gamma, synthetic_moments)
fe.LevineTrueDetails(anchor, gamma)
fe.BraunHollandDetails(synthetic_weight, synthetic_moments)
fe.FrequencyEstimationDetails(synthetic_weight, synthetic_moments)
fe.ChainedEquipercentileDetails(anchor_distributions)
fe.NominalWeightsDetails(n_items_x, n_items_y, n_items_anchor, synthetic_weight, gamma,
                         synthetic_moments)
fe.CircleArcDetails(arc, midpoint_method, low_point, midpoint, high_point, center, radius,
                    midpoint_details)

KernelEquatingResult.standard_error_of_difference(other)   # seed(other) は非推奨
```

| v0.1.0 | 0.2.0 |
|---|---|
| `method="levine_observed", anchor="internal"` | `method=LevineObserved(anchor="internal")` |
| `method="levine_true", anchor="external"` | `method=LevineTrue(anchor="external")` |
| `CircleArc(midpoint="levine_observed")` と `anchor=`（未公開） | `CircleArc(midpoint=LevineObserved(anchor=...))` |
| `standard_error="bootstrap", n_replications=B, rng=seed` | `standard_error=Bootstrap(rng=seed, n_replications=B)` |
| `result.synthetic_weight`、`result.anchor`、`result.gamma`、`result.synthetic_moments`、`result.anchor_distributions` | `result.details` の同じ名前 |
| `kernel_result.seed(other)` | `kernel_result.standard_error_of_difference(other)` |

- **移す引数。** `anchor` は 2 つの Levine 法だけのものなので、`LevineObserved` と `LevineTrue` のオプションに
  する。既定値はない（§4.6）ので、オブジェクトに既定の形はなく、文字列 `"levine_observed"` と `"levine_true"` は
  何の短縮形でもない。0.2.0 では非推奨の `anchor=` と一緒のときだけ動き、0.3.0 ではオブジェクトの名前を示す
  メッセージで拒否する。`n_replications` と `rng` はブートストラップだけのものなので、標準誤差の指定
  `Bootstrap` にする。`rng` は必須（§4.8）なので `"bootstrap"` も何の短縮形でもなく、0.3.0 で
  `standard_error` の選択肢から外す。**決定**（オーナー、2026-12-30）: `method` の文字列
  `"levine_observed"`・`"levine_true"` と `standard_error` の文字列 `"bootstrap"` が 0.3.0 から
  使えなくなることは受け入れる。オプションのない手法は文字列のまま（`"tucker"`、`"analytic"` など）。
  `ddof`、`synthetic_weight`、`identity_weight` は複数の手法にまたがるので `equate()` に残す。
- **`design`。** `equate()` に `kernel_equate()` と同じ `design` を足し、決め方をそろえる: 入力からデザインが
  決まるときは入力に従い、渡された `design` は入力と一致しなければならない（一致しなければ
  `SpecificationError`）。`equate()` では入力が必ずデザインを決めるので、この引数はデザインを明示して検査する
  だけである。名前は `EquatingResult.design` の名前。`kernel_equate()` は 2 つの同時分布に対する独自の名前
  （`"counterbalanced"`、`"chained"`、`"post_stratification"`。デザインと手法を合わせたもの）を保つ。
  **決定**（オーナー、2026-12-30）: 2 つの名前の集合を統一するかは、E11（カーネル等化の拡張）で決める（§8）。
- **移す結果フィールド。** 一部の等化手法だけが埋めるフィールド: `synthetic_weight`、`anchor`、`gamma`、
  `synthetic_moments`、`anchor_distributions`。同じ名前で `details` に移し、手法ごとのクラスがその手法の持つ
  フィールドだけを持つ。手法が円弧の中間点だけを与えるとき（`CircleArcDetails.midpoint_details`）は
  `synthetic_moments` が `None`。`synthetic_moments` は details どうしの比較に含めない（`DataFrame` は 1 つの
  真偽値にならない）。Levine 法の `method_options` は、非推奨の形で呼んだときもそのオブジェクト。
- **残すもの。** `slope`、`intercept`、`ddof`、`identity_weight` と、標準誤差のフィールド（`see`、
  `standard_error_method`、`n_replications`、`bootstrap_mean`）。後ろの 2 つは等化手法ではなくブートストラップに
  属し、`details` は等化手法を記述する。**決定**（オーナー、2026-12-30）: `n_replications` と
  `bootstrap_mean` は動かさない（手法ではなく標準誤差に属するため）。結果に入る計算方法の
  名前は文字列のまま（`Bootstrap` なら `"bootstrap"`）。そのフィールドは `standard_error_method`（下）。
- **非推奨。** 0.2.0 では、旧い引数、文字列 `"bootstrap"`、旧い結果フィールド、`seed()` は従来どおり動き、
  置き換え先を示す `DeprecationWarning` を出す。旧い形と新しい形を同時に渡す（`LevineObserved(...)` と
  `anchor=`、`Bootstrap(...)` と `rng=` または `n_replications=`）と `SpecificationError`。0.3.0 で削除する（この時期はオーナーが確定、2026-12-30）。
  マイナーバージョン 1 つで足りるとした理由: ライブラリは 0.x でリリースはまだ 1 回であり、置き換えはどれも
  呼び出しの機械的な書き換えで済む。
- `seed()` を `standard_error_of_difference()` に改名する。`seed` は乱数のシードと読めるため。返す表の列
  `seed` は名前を保つ（文献の略語 SEED）。
- **標準誤差の計算方法の名前。** **決定**（オーナー、2026-12-31）: `standard_error` の 2 つの意味を、下の A の形で分ける。
  `equate()` と
  `standard_error_of_difference()` の `standard_error` は標準誤差の計算方法を選ぶ引数で、値は `see` に入る。
  一方、フィールド `EquatingResult.standard_error` には計算方法の名前（`"analytic"`、`"analytic_normal"`、
  `"bootstrap"`）が入っていて、読む人はそこに値があると思う。A（決定）: 結果に、その名前を持つ
  フィールド `standard_error_method` を足す。`EquatingResult.standard_error` は、0.2.0 では同じ文字列を
  `DeprecationWarning` つきで返すプロパティにし、ほかの非推奨のフィールドと同じく 0.3.0 で削除する。0.2.0 で
  値は変えないので、これを読んでいるコードはそのまま動く。0.3.0 でもこの名前を値のために使い直さない（値は
  `see` にある）ので、名前の意味が黙って変わる版はない。引数 `standard_error=` とフィールド `see` は変えない。
  B（採らない）: 同じことを `see_method` という名前で行う。`see` と対になる名前である。このフィールドは
  引数 `standard_error` の値を報告するものなので、A にした。A の帰結（受け入れ済み）:
  `dataclasses.replace(result, standard_error=...)` は使えなくなる（フィールドの名前でなくなる）。結果は
  `equate()` が作るもので、手で作る使い方は文書にない。ほかの結果にこのフィールドはない。
  `KernelEquatingResult` には `see` とメソッド `standard_error_of_difference()` があり、合成の結果とベイズの
  結果にはどちらもない。
- **内部の関数。** **決定**（オーナー、2026-12-31）: 公開のモジュールでアンダースコアなしに定義されているが、
  エクスポートも文書化もされていない 4 つの関数に、アンダースコアを付ける。`percentile_rank_proportion` と
  `percentile_from_proportion`（`distributions.py`）、`loglinear_c_matrix` と `saturated_c_matrix`
  （`presmoothing.py`）。どの `__all__` にも、v0.1.0 のどの文書（README、この文書）にもないので、
  非推奨の期間は置かない（オーナーが了承。直接 import していたコードは `ImportError` になる）。非公開のモジュール（`_neat`、`_small_sample`、`_standard_errors`）の中の
  アンダースコアなしの名前は変えない。モジュール名が内部用であることを示している。

## 6. 構成

```
pyproject.toml          hatchling + hatch-vcs（バージョンはリポジトリのタグから）
README.md, README.ja.md
docs/DESIGN.md, DESIGN.ja.md
src/flexpyequate/
  distributions.py    ScoreDistribution, BivariateScoreDistribution (conditional_moments())
  equating.py         equate(), EquatingResult
  methods.py          手法オブジェクト（CircleArc、NominalWeights、LevineObserved、LevineTrue）、
                      Bootstrap、details のクラス
  _neat.py            アンカーテストつき非等価群の式
  _small_sample.py    円弧等化と名目重みの式
  _standard_errors.py 従来手法のデルタ法による標準誤差
  presmoothing.py     presmooth(), LoglinearResult, compare_presmoothing(),
                      select_presmoothing(), PresmoothingSelection
  kernel.py           kernel_equate(), KernelEquatingResult
  errors.py
tests/                単体テスト、R 照合テスト、reference/*.json
validation/r/equate_*.R 参照値の生成スクリプト（CI では実行しない）
```

## 7. 検証計画

**決定**（オーナー、2026-12-30。§1 の原則 1）: 各ケースは 2 種類の検証のどちらかで完成とする。
どちらかは、ケース表の「検証」の列に書く。

- **R**: R の参照値との数値照合。R に照合先があるときは必ずこれを使う。
- **理論値**: R に照合先がない。理論値（閉じた式、特殊ケース、極限）と、人工データでの計算
  （すべてのセル確率についての数値微分で書き下した独立なデルタ法、既知の母集団からの
  シミュレーション）と比べる。このテストは参照ファイルなしで `tests/test_*.py` に置く。

参照値は R で生成し、JSON として `tests/reference/` にコミットする。各ファイルに R とパッケージの
バージョンを記録する。CI では R を実行しない。再生成するにはリポジトリルートで次を実行する。

```bash
Rscript validation/r/equate_e1_reference.R
Rscript validation/r/equate_e2_reference.R
Rscript validation/r/equate_e3_reference.R
Rscript validation/r/equate_e4_reference.R
Rscript validation/r/equate_e5_reference.R
Rscript validation/r/equate_e6_reference.R
Rscript validation/r/equate_e7_standard_errors_reference.R  # 約 10 分（equate::bootstrap）
Rscript validation/r/equate_e7_kernel_reference.R           # E3・E6 のファイルを読む
Rscript validation/r/equate_e8_reference.R                  # 約 1 分（equate::bootstrap）
Rscript validation/r/equate_e9_reference.R
Rscript validation/r/equate_e10_reference.R                 # 約 2 分（equate::bootstrap）
Rscript validation/r/equate_e11_reference.R                 # 約 1.5 分
Rscript validation/r/equate_e12_reference.R                 # CRAN の betafunctions が要る
```

E7 の 2 つの生成スクリプトは、コミット済みの E1・E3・E4・E6 の参照ファイルからデータを読む。それらを
先に生成しておくこと。

### ケース

| ID | 内容 | 参照 | 検証 | MS |
|---|---|---|---|---|
| Q1 | 平均・線形等化。EG（`ACTmath`、長さや刻み幅の異なるシミュレーションの版）と SG（2 変量シミュレーション） | `equate::equate(type = "mean", sx = 1, sy = 1)`、`equate(type = "linear")` | R | E1 |
| Q2 | パーセンタイル順位と等パーセンタイル等化。EG と SG。途中や両端に度数 0 がある分布、刻み幅が 1 でない得点を含む | `equate::px`、`equate::equate(type = "equipercentile")`、丸めをしない Kolen & Brennan 2 章の独立 R 実装 | R | E1 |
| Q3 | 対数線形モデルによる事前平滑化。1 変量（2〜8 次）、交差項あり・なしの 2 変量。平滑化後の分布の等パーセンタイル等化 | 厳しい収束判定の `stats::glm(family = poisson)`、`equate::presmoothing(smoothmethod = "loglinear")`、`equate(..., smoothmethod = "loglinear")` | R | E2 |
| Q4 | カーネル等化（EG）。バンド幅を与えたときの連続化 CDF、等化後得点、SEE、PRE。事前平滑化あり（3 データ）・なし（1 データ） | `kequate::kequate("EG", ...)`、`SNSequate::ker.eq`、厳しい求根精度と有限差分 SEE による独立 R 実装 | R | E3 |
| Q5 | ペナルティ関数の値と、ペナルティによるバンド幅（$K = 0$ と $K = 1$） | `kequate`（`KPEN = 0`）、`SNSequate::bandwidth`、独立 R 実装 | R | E3 |
| Q6 | Tucker、Levine 観測得点、Braun–Holland（それぞれ合成母集団の重み 4 通り）、Levine 真値、連鎖線形。内部アンカー（`KBneat`）と外部アンカー（シミュレーション。標本サイズと版の長さが異なる） | `equate::equate(type = "linear", method = "tucker" / "levine" / "braun/holland" / "chained", lts = )`、母集団モーメントで Kolen & Brennan の式を書き下した R 実装 | R | E4 |
| Q7 | 頻度推定（合成母集団の重み 4 通り）と連鎖等パーセンタイル等化。`KBneat` と外部アンカーのシミュレーションデータ。2 変量対数線形モデルで事前平滑化した `KBneat` での両手法 | `equate::equate(type = "equipercentile", method = "frequency estimation" / "chained", smoothmethod = )`、丸めをしない Kolen & Brennan の R 実装 | R | E5 |
| Q8 | SG（事前平滑化あり・なし）、CB（重み 3 通り）、NEAT PSE（重み 3 通り）、NEAT CE のカーネル等化。等化後得点、SEE、線形版とカーネル対線形の SEED、PRE、ペナルティによるバンド幅 | `kequate::kequate("SG" / "CB" / "NEAT_PSE" / "NEAT_CE", ...)`、デザイン関数を書き下し全セル確率についての有限差分で SEE を求める R 実装 | R | E6 |
| Q9 | 解析的標準誤差。平均・線形等化（EG の 3 データと SG）、等パーセンタイル等化の Lord の標準誤差（EG）、Tucker と Levine 観測得点（合成母集団の重み 3 通り）、Levine 真値、連鎖線形、Braun–Holland（内部アンカーの `KBneat` と外部アンカーのシミュレーションデータ）。分布を仮定しない版と正規理論版 | `equate::equate(..., verbose = TRUE)$concordance$se`（EG の線形と等パーセンタイル。Tucker、Levine 観測得点、連鎖は `se.g` と `se.n`）、全度数を 1e6 倍した同じ呼び出し、全セル確率（正規理論版はモーメント）についての有限差分ヤコビアンでデルタ法を書き下した R 実装 | R | E7 |
| Q10 | ブートストラップ標準誤差（2000 回）。EG と SG の線形・等パーセンタイル、Tucker、連鎖線形、頻度推定、連鎖等パーセンタイル | `equate::bootstrap(reps = 2000)`。2 つのモンテカルロ推定値の**統計的な**比較（R の乱数は再現できない）。解析的標準誤差との単体テスト、再抽出の手順の単体テスト | R | E7 |
| Q11 | すべてのデザイン（EG、SG、CB は重み 2 通り、PSE は重み 2 通り、CE）でのロジスティック・一様カーネル。連続化 CDF と密度、等化後得点、SEE、ガウスの線形関数に対する SEED、PRE、ペナルティの値とペナルティによるバンド幅 | `kequate::kequate(..., kernel = "logistic" / "uniform")`、`kequate:::PEN`、`SNSequate::bandwidth(kert = "logis" / "unif")`、一般のカーネルの連続化を書き下し有限差分で SEE を求める R 実装 | R | E7 |
| Q12 | 経験則、二重平滑化、1 個抜き交差検証によるバンド幅（取りうる得点が 9〜41 個の 8 分布）。格子上の基準の値。EG と CE での一連の計算 | `kequate:::bandwidth.select("altopt" / "DS" / "CV")`、`kequate:::DS`、`kequate:::CV`、`kequate(..., DS = TRUE)`、`kequate(..., CV = TRUE)`、基準を書き下した R 実装 | R | E7 |
| Q13 | 名目重み平均等化（合成母集団の重み 4 通り）。`KBneat`（内部アンカー）と、外部アンカーで版の長さが異なるシミュレーションデータ | `equate::equate(type = "mean", method = "nominal weights", ws = , sx = 1, sy = 1)`、§4.10 の式を書き下した R 実装 | R | E8 |
| Q14 | 円弧等化の単純化版と対称版。EG（`ACTmath`。長さの異なるシミュレーションの版では端点を当て推量の得点にした場合も）、SG、NEAT の 6 通りの中間点（`KBneat`、外部アンカー） | `equate::equate(type = "circle-arc", simple = , method = , chainmidp = , lowp = , highp = )`、§4.10 の式を書き下した R 実装（単純化版の式変形をしない素直な形） | R | E8 |
| Q15 | 恒等関数との合成（恒等関数の重み 0.25、0.5、0.9）。線形・等パーセンタイル・円弧等化（EG）、Tucker・名目重み・連鎖等パーセンタイル等化（`KBneat`） | `equate::composite(list(identity, equating), wc = c(w_I, 1 - w_I))`、加重平均を書き下した R 実装 | R | E8 |
| Q16 | ブートストラップ標準誤差（2000 回）。名目重み、EG の円弧等化、Tucker の中間点による円弧等化 | `equate::bootstrap(reps = 2000)`。Q10 と同じ統計的な比較。`identity_weight` を指定したときのブートストラップ標準誤差は、指定しないときの $(1 - w_I)$ 倍になること（同じシード、単体テスト） | R | E8 |
| T1 | 名目重み平均等化の解析的な標準誤差（合成母集団の重み 3 通り、`ddof` 0 と 1） | R に照合先なし。閉じた式（4 つの標本平均の和の分散）。すべてのセル確率についての数値微分で書き下したデルタ法。既知の母集団からのシミュレーション（4000 標本）。ブートストラップ | 理論値 | E8 |
| T2 | 円弧等化（単純化版・対称版）の解析的な標準誤差。EG、SG、6 通りの中間点の手法による NEAT | R に照合先なし。弧の微分を差分と比較、中間点での値（$g = (-e'(x_M), 1)$）、端点での値（0）、中間点が直線上にある極限。EG の閉じた式。すべてのセル確率についての数値微分で書き下したデルタ法。$\mathrm{SE} \propto N^{-1/2}$。既知の母集団からのシミュレーション（3000 標本）。ブートストラップ | 理論値 | E8 |
| T3 | `identity_weight`（0、0.25、0.9、1）を指定したときの解析的な標準誤差。解析的な標準誤差がある手法すべて | R に照合先なし。厳密な恒等式 $\mathrm{SE} = (1 - w_I)\,\mathrm{SE}_0$。セル確率についてのデルタ法。ブートストラップ | 理論値 | E8 |
| T4 | 円弧等化: Livingston & Kim (2009, pp. 334–336) の数値例（端点 (5, 5)・(20, 20)、中間点 (12, 14)）。端点の外の得点（端点を得点の範囲の内側に指定したとき） | これらに R の照合先なし。文献: 変換後の点 (5, 0)・(12, 2)・(20, 0)、中心 (12.5, −13)、半径 $\sqrt{225.25}$。端点の外: §4.10 の直線を R で書き下したもの（`independent`）と、単体テストでの手計算。`equate` と一致するのは尺度の端が $\ell$ 上にあるときだけ | 理論値 | E8 |
| Q17 | 1 変量の対数線形モデルの比較と選択。次数 1〜8（`ACTmath` の X と Y）と 1〜6（シミュレーション、$N = 150$）: $G^2$、AIC、BIC、CAIC、逐次の尤度比検定、AIC・BIC・CAIC・尤度比の規則（水準 0.05、0.001、`equate` の既定）で選ばれるモデル | 厳しい収束基準の `stats::glm`（`deviance`、`logLik`、`AIC`）。`equate::presmoothing(compare = TRUE)` と `(choose = TRUE, choosemethod = "aic" / "chi", chip = )`。逸脱度の差と `pchisq` を R で書き下したもの。BIC: R の対数尤度と母数の数から $\log N$ で組み直したもの（R 自身の BIC は $\log K$ を使い、差がちょうど $p(\log K - \log N)$ であることを確かめる）。CAIC: 同じように組み直したもの。`equate` の CAIC の列（形と母数 1 つぶんが違う。「既知の違い」） | R | E9 |
| Q18 | 指示変数の項: 得点 2 つ（`ACTmath` の X）。0 点。0 点と、5 の倍数が共有する項（5 の倍数への丸めを入れたシミュレーション） | 指示変数の列を入れた `stats::glm`。`equate::presmoothing(scorefun = )` | R | E9 |
| Q19 | Q17 と Q20 の全モデルの Freeman–Tukey 残差 | `kequate::FTres` | R | E9 |
| Q20 | `KBneat` のフォーム X とアンカーの 2 変量モデル（入れ子の 5 つ）: 比較表、選択、一方の得点を与えたときの他方の平均・分散・歪度・尖度（観測と当てはめ） | `stats::glm`。`kequate::cdist`。Q17 と同じ手計算 | R | E9 |
| T5 | 指示変数の項: 1 つの得点で当てはめた度数が観測度数に一致、共有する集合では合計が一致、積率が保たれる。度数 0 の集合の拒否。BIC $-$ AIC $= p(\log N - 2)$、CAIC $-$ BIC $= p$。文献の形 $G^2 +$ 罰則は、返す値とどのモデルでも $-2\ell_{\mathrm{sat}}$ だけ違う。モデルの選択: 次数 3 の既知の対数線形母集団から発生させたデータ（$N = 200000$）で、BIC と尤度比の規則が次数 3 を選ぶ。条件つき積率: 積の分布での閉じた式（周辺の積率に等しい）と手計算の表 | R の照合先は不要。単体テスト | 理論値 | E9 |
| Q21 | 規準つきのブートストラップの偏りと RMSE: 等パーセンタイルの関数を規準にした線形等化と、その逆（`ACTmath`） | `equate::bootstrap(crit = , eqs = TRUE)`: R 自身の反復から求めた平均・標準誤差・偏り・RMSE（厳密に一致）。2000 回では Q10 と同じ統計的な比較 | R | E10 |
| Q22 | ブートストラップの SEED（2000 回）: 線形と等パーセンタイル（EG）、Tucker と連鎖線形、頻度推定と連鎖等パーセンタイル（`KBneat`） | `equate::bootstrap(args = list(2 つの手法), eqs = TRUE)`: 同じブートストラップ標本での 2 つの手法の差の標準偏差。統計的な比較 | R | E10 |
| Q23 | 重みつき平均: 重みの違う 3 つの手法（EG）、Tucker と連鎖等パーセンタイル（`KBneat`）。とりうる得点と、その間の得点 | `equate::composite(list, wc = )`、`equate(scores, y = composite)` | R | E10 |
| Q24 | 第 3 の版を通る連鎖（長さの違う 3 つのシミュレーションの版）: 線形どうし、等パーセンタイルどうし、線形と等パーセンタイル、3 つのリンクの連鎖 | `equate(equate(x, y)$concordance$yx, y = equate(y, z))` | R | E10 |
| Q25 | 母集団不変性: 部分集団が 2 つと 3 つのときの RMSD と REMSD。平均・線形・等パーセンタイル等化（シミュレーション、EG）、既定の重みと指定した重み | §4.12 の式を、`equate` の等化結果の上で R に書き下したもの | R | E10 |
| Q26 | 共変量つきのカーネル等化: 共変量 2 つ（順序つき 1 つ、名義 1 つ。組み合わせ 12 個）、因子の項と交互作用を含む対数線形モデル。当てはめた確率、$r$ と $s$、等化後得点、SEE、線形の関数と SEED、PRE、ペナルティのバンド幅。重み 3 つ、Gauss・ロジスティック・一様カーネル（シミュレーション） | `glm`（Poisson）、`kequate("NEC", ...)`、デザイン関数と数値的なデルタ法を R に書き下したもの |
| Q27 | 4 母数ベータ二項モデルによる事前平滑化: 4 つのモーメントからの推定値（Lord の $k = 0$ と $k > 0$）、4 モーメントの解が有効でないときの 3 モーメントの解、当てはめた確率、信頼性から求める Lord の $k$（`ACTmath` のフォーム X と Y、30 項目のシミュレーションデータ） | `betafunctions::HB.beta.tp.fit`、`dBetaBinom`、`dBetacBinom`、`Lords.k`。度数を 1e3 倍した `SNSequate::BB.smooth(nparm = 4)` |
| T6 | 伝統的な手法の解析的な SEED: EG・SG・アンカーテストでのモーメントの手法のすべての組（分布によらない版と正規理論版）、等パーセンタイルと identity・mean・linear・円弧（EG） | R に照合先なし。$\mathrm{SEED}(m, m) = 0$。モーメントの手法では $\mathrm{SEED}(m, \text{identity}) = \mathrm{SE}(m)$。線形と平均等化の閉じた式。モーメント版とセル版の一致。§4.12 の等パーセンタイル等化の分散の閉じた式。全セル確率についての数値微分で書いたデルタ法。既知の母集団からのシミュレーション。ブートストラップの SEED | 理論値 | E10 |
| T7 | 母集団不変性: 平行な線形の場合 | Dorans & Holland (2000, 定理 2) の閉じた式（部分母集団が複数のときと 2 つのとき）。部分集団の関数が全体の関数に等しいとき 0。手計算の例 | 理論値 | E10 |
| T8 | 平均と連鎖 | 線形関数の平均と連鎖の傾きと切片。恒等関数との平均が `identity_weight` に等しいこと。恒等関数との連鎖。とりうる得点の間での `transform()` | 理論値 | E10 |
| T9 | 共変量つきのカーネル等化 | 同じ表に対する `"post_stratification"` と同じ値。共変量が得点と独立なら、どの $w$ でも観測された周辺分布になる。$w = 1$ と $w = 0$ の手計算。事前平滑化なしの SEE と、セルについての数値的なデルタ法。多項式の列をそのまま与えた `additional_terms` が多項式の当てはめを再現する。共変量の組み合わせごとに指示変数を入れたモデルが、観測された共変量の周辺分布を再現する |
| T10 | 4 母数ベータ二項モデル | 当てはめた確率が、モデルの積分（端点の特異性を重みにした適応求積）と、上下限が 0 と 1 のときのベータ二項分布に一致する。モデルの分布の階乗モーメントから真の得点のモーメントを再現する（$k = 0$ と $k > 0$）。モデルの分布の母数を再現する（境界上も）。観測分布の 4 つ（または 3 つ）のモーメントを保つ。3 モーメントの解が尖度の差を最小にする。Lord の $k$ が KR-21 で 0 になり、Hanson の式 4 の真の得点の分散と整合する |
| T11 | 独立なディリクレ過程による等化（§4.15） | $u$ についての積分が適応求積とシミュレーションに一致し、同じ分布どうしでは 1/2 になる（0 や 1 に集中した分布でも）。事後分布関数が事後分布のシミュレーション（細かい分割の上のディリクレ分布）に一致する。観測得点での跳びが論文の点質量に等しく、点質量の合計が 1 になるのは $m \to 0$ のときだけである。平均と分位点が分布関数と整合する。精度を大きくすると `equate()` の線形等化・平均等化・等パーセンタイル等化になり、誤差は $n / m$ に比例する。精度を小さくするとベイズ流ブートストラップ（シミュレーション）になる |
| T12 | 潜在変数モデル（§4.16） | ステップ 3〜8 の条件つき分布が数値的に正規化した密度に一致し、ステップ 4 と 8 の印刷の形は一致しない。サンプラー全体の同時分布のテスト（Geweke, 2004）: 毎回モデルからデータを引き直すと、母数は事前分布の平均と分散を保つ。潜在の値が得点の区間にとどまる。混合分布の分布関数の逆関数。独立な系列と自己回帰の系列での $\hat R$ と有効標本サイズ。人工データ（正規と 2 峰の潜在分布）でのカテゴリ確率と潜在の等化関数の回復。両方のフォームに同じデータを与えると、中点では恒等、左端では五分五分になる。同じシードで同じ結果になる |
| T13 | 丸め誤差とアンダーフロー（§4.1、§4.4、§4.5、§4.14） | 度数 0 を含むシミュレーション標本で、等パーセンタイル等化が有理数の計算に一致する。得点を逆順にしたカーネル等化が、もとの結果の逆順になる（上側の裾も含む。等化後得点と SEE、連鎖では等化後得点）。あてはめた度数がアンダーフローしても情報量規準が有限。二項分布は拒否し、それに近い分布はあてはめる |

### 許容誤差（断りがなければ最大絶対差）

| 量 | 参照 | 許容誤差 |
|---|---|---|
| モーメント、平均・線形等化の等化後得点、傾き、切片 | `equate`（`ddof=1`） | 1e-10 |
| パーセンタイル順位 | `equate::px` | 1e-12 |
| 等パーセンタイル等化の等化後得点 | 独立 R 実装 | 1e-10 |
| 等パーセンタイル等化の等化後得点（順位が 0 と 1 の間にあるもの） | `equate` | 1e-7 |
| NEAT の線形手法: 傾き、切片、$\gamma$、合成母集団の平均と標準偏差 | `equate`（`ddof=1`）、独立 R 実装（`ddof=0`） | 1e-10 |
| 頻度推定の合成確率 | 独立 R 実装 | 1e-13 |
| 頻度推定・連鎖等パーセンタイルの等化後得点 | 独立 R 実装 | 1e-10 |
| 頻度推定・連鎖等パーセンタイルの等化後得点（順位が 0 と 1 の間にあるもの） | `equate` | 5e-7 |
| 同上、事前平滑化した同時分布（`equate` が平滑化した表、および平滑化から通した場合） | `equate` | 5e-6 |
| 事前平滑化後の度数（相対） | `glm`（`epsilon = 1e-13`） | 1e-8 |
| 事前平滑化後の度数（相対） | `equate::presmoothing`（`glm` の既定の収束判定） | 1e-5 |
| $G^2$、Pearson・Freeman–Tukey の $\chi^2$、対数尤度、AIC（相対） | `glm` | 1e-7 |
| 事前平滑化した分布の等パーセンタイル等化 | `equate` | 1e-5 |
| あてはめた確率の共分散 $CC^\top/N$（最大要素に対する相対） | `kequate` | 1e-9 |
| カーネルの CDF $F_h$・$G_h$、密度 | `kequate`、独立 R 実装 | 1e-12 |
| カーネル等化の等化後得点 | 独立 R 実装 | 1e-9 |
| カーネル等化の等化後得点 | 分散の係数を除いた `kequate` | 1e-6 |
| SEE（相対） | 分散の係数を除いた `kequate`、独立実装の有限差分 SEE | 1e-6 |
| PRE | 分散の係数を除いた `kequate` | 1e-5 |
| ペナルティの値（相対） | 独立 R 実装 | 1e-10 |
| バンド幅（$K = 0$） | 分散の係数を除いた `kequate` | 1e-6 |
| バンド幅（$K = 0$ と $K = 1$） | 独立 R 実装 | 1e-6 |
| バンド幅（$K = 0$ と $K = 1$） | `SNSequate` | 1e-3 |
| カーネル等化の等化後得点 / SEE（相対） | `SNSequate::ker.eq` | 1e-4 / 1e-4 |
| SG・CB・PSE・CE: カーネル等化の等化後得点、SEE（相対） | 独立 R 実装 | 1e-9、1e-6 |
| SG・CB・PSE・CE: カーネル等化の等化後得点、SEE（相対）、PRE、バンド幅（$K = 0$） | 分散の係数を除いた `kequate` | 1e-6、1e-6、1e-5、1e-6 |
| SG・CB・PSE・CE: 線形版の等化後得点、線形版の SEE とカーネル対線形の SEED（相対） | 分散の係数を除いた `kequate` | 1e-6、1e-5 |
| カーネル等化の等化後得点 / SEE（相対） / バンド幅 | 通常の `kequate` 呼び出し | 5e-3 / 1e-3 / 1e-4 |
| EG の線形等化の標準誤差（`ddof=1`、相対） | `equate` | 1e-10 |
| 連鎖線形の標準誤差（分布を仮定しない版・正規理論版、相対） | `equate` | 1e-10 |
| Tucker、Levine 観測得点の標準誤差（両方の版、相対） | 度数を 1e6 倍した `equate` | 1e-8 |
| 同上（`ddof=0` と `ddof=1`、相対） | 通常の `equate` 呼び出し | 2e-3 |
| 平均・線形（EG・SG）、Tucker、Levine 観測得点・真値、連鎖線形、Braun–Holland の標準誤差と正規理論版（相対） | 独立 R 実装（有限差分） | 1e-8 |
| EG の等パーセンタイル等化の Lord の標準誤差（絶対・相対） | `equate` | 1e-6 |
| ブートストラップ標準誤差（2000 回、相対）: 各得点 / 得点についての平均 | `equate::bootstrap`（2000 回） | 0.12 / 0.06（統計的） |
| ロジスティック・一様カーネル: CDF、密度 | 独立 R 実装 | 1e-12 |
| ロジスティック・一様カーネル、全デザイン: 等化後得点、SEE（相対） | 独立 R 実装 | 1e-9、1e-6 |
| ロジスティック・一様カーネル、全デザイン: 等化後得点、SEE（相対）、ガウスの線形関数に対する SEED（相対）、PRE | 分散の係数を除いた `kequate` | 1e-6、1e-6、1e-5、5e-5 |
| ロジスティック・一様カーネルのペナルティの値（相対） | `kequate:::PEN`（$K = 0$）、独立 R 実装（$K = 0, 1$） | 1e-10 |
| ロジスティック・一様カーネルのペナルティによるバンド幅 | `kequate`（$K = 0$）、独立 R 実装 | 1e-6 |
| ロジスティック・一様カーネルのペナルティによるバンド幅（$K = 1$） | `SNSequate::bandwidth` | 1e-5 |
| 二重平滑化・交差検証の基準の値（相対） | `kequate:::DS`、`kequate:::CV`、独立 R 実装 | 1e-10 |
| 二重平滑化のバンド幅 | 分散の係数を除いた `kequate`、独立 R 実装 | 1e-6 |
| 交差検証のバンド幅 | 分散の係数を除いた `kequate`、独立 R 実装 | 1e-5 |
| 経験則のバンド幅（相対） | 係数 $\sqrt{N/(N-1)}$ を掛けた上での `kequate`、独立 R 実装 | 1e-10 |
| 二重平滑化・交差検証の一連の計算（EG、CE）: 等化後得点、SEE（相対） | 分散の係数を除いた `kequate(..., DS = TRUE / CV = TRUE)` | 1e-5、1e-5 |
| 名目重み: 切片、$\gamma$、合成母集団の平均、等化後得点 | `equate`、独立 R 実装 | 1e-10 |
| 円弧等化: 中間点 / 等化後得点 | `equate`、独立 R 実装 | 1e-10 / 1e-9 |
| 円弧等化: 中心と半径（相対） | `equate`、独立 R 実装 | 1e-9 |
| 恒等関数との合成: 等化後得点（線形、円弧、Tucker、名目重み） | `equate::composite`、独立 R 実装 | 1e-9 |
| 恒等関数との合成: 等化後得点（等パーセンタイルの手法、順位が 0 と 1 の間にあるもの） | `equate::composite` | 1e-6 |
| 小標本向けの手法のブートストラップ標準誤差（2000 回、相対）: 各得点 / 得点についての平均 | `equate::bootstrap`（2000 回） | 0.12 / 0.06（統計的） |
| 理論値: 名目重みの標準誤差（相対）、EG の円弧等化の標準誤差（相対） | 閉じた式 | 1e-12 |
| 理論値: 中間点についての弧の微分 | 差分 | 1e-6 |
| 理論値: 小標本向けの手法の標準誤差。すべてのデザインと中間点（`ddof=0`） | セル確率についての数値微分で書き下したデルタ法 | 1e-6 |
| 理論値: `identity_weight` を指定したときの標準誤差（相対） | 指定しないときの $(1 - w_I)$ 倍 | 1e-13 |
| 理論値: 標準誤差と、既知の母集団からの標本についての標準偏差（相対） | シミュレーション、$R$ 標本 | 名目重み（式が厳密）は $5/\sqrt{2R}$、円弧等化は $5/\sqrt{2R} + 0.03$ |
| 理論値: 標準誤差とブートストラップ（1500 回、相対） | ブートストラップ | $5/\sqrt{3000} + 0.03$ |

実際の差はこれより十分小さい。`kequate` に対して SEE は 1e-8 程度、等化後得点は 2e-7 程度（後者は
`kequate` の求根精度による）。

E7 での実測値（全ケースでの最大）:

| 量 | 参照 | 実測 |
|---|---|---|
| EG の線形等化の標準誤差、`ddof=1`（相対） | `equate` | 1.9e-14 |
| 連鎖線形の標準誤差（相対） | `equate` | 3.6e-15 |
| Tucker、Levine 観測得点の標準誤差（相対） | 度数を 1e6 倍した `equate` | 8.1e-10 |
| Tucker、Levine 観測得点の標準誤差（相対） | 通常の `equate` | 7.6e-4（`ddof=0`）、3.4e-4（`ddof=1`） |
| デルタ法の標準誤差すべて、両方の版（相対） | 独立 R 実装 | 4.3e-10 |
| 正規性のもとでの SG の線形等化の標準誤差（相対） | 閉形式 $\sigma_Y^2(1-\rho)[z^2(1+\rho)+2]/N$ | 4.6e-15 |
| Lord の標準誤差（絶対、相対） | `equate` | 1.4e-7、1.7e-7 |
| 線形手法のブートストラップ標準誤差（相対、最悪の得点） | `equate::bootstrap` | 0.054 |
| 等パーセンタイル手法のブートストラップ標準誤差、パーセンタイル順位 2〜98（相対、最悪の得点） | `equate::bootstrap` | 0.074 |
| ブートストラップ標準誤差の得点についての平均（相対、最悪のケース） | `equate::bootstrap` | 0.038 |
| ロジスティック・一様カーネル: 等化後得点、SEE（相対） | 独立 R 実装 | 4.4e-11、1.3e-9 |
| ロジスティック・一様カーネル: 等化後得点、SEE（相対）、SEED（相対）、PRE | 分散の係数を除いた `kequate` | 5.5e-7、1.5e-7、5.3e-8、9.3e-6 |
| ペナルティの値（相対） | `kequate:::PEN`、独立実装 | 2.4e-13 |
| ロジスティック・一様カーネルのペナルティによるバンド幅 | `kequate`、独立実装、`SNSequate` | 1.3e-8、7.4e-9、6.6e-9 |
| 二重平滑化・交差検証の基準の値（相対） | `kequate`、独立実装 | 9.8e-15 |
| 二重平滑化のバンド幅 | `kequate`、独立実装 | 1.8e-8、9.4e-9 |
| 交差検証のバンド幅 | `kequate`、独立実装 | 2.6e-7、1.3e-6 |
| 経験則のバンド幅（相対） | `kequate`、独立実装 | 2.5e-13、4.9e-15 |
| 一連の計算（EG、CE）: 等化後得点、SEE（相対） | `kequate(DS = TRUE / CV = TRUE)` | 7.7e-7、7.2e-7 |

E8 での実測値（全ケースでの最大）:

| 量 | 参照 | 実測 |
|---|---|---|
| 名目重み: 切片、$\gamma$、合成母集団の平均、等化後得点 | `equate`、独立 R 実装 | 5.3e-14 |
| 円弧等化: 中間点 | `equate`、独立 R 実装 | 5.3e-14 |
| 円弧等化: 等化後得点 | `equate`、独立 R 実装 | 1.8e-12、1.9e-12 |
| 円弧等化: 中心と半径（相対） | `equate`、独立 R 実装 | 5.8e-14 |
| 恒等関数との合成: 等化後得点（線形、円弧、Tucker、名目重み） | `equate::composite`、独立 R 実装 | 5.7e-14、6.4e-14 |
| 恒等関数との合成: 等化後得点（等パーセンタイル、連鎖等パーセンタイル） | `equate::composite` | 7.2e-8 |
| ブートストラップ標準誤差（相対）: 最悪の得点、得点についての平均（最悪のケース） | `equate::bootstrap` | 0.034、0.032 |
| 理論値: 小標本向けの手法の標準誤差、21 ケース | セル確率についての数値微分で書き下したデルタ法 | 2.2e-8 |
| 理論値: 名目重みの標準誤差（相対） | シミュレーション、4000 標本（モンテカルロ誤差 1.1%） | 0.031（40000 標本では 0.002） |
| 理論値: EG の円弧等化の標準誤差、単純化版、対称版（相対、最悪の得点） | シミュレーション、3000 標本 | 0.012、0.021 |
| 理論値: 標準誤差（相対）: 最悪の得点、得点についての平均（最悪のケース） | ブートストラップ、1500 回 | 0.027、0.019 |

E9 での実測値（全ケースでの最大）:

| 量 | 参照 | 実測 |
|---|---|---|
| 当てはめた度数（相対）: 1 変量。指示変数の項つき。2 変量（1e-12 より大きいセル） | `glm`（`epsilon = 1e-13`） | 1.9e-10、1.4e-10、3.5e-10 |
| 指示変数の項つきの当てはめた度数（相対） | `equate::presmoothing(scorefun = )` | 5.8e-10 |
| $G^2$、Pearson と Freeman–Tukey のカイ二乗、AIC（相対） | `glm` | 1.1e-11 |
| 受験者数による BIC（相対） | R で `logLik` から組み直したもの | 6.2e-15 |
| CAIC（相対）: 返す値。$G^2 +$ 罰則の形 | R で `logLik` から組み直したもの。`deviance` から | 6.0e-15、2.4e-14 |
| `equate` の CAIC の列から $G^2 + p\,(1 + \log N)$ を引いた値と $1 + \log N$ の差 | `equate::presmoothing(compare = TRUE)` | 4.3e-11 |
| $\Delta G^2$。p 値（相対） | R での逸脱度の差と `pchisq` | 3.1e-12、2.6e-13 |
| $G^2$、AIC、Freeman–Tukey のカイ二乗。1e-12 より大きい p 値（相対） | `equate::presmoothing(compare = TRUE)` | 5.0e-10、2.4e-11 |
| 選ばれるモデル: AIC、尤度比の規則（水準 3 つ）、BIC、CAIC | `equate`（`choose = TRUE`。CAIC はその列の最小値）。R での手計算 | 全ケースで一致 |
| Freeman–Tukey 残差 | `kequate::FTres` | 1.4e-10 |
| 条件つきの平均・分散・歪度・尖度（1 を超える値では相対）: 観測。当てはめ | `kequate::cdist` | 1.3e-13、1.4e-11 |

E10 での実測値（全ケースでの最大）:

| 量 | 参照 | 実測 |
|---|---|---|
| R 自身のブートストラップの反復から求めた平均・標準誤差・偏り・RMSE | `equate::bootstrap(crit = , eqs = TRUE)` | 5.0e-14 |
| ブートストラップの偏り（どちらも 2000 回、中央の得点）: 等パーセンタイルを規準にした線形。その逆 | `equate::bootstrap(crit = )` | 0.005、0.019（モンテカルロ） |
| ブートストラップの RMSE、R との比 − 1: 最大。平均 | `equate::bootstrap(crit = )` | 0.058、0.020（モンテカルロ） |
| ブートストラップの SEED、R との比 − 1 の最大と平均: 線形と等パーセンタイル。Tucker と連鎖線形。頻度推定と連鎖等パーセンタイル | `equate::bootstrap(args = , eqs = TRUE)` の差の標準偏差 | 0.032 と −0.002、0.046 と −0.018、0.060 と −0.001（モンテカルロ） |
| 重みつき平均: とりうる得点。その間の得点（順位が 0 と 1 の間にあるもの） | `equate::composite`、`equate(scores, y = composite)` | 2.9e-8、1.3e-8 |
| 連鎖: 線形のリンクだけ。等パーセンタイルのリンクを含む | `equate(scores, y = equating)` | 5.0e-14、1.1e-8 |
| RMSD と REMSD: 平均等化と線形等化。等パーセンタイル等化 | Dorans & Holland (2000) を `equate` の等化結果の上で R に書き下したもの | 1.7e-15、4.2e-9 |
| 解析的な SEED と、全セルについての数値微分によるデルタ法（相対）。3 つのデザインのモーメントの手法 37 組 | 理論値（T6） | 2e-5 以内（差分の精度） |
| 解析的な SEED とシミュレーション（4000 標本。線形と平均、線形・円弧と等パーセンタイル） | 理論値（T6） | 6 % 以内（モンテカルロ） |

E10 のテストの許容誤差: R の反復から求めた要約は 1e-11。ブートストラップの比較は Q10 と同じ比
（12 %、平均 6 %）、偏りはモンテカルロ標準誤差の 5 倍。平均と連鎖は 5e-7。RMSD と REMSD は 5e-8。

E11 での実測値（全ケースでの最大。共変量 2 つ、組み合わせ 12 個のデータ 1 組）:

| 量 | 参照 | 実測 |
|---|---|---|
| 因子の項と交互作用を含むモデルの当てはめたセル確率（相対）。$G^2$（相対） | `glm`（`epsilon = 1e-13`） | 1.2e-13、1.6e-15 |
| $r$、$s$（相対） | R に書き下したデザイン関数。$w = 1/2$ での `kequate("NEC")` | 7.9e-14 |
| 等化後得点。SEE（相対）: 重み 4 つ、カーネル 3 つ、事前平滑化なし | R の独立実装（差分による SEE） | 9.1e-14、7.3e-10 |
| 等化後得点。SEE（相対）: $w = 1/2$ での Gauss・ロジスティック・一様カーネル | `kequate("NEC")`、標本サイズを 1e8 倍 | 2.3e-7、3.7e-8 |
| 線形の関数。その SEE と SEED（相対）。PRE。ペナルティのバンド幅 | `kequate("NEC")`、標本サイズを 1e8 倍 | 1.6e-7、2.4e-8、2.1e-6、1.5e-8 |
| 等化後得点。SEE（相対） | 通常の `kequate("NEC")` の呼び出し（$N / (N - 1)$ の因子） | 9.9e-6、1.3e-5 |

E11 のテストの許容誤差は Q8 と同じ。

E12 の実測値（全ケースの最大値）:

| 量 | 照合先 | 実測 |
|---|---|---|
| 4 つのモーメントからの $\alpha$、$\beta$、$l$、$u$（相対）、$k = 0$ と $k > 0$ | `betafunctions::HB.beta.tp.fit` | 1.4e-13 |
| $\alpha$、$\beta$、$l$、$u$（相対）、4 モーメントの解と 3 モーメントの解。当てはめた確率 | 度数を 1e3 倍した `SNSequate::BB.smooth` | 3.7e-7、1.3e-8 |
| 与えた母数での確率、形状母数が 1 より大きく 30 項目（$k = 0$ と $k = 2$） | `betafunctions::dBetaBinom`、`dBetacBinom` | 1.6e-16 |
| 与えた母数での確率、形状母数が 1 未満、または 60 項目 | 同上（その確率の和は $1 - 2 \times 10^{-6}$、$1 - 10^{-7}$） | 1.1e-6、3.6e-8 |
| 確率とモデルの積分（理論値、T10） | 適応求積 | 3.7e-16 |
| 信頼性から求めた Lord の $k$（相対）、除数 $N - 1$ の分散を使った場合 | `betafunctions::Lords.k` | 6.7e-15 |

E12 のテストの許容誤差: `betafunctions` に対する推定値は 1e-10（相対）。`SNSequate` に対しては 2e-6（相対）と
1e-7（1e3 倍では $N / (N - 1)$ が 1 から 3e-7 以内にとどまる）。確率は 1e-14、`betafunctions` のほうが
不正確なところでは 2e-6。Lord の $k$ は 1e-12（相対）。

E13 の実測値（R に照合先なし。理論値と人工データ）:

| 量 | 参照 | 実測 |
|---|---|---|
| IDP: $\Pr(B_Y \ge B_X)$、7 組の母数（T11） | 適応求積 | 1e-7 未満 |
| IDP: 事後平均と `equate()` の差、精度 $10^5$ と $10^6$（11 得点、$n \approx 300$） | 線形・平均・等パーセンタイル | $10^6$ で 2e-3 未満。2 つの誤差の比は 10（25% 以内） |
| IDP: 事後平均と `equate()` の差、精度 $10^{10}$（21 得点、$n \approx 800$） | 線形、等パーセンタイル | 1.3e-7、9.9e-8 |
| IDP: 事後分布関数 | 事後分布のシミュレーション（40,000 回） | 0.012 以内 |
| 潜在変数モデル: 同時分布のテストでの $M$、$\beta$、$\lambda$、$\log\tau$、$\log s_2$、$\Pr(V_1 < 1/2)$ の平均（60,000 回） | 事前分布 | すべて標準誤差（バッチ平均）の 4 倍以内 |
| 潜在変数モデル: カテゴリ確率（9 カテゴリ、$n = 1500$、正規と 2 峰の潜在分布） | 真の確率 | 0.007 と 0.019（どちらも割合の標準誤差の 1.8 倍） |
| 潜在変数モデル: 内側の得点での潜在の等化関数 | 真の関数 | SEE の 1.5 倍以内。離散の等化後得点は、真の関数に式 19 を当てた値と 9 得点すべてで一致 |
| 潜在変数モデル: 両フォームに同じデータ、左端 | 1/2 | 境界より上の抽出の割合 0.45〜0.55 |

回復のテストは 2 連鎖 × 2,400 反復（バーンイン 1,200、間引き 3）で走らせている。2 峰の分布では、
有効標本サイズの最小が 13（$\hat R$ の最大が 1.09）だった。この長さではこのケースには短すぎ、診断がそれを
示している。既定の設定、21 得点、フォームあたり $n = 1450$（単峰）では、1 回の呼び出しに 27 秒かかり、
$\hat R$ の最大は 1.02、有効標本サイズの最小は 1,800 抽出のうち 243 だった。

**ブートストラップの R との一致は統計的なもので、数値的なものではない。** R と NumPy の乱数生成器は
異なるので、2 つのブートストラップ標準誤差は同じ量の 2 つのモンテカルロ推定値である。それぞれ
$B = 2000$ 回なら、比の標準偏差は得点ごとに約 $1/\sqrt{B} = 2.2\%$。ブートストラップは 3 通りに検証
している。(a) 手法とデザインの 8 通りの組み合わせで解析的標準誤差と比べる（1500 回、許容誤差は
モンテカルロ標準誤差の 5 倍に 3% を加えたもの）。(b) 文書に書いた再抽出の手順（多項分布の度数、X の
標本を先に Y の標本を後に、分母 $B - 1$ の標準偏差）をテスト内で書き下し、同じシードから `see` と
`bootstrap_mean` が丸め誤差の範囲で再現されることを EG・SG・アンカーテストのデザインで確かめる
（決定的なテスト）。(c) `equate::bootstrap` と上の許容誤差で比べる。

### R パッケージとの既知の違い

- **`equate` は分散を $N - 1$ で割る**。Kolen & Brennan は $N$ を使う。`ddof=1` で `equate` を再現できる。
  既定は `ddof=0`。
- **`equate` の `type = "mean"`** は傾きが（Y の得点範囲）/（X の得点範囲）で、2 つの版の得点範囲が同じ
  ときだけ 1 になる。flexpyequate の平均等化は傾き 1（Kolen & Brennan の 2 章）。参照値は `sx = 1, sy = 1`
  を指定して生成している。
- **`equate` の Braun–Holland（および頻度推定）の合成分布**は、2 つの母集団を度数のまま混ぜる
  （$w\,n_1(x, v) + (1 - w)\,n_1(x, v)\,n_2(v)/n_1(v)$）。そのため母集団 1 の実質的な重みは $w$ でなく
  $wN_1/(wN_1 + (1 - w)N_2)$ になる（既定の $w$ では $N_1^2/(N_1^2 + N_2^2)$）。flexpyequate は Kolen &
  Brennan と同じく確率を混ぜる。実質的な重みを `synthetic_weight` に渡せば `equate` を再現できる
  （$N_1 = 1200$、$N_2 = 2000$ の例で切片の差は 0.02）。また `equate` の合成分布の標準偏差は総度数 − 1 で
  割るが、傾きでは打ち消し合う。
- **`equate` は丸める**。等パーセンタイルの処理の中で、パーセンタイル順位と累積割合を小数 10 桁に丸める。
  丸め誤差（最大 5e-11）が相対度数で割られるので、一致は 1e-8 程度までになる。そのため、厳しい照合には
  丸めをしない独立 R 実装を使う。
- **パーセンタイル順位がちょうど 0 または 1 のとき**、`equate` は Y の得点範囲の端
  （$y_1 - \delta/2$ または $y_K + \delta/2$）を返す。ここで採用している Kolen & Brennan の定義は上側と
  下側のパーセンタイルの平均で、Y のその端に観測がないときに値が異なる（ACT 数学の $x = 0$ では −0.5 で
  なく 0.0）。`equate` との比較ではこれらの得点を除き、独立実装との比較で確認している。
- **`kequate` は連続化の分散に $N/(N - 1)$ を掛ける**（$a_X^2 = \sigma_X^2/(\sigma_X^2 + h_X^2)$）。一方で
  微分の式は von Davier らのもの（$\sigma_X^2 = \sum_j r_j (x_j - \mu_X)^2$ を前提にする）をそのまま使って
  いる。flexpyequate は同書に従う（`SNSequate` も同じ）。厳しい照合では、`kequate` に確率ベクトルを渡し、
  標本サイズを $10^{8}$ 倍して係数の影響を無視できるようにし、SEE を $10^{4}$ 倍して戻す（SEE は
  $N^{-1/2}$ に正確に比例する）。もう 1 つの照合では通常の `kequate` 呼び出しを使い、この係数の影響を
  含む許容誤差にしている（$N \approx 600$、バンド幅 2 の例で等化後得点が最大 1.2e-3 動いた）。
- **`kequate` のカウンターバランスデザイン**は重みが `wcb` の 1 つで、$r = w r_1 + (1 - w) r_2$、
  $s = w s_1 + (1 - w) s_2$ とする。ところが SEE では Y の周辺の重みが逆になっている（第 1 標本に
  $1 - w$）。そのため SEE が等化関数と対応するのは $w = 1/2$ のときだけである。参照データで `wcb = 0.3` と
  すると、有限差分による SEE と最大 29% 違う（flexpyequate の SEE は 1e-6 で一致する）。flexpyequate は
  重みを 2 つ $(w_X, w_Y)$ 持ち、`kequate` とは $(1/2, 1/2)$ で照合している。
- **`kequate` は $G_h(y) = F_h(x)$ を `uniroot(tol = 1e-6)` で解く**。そのため等化後得点の一致は 1e-6 程度
  までになる。
- **`kequate` のペナルティ第 2 項**は、密度が極大になる得点（左で $f' > 0$、右で $f' < 0$）も数える。
  同書の 4 章および `SNSequate` とは異なる。flexpyequate は同書に従う。$K = 0$（`kequate` の既定）では
  この項は入らない。flexpyequate の既定は同書と同じ $K = 1$。
- **`kequate` と `SNSequate` は得点が 0, 1, 2, … であることを前提にする**。それ以外の得点尺度は同変性の
  単体テストだけで確認している。
- **`SNSequate::ker.eq`** は等化後得点を $(-1, 101)$ の範囲で探し、−1 を下回る得点があると失敗する
  （試した 2 ケースのうち 1 つ）。バンド幅は 0.65 から始めた `optim()` で求めている。
- **`equate` の Tucker・Levine 観測得点等化の標準誤差**は、母集団形（$N$ で割る）の分散・共分散から
  計算するが、$\gamma$ と合成母集団の平均・標準偏差には $N - 1$ を使う等化関数のものを使う。この混在で
  標準誤差は相対的に $1/N$ 程度変わる（参照データで最大 7.6e-4）。flexpyequate の `ddof` をどちらに
  しても同じ。全度数を $10^6$ 倍して（結果を $10^3$ 倍して）比べると 2 つの形は一致し、差は 1e-9 に
  なる。連鎖線形等化は影響を受けない（1 つの母集団の中での比だから）。
- **`equate` には解析的標準誤差がない**手法がある: 平均等化、SG デザイン、Levine 真値等化、
  Braun–Holland 法、アンカーテストの等パーセンタイル手法（最初の 2 つの関数は `NULL` を返す）。
  flexpyequate のものは有限差分による独立実装と照合し、最後のものはブートストラップのみとする。
- **`equate` の等パーセンタイル等化の標準誤差**には得点の刻み幅が入っていないので、Y の刻み幅が
  $\delta_Y \ne 1$ のときは刻み幅の単位になる。flexpyequate は $\delta_Y$ を掛ける。パーセンタイル
  順位は小数 10 桁に丸められる（一致は 2e-7）。
- **`equate::bootstrap` と得点範囲の両端**: パーセンタイル順位が 0 か 1 のところで `equate` と
  flexpyequate は等パーセンタイル等化の値の定義が異なり（上記）、最低点・最高点付近のブートストラップ
  標準誤差に差が出る（参照データで比が 0.48 まで下がる）。比較にはパーセンタイル順位が 2〜98 の得点を
  使う。頻度推定では `equate` の実効的な合成母集団の重み（上記）を渡す。
- **`kequate` のロジスティックカーネルのペナルティ**は、密度の微分に余分な係数 $1/(a h)$ を掛けている。
  正の数なので、符号もペナルティも変わらない。
- **`kequate` はバンド幅の探索範囲**を $(0, 4)$（一様カーネルでは $(0, 2.618)$）に限り、局所探索の
  `optimize()` を使う。flexpyequate はまず刻み幅の $(0.05, 10)$ 倍の格子を調べる（二重平滑化は
  パイロットバンド幅 4 まで）。参照ケースではすべて同じバンド幅が選ばれた。
- **`kequate` の `altopt`**（経験則）は、バージョン 1.6.4 では `CV = TRUE` と併用したときだけバンド幅
  に反映され、$h \propto \hat\sigma$ を考慮した別の微分 $\partial F/\partial r$ に切り替わる。
  $h = c\sigma$ として $F$ を微分すると $\tfrac12 a\,z_j^2 \sum_k x_k r_k \phi(R_k)/(a h)$ という項が
  出るが、`kequate` のものには係数 $a$ がない。また EG のコードは Y の版に X の平均を渡している。その
  ため、この SEE は参照に使わず、バンド幅だけを比べる。
- **`kequate` の `CV`** は得点についての 1 個抜き基準で、標本を分割する Liang & von Davier (2014) の
  尤度交差検証ではない。`kequate` の `DS` は差の 2 乗の項だけを（平均として）返す。最小点は和の場合と
  同じ。
- 独立実装の SEE では、得点確率が 5e-6 程度のところで、刻み 1e-6 の 2 点差分は精度が足りない（誤差
  1.4e-3）。生成スクリプトは刻み 1e-7 の 5 点差分を使う。
- **`equate` の名目重み**は、$\gamma$ を項目数の比ではなく最高点の比
  `max(scales(x)) / max(scales(v))` とする。0 から始まる正答数得点では両者は一致する。flexpyequate は
  項目数（`NominalWeights`）を使い、既定では得点尺度の刻みの数とする。ほかの平均等化と同じく
  `type = "mean"` の傾きは（Y の得点範囲）/（X の得点範囲）なので、参照値は `sx = 1, sy = 1` を
  指定して生成している。
- **`equate` のアンカーテストつきの円弧等化**は、中間点を `equate` 自身の合成母集団の平均からとる。
  `method = "braun/holland"` では上に書いた実質的な重みが入る。`method = "frequency estimation"` は
  バージョン 2.0.9 ではエラーで止まり、ここでは `midpoint` に含めていない。`chainmidp = "mean"` が
  `midpoint="chained_mean"`、`chainmidp = "linear"` が `"chained_linear"` にあたる。
- **端点の外で `equate` は端点を結ぶ直線 $\ell$ を延長する。** flexpyequate は下端を取りうる最低点と
  （Livingston & Kim, 2009, p. 332）、上端を取りうる最高点と結ぶ（§4.10）。尺度の端が $\ell$ の上に
  あれば両者は一致する（下端を (6, 7)、上端を尺度の上端にした参照ケースがそうである）。30 項目と
  35 項目の版で端点を (6, 7) と (28, 33) にしたケースでは、得点 0〜5 と 29〜30 で違い、差は最大
  0.36（$x = 30$ で `equate` は 35.36 と最高点を超え、flexpyequate は 35）。そこでは `equate` との
  比較を端点の間の得点に限り、残りは独立 R 実装と比べる。
- **`equate` の円弧は検査されていない。** 中間点が端点を結ぶ直線から離れすぎているとき（§4.10）、
  `equate` は端点を通らないほうの半円を返す。3 点が $(0, 0)$、$(2, 9)$、$(10, 10)$ のとき、$x = 0$ で
  4.71（単純化版）、6.43（対称版）になる。flexpyequate は `SpecificationError` を投げる。中間点が
  ちょうど直線の上にあるとき、`equate` の単純化版は直線でなく $x$ を返し（2 つの尺度が違うと一致
  しない。尺度が 0〜30 と 0〜35 のとき、中央で 14 でなく 12）、対称版は「system is exactly singular」で
  止まる。flexpyequate は直線を返す。後者は小さいデータのブートストラップ標本で実際に起こるので、
  対称版のブートストラップの参照には `ACTmath` を使っている。
- **`equate` には標準誤差がない**: 円弧等化、名目重み法、合成（composite）のいずれも `concordance` に
  `se` の列がない。そのため flexpyequate の解析的な標準誤差は理論値で検証し
  （ケース T1〜T3）、ブートストラップは `equate::bootstrap` と比べる。
- **`equate` の BIC はセル数を使う。** `equate` の表は Poisson `glm` の `BIC()`、つまり $K$ をセル数
  （`ACTmath` なら 41）として $-2\ell + p \log K$ を載せる。flexpyequate は受験者数を使い、
  $-2\ell + p \log N$ とする（§4.11）。2 つは違うモデルを選ぶことがある: `ACTmath` のフォーム X、
  次数 1〜8 では、`equate` は次数 6、flexpyequate は次数 4 を選ぶ。
- **`equate` の尤度比の規則は既定の水準が違う。** モデルが $M$ 個のとき $1 - 0.95^{1/(M - 1)}$（8 個なら
  0.0073）。flexpyequate の `significance_level` は検定 1 つずつの水準で、既定は 0.05。`equate` の水準を
  渡せば `equate` を再現する。
- **`equate` の CAIC は母数を 1 つ多く数え、形も違う。** その列は $N$ を受験者数として
  $G^2 + (1 + \log N)(p + 1)$ である（`deviance + (1 + log(N)) * (rank + 1)`）。Liu & Kolen (2019) と
  flexpyequate では $p$。この列は、flexpyequate の `likelihood_ratio` に $p\,(1 + \log N)$ を足した値と、
  どのモデルでもちょうど $1 + \log N$ だけ違うので、値が最小のモデルは同じである。`equate` はこの列では
  選べない（`choosemethod = "caic"` は `loglinear()` が拒否する）。
- **`equate` の表の CR・GM の列**は提供しない。それらによる選択も提供しない。
- **`glm` は、マシンイプシロン（2.2e-16）より小さい当てはめた度数をマシンイプシロンに置き換える**
  （"fitted rates numerically 0 occurred"）。`KBneat` の 2 変量モデル 5 つのうち 4 つで、481 セルのうち
  12〜15 がこれに当たる。flexpyequate は当てはめた値そのもの（1e-21 まで）を返す。このため、当てはめた度数の
  照合には絶対許容誤差 1e-15 を置いている。
- **観測度数の合計が 0 の集合への指示変数の項**では、`glm` は警告（"fitted rates numerically 0
  occurred"）を出して 0 に近い度数を返す。最尤推定値は存在しない。flexpyequate は `SpecificationError` を
  出す。
- **`kequate::cdist`** は条件つき分散を $E[X^2] - \mu^2$ で計算し、flexpyequate は $E[(X - \mu)^2]$ で
  計算する。違いは丸め誤差だけである。
- **`equate::composite`** は `equate` オブジェクトを平均する。恒等関数の成分は 2 つの尺度の端点を
  通る直線である。参照値には得点尺度が同じ版を使っており、そこではその直線は $x$ になる。
- **`equate::bootstrap`** は、`crit` を指定したときだけ偏りと RMSE を返す。flexpyequate は、規準を
  指定しないときは標本全体から推定した関数を規準にする（§4.12）。Albano (2016, 付録 D) は標準誤差を
  $R$ で割り、$\mathrm{RMSE}^2 = \mathrm{bias}^2 + \mathrm{SE}^2$ と書いている。パッケージは標準誤差を
  $R - 1$ で割るので、$\mathrm{RMSE}^2 = \mathrm{bias}^2 + \frac{R - 1}{R}\mathrm{SE}^2$ であり、
  flexpyequate も同じである。
- **`equate::composite`** は重みの合計が 1 であることを求めない。`average_equatings()` は求める。
  対称な重み（`symmetric = TRUE`）は提供しない（§4.12）。
- **`equate` の平均等化**は得点の範囲の比を掛ける（E1）。長さの違う版を通る連鎖の参照値では
  `sx = 1, sy = 1` を使う。
- **等パーセンタイル等化の標準誤差**（Lord, 1982。R `equate` も同じ）は、X 版の項が $p(1 - p)$ である。
  SEED が使う、得点の確率についてのデルタ法（Moses & Zhang, 2011）では
  $F(x_{j^*-1}) + r_{j^*}/4 - p^2$ になる（§4.12）。シミュレーションでは、後者が等化後得点の標準偏差と
  合う。
- **`kequate("NEC", ...)`** には合成母集団の重みの引数がない。その得点確率は $w = 1/2$ のものである
  （デザイン関数を $w$ について解いて確かめた）。flexpyequate の既定は事後層化と同じ
  $w = N_P / (N_P + N_Q)$ で、`synthetic_weight=0.5` を指定すると `kequate` を再現する。
- **`SNSequate::BB.smooth(nparm = 4)`** は分散を除数 $N - 1$ で計算する（歪度と尖度はそのまま）。
  flexpyequate は除数 $N$ を使う。`ACTmath` では母数が相対で 2e-4 ずれる。`nparm = 4` のとき引数 `rel` を
  使わない（`rel = 0` と `rel = 0.8` で結果が同じ）。Q27 のシミュレーションデータは 4 モーメントの解が有効
  だが、`SNSequate` は別の解（$l = 0.24$）を返し、その当てはめた分布の尖度は 2.574 である（観測分布は
  2.546）。flexpyequate と `betafunctions` は 4 つのモーメントを再現する。このケースは `SNSequate` と
  照合しない。
- **`betafunctions::HB.beta.tp.fit`** は、`failsafe = TRUE` でなければ 4 モーメントの解を検査せずに返す
  （`ACTmath` のフォーム X では上限が 1.014）。`failsafe = TRUE` では 2 母数モデルを当てはめる。
  flexpyequate は 3 つのモーメントを合わせる（Hanson, 1991）。**`Lords.k`** は除数 $N - 1$ の分散を使う。
  **`dBetaBinom` と `dBetacBinom`** は数値積分で、形状母数が 1 未満のとき最大 1e-6 ずれる。

## 8. 今後のマイルストーン（E9〜E13）

E9（§4.11）と E10（§4.12）は実装済み。E11 は共変量つきのデザイン（§4.13）を実装した。E11 の 2 つのカーネルは未実装（出典を入手できなかった。§4.13）。E12 はベータ二項モデル（§4.14）を実装した。3 次スプラインによる事後平滑化は未実装（出典を入手できなかった。§4.14）。E13 は実装済み（§4.15、§4.16。共変量つきのモデルは下の決定のとおり先送り）。どのマイルストーンも、コードの前に §4 に節（式、出典、決定）を書く（§1）。「照合先」の列は、
インストールした実物（R 4.6.2、`equate` 2.0.9、`kequate` 1.6.4、`SNSequate` 1.3-5。E12 では `betafunctions` も）で調べた結果である。
E9〜E13 の調査は途中で打ち切っており、「未確認」はそのままの意味である。

**決定**（オーナー、2026-12-30）: マイルストーンは番号順、E9 → E10 → E11 → E12 → E13 で進める。

| | 内容 | 照合先 |
|---|---|---|
| E9 | 事前平滑化: 対数線形モデルの次数の選択（段階的な比較、AIC、BIC）、特定の得点への指示変数、Freeman–Tukey 残差、2 変量モデルの適合診断（条件つき積率） | `equate::presmoothing`（`stepup`、`compare`、`choose`、`scorefun`）、`kequate::FTres`、`kequate::cdist`: 実行して確認。`SNSequate::gof`: 未確認。`equate` の BIC は受験者数でなくセル数を使う |
| E10 | 評価: 従来手法の SEED、ブートストラップの偏りと RMSE、母集団不変性（RMSD、REMSD）、等化関数の連鎖と加重平均 | `equate::bootstrap(crit=)`、`equate::composite`、`kequate::genseed`、`SNSequate::SEED`: 実行して確認。カーネル等化以外の SEED と不変性の指標は R に照合先がない（理論値または人工データ、§1） |
| E11 | カーネル等化: 共変量つき非等価群、Epanechnikov カーネルと適応カーネル | `kequate("NEC", ...)`（入力は集計した度数）、`SNSequate::ker.eq` の `kert="epan"` と `"adap"`: 実行して確認 |
| E12 | 3 次スプラインによる事後平滑化。4 母数ベータ二項（強真値）モデルによる事前平滑化 | 3 次スプライン: R に照合先なし。ベータ二項: `SNSequate::BB.smooth`、CRAN の `betafunctions`（両者はずれる。原因は §7「既知の違い」） |
| E13 | ベイズ・ノンパラメトリック等化 | CRAN の `SNSequate::BNP.eq` は中身のないスタブ。実装は GitHub 版だけにある（ビルドしていない）。Karabatsos & Walker (2009) と Varas et al. (2020) は CRAN に実装が見つからない |

**決定**（オーナー、2026-12-30）: `kernel_equate()` のデザイン名を `equate()` とそろえるかは、E11 で、§4 の
その節を書くときに決める（§5.1）。

**決定**（オーナー、2026-12-30）: E13 では Varas, González & Quintana (2020) のモデルと Karabatsos & Walker
(2009) のモデルを先に扱う。共変量つきの González, Barrientos & Quintana (2015) のモデルは後回しにし、
受験者単位の入力の渡し方の決定もそれまで先送りする（このライブラリの入力はいまのところ得点分布）。
3 つの論文は参考文献に挙げた。

## 参考文献

- Andersson, B., & von Davier, A. A. (2014). Improving the bandwidth selection in kernel
  equating. *Journal of Educational Measurement, 51*, 223–238.
- Angoff, W. H. (1971). Scales, norms, and equivalent scores. In R. L. Thorndike (Ed.),
  *Educational measurement* (2nd ed., pp. 508–600). American Council on Education.
- Braun, H. I., & Holland, P. W. (1982). Observed-score test equating: A mathematical analysis
  of some ETS equating procedures. In P. W. Holland & D. B. Rubin (Eds.), *Test equating*
  (pp. 9–49). Academic Press.
- Häggström, J., & Wiberg, M. (2014). Optimal bandwidth selection in observed-score kernel
  equating. *Journal of Educational Measurement, 51*, 201–211.
- Jarjoura, D., & Kolen, M. J. (1985). Standard errors of equipercentile equating for the
  common item nonequivalent populations design. *Journal of Educational Statistics, 10*,
  143–160.
- Kolen, M. J. (1985). Standard errors of Tucker equating. *Applied Psychological Measurement,
  9*, 209–223.
- Lee, Y.-H., & von Davier, A. A. (2011). Equating through alternative kernels. In A. A. von
  Davier (Ed.), *Statistical models for test equating, scaling, and linking* (pp. 159–173).
  Springer.（ETS RR-08-12 として参照）
- Liang, T., & von Davier, A. A. (2014). Cross-validation: An alternative bandwidth selection
  method in kernel equating. *Applied Psychological Measurement, 38*, 281–295.
- Liou, M., & Cheng, P. E. (1995). Asymptotic standard error of equipercentile equating.
  *Journal of Educational and Behavioral Statistics, 20*, 259–286.
- Lord, F. M. (1950). *Notes on comparable scales for test scores* (ETS RB-50-48).
- Kolen, M. J. (1984). Effectiveness of analytic smoothing in equipercentile equating.
  *Journal of Educational Statistics, 9*(1), 25–44. https://doi.org/10.3102/10769986009001025
  （未入手）
- Lord, F. M. (1965). A strong true-score theory, with applications. *Psychometrika, 30*(3),
  239–270. https://doi.org/10.1007/BF02289490 （読んでいない。Hanson, 1991 を通して引く）
- Lord, F. M. (1982). The standard error of equipercentile equating. *Journal of Educational
  Statistics, 7*, 165–174.
- Wallin, G., Häggström, J., & Wiberg, M. (2021). How important is the choice of bandwidth in
  kernel equating? *Applied Psychological Measurement, 45*, 518–535.
- Zu, J., & Yuan, K.-H. (2012). Standard error of linear observed-score equating for the NEAT
  design with nonnormally distributed data. *Journal of Educational Measurement, 49*, 190–213.
- Brennan, R. L., Wang, T., Kim, S., & Seol, J. (2009). *Equating recipes* (CASMA Monograph
  No. 1). University of Iowa. （未入手）
- Golub, G. H., & Welsch, J. H. (1969). Calculation of Gauss quadrature rules. *Mathematics of
  Computation, 23*(106), 221–230.
- Hanson, B. A. (1991). *Method of moments estimates for the four-parameter beta compound
  binomial model and the calculation of classification consistency indexes* (ACT Research
  Report 91-5). American College Testing. https://files.eric.ed.gov/fulltext/ED344945.pdf
  （式 1〜24 を ERIC のスキャンで読んだ、2026-12-31）
- Hanson, B. A., Zeng, L., & Colton, D. (1994). *A comparison of presmoothing and postsmoothing
  methods in equipercentile equating* (ACT Research Report 94-4). American College Testing.
- Holland, P. W., & Thayer, D. T. (1987). *Notes on the use of log-linear models for fitting
  discrete probability distributions* (ETS RR-87-31).
- Holland, P. W., & Thayer, D. T. (2000). Univariate and bivariate loglinear models for discrete
  test score distributions. *Journal of Educational and Behavioral Statistics, 25*, 133–183.
- Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.). Springer.
- von Davier, A. A., Holland, P. W., & Thayer, D. T. (2004). *The kernel method of test equating*.
  Springer.
- Albano, A. D. (2016). equate: An R package for observed-score linking and equating. *Journal of
  Statistical Software, 74*(8).
- Andersson, B., Bränberg, K., & Wiberg, M. (2013). Performing the kernel method of test equating
  with the package kequate. *Journal of Statistical Software, 55*(6).
- González, J. (2014). SNSequate: Standard and nonstandard statistical models and methods for test
  equating. *Journal of Statistical Software, 59*(7).
- Babcock, B., Albano, A., & Raymond, M. (2012). Nominal weights mean equating: A method for
  very small samples. *Educational and Psychological Measurement, 72*, 608–628. （照合済み、2026-12-30）
- Dorans, N. J., & Holland, P. W. (2000). Population invariance and the equatability of tests:
  Basic theory and the linear case. *Journal of Educational Measurement, 37*(4), 281–306.
  doi:10.1111/j.1745-3984.2000.tb01088.x （ETS RR-00-19、doi:10.1002/j.2333-8504.2000.tb01842.x として
  読んだ。式番号はレポートのもの。書誌は Crossref で確認、2026-12-30）
- Moses, T., & Zhang, W. (2011). Standard errors of equating differences: Prior developments,
  extensions, and simulations. *Journal of Educational and Behavioral Statistics, 36*(6),
  779–803. doi:10.3102/1076998610396892 （ETS RR-10-25 "Research on standard errors of equating
  differences"、doi:10.1002/j.2333-8504.2010.tb02232.x として読んだ。雑誌論文は未確認。Crossref で
  確認、2026-12-30）
- von Davier, A. A., Holland, P. W., & Thayer, D. T. (2004b). The chain and post-stratification
  methods for observed-score equating: Their relationship to population invariance. *Journal
  of Educational Measurement, 41*(1), 15–32. doi:10.1111/j.1745-3984.2004.tb01156.x （未確認。
  Crossref で確認、2026-12-30）
- Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.
  doi:10.1007/978-1-4899-4541-9 （未確認。Crossref で確認、2026-12-30）
- Holland, P. W., & Strawderman, W. E. (2011). How to average equating functions, if you must.
  In A. A. von Davier (Ed.), *Statistical models for test equating, scaling, and linking*
  (pp. 89–107). Springer. （未入手。Albano, 2016 を通じて引用）
- Kim, S., von Davier, A. A., & Haberman, S. (2008). Small-sample equating using a synthetic
  linking function. *Journal of Educational Measurement, 45*, 325–342. （未入手。Albano, 2016 を通じて引用）
- Kim, S., & Livingston, S. A. (2010). Comparisons among small sample equating methods in a
  common-item design. *Journal of Educational Measurement, 47*, 286–298. （照合済み、2026-12-30）
- Livingston, S. A., & Kim, S. (2008). Small-sample equating by the circle-arc method. *ETS
  Research Report Series, 2008*(2). https://doi.org/10.1002/j.2333-8504.2008.tb02125.x
  （書誌は Crossref による。本文は未照合で、Kim & Livingston, 2010 を通じて引用）
- Livingston, S. A., & Kim, S. (2009). The circle-arc method for equating in small samples.
  *Journal of Educational Measurement, 46*, 330–343. （照合済み、2026-12-30）
- Liu, C., & Kolen, M. J. (2020). A new statistic for selecting the smoothing parameter for
  polynomial loglinear equating under the random groups design. *Journal of Educational
  Measurement, 57*(3), 458–479. https://doi.org/10.1111/jedm.12257 （オンライン公開は 2019 年で、Liu & Kolen, 2019 として引く。巻・号・ページは Crossref による。式 2〜4 はオーナーの手元の論文で確認、2026-12-30）
- Bozdogan, H. (1987). Model selection and Akaike's Information Criterion (AIC): The general
  theory and its analytical extensions. *Psychometrika, 52*(3), 345–370.
  https://doi.org/10.1007/BF02294361 （書誌は Crossref による。本文は未照合で、Liu & Kolen, 2019 と Holland & Thayer, 2000 を通じて引用）
- Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on
  Automatic Control, 19*(6), 716–723. （未照合。AIC の定義）
- Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics, 6*(2),
  461–464. （未照合。BIC の定義）
- Karabatsos, G., & Walker, S. G. (2009). A Bayesian nonparametric approach to test equating.
  *Psychometrika, 74*(2), 211–232. https://doi.org/10.1007/s11336-008-9096-6
- González, J., Barrientos, A. F., & Quintana, F. A. (2015). Bayesian nonparametric estimation
  of test equating functions with covariates. *Computational Statistics & Data Analysis, 89*,
  222–244. https://doi.org/10.1016/j.csda.2015.03.012
- Varas, I. M., González, J., & Quintana, F. A. (2020). A Bayesian nonparametric latent approach
  for score distributions in test equating. *Journal of Educational and Behavioral Statistics,
  45*(6), 639–666. https://doi.org/10.3102/1076998620907381
  （E13 の 3 論文、§8。書誌はオーナーが Paperpile と Crossref で確認、2026-12-30。Karabatsos & Walker (2009) と、
  Varas et al. (2020) およびそのオンライン付録は、オーナーの側で読み、§4.15 と §4.16 の式を受け取った。
  González et al. (2015) は未照合）
- Ishwaran, H., & James, L. F. (2001). Gibbs sampling methods for stick-breaking priors.
  *Journal of the American Statistical Association, 96*(453), 161–173.（未照合。Varas et al., 2020 が
  サンプラーの出典として引く）
- Geweke, J. (2004). Getting it right: Joint distribution tests of posterior simulators.
  *Journal of the American Statistical Association, 99*(467), 799–804.（未照合。T12 のテストの考え方。
  書誌は記憶による）
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013).
  *Bayesian data analysis* (3rd ed.). CRC Press.（未照合。§4.16 の $\hat R$ と有効標本サイズは、一般に
  知られた形で書き、理論値で確かめた。T12）
- Wiberg, M., & Bränberg, K. (2015). Kernel equating under the non-equivalent groups with
  covariates design. *Applied Psychological Measurement, 39*(5), 349–361.
  doi:10.1177/0146621614567939 （PubMed Central の全文 PMC5978600 で読んだ。式番号はその版の別行立ての
  式を数えたもの。書誌は Crossref で確認、2026-12-31）
- Cid, J. A., & von Davier, A. A. (2015). Examining potential boundary bias effects in kernel
  smoothing on equating: An introduction for the adaptive and Epanechnikov kernels. *Applied
  Psychological Measurement, 39*(3), 208–222. doi:10.1177/0146621614555901 （本文は PubMed Central、
  PMC5978534 で読んだ。式のあるオンライン付録は未入手。書誌は Crossref で確認、2026-12-31）
- González, J., & von Davier, A. A. (2017). An illustration of the Epanechnikov and adaptive
  continuization methods in kernel equating. In L. A. van der Ark, M. Wiberg, S. A. Culpepper,
  J. A. Douglas, & W.-C. Wang (Eds.), *Quantitative psychology* (pp. 253–262). Springer.
  doi:10.1007/978-3-319-56294-0_23 （未入手。書誌は Crossref で確認。Crossref に編者の記載はなく、
  編者は Wallin et al., 2021 の文献一覧による。2026-12-31）
- Bränberg, K., & Wiberg, M. (2011). Observed score linear equating with covariates. *Journal
  of Educational Measurement, 48*(4), 419–440. doi:10.1111/j.1745-3984.2011.00153.x （未入手、
  不使用。書誌は Crossref で確認、2026-12-31）
- Reinsch, C. H. (1967). Smoothing by spline functions. *Numerische Mathematik, 10*, 177–183.
  （未入手）
- Wang, T., & Kolen, M. J. (1994). *A quadratic curve equating method to equate the first three
  moments in equipercentile equating* (ACT Research Report 94-2). American College Testing.
