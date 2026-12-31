# 精度と検証

[English](accuracy.md) | 日本語

flexpyequate の結果をどう確かめているか、R のパッケージとどこまで一致するか、どこで意図して R と違えているかを
まとめる。

## 結果の確かめ方

flexpyequate は公刊された式から実装しており、R のコードを移したものではない。R は独立な参照先として使う。
機能ごとに、次のどちらかで確かめる。

- **R との照合。** R のパッケージにその機能があるときは、R で参照値を計算してソースコードとともに保存し、
  変更のたびにテストで照合する。使うパッケージは `equate` 2.0.9、`kequate` 1.6.4、`SNSequate` 1.3.5、
  `betafunctions` 2.0.0（R 4.5.2 と 4.6.2 で実行）と、対数線形モデルでは R 本体の `glm` である。
  パッケージが値を丸める、反復を早く止める、公刊された式と違う計算をする、といった場合
  （[下記](#r-パッケージとの既知の違い)）には、パッケージとは別に式を R で書き起こし（丸めなし、
  厳しい許容誤差）、flexpyequate を両方と照合する。
- **理論値と人工データ。** R に比べる相手がないときは、閉じた式、特殊ケースと極限、論文に載っている数値例、
  すべてのセル確率についての数値微分で書き起こしたデルタ法、既知の母集団から生成したデータを使う。
  該当する機能は [別の節](#r-に参照先がない機能) にまとめる。

データは、`equate` に含まれるデータセット（`ACTmath`: 等価群が受けた 40 項目の 2 つの版。`KBneat`:
12 項目の内部アンカーを含む 36 項目の 2 つの版）と、シードを固定した人工データである。人工データには、
長さの違う版、間隔が 1 でない得点、度数 0 の得点がある分布、外部アンカー、標本サイズの違う群、共変量を含む。

これらのテストが通った機能だけを [機能一覧](features.ja.md) に載せている。

## 許容誤差

テストが許す最大の差（断りがなければ絶対誤差）。次の節の実測値は、たいていこれよりずっと小さい。

| 量 | 参照先 | 許容誤差 |
|---|---|---|
| モーメント、平均等化・線形等化の等化後得点、傾き、切片 | `equate` | 1e-10 |
| パーセンタイル順位 | `equate` | 1e-12 |
| 等パーセンタイル等化の等化後得点 | 独立な R 実装 | 1e-10 |
| 等パーセンタイル等化の等化後得点 | `equate` | 1e-7 |
| アンカーテストを使う線形の手法: 傾き、切片、合成母集団の平均と標準偏差 | `equate`、独立な R 実装 | 1e-10 |
| 頻度推定法と連鎖等パーセンタイル法の等化後得点 | 独立な R 実装 | 1e-10 |
| 頻度推定法と連鎖等パーセンタイル法の等化後得点 | `equate` | 5e-7 |
| 事前平滑化した度数（相対） | 収束基準を厳しくした `glm` | 1e-8 |
| カイ二乗、対数尤度、AIC（相対） | `glm` | 1e-7 |
| 事前平滑化した分布の等パーセンタイル等化 | `equate` | 1e-5 |
| カーネル等化: 連続化した分布関数と密度 | `kequate`、独立な R 実装 | 1e-12 |
| カーネル等化の等化後得点（すべてのデザインとカーネル） | 独立な R 実装 | 1e-9 |
| カーネル等化の等化後得点（すべてのデザインとカーネル） | `kequate` | 1e-6 |
| カーネル等化の標準誤差（相対） | `kequate`、独立な R 実装 | 1e-6 |
| モーメントの相対誤差（PRE） | `kequate` | 1e-5 |
| ペナルティによるバンド幅 | `kequate`、独立な R 実装 | 1e-6 |
| 線形等化と連鎖線形等化の解析的な標準誤差（相対） | `equate` | 1e-10 |
| モーメントに依存するすべての手法の解析的な標準誤差（相対） | 独立な R 実装 | 1e-8 |
| 等パーセンタイル等化の Lord の標準誤差 | `equate` | 1e-6 |
| ブートストラップ標準誤差、2000 回（相対）: 各得点、得点全体の平均 | `equate` | 0.12、0.06（統計的） |
| 名目重みと円弧等化の等化後得点 | `equate`、独立な R 実装 | 1e-10、1e-9 |
| ベータ二項モデルの母数（相対） | `betafunctions` | 1e-10 |

この表の `kequate` との照合では、標本サイズを 1e8 倍して `kequate` を呼び、分散に掛かる係数（下記）を
消している。ふつうの呼び出しとも照合しており、そのときの許容誤差は係数の分を含めて、等化後得点で 5e-3、
標準誤差で 1e-3（相対）である。

## 実測した一致

それぞれの種類のすべてのケースで見つかった最大の差。

| 量 | 参照先 | 最大の差 |
|---|---|---|
| 線形等化の解析的な標準誤差、等価群（相対） | `equate` | 1.9e-14 |
| 連鎖線形等化の解析的な標準誤差（相対） | `equate` | 3.6e-15 |
| モーメントに依存するすべての手法のデルタ法の標準誤差（相対） | 独立な R 実装 | 4.3e-10 |
| 等パーセンタイル等化の Lord の標準誤差 | `equate` | 1.4e-7 |
| ブートストラップ標準誤差、線形の手法（相対、最悪の得点） | `equate` | 0.054 |
| ブートストラップ標準誤差、等パーセンタイルの手法、パーセンタイル順位 2–98（相対、最悪の得点） | `equate` | 0.074 |
| カーネル等化の等化後得点、標準誤差（相対）。`kequate` 自身の許容誤差を含む | `kequate` | 2e-7、1e-8 |
| ロジスティックカーネルと一様カーネル: 等化後得点、標準誤差（相対） | 独立な R 実装 | 4.4e-11、1.3e-9 |
| ロジスティックカーネルと一様カーネル: 等化後得点、標準誤差（相対） | `kequate` | 5.5e-7、1.5e-7 |
| ペナルティによるバンド幅、ロジスティックカーネルと一様カーネル | `kequate`、`SNSequate` | 1.3e-8、6.6e-9 |
| 二重平滑化、交差検証のバンド幅 | `kequate` | 1.8e-8、2.6e-7 |
| 経験則のバンド幅（相対） | `kequate` | 2.5e-13 |
| 共変量を使うカーネル等化: 等化後得点、標準誤差（相対） | 独立な R 実装 | 9.1e-14、7.3e-10 |
| 共変量を使うカーネル等化: 等化後得点、標準誤差（相対） | `kequate` | 2.3e-7、3.7e-8 |
| 名目重み: 切片、合成母集団の平均、等化後得点 | `equate` | 5.3e-14 |
| 円弧等化の等化後得点 | `equate` | 1.8e-12 |
| 恒等関数との平均: 線形の手法、等パーセンタイルの手法 | `equate` | 5.7e-14、7.2e-8 |
| 事前平滑化した度数（相対）: 1 つの得点、指示項つき、2 つの得点 | `glm` | 1.9e-10、1.4e-10、3.5e-10 |
| カイ二乗と AIC（相対） | `glm` | 1.1e-11 |
| AIC、BIC、CAIC、尤度比の規則で選ばれるモデル | `equate`、R での手計算 | すべてのケースで同じ |
| Freeman–Tukey 残差 | `kequate` | 1.4e-10 |
| 同時分布の条件つきモーメント（相対）: 観測値、当てはめた値 | `kequate` | 1.3e-13、1.4e-11 |
| 等化関数の重みつき平均 | `equate` | 2.9e-8 |
| 連鎖: 線形の連結だけ、等パーセンタイルの連結を含む | `equate` | 5.0e-14、1.1e-8 |
| RMSD と REMSD: 平均等化と線形等化、等パーセンタイル等化 | R で書き起こした式 | 1.7e-15、4.2e-9 |
| 4 つのモーメントから求めたベータ二項モデルの母数（相対） | `betafunctions` | 1.4e-13 |
| ベータ二項モデルの母数（相対）、当てはめた確率 | `SNSequate` | 3.7e-7、1.3e-8 |

**ブートストラップの R との一致は統計的なもので、数値の一致ではない。** R と NumPy の乱数生成器は違うので、
2 つのブートストラップ標準誤差は同じ量の 2 つのモンテカルロ推定値である。2000 回ずつなら、その比の標準偏差は
得点ごとに約 2.2% になる。ブートストラップは、解析的な標準誤差との比較と、再標本化を書き起こして同じシードから
結果を丸め誤差の範囲で再現するテストでも確かめている。

## R に参照先がない機能

| 機能 | 確かめ方 |
|---|---|
| 名目重み平均等化の解析的な標準誤差 | 閉じた式、すべてのセル確率についての数値微分によるデルタ法、既知の母集団からのシミュレーション、ブートストラップ |
| 円弧等化の解析的な標準誤差 | 円弧の微分と有限差分の比較、等価群の閉じた式、数値微分によるデルタ法、シミュレーション（3000 標本で、簡易の弧は 1.2% 以内、対称の弧は 2.1% 以内）、ブートストラップ |
| `identity_weight` を使うときの標準誤差 | 厳密な関係: 使わないときの標準誤差の（1 − 重み）倍 |
| 端点を指定した円弧等化 | Livingston & Kim (2009) の数値例 |
| 2 つの手法の差の解析的な標準誤差 | 同じ手法どうしでは 0、恒等関数との差では標準誤差に等しい、線形等化と平均等化の差の閉じた式、数値微分によるデルタ法（3 つのデザインの 37 組で 2e-5 以内）、シミュレーション（4000 標本で 6% 以内）、ブートストラップ |
| 母集団不変性 | 平行な線形関数についての Dorans & Holland (2000) の閉じた式、手計算の例 |
| 4 母数ベータ二項モデル | 当てはめた確率とモデルの数値積分の比較（3.7e-16）、モデルの分布からの母数の復元 |
| 独立なディリクレ過程による等化 | 積分と適応求積（1e-7 未満）・シミュレーションの比較、事後分布関数と 40,000 回の抽出の比較（0.012 以内）、精度が大きいと `equate()` の平均等化・線形等化・等パーセンタイル等化になること（精度 1e10 で 1.3e-7 と 9.9e-8） |
| 潜在変数の混合モデル | サンプラーの各条件つき分布と数値的に正規化した密度の比較、サンプラー全体の同時分布テスト（Geweke, 2004）、人工データからのカテゴリ確率と潜在尺度の等化関数の復元（正規分布と 2 峰の潜在分布、版ごとに受検者 1500 人）、2 つの版に同じデータを与えると恒等関数になること |

## R パッケージとの既知の違い

パッケージが公刊された式と違うところでは、flexpyequate は式に従う。R の結果を再現する引数があるときは
それを示す。

### `equate`

- **分散。** `equate` は分散を N − 1 で割る。flexpyequate の既定は Kolen & Brennan (2014) の母集団形である。
  `ddof=1` を指定すると `equate` の線形等化と一致する。
- **平均等化。** `equate` の `type = "mean"` は得点に 2 つの得点範囲の比を掛ける。flexpyequate の
  平均等化は常に傾き 1 である。得点範囲が同じ版どうしでは両者は一致する。
- **パーセンタイル順位 0 と 100。** X 版の得点のパーセンタイル順位がちょうど 0 または 100 のとき、
  flexpyequate は Kolen & Brennan の定義どおり Y 版の上側・下側パーセンタイルの平均を返す。`equate` は
  Y 版の得点範囲の端を返す。両者が異なるのは、Y 版の最低点（または最高点）付近を取った受検者がいない
  ときだけである（`ACTmath` の得点 0 では −0.5 でなく 0.0）。
- **丸め。** `equate` は等パーセンタイル等化の中でパーセンタイル順位を小数 10 桁に丸めるので、
  等化後得点の一致は 1e-8 程度までになる。
- **合成母集団の重み。** Braun–Holland 法と頻度推定法で、`equate` は 2 つの群を度数のまま混ぜる。
  そのため標本サイズが異なると、第 1 群の重みが w でなく wN₁ / (wN₁ + (1 − w)N₂) になる。
  flexpyequate は w そのものを使う。`equate` を再現するには、その実質的な重みを `synthetic_weight` に
  渡す。
- **Tucker 法と Levine 観測得点法の標準誤差。** `equate` は、除数 N の分散と、N − 1 を使うその等化関数の
  量を組み合わせる。相対的な差は 1/N 程度である（照合では最大 7.6e-4）。すべての度数を 1e6 倍すると
  両者は 8.1e-10 まで一致する。
- **等パーセンタイル等化の標準誤差。** `equate` の値には得点の間隔が入っていない。flexpyequate は
  Y 版の間隔を掛けるので、間隔が 1 でないときは両者が異なる。`equate(..., standard_error="analytic")` は
  `equate` と同じ Lord (1982) の式である。`standard_error_of_difference()` は得点の確率についての
  デルタ法（Moses & Zhang, 2011）を使い、値は少し小さくなる。
- **`equate` にない標準誤差。** 平均等化、単一群デザイン、Levine 真値法、Braun–Holland 法、円弧等化、
  名目重み。これらは独立な実装または理論値と照合する。
- **名目重み。** `equate` はとりうる最高点の比を使い、flexpyequate は項目数の比を使う
  （`NominalWeights`）。正答数得点では一致する。
- **円弧。** 端点の外では、`equate` は端点を通る直線をそのまま延ばす。flexpyequate は
  Livingston & Kim (2009) の記述どおり、端点を得点の範囲の端と結ぶ。端点が得点の範囲の端のとき（既定）は
  両者は一致する。中間点が端点を通る直線から離れすぎているとき、`equate` は端点を通らない曲線を返し、
  flexpyequate はエラーにする。中間点がちょうどその直線の上にあるとき、`equate` の簡易の弧は X 版の得点を
  そのまま返し、flexpyequate はその直線を返す。
- **BIC と CAIC。** flexpyequate の BIC と CAIC の標本サイズは受検者数である（Liu & Kolen, 2019 と同じ）。
  `equate` が載せる BIC はとりうる得点の数を使うので、2 つは違うモデルを選ぶことがある（`ACTmath` の
  X 版、次数 1〜8 では次数 6 と次数 4）。`equate` の CAIC は母数を 1 つ多く数えるが、選ばれるモデルは
  変わらない。
- **尤度比の規則。** `select_presmoothing()` の `significance_level` は検定 1 つずつの水準（既定 0.05）で
  ある。`equate` の既定は、検定全体で水準が 0.05 になるように下げた水準である（8 つのモデルでは
  0.0073）。その水準を渡すと `equate` を再現する。
- **ブートストラップの偏りと RMSE。** `equate::bootstrap` は規準を指定したときだけ返す。
  flexpyequate は、規準がなければ標本全体から推定した関数を使う。
- **平均。** `equate::composite` は合計が 1 でない重みも受けつける。`average_equatings()` は合計が
  1 であることを求め、対称な重みはない。

### `kequate`

- **連続化の分散。** `kequate` は分散に N / (N − 1) を掛ける。flexpyequate は von Davier, Holland &
  Thayer (2004) および `SNSequate` と同じく、得点分布そのものの分散を使う。等化後得点の差は標本が
  大きいほど小さくなる（照合では受検者約 600 人で最大 1.2e-3、数千人で 1e-5）。
- **求根の許容誤差。** `kequate` は等化後得点を許容誤差 1e-6 で解くので、一致はその程度までになる。
- **カウンターバランスデザイン。** `kequate` の重みは 1 つで、その標準誤差が等化関数と対応するのは
  重みが 1/2 のときだけである（照合では、重み 0.3 のとき有限差分の標準誤差と最大 29% 違う）。
  flexpyequate は重みを 2 つ持ち（`counterbalance_weights`）、標準誤差はどの重みでも成り立つ。
- **ペナルティ。** `kernel_equate()` は成書のペナルティの 2 つの項を両方使ってバンド幅を選ぶ
  （`penalty_weight=1`）。`kequate` の既定は第 1 項のみである（`penalty_weight=0` で再現できる）。
  `kequate` の第 2 項は密度が極大になる得点も数える。flexpyequate は成書と `SNSequate` に従う。
- **バンド幅の探索。** `kequate` は 4 未満のバンド幅を局所探索で探す。flexpyequate は先に格子の上で探す。
  選ばれたバンド幅は、照合したすべてのケースで一致した。
- **交差検証。** `bandwidth_method="cross_validation"` は `kequate` の、得点についての 1 個抜き基準で
  ある。Liang & von Davier (2014) の、標本を分割する交差検証ではない。
- **共変量。** `kequate("NEC", ...)` には合成母集団の重みの引数がなく、w = 1/2 を使う。flexpyequate の
  既定は事後層化と同じ N₁ / (N₁ + N₂) である。`synthetic_weight=0.5` を指定すると `kequate` を
  再現する。
- **得点の尺度。** `kequate` と `SNSequate` は得点が 0, 1, 2, … であることを前提にする。それ以外の尺度は、
  得点を変換しても結果が対応して変わること（同変性）のテストだけで確かめている。

### `SNSequate` と `betafunctions`

- **ベータ二項モデル。** `SNSequate::BB.smooth(nparm = 4)` は分散を除数 N − 1 で計算し、
  `presmooth_beta_binomial()` は N で計算するので、母数がわずかにずれる（受検者 4000 人で 2e-4）。
  `betafunctions::HB.beta.tp.fit` は、真の得点の上下限が [0, 1] の外に出ても 4 モーメントの解を返す。
  flexpyequate はそのとき、`BB.smooth` と同じく 3 つのモーメントを合わせる（Hanson, 1991）。
  `betafunctions::Lords.k` も除数 N − 1 を使う。
- **ベイズ・ノンパラメトリックモデル。** CRAN 版の `SNSequate::BNP.eq` は中身のない関数なので、これらの
  モデルには R の参照先がない。flexpyequate が論文と違う点は
  [ユーザーガイド](guide.ja.md#10-ベイズノンパラメトリック等化) に書いてある。

## 参考文献

- Albano, A. D. (2016). equate: An R package for observed-score linking and equating. *Journal
  of Statistical Software, 74*(8).
- Andersson, B., Bränberg, K., & Wiberg, M. (2013). Performing the kernel method of test
  equating with the package kequate. *Journal of Statistical Software, 55*(6).
- Dorans, N. J., & Holland, P. W. (2000). Population invariance and the equatability of tests:
  Basic theory and the linear case. *Journal of Educational Measurement, 37*(4), 281–306.
- Geweke, J. (2004). Getting it right: Joint distribution tests of posterior simulators.
  *Journal of the American Statistical Association, 99*(467), 799–804.
- González, J. (2014). SNSequate: Standard and nonstandard statistical models and methods for
  test equating. *Journal of Statistical Software, 59*(7).
- Hanson, B. A. (1991). *Method of moments estimates for the four-parameter beta compound
  binomial model and the calculation of classification consistency indexes* (ACT Research
  Report 91-5). American College Testing.
- Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.).
  Springer.
- Liang, T., & von Davier, A. A. (2014). Cross-validation: An alternative bandwidth selection
  method in kernel equating. *Applied Psychological Measurement, 38*, 281–295.
- Livingston, S. A., & Kim, S. (2009). The circle-arc method for equating in small samples.
  *Journal of Educational Measurement, 46*, 330–343.
- von Davier, A. A., Holland, P. W., & Thayer, D. T. (2004). *The kernel method of test
  equating*. Springer.

その他の論文は [ユーザーガイド](guide.ja.md#参考文献) に挙げてある。
