# flexpyequate の引用

[English](citation.md) | 日本語

論文、報告書、学位論文で flexpyequate を使ったときは、ソフトウェアを引用し、使ったバージョンを書いてほしい。
1.0.0 より前はバージョンによって結果が変わることがあるので、分析を再現できるようにするにはバージョンが要る。

```bash
python -c "import flexpyequate; print(flexpyequate.__version__)"
```

引用のためのメタデータは、リポジトリの [`CITATION.cff`](../CITATION.cff) にある。GitHub では、サイドバーの
「Cite this repository」から APA 形式または BibTeX で取り出せる。

## 引用の例

APA 形式。`X.Y.Z` を使ったバージョンに置き換える。

> Itamiya, T. (2026). *flexpyequate: Equating of test score distributions in Python*
> (Version X.Y.Z) [Computer software]. https://github.com/takuizum/flexpyequate

BibTeX:

```bibtex
@software{flexpyequate,
  author  = {Itamiya, Takumi},
  title   = {{flexpyequate}: Equating of test score distributions in {Python}},
  year    = {2026},
  version = {X.Y.Z},
  url     = {https://github.com/takuizum/flexpyequate},
  license = {MIT}
}
```

## 手法と関連ソフトウェア

ソフトウェアの引用は、どのプログラムで結果を計算したかを示す。あわせて、分析で使った手法も引用してほしい。
たとえば次のとおり。

- Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.).
  Springer.
- von Davier, A. A., Holland, P. W., & Thayer, D. T. (2004). *The kernel method of test
  equating*. Springer.
- 使った手法、標準誤差、事前平滑化のモデルについて、[ユーザーガイド](guide.ja.md#参考文献) と
  [API リファレンス](reference.ja.md) に挙げてある論文。

flexpyequate は R のパッケージ `equate`・`kequate`・`SNSequate`・`betafunctions` と数値を照合している
（[精度と検証](accuracy.ja.md) を参照）。その一致を報告するとき、またはどれかと結果を比べるときは、
そのパッケージも引用する。

- Albano, A. D. (2016). equate: An R package for observed-score linking and equating. *Journal
  of Statistical Software, 74*(8).
- Andersson, B., Bränberg, K., & Wiberg, M. (2013). Performing the kernel method of test
  equating with the package kequate. *Journal of Statistical Software, 55*(6).
- González, J. (2014). SNSequate: Standard and nonstandard statistical models and methods for
  test equating. *Journal of Statistical Software, 59*(7).

[flexpyirt](https://pypi.org/project/flexpyirt/)（IRT による等化と尺度のリンキング）も使った分析では、
flexpyirt も同じ形で、そのバージョンとともに引用できる。
