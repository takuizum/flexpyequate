# Citing flexpyequate

English | [日本語](citation.ja.md)

If you use flexpyequate in a paper, report or thesis, please cite the software and state the
version you used. Results can change between versions before 1.0.0, so the version is what
makes an analysis reproducible:

```bash
python -c "import flexpyequate; print(flexpyequate.__version__)"
```

The citation metadata is kept in [`CITATION.cff`](../CITATION.cff) in the repository. On GitHub,
"Cite this repository" in the sidebar exports it as APA or BibTeX.

## Suggested citation

APA style, with the version you used in place of `X.Y.Z`:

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

## Methods and related software

The software citation says which program computed the results. Please also cite the methods
your analysis relies on, for example:

- Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.).
  Springer.
- von Davier, A. A., Holland, P. W., & Thayer, D. T. (2004). *The kernel method of test
  equating*. Springer.
- The articles named in the [user guide](guide.md#references) and the
  [API reference](reference.md) for the method, standard error or presmoothing model you used.

flexpyequate is checked numerically against the R packages `equate`, `kequate`, `SNSequate` and
`betafunctions` (see [accuracy and validation](accuracy.md)). If you report that agreement, or
compare results with one of them, cite the package as well:

- Albano, A. D. (2016). equate: An R package for observed-score linking and equating. *Journal
  of Statistical Software, 74*(8).
- Andersson, B., Bränberg, K., & Wiberg, M. (2013). Performing the kernel method of test
  equating with the package kequate. *Journal of Statistical Software, 55*(6).
- González, J. (2014). SNSequate: Standard and nonstandard statistical models and methods for
  test equating. *Journal of Statistical Software, 59*(7).

Analyses that also use [flexpyirt](https://pypi.org/project/flexpyirt/) (IRT equating and scale
linking) can cite it in the same way, with its own version.
