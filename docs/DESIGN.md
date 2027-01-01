# flexpyequate design (DESIGN)

English | [日本語](DESIGN.ja.md)

> Status: draft v0.13 (2026-12-31). Milestones E1–E7 are implemented and validated against R
> (§7), and so are E8 (§4.10), E9 (§4.11), E10 (§4.12), the design with covariates of E11 (§4.13) and the beta binomial model of E12 (§4.14); the analytic standard errors of E8,
> the analytic SEED of E10 and the two Bayesian nonparametric models of E13 (§4.15, §4.16), for which R has no reference, are validated against theory and synthetic data (§7). Decisions are marked "Decision".

## 1. Purpose and non-goals

### Purpose
- Equating of **score distributions**: given the score distributions of two test forms X and Y,
  find the function $e_Y(x)$ that puts form-X scores on the form-Y scale.
- Cover the observed-score methods of Kolen & Brennan (2014) and the kernel method of von Davier,
  Holland & Thayer (2004), each implemented from the published formulas and checked numerically
  against R (`equate`, `kequate`, `SNSequate`) or, where R has no reference, against theory
  (principle 1).
- A light distribution: NumPy, SciPy and pandas only.

### Non-goals
- **Anything that needs item parameters**: IRT true-score and observed-score equating, scale
  linking and raw-to-scale tables stay in flexpyirt. flexpyequate never imports flexpyirt or JAX
  (decision of issue #87).
- Item-level data. The input is always a score distribution (or the scores it is tabulated from).
- Reproducing the argument names or object structure of the R packages.

### Principles (shared with flexpyirt)
1. Correctness over speed over number of features. A method is "done" when its validation
   tests pass; only validated methods appear in the README.

   **Decision** (owner, 2026-12-30): there are two kinds of validation.
   - *R comparison*: a numerical comparison with an R reference. Required whenever R
     (`equate`, `kequate`, `SNSequate`) has a reference for the quantity.
   - *Theory and synthetic data*: where R has no reference, a feature may still be implemented
     if it can be tested against theoretical values (closed forms, known special cases and
     limits, numerical examples in the literature) or on synthetic data (an independent
     computation of the same quantity, simulation from a known population).

   What does not change: a formula that cannot be established, because the literature is not
   available, is not written from a guess. §7 records for every case which kind of validation
   it was completed with; the README lists the validated methods without saying which kind.
2. Formulas first: the code is written from the formulas in §4, and the R packages are reference
   values only. Where an R package deviates from the published formula, the deviation is recorded
   in §7 and the published formula wins.
3. Pure functions on arrays inside, validation and DataFrames in the public layer.

## 2. Data collection designs

| Design | Data | Container |
|---|---|---|
| Equivalent groups (EG) | X from sample 1, Y from an independent sample 2 | two `ScoreDistribution` |
| Single group (SG) | X and Y from the same examinees | one `BivariateScoreDistribution` |
| Counterbalanced (CB) | two SG samples taking the forms in opposite orders | two `BivariateScoreDistribution` of (X, Y): the sample that took X first, then the one that took Y first (kernel equating, E6) |
| Non-equivalent groups with anchor test (NEAT) | (X, A) from population P and (Y, A) from population Q | two `BivariateScoreDistribution`, anchor as the second variable (E4, E5; kernel equating E6) |

For NEAT, two families of methods exist and both are planned: **chained** equating (X → A on P,
then A → Y on Q) and **post-stratification** (a synthetic population
$T = wP + (1 - w)Q$; Tucker, Levine, Braun–Holland, frequency estimation, kernel PSE).

## 3. Notation

| Symbol | Meaning |
|---|---|
| $x_j,\ j = 1..J$; $y_k,\ k = 1..K$ | possible scores of X and Y (equally spaced, increment $\delta$) |
| $n_j$, $N = \sum_j n_j$ | frequency of $x_j$, sample size |
| $r_j = n_j / N$, $s_k$ | score probabilities of X and Y |
| $F$, $G$ | discrete cumulative distributions of X and Y |
| $\mu_X, \sigma_X^2$ | mean and variance of X |
| $e_Y(x)$ | equating function, X to the Y scale |

## 4. Methods

Formulas are cited by author, year and chapter. Equation numbers are deliberately not given yet:
they are to be added after checking them against the printed books.

### 4.1 Score distributions (E1)

`ScoreDistribution` holds the equally spaced possible scores and their (non-negative, possibly
non-integer) frequencies. Moments use the population form
$\sigma_X^2 = \sum_j r_j (x_j - \mu_X)^2$ unless `ddof=1` is asked for.

**Percentile rank** (Kolen & Brennan, 2014, ch. 2; written here as a proportion, the public
methods use the 0–100 scale of the book). A discrete score is
treated as uniform on $[x_j - \delta/2,\, x_j + \delta/2)$. With $x^*$ the possible score nearest
to $x$ (halves rounded up),

$$P(x) = F(x^* - \delta) + \frac{x - (x^* - \delta/2)}{\delta}\,\bigl[F(x^*) - F(x^* - \delta)\bigr]$$

for $x_1 - \delta/2 \le x < x_J + \delta/2$, with $P = 0$ below and $P = 1$ above.

**Percentile** (inverse; Kolen & Brennan, 2014, ch. 2). For a proportion $p$,

$$P^{-1}_U(p) = x^*_U - \frac{\delta}{2} + \delta\,\frac{p - F(x^*_U - \delta)}{F(x^*_U) - F(x^*_U - \delta)},
\qquad x^*_U = \min\{x_j : F(x_j) > p\},$$

$$P^{-1}_L(p) = x^*_L + \frac{\delta}{2} + \delta\,\frac{p - F(x^*_L)}{F(x^*_L + \delta) - F(x^*_L)},
\qquad x^*_L = \max\{x_j : F(x_j) < p\},$$

with $P^{-1}_U(1) = x_J + \delta/2$ and $P^{-1}_L(0) = x_1 - \delta/2$, and
$P^{-1}(p) = \tfrac12\,[P^{-1}_U(p) + P^{-1}_L(p)]$. The two differ only where a run of zero
frequencies makes $F$ flat; the average is then the middle of the flat stretch.

**Decision**: frequencies may be non-integer, because presmoothed distributions are passed through
the same container.

**Decision** (rounding): on a flat stretch of $F$ the inverse jumps, so a $p$ that equals its level
in exact arithmetic must not be decided by the last digits. A $p$ within a relative $10^{-13}$ of
the level, and within $10^{-4}$ of the adjacent step of $F$, is set to the level. Only flat
stretches are treated this way (elsewhere $P^{-1}$ is continuous), and the second condition keeps
the thin tails of presmoothed distributions. Two different proportions can be confused only when
$N_X N_Y$ exceeds about $5 \times 10^{12}$. The analytic standard error and the delta method use the
same rule. The test compares with rational arithmetic. R `equate` avoids the problem by rounding to
10 decimals (§7).

### 4.2 Identity, mean and linear equating (E1)

- Identity: $e_Y(x) = x$.
- Mean (Kolen & Brennan, 2014, ch. 2): $e_Y(x) = x - \mu_X + \mu_Y$.
- Linear (ch. 2): $e_Y(x) = \dfrac{\sigma_Y}{\sigma_X}(x - \mu_X) + \mu_Y$.

For SG data the same formulas apply to the two margins (the dependence between X and Y matters
only for standard errors, §4.8).

**Decision**: the population variance (`ddof=0`) is the default because that is the formula in
Kolen & Brennan; `ddof=1` reproduces R `equate`, which divides by $N - 1$ (§7).

### 4.3 Equipercentile equating (E1)

$$e_Y(x) = Q^{-1}\bigl(P(x)\bigr)$$

(Kolen & Brennan, 2014, ch. 2), with $P$ the percentile-rank function of X and $Q^{-1}$ the
percentile function of Y from §4.1. Equated scores lie in
$[y_1 - \delta_Y/2,\ y_K + \delta_Y/2]$.

### 4.4 Log-linear presmoothing (E2)

Polynomial log-linear model for the score frequencies (Holland & Thayer, 2000):

$$\log(N r_j) = \beta_0 + \sum_{i=1}^{C} \beta_i\, x_j^{\,i},$$

and for a bivariate distribution

$$\log(N p_{jk}) = \beta_0 + \sum_{i=1}^{C_X} \beta_{Xi}\, x_j^{\,i} + \sum_{i=1}^{C_Y} \beta_{Yi}\, y_k^{\,i}
+ \sum_{(a,b)} \beta_{ab}\, x_j^{\,a} y_k^{\,b}.$$

Fitted by maximum likelihood (Poisson = multinomial likelihood) with Newton's method. The fitted
distribution reproduces the first $C$ sample moments of the observed one (and the cross moments
$E[X^aY^b]$ for the included cross terms); this is a unit test.

**Decision**: the design matrix is orthonormalized (QR of the centred, scaled powers) before
fitting. Fitted frequencies do not depend on the basis, and raw powers of scores up to 40–100 with
degree 6–10 are too ill-conditioned for Newton's method. Coefficients are therefore not reported in
the raw-power basis; the result exposes the fitted distribution, the design matrix and the fit
statistics (Poisson log-likelihood, likelihood-ratio $G^2$, Pearson $\chi^2$, Freeman–Tukey
$\chi^2$, AIC and degrees of freedom). BIC is left out for now: R's `BIC()` on the Poisson `glm`
uses the number of cells as the sample size, the equating literature uses the number of
examinees, and there is no reference to validate a choice against.

The asymptotic covariance of $\sqrt{N}(\hat r - r)$ is $C C^\top$ with the "C-matrix" of Holland &
Thayer (1987): with $B$ the design matrix (no intercept column) and
$M = (D_{\sqrt r} - \sqrt r\, r^\top) B = QR$,

$$C = D_{\sqrt r}\, Q, \qquad \operatorname{Cov}(\hat r) = \tfrac1N\, C C^\top .$$

Without presmoothing (saturated model) $C = D_{\sqrt r} - r \sqrt r^\top$, which gives the
multinomial covariance $D_r - r r^\top$.

**Decision**: the log-likelihood is computed from $\log m_j = \beta_0 + B_j \beta$, not from
$\log$ of the fitted frequency, because $m_j$ can underflow to 0 far from the data while
$\log m_j$ stays finite. An empty cell contributes $m_j$ to the Pearson chi-square. A criterion
that is still not finite is an error in `select_presmoothing`, never a choice.

### 4.5 Kernel equating (E3 for EG; E6 for the other designs and SEED)

Five steps (von Davier, Holland & Thayer, 2004): presmoothing (§4.4), estimation of the score
probabilities $r, s$ through the design function, continuization, equating, and the standard error
of equating.

**Continuization** with a Gaussian kernel (ch. 4). With bandwidth $h_X > 0$ and
$a_X^2 = \sigma_X^2 / (\sigma_X^2 + h_X^2)$,

$$F_{h}(x) = \sum_j r_j\, \Phi\bigl(R_{jX}(x)\bigr), \qquad
R_{jX}(x) = \frac{x - a_X x_j - (1 - a_X)\mu_X}{a_X h_X},$$

$$f_{h}(x) = \frac{1}{a_X h_X} \sum_j r_j\, \phi\bigl(R_{jX}(x)\bigr).$$

The continuized variable has mean $\mu_X$ and variance $\sigma_X^2$ for every $h_X$. As
$h_X \to \infty$ the kernel equating function tends to the linear one.

**Bandwidth** (ch. 4): minimize

$$\mathrm{PEN}(h) = \sum_j \bigl(r_j - f_h(x_j)\bigr)^2 + K \sum_j A_j (1 - B_j),$$

where $A_j = 1$ if $f_h'(x_j - w) < 0$ and $B_j = 0$ if $f_h'(x_j + w) > 0$ ($w = 1/4$): the second
term counts the scores at which the density is U-shaped. $K = 1$ by default.

**Decision**: the minimizer is found by a grid search on $h$ (400 points, log-spaced between
0.05 and 10 score increments) followed by a bounded scalar minimization around the best grid
point, because the penalty is not unimodal in general and is discontinuous when $K > 0$.

**Decision**: the penalty is evaluated with scores measured in units of their increment
$\delta$ (the book assumes integer scores, where a density and a probability are comparable), and
the bandwidth is reported on the score scale. Kernel equating is then equivariant under linear
transformations of either score scale (a unit test).

**Equating** (ch. 4): $e_Y(x) = G_{h_Y}^{-1}\bigl(F_{h_X}(x)\bigr)$, solved by a safeguarded
Newton iteration to machine precision.

**Decision**: above the median the survival functions $1 - F_{h_X}$ and $1 - G_{h_Y}$, computed from
$K(-z)$, are used in place of $F$ and $G$. Near 1 a proportion is rounded to a multiple of about
$10^{-16}$, which from about 7.5 standard deviations above the mean no longer determines the score.
For the same reason $K(R_j) - 1 = -K(-R_j)$ replaces $K(R_j)$ in the derivatives below; the constant
drops out because changes of the probabilities sum to zero. Both tails are then equally precise
(tested by reversing the scores).

**Standard error of equating** (ch. 5). With $J_{e_Y} = (\partial e_Y/\partial r,\,
\partial e_Y/\partial s)$,

$$\frac{\partial e_Y(x)}{\partial r_j} = \frac{1}{G'(e_Y(x))} \frac{\partial F_h(x)}{\partial r_j}, \qquad
\frac{\partial e_Y(x)}{\partial s_k} = -\frac{1}{G'(e_Y(x))} \frac{\partial G_h(y)}{\partial s_k}\Big|_{y = e_Y(x)},$$

$$\frac{\partial F_h(x)}{\partial r_j} = \Phi\bigl(R_{jX}(x)\bigr) - M_{jX}(x)\, f_h(x), \qquad
M_{jX}(x) = \tfrac12 (x - \mu_X)(1 - a_X^2)\Bigl(\frac{x_j - \mu_X}{\sigma_X}\Bigr)^2 + (1 - a_X)\, x_j,$$

and, for EG with independent samples of sizes $N$ and $M$,

$$\mathrm{SEE}_Y(x) = \sqrt{\tfrac1N \bigl\lVert \tfrac{\partial e_Y}{\partial r}^{\!\top} C_r \bigr\rVert^2
+ \tfrac1M \bigl\lVert \tfrac{\partial e_Y}{\partial s}^{\!\top} C_s \bigr\rVert^2 } .$$

The derivative formulas are checked against finite differences in the unit tests, and the SEE
against a parametric bootstrap. Without presmoothing the multinomial covariance is used
($C = D_{\sqrt r} - r\sqrt r^\top$, §4.4).

**Percent relative error** (ch. 4): $\mathrm{PRE}(p) = 100\,[\mu_p(e_Y(X)) - \mu_p(Y)]/\mu_p(Y)$
for the $p$-th raw moments, $p = 1..10$, with $e_Y(X)$ taking the value $e_Y(x_j)$ with
probability $r_j$.

**Design functions** (E6; ch. 2 and 3 of the book). Every design gives $r$ and $s$ as functions
of the estimated joint probabilities, and the SEE is $\lVert J_{e_Y} J_{DF}\, C \rVert$ with
$J_{DF}$ the Jacobian of the design function and $C C^\top$ the covariance of the estimated
probabilities of each independent sample (blocks side by side).

| Design | $r$, $s$ |
|---|---|
| EG | the two sets of score probabilities |
| SG, joint $P$ of (X, Y) | $r_j = \sum_k p_{jk}$, $s_k = \sum_j p_{jk}$ |
| CB, joints $P_{12}$ (X first) and $P_{21}$ (Y first) with margins $r_1, s_1$, $r_2, s_2$ | $r = w_X r_1 + (1 - w_X) r_2$, $s = w_Y s_1 + (1 - w_Y) s_2$ |
| NEAT PSE, $P$ of (X, A) and $Q$ of (Y, A), anchor margins $t_P$, $t_Q$, $T = wP + (1 - w)Q$ | $r_j = \sum_l \bigl[w + (1 - w)\tfrac{t_{Ql}}{t_{Pl}}\bigr] p_{jl}$, $s_k = \sum_l \bigl[(1 - w) + w\tfrac{t_{Pl}}{t_{Ql}}\bigr] q_{kl}$ |

For PSE,

$$dr_j = \sum_l \Bigl[w + (1 - w)\frac{t_{Ql}}{t_{Pl}}\Bigr] dp_{jl}
- (1 - w)\sum_l \frac{p_{jl}\, t_{Ql}}{t_{Pl}^2}\, dt_{Pl} + (1 - w)\sum_l \frac{p_{jl}}{t_{Pl}}\, dt_{Ql},$$

and symmetrically for $s$.

**Chained equating (NEAT CE)** continuizes four distributions, X and A in P ($F_P$, $H_P$) and A
and Y in Q ($H_Q$, $G_Q$), each with its own bandwidth:

$$e_Y(x) = G_Q^{-1}\Bigl(H_Q\bigl(H_P^{-1}(F_P(x))\bigr)\Bigr).$$

With $a = H_P^{-1}(F_P(x))$, the chain rule gives two independent parts,

$$\mathrm{SEE}_Y(x)^2 =
\Bigl\lVert \frac{H_Q'(a)}{G_Q'(e_Y(x))}\,\frac{1}{H_P'(a)}
\Bigl(\frac{\partial F_P(x)}{\partial r_P} J_r - \frac{\partial H_P(a)}{\partial t_P} J_t\Bigr) C_P \Bigr\rVert^2
+ \Bigl\lVert \frac{1}{G_Q'(e_Y(x))}
\Bigl(\frac{\partial H_Q(a)}{\partial t_Q} J_t - \frac{\partial G_Q(e_Y(x))}{\partial s_Q} J_s\Bigr) C_Q \Bigr\rVert^2 ,$$

where $J_r$ and $J_t$ sum the cell probabilities over the anchor and over the total score. The
percent relative error is reported for each link (X to A in P, A to Y in Q).

**SEED** (E6): the standard error of the difference between two equating functions estimated
from the same data is $\lVert v_1(x) - v_2(x) \rVert$, where $v(x) = J_{e}(x) J_{DF} C$ is the
vector whose norm is the SEE (ch. 5). `KernelEquatingResult` keeps these vectors
(`see_vectors`) and `standard_error_of_difference(other)` takes the difference: kernel against linear (`linear=True`,
bandwidths of 1000 standard deviations as in `kequate`), two sets of bandwidths, or chained
against post-stratification equating.

**Decision**: with two joint distributions the design must be named (`design="counterbalanced"`,
`"chained"` or `"post_stratification"`); the three cannot be told apart from the data.
Equivalent groups and single group are inferred.

**Decision**: the default PSE weight is $w = N_P/(N_P + N_Q)$, as for the methods of §4.6
(`kequate` defaults to 0.5). The CB weights default to $(1/2, 1/2)$.

**Decision**: kernel PSE raises an error when an anchor score has probability zero in one
population only, instead of dropping it as §4.6 does: the Jacobian of the design function is not
defined there, and the kernel method presupposes presmoothing.

**Decision**: `standard_error_of_difference()` checks only what it can (same design family, X scores and number of
columns of `see_vectors`). The columns depend on the QR factorization behind each C-matrix, so
both results must come from the same presmoothing results; this is documented, not enforced.

### 4.6 NEAT, linear methods (E4)

Population 1 takes X and the anchor V, population 2 takes Y and V (Kolen & Brennan, 2014, ch. 4).
Each population is one `BivariateScoreDistribution` with the anchor as the second variable.

**Synthetic population** $T = w_1 P_1 + w_2 P_2$, $w_1 + w_2 = 1$. The Tucker and the Levine
observed-score methods equate linearly in $T$,
$l_Y(x) = \dfrac{\sigma_s(Y)}{\sigma_s(X)}[x - \mu_s(X)] + \mu_s(Y)$, with

$$\mu_s(X) = \mu_1(X) - w_2 \gamma_1 [\mu_1(V) - \mu_2(V)], \qquad
\mu_s(Y) = \mu_2(Y) + w_1 \gamma_2 [\mu_1(V) - \mu_2(V)],$$

$$\sigma_s^2(X) = \sigma_1^2(X) - w_2 \gamma_1^2 [\sigma_1^2(V) - \sigma_2^2(V)] + w_1 w_2 \gamma_1^2 [\mu_1(V) - \mu_2(V)]^2,$$

$$\sigma_s^2(Y) = \sigma_2^2(Y) + w_1 \gamma_2^2 [\sigma_1^2(V) - \sigma_2^2(V)] + w_1 w_2 \gamma_2^2 [\mu_1(V) - \mu_2(V)]^2 .$$

| Method | $\gamma_1$ ($\gamma_2$ likewise from Y and V in population 2) |
|---|---|
| Tucker (regression of X on V is linear and the same in both populations) | $\sigma_1(X, V) / \sigma_1^2(V)$ |
| Levine, internal anchor (classical congeneric model) | $\sigma_1^2(X) / \sigma_1(X, V)$ |
| Levine, external anchor | $[\sigma_1^2(X) + \sigma_1(X, V)] / [\sigma_1^2(V) + \sigma_1(X, V)]$ |

**Levine true-score** equating, applied to observed scores, and **chained linear** equating do
not use a synthetic population:

$$l_Y(x) = \frac{\gamma_2}{\gamma_1}[x - \mu_1(X)] + \mu_2(Y) + \gamma_2[\mu_1(V) - \mu_2(V)],$$

$$l_Y(x) = \mu_2(Y) + \frac{\sigma_2(Y)}{\sigma_2(V)}\Bigl[\mu_1(V) + \frac{\sigma_1(V)}{\sigma_1(X)}(x - \mu_1(X)) - \mu_2(V)\Bigr].$$

**Braun–Holland**: linear equating with the means and standard deviations of the
frequency-estimation (post-stratification) distributions (Kolen & Brennan, 2014, ch. 5),

$$f_s(x) = w_1 f_1(x) + w_2 \sum_v f_1(x \mid v)\, h_2(v), \qquad
g_s(y) = w_1 \sum_v g_2(y \mid v)\, h_1(v) + w_2\, g_2(y),$$

with $h_1, h_2$ the anchor distributions. The same synthetic distributions serve frequency
estimation in E5.

**Decision**: the default weight is proportional to the sample sizes, $w_1 = N_1/(N_1 + N_2)$
(`synthetic_weight=None`).

**Decision**: the Levine methods require `anchor="internal"` or `"external"` explicitly. There
is no default, because the wrong choice gives a wrong answer without any warning.

**Decision**: where an anchor score occurs in one population only, $f_1(x \mid v)$ (or
$g_2(y \mid v)$) is not estimable. That part of the other population is left out, the synthetic
distribution is renormalized, and a `SparseDataWarning` reports the probability left out.
Presmoothing the joint distributions avoids the situation.

**Decision**: `x` and `y` must have the same possible anchor scores. The anchor is one test
taken by both populations; different anchor scales are rejected rather than silently compared.

**Decision**: `ddof` applies to the variances and covariances of the Tucker and Levine
observed-score methods. It cancels in $\gamma$, in Levine true-score and in chained linear
equating (ratios of moments of one population), and the Braun–Holland method uses the moments of
the synthetic distributions, which have no sample size of their own.

### 4.7 NEAT, equipercentile methods (E5)

Kolen & Brennan (2014, ch. 5). Both methods reuse the percentile-rank and percentile functions of
§4.1.

**Frequency estimation** (post-stratification on the anchor): equipercentile equating of the
synthetic distributions $f_s$ and $g_s$ of §4.6,

$$e_Y(x) = Q_s^{-1}\bigl(P_s(x)\bigr).$$

**Chained equipercentile** equating: X is equated to the anchor in population 1 and the anchor to
Y in population 2,

$$e_Y(x) = Q_2^{-1}\Bigl(H_2\bigl(H_1^{-1}(P_1(x))\bigr)\Bigr),$$

with $P_1$, $H_1$ the percentile-rank functions of X and V in population 1 and $H_2$, $Q_2$ those
of V and Y in population 2. $H_2$ is evaluated at the non-integer anchor equivalents with the
continuous percentile-rank function of §4.1.

Presmoothing is not an option of `equate()`: pass the presmoothed joint distributions
(`presmooth(xa, degree=(…, …), cross_terms=…).distribution`).

**Decision**: for frequency estimation, `EquatingResult.x` and `.y` are the synthetic
distributions (total frequency $N_1 + N_2$), because that is the population in which the
equating is defined; `moments` then describes the synthetic population. For chained equating
they are X in population 1 and Y in population 2, and the two anchor distributions are kept in
`anchor_distributions` so that `transform()` can equate arbitrary scores.

### 4.8 Standard errors of the traditional methods (E7)

`equate(..., standard_error=...)` returns the standard error of equating at the possible scores
of X (`EquatingResult.see`, a column `see` of `table`).

**Delta method** (`"analytic"`; Kolen, 1985; Kolen & Brennan, 2014, ch. 7; Zu & Yuan, 2012).
Every linear method except Braun–Holland is a function $e_Y(x) = c(\theta) + b(\theta)x$ of the
means, variances and covariances $\theta$ of the samples, so

$$\mathrm{SE}[\hat e_Y(x)]^2 = g(x)^\top \Omega\, g(x), \qquad g(x) = \nabla c + x\,\nabla b,
\qquad \Omega = \operatorname{Cov}(\hat\theta),$$

with one block of $\Omega$ per independent sample. For a sample of size $N$ with scores $A, B,
\dots$ and central moments $\mu$,

$$N\operatorname{Cov}(\bar A, \bar B) = \sigma_{AB}, \qquad
N\operatorname{Cov}(\bar A, s_{BC}) = \mu_{ABC}, \qquad
N\operatorname{Cov}(s_{AB}, s_{CD}) = \mu_{ABCD} - \sigma_{AB}\sigma_{CD},$$

which is the multinomial covariance of the cell proportions carried to the moments (no
distributional assumption). For linear equating of equivalent groups this gives the formula of
Braun & Holland (1982),

$$\mathrm{SE}^2 = \sigma_Y^2\Bigl\{\frac{1}{N_X} + \frac{1}{N_Y}
+ \Bigl[\frac{\mathrm{sk}(X)}{N_X} + \frac{\mathrm{sk}(Y)}{N_Y}\Bigr] z
+ \Bigl[\frac{\mathrm{ku}(X) - 1}{4N_X} + \frac{\mathrm{ku}(Y) - 1}{4N_Y}\Bigr] z^2\Bigr\},
\qquad z = \frac{x - \mu_X}{\sigma_X}.$$

The gradients: for mean and linear equating, $\partial b/\partial\sigma_X^2 = -b/(2\sigma_X^2)$,
$\partial b/\partial\sigma_Y^2 = b/(2\sigma_Y^2)$ and
$\nabla c = \nabla\mu_Y - b\nabla\mu_X - \mu_X\nabla b$ ($b = 1$ for mean equating). For the
Tucker and Levine observed-score methods, with $\Delta_\mu = \mu_1(V) - \mu_2(V)$ and
$\Delta_\sigma = \sigma_1^2(V) - \sigma_2^2(V)$ (§4.6),

$$d\mu_s(X) = d\mu_1(X) - w_2\Delta_\mu\, d\gamma_1 - w_2\gamma_1\, d\Delta_\mu, \qquad
d\mu_s(Y) = d\mu_2(Y) + w_1\Delta_\mu\, d\gamma_2 + w_1\gamma_2\, d\Delta_\mu,$$

$$d\sigma_s^2(X) = d\sigma_1^2(X) + 2\gamma_1(-w_2\Delta_\sigma + w_1w_2\Delta_\mu^2)\, d\gamma_1
- w_2\gamma_1^2\, d\Delta_\sigma + 2w_1w_2\gamma_1^2\Delta_\mu\, d\Delta_\mu,$$

$$d\sigma_s^2(Y) = d\sigma_2^2(Y) + 2\gamma_2(w_1\Delta_\sigma + w_1w_2\Delta_\mu^2)\, d\gamma_2
+ w_1\gamma_2^2\, d\Delta_\sigma + 2w_1w_2\gamma_2^2\Delta_\mu\, d\Delta_\mu,$$

$$db = \frac b2\Bigl[\frac{d\sigma_s^2(Y)}{\sigma_s^2(Y)} - \frac{d\sigma_s^2(X)}{\sigma_s^2(X)}\Bigr],
\qquad dc = d\mu_s(Y) - b\, d\mu_s(X) - \mu_s(X)\, db,$$

and $d\gamma$ from the definition of $\gamma$ (Tucker: $\partial\gamma/\partial\sigma_{XV} =
1/\sigma_V^2$, $\partial\gamma/\partial\sigma_V^2 = -\sigma_{XV}/\sigma_V^4$; Levine, internal:
$1/\sigma_{XV}$ for $\sigma_X^2$ and $-\sigma_X^2/\sigma_{XV}^2$ for $\sigma_{XV}$; Levine,
external: $1/(\sigma_V^2 + \sigma_{XV})$, $(\sigma_V^2 - \sigma_X^2)/(\sigma_V^2 +
\sigma_{XV})^2$ and $-(\sigma_X^2 + \sigma_{XV})/(\sigma_V^2 + \sigma_{XV})^2$ for
$\sigma_X^2$, $\sigma_{XV}$, $\sigma_V^2$). Levine true-score and chained linear equating are
differentiated in the same way from their formulas in §4.6. The synthetic weight is a constant.

**Braun–Holland** depends on the whole joint distributions, so it is differentiated with respect
to the cell probabilities $p_{jl}$ (X, V in population 1) and $q_{kl}$ (Y, V in population 2).
With $e = \mu_s(Y) + b\,(x - \mu_s(X))$,
$A_j = -b\,x_j - b\,(x - \mu_s(X))(x_j - \mu_s(X))^2 / (2\sigma_s^2(X))$,
$B_k = y_k + b\,(x - \mu_s(X))(y_k - \mu_s(Y))^2 / (2\sigma_s^2(Y))$,
$\bar A_l = \sum_j A_j p_{jl}$ and $\bar B_l = \sum_k B_k q_{kl}$,

$$\frac{\partial e}{\partial p_{jl}} = A_j\Bigl[w_1 + w_2\frac{h_{2l}}{h_{1l}}\Bigr]
- w_2\frac{h_{2l}}{h_{1l}^2}\bar A_l + w_1\frac{\bar B_l}{h_{2l}}, \qquad
\frac{\partial e}{\partial q_{kl}} = B_k\Bigl[w_2 + w_1\frac{h_{1l}}{h_{2l}}\Bigr]
- w_1\frac{h_{1l}}{h_{2l}^2}\bar B_l + w_2\frac{\bar A_l}{h_{1l}},$$

and the variance is $\sum_{\text{samples}}[\sum p\,(\partial e)^2 - (\sum p\,\partial e)^2]/N$.

**Normal theory** (`"analytic_normal"`): the same gradients with $\Omega$ under (bivariate)
normality, i.e. third moments zero and $\mu_{ABCD} - \sigma_{AB}\sigma_{CD} =
\sigma_{AC}\sigma_{BD} + \sigma_{AD}\sigma_{BC}$. For linear equating this gives
$\sigma_Y^2 (1/N_X + 1/N_Y)(1 + z^2/2)$ for equivalent groups and
$\sigma_Y^2 (1 - \rho)[z^2(1 + \rho) + 2]/N$ for a single group (Lord, 1950; Angoff, 1971; unit
tests).

**Equipercentile equating, equivalent groups** (Lord, 1982; Kolen & Brennan, 2014, ch. 7). With
$p = P(x)$ as a proportion, $y^*_U = \min\{y_k : G(y_k) > p\}$, $G_0 = G(y^*_U - \delta_Y)$ and
$g = G(y^*_U) - G_0$,

$$\mathrm{SE}^2 = \frac{\delta_Y^2}{g^2}\Bigl\{\frac{p(1 - p)}{N_X}
+ \frac{1}{N_Y}\Bigl[G_0 - p^2 + \frac{(p - G_0)^2}{g}\Bigr]\Bigr\}.$$

The second term is the exact delta-method variance of $Q(y)$; the first treats the percentile
rank as a binomial proportion, which overstates its variance by $f(x)/(4N_X)$ for a discrete
score. The formula is therefore an approximation: over the scores with percentile rank between
2 and 98 the ratio of the bootstrap standard error (2000 replications) to Lord's lies between
0.87 and 1.13, with a mean of 0.98 to 1.01, in the three reference data sets.

**Bootstrap** (`"bootstrap"`; Kolen & Brennan, 2014, ch. 7; as `equate::bootstrap`). Each of
`n_replications` replications draws $N$ examinees with replacement from every sample, which for
frequency data is a multinomial draw with the observed relative frequencies (the cells of a
joint distribution are resampled, so the dependence between the two scores is kept); the
sample of X is drawn first, then that of Y. Each bootstrap sample is equated with the same
method, and the standard error is the standard deviation (divisor $B - 1$) of the equated
scores. `bootstrap_mean` is their mean.

| Method (design) | `analytic` | `analytic_normal` | `bootstrap` |
|---|---|---|---|
| identity | 0 | 0 | 0 |
| mean, linear (EG) | yes (Braun & Holland, 1982) | yes | yes |
| mean, linear (SG) | yes | yes | yes |
| equipercentile (EG) | yes (Lord, 1982) | no | yes |
| equipercentile (SG) | no | no | yes |
| Tucker, Levine observed score, chained linear | yes | yes | yes |
| Levine true score | yes | yes | yes |
| Braun–Holland | yes (cell probabilities) | no | yes |
| frequency estimation, chained equipercentile | no | no | yes |

**Decision**: the standard error is an option of `equate()` (`standard_error=None` by default,
so existing calls do not change), not a separate function: it needs the same inputs and the
same validated options.

**Decision**: `"analytic"` means the distribution-free delta method. R `equate` reports both
versions for the anchor-test methods and only the distribution-free one for equivalent groups;
the normal-theory version is the separate option `"analytic_normal"`.

**Decision**: the variances and covariances that are plugged into the analytic formulas follow
`ddof`, like the equating function itself; third and fourth moments always divide by $N$. With
`ddof=1` this reproduces `equate`'s standard error of linear equating for equivalent groups
exactly.

**Decision**: the bootstrap requires `rng` (a `numpy.random.Generator` or a non-negative
integer seed) and raises without it, so that every bootstrap result can be reproduced. The
argument is called `rng` as in flexpyctt, and the number of replications `n_replications` as in
flexpyirt.

**Decision**: the default synthetic weight $N_1/(N_1 + N_2)$ is computed once from the data and
kept fixed over the bootstrap samples (their sizes are the same).

**Decision**: a bootstrap sample that cannot be equated (a score without variance, a
non-positive covariance for Levine's methods, a non-finite result) is left out, and a
`SparseDataWarning` reports how many; `n_replications` of the result is the number used. Fewer
than two usable samples is an error.

**Decision**: where the percentile rank of $x$ is 0 or 1, Lord's standard error is 0 (as in
`equate`): the formula has no value there.

**Decision**: all three kinds treat the frequencies as observed. With a presmoothed
distribution as input the analytic formulas ignore that a model was fitted and the bootstrap
draws from the smoothed distribution without refitting it (a parametric bootstrap with a fixed
model); the total frequency, rounded for the bootstrap, is the sample size. Standard errors
that account for presmoothing are not covered (see below); kernel equating has them.

**Decision**: the analytic standard error of Braun–Holland raises an error when an anchor score
was observed in one population only (the derivative does not exist); the bootstrap works.

**Not covered**: analytic standard errors of equipercentile equating for a single group, of
frequency estimation and of chained equipercentile equating (formulas exist in the literature,
e.g. Jarjoura & Kolen, 1985; Liou & Cheng, 1995; R `equate` has none to compare with, so they
are bootstrap only); standard errors that account for presmoothing in `equate()` (refitting the
log-linear model in every bootstrap sample, as `equate::bootstrap` can do); bootstrap standard
errors for `kernel_equate()`; bootstrap bias, RMSE and percentile intervals.

### 4.9 Further kernels and bandwidth rules (E7)

**Kernels** (Lee & von Davier, 2011). With a kernel variable $V$ with distribution function
$K$, density $k$, mean 0 and variance $\sigma_V^2$, the continuization of §4.5 becomes

$$F_h(x) = \sum_j r_j\, K\bigl(R_{jX}(x)\bigr), \qquad
R_{jX}(x) = \frac{x - a_X x_j - (1 - a_X)\mu_X}{a_X h_X}, \qquad
a_X^2 = \frac{\sigma_X^2}{\sigma_X^2 + \sigma_V^2 h_X^2},$$

$$f_h(x) = \frac{1}{a_X h_X}\sum_j r_j\, k\bigl(R_{jX}(x)\bigr), \qquad
f_h'(x) = \frac{1}{(a_X h_X)^2}\sum_j r_j\, k'\bigl(R_{jX}(x)\bigr),$$

and the derivative used for the SEE keeps its form,
$\partial F_h(x)/\partial r_j = K(R_{jX}(x)) - M_{jX}(x) f_h(x)$ with the same $M_{jX}$ and the
kernel's own $a_X$. Mean and variance are preserved for every kernel (unit test).

| `kernel` | $K(z)$ | $k(z)$ | $k'(z)$ | $\sigma_V^2$ |
|---|---|---|---|---|
| `"gaussian"` | $\Phi(z)$ | $\phi(z)$ | $-z\phi(z)$ | 1 |
| `"logistic"` | $1/(1 + e^{-z})$ | $K(1 - K)$ | $k\,(1 - 2K)$ | $\pi^2/3$ |
| `"uniform"` | $\min\{\max(z + \tfrac12, 0), 1\}$ | 1 on $[-\tfrac12, \tfrac12)$ | 0 | $1/12$ |

Every design of §4.5, the SEE, the SEED and the percent relative error use the same code with
the kernel exchanged. The penalty of §4.5 is used with the kernel's density; for the uniform
kernel its second term is zero.

**Decision**: the logistic kernel is the standard logistic and the uniform kernel is uniform on
$(-1/2, 1/2)$: the "standard" versions of Lee & von Davier and the defaults of `kequate`
(`slog = 1`, `bunif = 0.5`) and `SNSequate`. Their rescaled versions are the same continuization
with another bandwidth ($\sigma_{V1} h_1 = \sigma_{V2} h_2$), so no scale parameter is offered.

**Decision**: the density of the uniform kernel is taken on the half-open interval
$[-1/2, 1/2)$, so that kernels that touch do not count twice (R's `dunif` includes both ends);
this matters on a set of measure zero.

**Decision**: with the uniform kernel $F_h$ is flat outside the support of the continuized
distribution and, when $h$ is below the score increment, between possible scores. The quantile
is then kept inside the support, and where the density of Y is zero at an equated score the SEE
is `nan` (the delta method does not apply). A bandwidth of at least one increment avoids gaps.

**Decision**: `linear=True` is refused with the uniform kernel: its support is bounded, so a
large bandwidth does not give the linear function. With the logistic kernel it does. `kequate`
always computes its linear function and SEED with the Gaussian kernel, which here is
`result.standard_error_of_difference(kernel_equate(..., linear=True))`.

**Decision**: the penalty of the uniform kernel jumps where the edge of a kernel passes a
possible score. The same search as for the other kernels is used (grid, then a bounded local
search); it returns the best point found.

**Bandwidth rules** (`bandwidth_method`, Gaussian kernel) besides the penalty:

- `"rule_of_thumb"` (Andersson & von Davier, 2014):
  $h = 9\sigma/\sqrt{100N^{2/5} - 81}$, which is Silverman's rule
  $a h = 0.9\,\sigma N^{-1/5}$ for the density actually used, solved for $h$.
- `"double_smoothing"` (Häggström & Wiberg, 2014). A pilot continuization $f_g$ with a large
  bandwidth $g$ stands in for the unknown density. On the grid $x^*_l$, $l = 1..2J - 1$, of the
  possible scores and the points halfway between them,

  $$\mathrm{DS}(h) = \sum_l \Bigl[\sum_j f_g(x_j)\,\frac{1}{a h}\phi\bigl(R_j(x^*_l)\bigr)
  - r^*_l\Bigr]^2,$$

  with $r^*_l = r_j$ at a possible score and $f_g(x^*_l)$ halfway between two.
- `"cross_validation"`: the leave-one-out criterion of `kequate`,

  $$\mathrm{CV}(h) = \sum_j \bigl(r_j - \hat r_{(j)}\bigr)^2, \qquad
  \hat r_{(j)} = \frac{\sum_{i \ne j} r_i\,\phi(R_i(x_j))}{\sum_{i \ne j}\phi(R_i(x_j))}.$$

Like the penalty, the last two are evaluated with scores in units of their increment and
minimized by the grid and local search of §4.5.

**Decision**: the three rules are options of `kernel_equate()` (`bandwidth_method`), which
reports the bandwidths it used; no new public function is added.

**Decision**: $\sigma$ of the rule of thumb is the standard deviation of the distribution that
is continuized (population form, like everything else in the continuization; `kequate` uses
$N/(N - 1)$ times the variance), and $N$ is the size of the sample that took the form: $N_X$,
$N_Y$ for EG, $N$ for SG, the size of population P for X (and its anchor) and of Q for Y (and
its anchor) in the anchor-test designs, as in `kequate`. The counterbalanced design, where each
form is observed in two samples, is refused.

**Decision**: the pilot bandwidth of double smoothing is 4 score increments and candidates are
searched below it. The source describes the pilot as "large, subjectively chosen"; 4 is
`kequate`'s value (the upper end of its search interval). Without the bound the criterion has
its global minimum at the largest bandwidth for short tests (the 9-point anchor of the
reference data).

**Decision**: `"cross_validation"` is `kequate`'s criterion (`CV = TRUE`), named after it. It is
not the likelihood cross-validation of Liang & von Davier (2014), which splits the sample at
random into two halves and repeats; the papers were not available for this work and the
formulas above are taken from Wallin, Häggström & Wiberg (2021) and the `kequate` source, which
is recorded here as a limit of the verification.

**Decision**: the SEE treats the selected bandwidth as fixed for every rule, as the book does
for the penalty. Andersson & von Davier (2014) give a SEE for the rule of thumb that accounts
for $h$ being proportional to $\hat\sigma$; `kequate`'s version of it (`altopt = TRUE`) differs
from the derivative we obtain (§7), so there is no usable reference and it is not covered.

**Not covered**: the Epanechnikov and adaptive kernels of `SNSequate`; `kequate`'s
`"stdgaussian"` kernel; scale parameters of the logistic and uniform kernels; the bandwidth
rules for kernels other than the Gaussian; the likelihood cross-validation of Liang & von
Davier (2014); the SEE of Andersson & von Davier (2014) for a data-dependent bandwidth; the
rule of thumb for the counterbalanced design.

### 4.10 Small-sample methods (E8)

Three methods meant for samples too small for the methods above: nominal weights mean
equating, circle-arc equating and the synthetic function. The formulas were first taken from
Albano (2016) and then **checked against the original articles** (2026-12-30): Livingston & Kim
(2009) for circle-arc equating, Kim & Livingston (2010) for its two forms, and Babcock, Albano &
Raymond (2012) for the nominal weights method. Kim, von Davier & Haberman (2008) was not
available (see the synthetic function below). Anything that the articles do not state is marked
as a decision.

**Nominal weights mean equating** (NEAT; Babcock, Albano & Raymond, 2012; Albano, 2016, section "Nominal weights").
Mean equating in the synthetic population of §4.6 in which the regression slopes $\gamma$ of the
Tucker method are replaced by ratios of test lengths,

$$\gamma_1 = \frac{K_X}{K_V}, \qquad \gamma_2 = \frac{K_Y}{K_V},$$

with $K_X$, $K_Y$, $K_V$ the numbers of items of X, Y and the anchor V. With
$\mu_s(X) = \mu_1(X) - w_2\gamma_1[\mu_1(V) - \mu_2(V)]$ and
$\mu_s(Y) = \mu_2(Y) + w_1\gamma_2[\mu_1(V) - \mu_2(V)]$ as in §4.6,

$$e_Y(x) = x - \mu_s(X) + \mu_s(Y).$$

No variance or covariance is estimated; the assumption is that total and anchor test measure
the same thing with the same difficulty per item. These are equations 11 to 15 of Babcock et
al. (2012), who propose the mean version only and say that the synthetic weights are usually
taken proportional to the sample sizes (the default of §4.6).

Babcock et al. (2012) write the method for an **internal anchor**: the anchor items are part of
both forms, $K_X$ and $K_Y$ count all items of a form including the anchor items, and the
derivation in their appendix rests on it (covariance of total and anchor score over the
variance of the anchor score $\approx K_X/K_V$). They do not treat an external anchor.
flexpyequate applies the same formula to whatever joint distributions it is given, so with an
external anchor the result goes beyond the article; whether to refuse that is an open question
for the owner.

**Decision**: `method=NominalWeights(n_items_x=K_X, n_items_y=K_Y, n_items_anchor=K_V)` (§5);
`method="nominal_weights"` is short for `NominalWeights()`. The three numbers are given together
or not at all. When they are not given each is taken as the number of score steps
$(\text{highest} - \text{lowest possible score})/\delta$ of the scale, which is the number of
items for number-right scores $0, 1, \dots, K$. A `ScoreDistribution` does not know how many
items produced it, so for any other scoring the numbers must be given.

**Decision**: only the mean version. `equate` also offers a linear version (the synthetic
standard deviations of §4.6 with the nominal $\gamma$); it is not what Babcock et al. (2012)
proposed and is not covered.

**Circle-arc equating** (Livingston & Kim, 2009; Kim & Livingston, 2010; Albano, 2016, section
"Circle-arc functions"). Livingston & Kim (2009, pp. 334–336) give the formulas of the
simplified form below ($L(x)$, $y^* = y - L(x)$, $x_c$, $y_c$, $r$ and the rule for the sign);
they mention using the circle through the three points itself only as a possibility. The names
"symmetric" and "simplified" are those of Kim & Livingston (2010, p. 287), who identify the two
with Method 1 and Method 2 of the ETS report of Livingston & Kim (2008). The symmetric formulas
below are derived here from that definition, the circle through the three points. The equating
function is an arc of a circle through three points: a low point $(x_L, y_L)$ and a high point
$(x_H, y_H)$ fixed in advance, and a middle point $(x_M, y_M)$ estimated from the data. Let

$$\ell(x) = y_L + \frac{y_H - y_L}{x_H - x_L}\,(x - x_L)$$

be the line through the two end points.

*Symmetric* circle-arc: the circle through the three points. Its center $(x_c, y_c)$ solves

$$2(x_L - x_H)\,x_c + 2(y_L - y_H)\,y_c = x_L^2 - x_H^2 + y_L^2 - y_H^2,$$

$$2(x_M - x_H)\,x_c + 2(y_M - y_H)\,y_c = x_M^2 - x_H^2 + y_M^2 - y_H^2,$$

its radius is $r = \sqrt{(x_c - x_L)^2 + (y_c - y_L)^2}$, and

$$e_Y(x) = y_c \pm \sqrt{r^2 - (x - x_c)^2},$$

with $+$ when $y_M > \ell(x_M)$ and $-$ when $y_M < \ell(x_M)$.

*Simplified* circle-arc: the line $\ell$ plus an arc through $(x_L, 0)$, $(x_M, y_M^*)$ and
$(x_H, 0)$, where $y_M^* = y_M - \ell(x_M)$. The center of that circle is

$$x_c^* = \frac{x_H^2 - x_L^2}{2(x_H - x_L)}, \qquad
y_c^* = \frac{x_L^2 (x_H - x_M) - (x_M^2 + y_M^{*2})(x_H - x_L) + x_H^2 (x_M - x_L)}
{2\,y_M^* (x_L - x_H)},$$

its radius is $r^* = \sqrt{(x_c^* - x_L)^2 + y_c^{*2}}$, and

$$e_Y(x) = \ell(x) + y_c^* \pm \sqrt{r^{*2} - (x - x_c^*)^2},$$

with the sign of $y_M^*$.

*Middle point.* Equivalent groups and single group: $(\mu_X, \mu_Y)$, that is, mean equating at
the mean of X. With an anchor test Livingston & Kim (2009, p. 336) propose chained linear
equating of the mean of the new form, $y_M = \mu_2(Y) + \frac{\sigma_2(Y)}{\sigma_2(V)}
[\mu_1(V) - \mu_2(V)]$: `CircleArc(midpoint="chained_linear")`. The other choices are those of Albano
(2016, sections "Methods for the circle-arc function" and "Chained linear equating"):

| `midpoint` | $(x_M, y_M)$ |
|---|---|
| `"nominal_weights"`, `"tucker"`, `"levine_observed"`, `"braun_holland"` | $(\mu_s(X), \mu_s(Y))$, the synthetic means of that method (§4.6 and above) |
| `"chained_mean"` | $(\mu_1(X),\ \mu_2(Y) + \mu_1(V) - \mu_2(V))$ |
| `"chained_linear"` | $\bigl(\mu_1(X),\ \mu_2(Y) + \frac{\sigma_2(Y)}{\sigma_2(V)}[\mu_1(V) - \mu_2(V)]\bigr)$ |

**Decision**: `method=CircleArc(arc=..., midpoint=..., low_point=..., high_point=...)` (§5);
`method="circle_arc"` is short for `CircleArc()`. `arc="simplified"` (default) or `"symmetric"`.
`midpoint` is one of the strings of the table above or a `NominalWeights` object carrying the
numbers of items (`"nominal_weights"` is short for `NominalWeights()`). The
simplified form is the one that Livingston & Kim (2009) propose, Kim & Livingston (2010) report
that the two differ very little in accuracy, with the simplified form slightly better, and it
is the default of `equate`.

**Decision**: an arc that does not pass through its end points is an error. Both formulas take
one half of a circle ($y_c \pm \sqrt{\cdot}$), and that half contains both end points only if
the middle point is not too far from $\ell$:

- simplified: $(x_M - x_c^*)^2 + y_M^{*2} \le (x_H - x_L)^2/4$, that is, $(x_M, y_M^*)$ lies
  within the circle whose diameter is the chord from $(x_L, 0)$ to $(x_H, 0)$. Equivalently the
  center lies beyond the chord, $\pm y_c^* \le 0$;
- symmetric: $\pm(y_L - y_c) \ge 0$ and $\pm(y_H - y_c) \ge 0$.

Otherwise the formula returns a curve that misses one or both end points (at $x_L$ it gives
$2y_c - y_L$ instead of $y_L$). The articles do not mention the condition and `equate`
returns that curve; here `SpecificationError` is raised (and a bootstrap sample in which it
happens is left out, with a `SparseDataWarning`). With real test data the middle point is close
to $\ell$ and the condition holds by a wide margin.

**Decision**: the end points default to the lowest and highest possible scores,
$(x_1, y_1)$ and $(x_J, y_K)$. `CircleArc(low_point=(x, y), high_point=(x, y))` overrides them.
$x_L < x_M < x_H$ is required. In Livingston & Kim (2009) the high point is the highest possible
score and the low point is the lowest *meaningful* score, for a multiple-choice test the score
expected by chance; **their recommendation is therefore `low_point=(chance score on X, chance
score on Y)`**. Defaulting the low point to the lowest possible score follows `equate` and is a
decision made here, because a `ScoreDistribution` does not know the chance score.

**Decision**: scores below the low point are equated by the line that joins the lowest possible
scores $(x_1, y_1)$ to the low point,

$$e_Y(x) = y_1 + \frac{y_L - y_1}{x_L - x_1}\,(x - x_1), \qquad x < x_L,$$

as Livingston & Kim (2009, p. 332) prescribe ("connect the lower end of the arc to the point
representing the minimum possible scores on the two forms by a line segment"). Scores above the
high point are equated by the line that joins the high point to the highest possible scores
$(x_J, y_K)$. **The article has no such case** (its high point is always the highest possible
score); the rule is chosen here by symmetry. Both are continuous at the end points, and the
standard errors are zero there because all four points are fixed. If an end point is given
outside the score scale there is nothing to join it to and $\ell$ is continued. `equate`
continues $\ell$ on both sides instead (§7, known differences).

**Decision**: when the middle point lies on $\ell$ (to within $10^{-12}$ times the larger of
$1$ and $|y_H - y_L|$) the circle degenerates and the equating function is $\ell$ itself.

**Decision**: the simplified arc is evaluated as
$\pm\,(h^2 - d^2)\big/\bigl(\sqrt{r^{*2} - d^2} + |y_c^*|\bigr)$ with $h = (x_H - x_L)/2$ and
$d = x - x_c^*$. Under the condition above this equals $y_c^* \pm \sqrt{r^{*2} - d^2}$, because
$r^{*2} - y_c^{*2} = h^2$, and it avoids subtracting two numbers of size $h^2/(2|y_M^*|)$.

**Decision**: with an anchor test there is no default `midpoint`; the methods give different
middle points and the choice should be visible in the call. The proposal of Livingston & Kim
(2009) is `"chained_linear"`. Without an anchor test the middle point is the pair of means and
a `midpoint` is refused. A Levine middle point needs the kind of anchor:
`midpoint=LevineObserved(anchor=...)` (§5.1), and `synthetic_weight` applies as in §4.6. `ddof` has no effect on
any middle point (the variances enter as ratios within one population only).

**Synthetic function** (Kim, von Davier & Haberman, 2008; the composite function of Albano,
2016, section "Composite functions", with the identity as one of two components). **The
original article was not available and has not been checked.** The formula agrees with the
secondary descriptions: Babcock et al. (2012, eq. 10), $\mathrm{Syn} = w\,e + (1 - w)\,
\mathrm{ID}$, and Livingston & Kim (2009, Table 1), the average of chained linear equating and
the identity. Note the direction of the weight: `identity_weight` $w_I$ is the weight of the
identity, Babcock et al.'s $w$ is the weight of the equating function, $w = 1 - w_I$. A
weighted average of an equating function and the identity,

$$e_Y^{\,syn}(x) = (1 - w_I)\,e_Y(x) + w_I\,x, \qquad 0 \le w_I \le 1.$$

For a linear method the result is again linear, with slope $(1 - w_I)\,b + w_I$ and intercept
$(1 - w_I)\,c$.

**Decision**: `identity_weight` ($w_I$) is an argument of `equate()` and combines with every
method, so that the bootstrap resamples the whole procedure. The name avoids "synthetic", which
`synthetic_weight` already uses for the synthetic population. `None` (default) means no
averaging; `0.0` gives the same equated scores.

**Decision**: the identity is $e(x) = x$, as in §4.2 ("treat equal observed scores as
equivalent", Babcock et al., 2012, p. 612). `equate`'s identity is the line through
the end points of the two scales and equals $x$ only when the scales coincide; that linking
version is not covered.

**Standard errors.** `standard_error="bootstrap"` works for the three methods (the end points,
the numbers of items and `identity_weight` are held fixed over the bootstrap samples).

**Decision**: analytic standard errors are offered as well. `equate` has none to compare with
and the articles contain no formula; they follow from the delta method of §4.8 applied to the
formulas above, and are validated against theory (§7, cases T1–T3). Livingston & Kim (2009,
p. 340) observe that the standard deviation of circle-arc equating over replications decreases
to zero towards the end points, which is the behavior of the formula below.

*Nominal weights.* With $c = w_2\gamma_1 + w_1\gamma_2$ constant, the equated score is linear
in four sample means,
$e_Y(x) = x - [\bar X_1 - c\,\bar V_1] + [\bar Y_2 - c\,\bar V_2]$, so its variance is exact
(given the variances) and the same at every score:

$$\mathrm{SE}^2 = \frac{\sigma_1^2(X) - 2c\,\sigma_1(X, V) + c^2\sigma_1^2(V)}{N_1}
+ \frac{\sigma_2^2(Y) - 2c\,\sigma_2(Y, V) + c^2\sigma_2^2(V)}{N_2}.$$

*Circle-arc.* The end points are fixed, so the arc depends on the data through the middle point
only:

$$\mathrm{SE}[\hat e_Y(x)]^2 = g(x)^\top \operatorname{Cov}(\hat x_M, \hat y_M)\, g(x),
\qquad g(x) = \Bigl(\frac{\partial e_Y(x)}{\partial x_M},
\frac{\partial e_Y(x)}{\partial y_M}\Bigr).$$

The derivative of the arc. Every circle through the two end points has its center at
$m + t\,n$, with $m$ the midpoint of the chord, $n$ a normal to it and $h$ half its length. A
point $P$ lies on the circle with parameter
$t = \psi(P) = (\lVert P - m\rVert^2 - h^2) / (2 (P - m)^\top n)$, and
$\nabla\psi(P) = (P - C)/((P - m)^\top n)$ with $C$ the center. The equated score is defined by
$\psi(x, e) = \psi(x_M, y_M)$, so for the symmetric arc, with $P = (x, e_Y(x))$ and
$M = (x_M, y_M)$,

$$g(x) = \frac{(P - m)^\top n}{(M - m)^\top n}\;\frac{M - C}{e_Y(x) - y_c}.$$

For the simplified arc the same holds for the points $(x_L, 0)$, $(x_M, y_M^*)$, $(x_H, 0)$:
with $s = e_Y(x) - \ell(x)$ and $b_\ell$ the slope of $\ell$,

$$\frac{\partial e}{\partial y_M} = \frac{s}{s - y_c^*}\,\frac{y_M^* - y_c^*}{y_M^*}, \qquad
\frac{\partial e}{\partial x_M} = \frac{s}{s - y_c^*}\,\frac{x_M - x_c^*}{y_M^*}
- b_\ell\,\frac{\partial e}{\partial y_M}.$$

When the middle point lies on $\ell$, both have the limit
$\partial e/\partial y_M = (x_H - x)(x - x_L)/[(x_H - x_M)(x_M - x_L)]$ and
$\partial e/\partial x_M = -b_\ell\,\partial e/\partial y_M$. At the end points and outside them
$g = 0$: the standard error is zero there, as it must be for fixed points. At $x = x_M$,
$g = (-e_Y'(x_M), 1)$.

The covariance matrix of the middle point:

| Design, `midpoint` | $\operatorname{Cov}(\hat x_M, \hat y_M)$ |
|---|---|
| Equivalent groups | $\operatorname{diag}(\sigma_X^2/N_X,\ \sigma_Y^2/N_Y)$ |
| Single group | $\frac{1}{N}\begin{pmatrix}\sigma_X^2 & \sigma_{XY}\\ \sigma_{XY} & \sigma_Y^2\end{pmatrix}$ |
| `"nominal_weights"`, `"chained_mean"` | $G\,\Omega\,G^\top$ with $\Omega$ of §4.8; the point is linear in the means, so this is exact |
| `"tucker"`, `"levine_observed"` | $G\,\Omega\,G^\top$ with $d\mu_s(X)$, $d\mu_s(Y)$ of §4.8 |
| `"chained_linear"` | $G\,\Omega\,G^\top$ with $dy_M = d\mu_2(Y) + \Delta_\mu\,dk + k\,d\Delta_\mu$, $k = \sigma_2(Y)/\sigma_2(V)$ |
| `"braun_holland"` | delta method on the cell probabilities as in §4.8, with $A_j = g_1(x)\,x_j$ and $B_k = g_2(x)\,y_k$ |

`"analytic_normal"` uses the normal-theory $\Omega$; it differs from `"analytic"` only for the
Tucker, Levine and chained linear middle points (the others depend on means only) and does not
exist for the Braun–Holland middle point.

*Synthetic function.* The identity is not estimated, so for every method that has an analytic
standard error

$$\mathrm{SE}[(1 - w_I)\,\hat e_Y(x) + w_I x] = (1 - w_I)\,\mathrm{SE}[\hat e_Y(x)].$$

**Not covered**: the linear version of the nominal weights method; multiple anchor tests;
`equate`'s general linear function; the symmetric weights of Holland & Strawderman (2011) for
averages of linear functions; averages of more than one equating function with the identity
(planned with the composite functions of E10); the alternative middle point of Livingston & Kim
(2009, p. 337) for a new-form sample that is larger than the reference-form sample ($y_M$ the
mean of the reference form, $x_M$ by chained linear equating). These were left out of E8 as a
matter of scope, not for want of an R reference. A
frequency-estimation middle point is not a separate option: its synthetic means are those of
`"braun_holland"`.

### 4.11 Choice of the log-linear model and fit diagnostics (E9)

Additions to §4.4. Observed frequencies $n_j$, fitted frequencies $m_j$, $N = \sum_j n_j$
examinees, $K$ cells, $p$ parameters (the terms and the intercept), Poisson log-likelihood
$\ell = \sum_j [n_j \log m_j - m_j - \log n_j!]$.

**Indicator terms.** A term $\beta_S\, 1\{x_j \in S\}$ for a set $S$ of possible scores is added
to the model of one score (Holland & Thayer, 2000: scores that are over- or under-represented,
for example the score 0 or the multiples of a number). The likelihood equations then also give
$\sum_{j \in S} m_j = \sum_{j \in S} n_j$; for a single score $S = \{x_s\}$ the fitted frequency
equals the observed one, $m_s = n_s$. The moments of §4.4 stay preserved.

**Decision**: `presmooth(x, indicators=[0, (5, 10, 15)])`: each element is one term, either a
score or a tuple of scores that share the term. Refused with `SpecificationError`: a score that
is not a possible score; a score in two terms; a set whose observed total is zero (the
maximum-likelihood estimate does not exist: $\beta_S \to -\infty$); terms that are linearly
dependent on the polynomial ones. Indicator terms are for one score only; for a joint
distribution (indicators of cells) they are not covered.

**Freeman–Tukey residuals.** $\mathrm{FT}_j = \sqrt{n_j} + \sqrt{n_j + 1} - \sqrt{4 m_j + 1}$,
approximately standard normal under the model (Holland & Thayer, 2000); the sum of their
squares is the Freeman–Tukey chi-square of §4.4. `LoglinearResult.freeman_tukey_residuals` has
the shape of the frequencies.

**Information criteria.**

$$\mathrm{AIC} = -2\ell + 2p, \qquad \mathrm{BIC} = -2\ell + p \log N, \qquad
\mathrm{CAIC} = -2\ell + p\,(1 + \log N)$$

(Akaike, 1974; Schwarz, 1978; Bozdogan, 1987), so $\mathrm{CAIC} = \mathrm{BIC} + p$.

**Decision** (owner, 2026-12-30): the sample size $N$ in the BIC and the CAIC is the number of
examinees, as in Liu & Kolen (2019, equations 2–4). R's `BIC()` on the Poisson `glm`, and with
it `equate`, uses the number of cells $K$ (§7, known differences); the BIC is compared with R
by rebuilding it from R's log-likelihood and number of parameters. The sample size is taken in
one place in the code (`_sample_size`).

**Decision**: the number of parameters $p$ counts the intercept: $p = C + 1$ for a polynomial
of degree $C$, plus one for every cross term and every indicator term. This is the $C + 1$ of
Liu & Kolen (2019) and the number of coefficients of R's `glm`.

**Decision**: the three criteria are returned in the form $-2\ell + \text{penalty}$, which for
the AIC is the value of R's `AIC()` (E2). Liu & Kolen (2019) write them as
$G^2 + \text{penalty}$: $\mathrm{AIC} = G^2 + 2(C + 1)$, $\mathrm{BIC} = G^2 + \log(N)(C + 1)$,
$\mathrm{CAIC} = G^2 + [1 + \log(N)](C + 1)$. Since $G^2 = 2(\ell_{\mathrm{sat}} - \ell)$ with
$\ell_{\mathrm{sat}} = \sum_j [n_j \log n_j - n_j - \log n_j!]$ the log-likelihood of the
saturated model, the two forms differ by $-2\ell_{\mathrm{sat}}$, which is the same for every
model of one observed distribution: the differences between models and the chosen model are
the same, the values are not. The literature form is `likelihood_ratio` plus the penalty, both
in the table. With the multinomial likelihood (given $N$) $\ell$ changes by a constant and $p$
by one for every model, which again changes no difference between models.

**Comparison of models.** `compare_presmoothing(models)` takes fitted models of the same observed
distribution and returns one row per model: $p$, the residual degrees of freedom $K - p$,
$G^2$, Pearson and Freeman–Tukey chi-squares, AIC, BIC, CAIC, and the likelihood-ratio test against
the model before it,

$$\Delta G^2_k = G^2_{k-1} - G^2_k, \qquad \Delta\mathrm{df}_k = p_k - p_{k-1}, \qquad
P_k = \Pr\bigl(\chi^2_{\Delta\mathrm{df}_k} > \Delta G^2_k\bigr).$$

The test is filled in only when model $k - 1$ is nested in model $k$ (the columns of its design
matrix lie in the span of those of model $k$, checked numerically) and $\Delta\mathrm{df}_k > 0$;
otherwise the three columns are NaN.

**Choice of a model.** `select_presmoothing(models, criterion=...)`:

- `"aic"`, `"bic"`, `"caic"`: the model with the smallest value; the first one on ties.
- `"likelihood_ratio"`: the models must be nested in the order given. The last model that is
  significantly better than the one before it, $\max\{k : P_k < \alpha\}$, and the first model
  if there is none: the smallest model after which no step is significant
  (the rule of `equate`). $\alpha$ is `significance_level`, the level of each single test
  (default 0.05).

The models are fitted by the caller (`[presmooth(x, degree=d) for d in range(1, 9)]`), so any
sequence can be compared: degrees, cross terms, indicator terms. The function does not refit.

**Conditional moments.** For a joint distribution with probabilities $p_{jk}$,
`BivariateScoreDistribution.conditional_moments(given="y")` gives for every score $y_k$ the
conditional distribution $p_{j|k} = p_{jk} / \sum_{j'} p_{j'k}$ of X: its total frequency, mean
$\mu_k = \sum_j p_{j|k} x_j$, variance $\sigma_k^2 = \sum_j p_{j|k} (x_j - \mu_k)^2$, skewness
$\sum_j p_{j|k} (x_j - \mu_k)^3 / \sigma_k^3$ and kurtosis $\sum_j p_{j|k} (x_j - \mu_k)^4 /
\sigma_k^4$ (the definitions of §4.1; 3 for a normal distribution); `given="x"` the same for Y
given every $x_j$. A bivariate model is checked by comparing the conditional moments of the
fitted distribution with those of the observed one (von Davier, Holland & Thayer, 2004).
A conditioning score with zero frequency gives NaN, and so do skewness and kurtosis when the
conditional variance is zero.

Not covered: the other columns of `equate`'s table (Cressie–Read, Goodman) as criteria;
automatic generation of sequences of bivariate models (`equate`'s `stepup` for two scores);
indicator terms for cells of a joint distribution; `SNSequate::gof`.

### 4.12 Evaluation of equating functions (E10)

**Bootstrap bias and root mean squared error.** With $\hat e_b(x)$ the equated scores of
bootstrap replication $b = 1, \dots, B$ (§4.8), $\bar e(x)$ their mean and $e^c(x)$ a criterion
function,

$$\mathrm{bias}(x) = \bar e(x) - e^c(x), \qquad
\mathrm{RMSE}(x) = \sqrt{\frac{1}{B} \sum_b \bigl[\hat e_b(x) - e^c(x)\bigr]^2}
= \sqrt{\mathrm{bias}(x)^2 + \frac{B - 1}{B}\,\mathrm{SE}_{boot}(x)^2} .$$

These are the values of R `equate::bootstrap(crit = )`. Albano (2016, appendix D) writes
$\mathrm{RMSE} = \sqrt{\mathrm{bias}^2 + \mathrm{SE}^2}$ with the standard error divided by $R$;
the package returns `se` with the divisor $R - 1$ (as §4.8) and the RMSE above, so the identity
holds with the factor $(B - 1)/B$.

**Decision**: `Bootstrap(rng=..., criterion=...)`; `criterion` is one value for every possible
score of form X (the `equated` scores of another method, or the true function in a
simulation). The result has `bootstrap_bias` and `bootstrap_rmse` next to `bootstrap_mean`.
**Decision** (owner, 2026-12-31): without a criterion the criterion is the function
estimated from the whole sample, so that `bootstrap_bias` is the bootstrap estimate of bias,
$\bar e(x) - \hat e(x)$ (Efron & Tibshirani, 1993; text not consulted), and the two fields are
always filled in. `equate` returns no bias without `crit`. `equate`'s summaries over the scores
(`summary()`: means and frequency-weighted means of the three errors) are not provided.

**Standard error of equating difference (SEED) of the traditional methods.** For two equating
functions estimated from the same samples,

$$\mathrm{SEED}(x) = \sqrt{\operatorname{Var}[\hat e_1(x) - \hat e_2(x)]}
= \sqrt{\operatorname{Var}[\hat e_1(x)] + \operatorname{Var}[\hat e_2(x)]
- 2 \operatorname{Cov}[\hat e_1(x), \hat e_2(x)]}$$

(von Davier, Holland & Thayer, 2004, for kernel equating, §4.5). Moses & Zhang (2011; read as
ETS RR-10-25, equation 7) give it for the traditional methods as the delta method on the
difference with one common covariance matrix: with $\delta$ the statistics both functions are
computed from and $\Sigma_\delta$ their covariance matrix,

$$\mathrm{SEED}(x)^2 = \Bigl[\frac{\partial e_1(x)}{\partial \delta} -
\frac{\partial e_2(x)}{\partial \delta}\Bigr] \Sigma_\delta
\Bigl[\frac{\partial e_1(x)}{\partial \delta} - \frac{\partial e_2(x)}{\partial \delta}\Bigr]^\top .$$

Three ways, by what the two methods depend on:

1. *Both are functions of the moments* (identity, mean, linear, Tucker, Levine observed and true
   score, chained linear, nominal weights, circle arc except with the Braun–Holland middle
   point): $\delta$ is the vector of means, variances and covariances of the design, and the
   gradients and $\Omega$ are those of §4.8 and §4.10. The normal-theory $\Omega$ gives
   `"analytic_normal"`.
2. *Equivalent groups, one of them equipercentile equating* (Moses & Zhang, 2011, tables 1–2):
   $\delta = (r, s)$, the score probabilities of X and Y, with
   $\Sigma_r = (D_r - r r^\top)/N_X$, $\Sigma_s = (D_s - s s^\top)/N_Y$. With $p = P(x_{j^*})$,
   $y_u = \min\{y_k : G(y_k) > p\}$ (the score in whose interval $e_Y(x_{j^*})$ lies) and
   $\delta_Y$ the increment of the Y scores,

   $$\frac{\partial e_Y(x_{j^*})}{\partial r_j} = \frac{\delta_Y}{s_u}
   \Bigl[1\{j < j^*\} + \tfrac12\, 1\{j = j^*\}\Bigr], \qquad
   \frac{\partial e_Y(x_{j^*})}{\partial s_k} = -\frac{\delta_Y}{s_u}
   \Bigl[1\{k < u\} + \frac{p - G(y_{u-1})}{s_u}\, 1\{k = u\}\Bigr],$$

   zero where $p$ is 0 or 1. The moment methods are mapped by the chain rule,
   $\partial\mu_X/\partial r_j = x_j$, $\partial\sigma_X^2/\partial r_j = c\,(x_j - \mu_X)^2$
   with $c = N/(N - \mathrm{ddof})$ (a constant added to a column of derivatives changes
   nothing, because $\Sigma_r 1 = 0$). Moses & Zhang print the derivatives of linear equating
   in another form; the ones used here are those of §4.8, and case 1 and case 2 are checked to
   agree for pairs of moment methods.
3. *Bootstrap*, for every pair and design: every bootstrap sample is equated with both methods;
   the SEED is the standard deviation (divisor $B - 1$) of the differences.

Case 1 outside equivalent groups (single group, anchor test) is the same delta method with the
gradients of this library; Moses & Zhang only state that their approach extends to those
designs. It is validated by theory (§7, T6).

**Finding.** With the derivatives of case 2 the variance of equipercentile equating is

$$\operatorname{Var}[\hat e_Y(x_{j^*})] \approx \frac{\delta_Y^2}{s_u^2} \Bigl\{
\frac{F(x_{j^*-1}) + r_{j^*}/4 - p^2}{N_X}
+ \frac{1}{N_Y}\Bigl[G(y_{u-1}) - p^2 + \frac{(p - G(y_{u-1}))^2}{s_u}\Bigr] \Bigr\},$$

which differs from Lord's (1982) formula of §4.8 in the term of form X only: Lord has
$p(1 - p)$, which is larger by $r_{j^*}/4$. In a simulation from a known population (7 scores,
$N = 2000$ per form, 20000 samples) the standard deviation of the equated scores agrees with
the expression above (for example 0.0668 against 0.0668) and is smaller than Lord's formula
(0.0723). The standard error of `equate(method="equipercentile", standard_error="analytic")`
stays Lord's formula, which is also what R `equate` returns (§7, Q9); the SEED of equipercentile
equating against the identity is therefore a little smaller than that standard error.
**Decision** (owner, 2026-12-31): the standard error of equating stays Lord's formula for now;
whether it changes to the delta method is decided in issue #15.

**Decision**: `standard_error_of_difference(x, y, methods=(m1, m2), standard_error="analytic" |
"analytic_normal" | Bootstrap(...))` takes the data and the two methods and returns the table
`score`, `difference` ($e_1 - e_2$), `seed`, as `KernelEquatingResult.standard_error_of_difference`
does. It takes the data rather than two results, because the result of `equate()` does not
keep the joint distributions, and because this guarantees that both functions come from the
same data. `ddof` and `synthetic_weight` apply to both methods; `identity_weight` is not
supported. Not available analytically: Braun–Holland, frequency estimation, chained
equipercentile equating, and equipercentile equating outside equivalent groups (bootstrap).

**Population invariance.** Dorans & Holland (2000; read as ETS RR-00-19, equations 2 and 3;
they link Y to X, here X is equated to Y). The population $P$ is partitioned into subpopulations
$P_j$ with weights $w_j$, $\sum_j w_j = 1$; $e_P$ is the equating function computed on $P$ and
$e_{P_j}$ the one computed on $P_j$, by any method. With $\sigma_{YP}$ the standard deviation
of Y in $P$,

$$\mathrm{RMSD}(x) = \frac{\sqrt{\sum_j w_j\,[e_{P_j}(x) - e_P(x)]^2}}{\sigma_{YP}}, \qquad
\mathrm{REMSD} = \frac{\sqrt{\sum_j w_j\, E_P\{[e_{P_j}(X) - e_P(X)]^2\}}}{\sigma_{YP}},$$

where $E_P$ averages over the distribution of X in $P$. For the parallel-linear case
$e_{P_j}(x) = \mu_{YP_j} + (\sigma_{YP}/\sigma_{XP})(x - \mu_{XP_j})$ (their theorem 2)

$$\mathrm{RMSD}(x) = \mathrm{REMSD} = \sqrt{\sum_j w_j \Bigl[\frac{\mu_{YP_j} - \mu_{YP}}{\sigma_{YP}}
- \frac{\mu_{XP_j} - \mu_{XP}}{\sigma_{XP}}\Bigr]^2},$$

and for two subpopulations $\sqrt{w_1 w_2}\,\bigl|(\mu_{YP_1} - \mu_{YP_2})/\sigma_{YP} -
(\mu_{XP_1} - \mu_{XP_2})/\sigma_{XP}\bigr|$; both serve as theoretical values in the tests.

**Decision**: `population_invariance(total, subgroups, weights=None, ddof=0)`: `total` and
`subgroups` are results of `equate()` or `kernel_equate()` with the same possible scores of
form X; $E_P$ uses `total.x` and $\sigma_{YP}$ is `total.y.sd(ddof=ddof)`. **Decision** (owner,
2026-12-31): the default weights are proportional to the numbers of examinees of
form X in the subgroups (Dorans & Holland define $w_j$ as the proportion of $P$ in $P_j$).
Only equivalent groups and a single group, where `x` and `y` of the result are the
distributions in $P$. For an anchor test the choice of the population and of $\sigma_{YP}$ is
treated by von Davier, Holland & Thayer (2004b), which was not consulted: refused with
`SpecificationError`. Their MAXD and EMAXD, and the alternative with $E_{P_j}$, are not
provided. Dorans & Holland give no threshold for a difference that matters.

**Weighted averages and chains of equating functions.** A weighted average (Albano, 2016,
equation 31) and a chain through intermediate forms (composition):

$$\mathrm{avg}_Y(x) = \sum_h w_h\, e_h(x), \qquad
\mathrm{chain}_Z(x) = e_{Z \leftarrow Y}\bigl(e_{Y \leftarrow X}(x)\bigr) .$$

A linear average or chain of linear functions has slope $\sum_h w_h b_h$ and intercept
$\sum_h w_h c_h$, respectively slope $b_2 b_1$ and intercept $c_2 + b_2 c_1$. The synthetic
function of §4.10 is the average of a method with the identity.

**Decision**: `average_equatings(functions, weights=None)` and `compose_equatings(links)` return
a `CompositeEquatingResult` (`kind`, `components`, `weights`, `scores`, `equated`, `slope`,
`intercept`, `transform()`, `table`). The components are results of `equate()`,
`kernel_equate()` or composites. The weights are non-negative and sum to 1 (default: equal;
`equate::composite` does not check the sum). In an average all components have the same
possible scores of form X; in a chain the scores of form Y of each link are the scores of form
X of the next. A chain evaluates each link at the equated scores of the one before, with
`transform()`. No standard errors: the components may come from different data, and a
bootstrap would need the data of every component.

Not covered: the symmetric average of Holland & Strawderman (2011). Albano (2016, equation 32)
gives only the weights for linear functions, $W_h \propto w_h (1 + a_h^p)^{-1/p}$, and refers
to the chapter for the meaning of $p$; the chapter was not available. Standard errors of
composites. Bootstrap of a chain or an average.

### 4.13 Kernel equating with covariates (E11)

Sources. Wiberg & Bränberg (2015), read as the full text at PubMed Central (PMC5978600; the
equation numbers below count the display equations of that version, which has no page numbers).
Andersson, Bränberg & Wiberg (2013), read as the published PDF. Bränberg & Wiberg (2011) was not
obtained and is not used.

**Design** (Wiberg & Bränberg, 2015). Form X is observed in a sample from population $P$ and
form Y in a sample from $Q$; there is no anchor test. For every examinee a vector of $D$
discrete covariates is observed; $v_l$, $l = 1, \dots, L$, are all combinations of their values.
With $p_{jl} = P(X = x_j, V = v_l \mid P)$ and $q_{kl} = P(Y = y_k, V = v_l \mid Q)$, the two
tables of counts are independent multinomial samples. The target population is
$T = wP + (1 - w)Q$ and (eqs. 2–3)

$$
r_j = w\, r_{Pj} + (1 - w)\, r_{Qj}, \qquad s_k = w\, s_{Pk} + (1 - w)\, s_{Qk} .
$$

$r_{Pj} = \sum_l p_{jl}$ and $s_{Qk} = \sum_l q_{kl}$ are observed (eq. 4). Assuming that the
conditional distribution of X given $V$, and of Y given $V$, is the same in both populations
(the assumption of post-stratification equating with the covariates in place of the anchor
score), eq. 5 is

$$
r_{Qj} = \sum_l \frac{p_{jl}}{t_{Pl}}\, t_{Ql}, \qquad
s_{Pk} = \sum_l \frac{q_{kl}}{t_{Ql}}\, t_{Pl}, \qquad
t_{Pl} = \sum_j p_{jl}, \quad t_{Ql} = \sum_k q_{kl},
$$

so that the design function (eq. 13) is that of post-stratification (§4.5) with the covariate
combinations as columns:

$$
r = \sum_l \Bigl[w + (1 - w)\frac{t_{Ql}}{t_{Pl}}\Bigr] p_l, \qquad
s = \sum_l \Bigl[(1 - w) + w\frac{t_{Pl}}{t_{Ql}}\Bigr] q_l .
$$

Continuization, bandwidths, the equating function and the standard error
$\lVert J_{e_Y} J_{DF} C \rVert$ (eqs. 6–11, 14–16) are those of §4.5. The paper writes the
Jacobian of the design function in block form only; its entries are the derivatives of the
display above, which §4.5 already gives. The paper uses the Gaussian kernel; Andersson et al.
(2013, section 4.3) run the design with the logistic and the uniform kernel as well, and the
derivation does not depend on the kernel.

**Presmoothing** (eq. 1): $\log p_{jl} = \alpha_P + u_{Pjl}^\top \beta_P$ with known vectors
$u_{Pjl}$, fitted by maximum likelihood; likewise for $Q$. The examples of both papers use powers
of the score, powers of an ordered covariate, indicator (factor) terms of a nominal covariate,
and products of these. The polynomial model of `presmooth()` covers the first two only.

**Decision** (owner, 2026-12-31): the input of the design is the same as for the anchor-test
designs, two joint
distributions (or their log-linear fits) whose second variable is the **index of the covariate
combination**, $0, \dots, L - 1$, the same coding in both samples. The index is a label: its
order and spacing have no meaning, and nothing in the design uses them.
`kernel_equate(x, y, design="covariates", synthetic_weight=w)` computes the display above;
`KernelEquatingResult.design` is `"covariates"`, and `anchor_distributions` is `None`. The
computation is the one of `"post_stratification"`; the name states what the second variable is.
All kernels, bandwidth rules and `linear=True` apply as in §4.5 and §4.9. A helper that numbers
the combinations is not added; it is considered together with input per examinee.

**Decision** (owner, 2026-12-31): the default is $w = N_P / (N_P + N_Q)$, as for
post-stratification. `kequate("NEC")` has no weight argument and uses $w = 1/2$ (§7, known differences);
`synthetic_weight=0.5` gives its values.

**Decision**: `presmooth()` of a joint distribution takes `additional_terms`, a mapping from a
name to an array of shape `(n_x_scores, n_y_scores)` with the value of the term in every cell.
The columns are appended to the design matrix as given (not rescaled). With them the second
element of `degree` may be 0 (no powers of the second variable, which for a covariate index
would be meaningless), and `cross_terms` may be empty. Factor terms and their products with
powers of the score are built by the caller. The design matrix with the intercept must have full
column rank, else `SpecificationError` (the parameters would not be identified); a name that
repeats one of the polynomial terms is refused.

**Condition**: every covariate combination with positive probability in one population needs
positive probability in the other (the display divides by $t_{Pl}$ and $t_{Ql}$); otherwise
`SpecificationError`, as for post-stratification. The papers give no rule for such cells;
presmoothing makes all fitted probabilities positive. A combination that was observed in
neither sample is left out.

**Decision** (owner, 2026-12-31): the design names of `kernel_equate()` are not unified with
those of `equate()` in E11 (§5.1, §8). Renaming them would break the public API, and
`"chained"`, `"post_stratification"` and `"covariates"` name a design together with a method,
which the names of `equate()` do not. If the names are unified, it is done in a separate change
with a deprecation period; it is not urgent.

Not covered. The Epanechnikov kernel and adaptive kernels (§8), which are added once the
original sources are available (owner, 2026-12-31): the formulas are in the online
appendix of Cid & von Davier (2015) and in González & von Davier (2017), neither of which could
be obtained; the main text of Cid & von Davier (read at PubMed Central, PMC5978534) describes
both in words only and applies them as density estimators with Silverman's bandwidth, not as a
continuization with $a_X$. Chained equating with covariates and the combination of an anchor
test with covariates (mentioned by Wiberg & Bränberg as further work). Covariates in the
traditional methods of `equate()`. Raw data per examinee as input.

### 4.14 Presmoothing with the four-parameter beta binomial model (E12)

Source read: Hanson (1991), ACT Research Report 91-5, the scan at ERIC (ED344945), equations
1–24 (pp. 1–8 of the report). Hanson restates Lord (1965), whose equations 5, 37 and 39 are
cited through Hanson's equations 3, 8 and 4; Lord (1965) itself was not read.

**Model** (eqs. 1–3). A number-correct score $X \in \{0, \dots, K\}$ on $K$ dichotomous items
has

$$
\Pr(X = i) = \int_l^u \Pr(X = i \mid \tau, k)\, g(\tau \mid \alpha, \beta, l, u)\, d\tau,
\qquad
g(\tau \mid \alpha, \beta, l, u) =
\frac{(\tau - l)^{\alpha - 1} (u - \tau)^{\beta - 1}}{(u - l)^{\alpha + \beta - 1} B(\alpha, \beta)},
$$

with $\tau$ the proportion-correct true score, $\alpha, \beta > 0$ and $0 \le l < u \le 1$. The
conditional distribution is Lord's two-term approximation to the compound binomial,

$$
\Pr(X = i \mid \tau, k) = p(i \mid K, \tau)
- k \tau (1 - \tau) \bigl[p(i \mid K - 2, \tau) - 2 p(i - 1 \mid K - 2, \tau)
+ p(i - 2 \mid K - 2, \tau)\bigr],
$$

where $p(\cdot \mid n, \tau)$ is the binomial probability function; $k = 0$ is the binomial
(the beta binomial model in the narrow sense).

**Lord's $k$ from a reliability** (eqs. 5–6). With $\mu_x$, $\sigma_x^2$ the mean and variance
of the observed score and $\sigma_e^2 = \sigma_x^2 (1 - \rho)$ the average error variance,

$$
k = \frac{K \bigl[(K - 1)(\sigma_x^2 - \sigma_e^2) - K \sigma_x^2 + \mu_x (K - \mu_x)\bigr]}
{2 \bigl[\mu_x (K - \mu_x) - (\sigma_x^2 - \sigma_e^2)\bigr]} .
$$

**True-score moments** (eqs. 7–8). With $\mu_{[i]x} = E[X (X - 1) \cdots (X - i + 1)]$ the
factorial moments of the observed score and $j^{[l]} = j (j - 1) \cdots (j - l + 1)$, the
moments about zero of $\tau$ are

$$
\mu'_{1\tau} = \frac{\mu_{[1]x}}{K}, \qquad
\mu'_{i\tau} = \frac{\mu_{[i]x} / (K - 2)^{[i - 2]} + k\, i^{[2]} \mu'_{(i - 1)\tau}}
{K (K - 1) + k\, i^{[2]}}, \quad i \ge 2 .
$$

The report prints the factorial moment as $E[X (X + 1) \cdots (X + i - 1)]$. That is a misprint:
with $k = 0$ the binomial gives $E[X^{[i]} \mid \tau] = K^{[i]} \tau^i$, which is equation 8
only for the descending product, and the test of T10 (§7) confirms the descending product for
$k > 0$ as well.

**Four moments** (eqs. 9–13). With $\mu_{2\tau}$ the variance, $\gamma_3$ the skewness and
$\gamma_4$ the kurtosis of $\tau$ computed from the moments above,

$$
r = \frac{6 (\gamma_4 - \gamma_3^2 - 1)}{6 + 3 \gamma_3^2 - 2 \gamma_4}, \qquad
\{\alpha, \beta\} = \frac{r}{2} \Bigl(1 \pm
\sqrt{1 - \frac{24 (r + 1)}{(r + 2)(r + 3) \gamma_4 - 3 (r - 6)(r + 1)}}\Bigr),
$$

the larger root being $\beta$ when $\gamma_3 > 0$ and $\alpha$ otherwise, and

$$
l = \mu'_{1\tau} - \alpha \sqrt{\frac{\mu_{2\tau} (\alpha + \beta + 1)}{\alpha \beta}}, \qquad
u = \mu'_{1\tau} + \beta \sqrt{\frac{\mu_{2\tau} (\alpha + \beta + 1)}{\alpha \beta}} .
$$

**Decision** (implementation; issue #17). The expression under the square root is computed as

$$
\frac{(r + 2)^2 \gamma_3^2}{16 (r + 1) + (r + 2)^2 \gamma_3^2},
$$

which is the same rational function of $\gamma_3^2$ and $\gamma_4$ as the printed one.
[inference] For a beta distribution $\gamma_3^2 = 4 (\beta - \alpha)^2 (r + 1) / [(r + 2)^2
\alpha \beta]$ with $r = \alpha + \beta$, and the printed expression equals
$1 - 4 \alpha \beta / r^2 = (\beta - \alpha)^2 / r^2$; eliminating $\alpha \beta$ gives the form
above. The identity was checked in exact rational arithmetic at 20,000 points, and a test
compares the two forms. The reason is rounding: for a symmetric true-score distribution
($\gamma_3 = 0$, $\alpha = \beta$) the printed expression is exactly 0 in theory and is
computed as 1 minus a number next to 1, which gave values between $-9 \times 10^{-16}$ and
$7 \times 10^{-16}$; with a negative value the solution was taken not to exist, so that the same
data were fitted with four moments on one machine and with three on another. The form above has
no cancellation and is not negative for $r > -1$, so no tolerance is needed. The other
conditions ($l \ge 0$, $u \le 1$, $\alpha > 0$, $\beta > 0$) are kept exact, without a
tolerance: at such a border the three-moment solution with $l = 0$ or $u = 1$ is a candidate
and the fitted distribution changes continuously, only `n_moments_fitted` changes.
**Decision** (owner, 2026-12-31): this is left as it is. For a distribution whose four-moment
solution has $l = 0$ or $u = 1$ exactly, `n_moments_fitted` can be 4 on one machine and 3 on
another, with the same fitted distribution (difference of the probabilities below $10^{-7}$,
tested); stopping it would need a tolerance. The docstring and the reference say so.

**Decision** (near the binomial): a true-score variance up to $10^{-13} \mu'_{1\tau}$ is rounding
error and counts as not positive; without this, whether a binomial distribution was refused
depended on the machine. For $\alpha + \beta$ above about 1000 the quadrature below takes its nodes
and weights from the recurrence coefficients (Golub & Welsch, 1969), since the integral of the
weight function, by which `scipy.special.roots_jacobi` scales, overflows.

**Three moments** (eqs. 14–24). The solution above does not exist when the roots are not real,
and is invalid when $l < 0$, $u > 1$, $\alpha \le 0$ or $\beta \le 0$. Then the first three
moments are fitted for a given $l$:

$$
u = \frac{l \bigl(\mu_1'^2 \mu_2' - 2 \mu_2'^2 + \mu_1' \mu_3'\bigr)
+ \mu_1' \mu_2'^2 - 2 \mu_1'^2 \mu_3' + \mu_2' \mu_3'}
{l \bigl(2 \mu_1'^3 - 3 \mu_1' \mu_2' + \mu_3'\bigr)
+ 2 \mu_2'^2 - \mu_1'^2 \mu_2' - \mu_1' \mu_3'}
$$

(the subscript $\tau$ dropped; eq. 21), the same expression with $l$ and $u$ exchanged giving
$l$ for a given $u$ (eq. 24), and with $\tau^* = (\tau - l) / (u - l)$

$$
\alpha = \frac{\mu'_{1\tau^*} (\mu'_{1\tau^*} - \mu'_{2\tau^*})}{\mu'_{2\tau^*} - \mu'^2_{1\tau^*}},
\qquad
\beta = \frac{(1 - \mu'_{1\tau^*}) (\mu'_{1\tau^*} - \mu'_{2\tau^*})}
{\mu'_{2\tau^*} - \mu'^2_{1\tau^*}}
$$

(eq. 23). $l$ is chosen so that the kurtosis of the fitted true-score distribution (eq. 9) is
as close as possible to $\gamma_4$, among the values of $l$ with a valid solution. Hanson
computes the solutions with $l = 0$ and with $u = 1$, takes the better one, and then searches
$l > 0$ on a grid for a better one; the grid is not specified.

**Decision** (implementation; accepted by the owner, 2026-12-31): the search evaluates 1001 equally spaced values of $l$ in
$[0, \mu'_{1\tau})$, keeps those with a valid solution, refines the best one four times with a grid of 201 values
between its two neighbours, and returns the best of those values,
the solution with $l = 0$ and the solution with $u = 1$ (smallest squared difference of the
kurtoses; ties in that order). If no valid solution exists, `SpecificationError`.

**Fitted distribution.** Equation 1 with the estimates. The integrand is a polynomial of degree
$K$ in $\tau$ times the beta density, so Gauss–Jacobi quadrature with $\lfloor K / 2 \rfloor + 1$
nodes is exact; this replaces Hanson's equations 25–41 (a closed form of the same integral),
which were not used. The fitted frequencies are the probabilities times the observed total.

**Properties** (they follow from the equations and are tested, T10). With $k = 0$ and a valid
four-moment solution, the fitted distribution has the mean, variance, skewness and kurtosis of
the observed one; with the three-moment solution, the first three. The same holds for $k > 0$.
The two-term approximation can give negative probabilities for $k > 0$ (Hanson, p. 3 and
p. 14).

**Decision** (public API; owner, 2026-12-31):

```python
fit = fe.presmooth_beta_binomial(x, lord_k=0.0)  # or reliability=0.85
fit.distribution  # the presmoothed ScoreDistribution, passed to equate()
fit.alpha, fit.beta, fit.lower, fit.upper, fit.lord_k
fit.n_moments_fitted  # 4, or 3 when the four-moment solution is not valid
fit.true_score_moments  # mean, variance, skewness, kurtosis of the proportion-correct true score
fit.fit_statistics  # likelihood_ratio, pearson, freeman_tukey
```

- The possible scores must be $0, 1, \dots, K$ with $K \ge 4$ (number-correct scores);
  otherwise `SpecificationError`. $K$ is the highest possible score.
- `lord_k` and `reliability` are alternatives; `reliability` in $(0, 1]$ is converted by
  equation 6. The moments use the observed proportions (divisor $N$).
- `SpecificationError` if the estimated true-score variance is not positive (the observed
  variance does not exceed the binomial error variance), if no valid solution exists, or if a
  fitted probability is negative (possible only with $k > 0$; negative values within rounding
  error, $10^{-12}$, are set to zero). An argument that sets negative probabilities to zero and
  renormalises is not added for now (the moments would no longer be kept).
- The result is a separate class, `BetaBinomialResult`. It is not a `LoglinearResult`: the
  model is not log-linear, it is estimated by moments and not by maximum likelihood, and it has
  no C matrix. Therefore it is not accepted by `kernel_equate()`, `compare_presmoothing()` and
  `select_presmoothing()`; no degrees of freedom or information criteria are reported, because
  their reference distributions assume maximum likelihood.
- Standard errors: as for any presmoothed distribution passed to `equate()`, the analytic and
  bootstrap standard errors treat the fitted frequencies as observed (§4.8). A bootstrap that
  refits the model in every replication is not part of E12.

Not covered. The two-parameter beta binomial model ($l = 0$, $u = 1$; Lord & Novick, 1968, as
cited by Hanson et al., 1994), which `SNSequate::BB.smooth(nparm = 2)` fits: not in the plan
of §8. Classification consistency indexes (the second half of Hanson, 1991). Estimation of a
reliability. Bivariate strong true-score models.

Cubic-spline postsmoothing (§8) is not implemented, and is added once the original sources are
available. The method is that of Kolen (1984; also Kolen & Brennan, 2014, section 3.3), on the
smoothing spline of Reinsch (1967). None of the three could be obtained. What could be read,
Hanson, Zeng & Colton (1994, ACT Research Report 94-4, pp. 3–4) and Wang & Kolen (1994, ACT
Research Report 94-2), describes the procedure in words (a smoothing spline for X to Y, one
for Y to X with the same parameter, the average of the first and the inverse of the second,
linear interpolation at the extremes) and gives none of the formulas: the constraint with the
standard errors, the range of scores, the end points of the interpolation. *Equating Recipes*
(Brennan et al., 2009) refused the download.

### 4.15 Bayesian nonparametric equating: independent Dirichlet processes (E13)

Source: Karabatsos & Walker (2009), section 2.1 and Theorem 1 with its proof (appendix I). The
article was read by the owner's side, which supplied the formulas with the page images checked;
it was not read here. Statements are marked **[paper]** (in the article), **[inference]** (derived
here, not in the article) and **[not stated]** (the article is silent). The article's numerical
examples all belong to its bivariate Bernstein model, which is outside E13; there are no numbers
to compare the IDP model with. Hjort & Petrone (2007), which the article cites for the density of
the equating function, was not read and is not used.

**Model** [paper]. Scores $x_1, \dots, x_{n_X}$ and $y_1, \dots, y_{n_Y}$ of two independent
samples, with empirical distribution functions $\hat F_X$, $\hat F_Y$. Priors
$F_X \sim \mathrm{DP}(m_X, G_{0X})$ and $F_Y \sim \mathrm{DP}(m_Y, G_{0Y})$, independent;
$m > 0$ is the precision and $G_0$ the base distribution. For a set $A$,
$F(A) \sim \mathrm{Beta}(m G_0(A),\, m[1 - G_0(A)])$.

**Posterior** [paper]. $F(A) \mid \text{data} \sim \mathrm{Beta}\bigl(m G_0(A) + n \hat F(A),\;
m[1 - G_0(A)] + n[1 - \hat F(A)]\bigr)$, a Dirichlet distribution for a partition, and posterior
mean $(m G_0 + n \hat F) / (m + n)$. [inference] The posterior depends on the data through $n$
and $\hat F$ only, so the frequencies of the scores suffice. Write

$$
a_X(x) = m_X G_{0X}(x) + n_X \hat F_X(x), \qquad
b_X(x) = m_X [1 - G_{0X}(x)] + n_X [1 - \hat F_X(x)],
$$

and $a_Y(y)$, $b_Y(y)$ likewise; $F_X(x) \sim \mathrm{Beta}(a_X(x), b_X(x))$ and
$F_Y(y) \sim \mathrm{Beta}(a_Y(y), b_Y(y))$ are independent. The scores stay on their own scale
(whether the article rescales them to $[0, 1]$ for this model is [not stated]; the base
distributions of Theorem 1 are on the score scale).

**Equating function** $e_Y(x) = F_Y^{-1}(F_X(x))$. [paper]
$\Pr\bigl(e_Y(x) > y \mid F_X, \text{data}\bigr) = I_{F_X(x)}\bigl(a_Y(y), b_Y(y)\bigr)$, with $I$
the regularised incomplete beta function, and the point estimate is the mean of this
distribution. The article then gives a sampling procedure with point masses on the observed
scores of Y. [inference] That procedure is incomplete: for $m_Y > 0$ its probabilities sum to
less than 1, the rest being a continuous part that comes from $G_{0Y}$, and ties are excluded
by assumption. The displayed tail probability is that of the generalised inverse
$F_Y^{-1}(u) = \inf\{y : F_Y(y) \ge u\}$, for which $e_Y(x) > y \iff F_Y(y) < F_X(x)$.
Integrating over $F_X(x)$ gives the posterior distribution function

$$
H_x(y) = \Pr\bigl(e_Y(x) \le y \mid \text{data}\bigr)
= \Pr\bigl(B_Y \ge B_X\bigr)
= \int_0^1 \bigl[1 - I_u(a_Y(y), b_Y(y))\bigr]\, \beta\bigl(u; a_X(x), b_X(x)\bigr)\, du,
$$

with independent $B_X \sim \mathrm{Beta}(a_X(x), b_X(x))$ and $B_Y \sim \mathrm{Beta}(a_Y(y),
b_Y(y))$. $H_x$ is non-decreasing and right-continuous in $y$, with jumps at the observed scores
of Y and a continuous part elsewhere. The jump of the conditional distribution at an observed
score is the article's point mass (identity
$I_u(a, b + 1) - I_u(a + 1, b) = \beta(u; a + 1, b + 1) / (a + b + 1)$), which is tested (T11).

**Decision** (owner, 2026-12-31): the equating function is computed from $H_x$ by exact
integration, not by the article's sampling procedure. Returned are the posterior mean (the
article's point estimate), and as extensions that are not in the article the posterior median
and an equal-tailed credible interval:

$$
\bar e(x) = y_{\min} + \int_{y_{\min}}^{y_{\max}} [1 - H_x(y)]\, dy, \qquad
q_p(x) = \inf\{y : H_x(y) \ge p\} .
$$

**Decision** (implementation). The integral over $u$ is computed with 128 Gauss–Legendre nodes
on the probability scale of the narrower of the two beta distributions ($u = Q(p)$, the
integrand being the distribution function of the wider one); measured error below $10^{-7}$
(T11). Where $F_X(x)$ has its mean above 1/2 both variables are replaced by their complements,
and a quantile below $10^{-200}$ is taken from the leading term
$I_u(a, b) \approx u^a / (a B(a, b))$ on the logarithmic scale, so that distributions
concentrated at 0 or 1 (a score with nothing observed below or above it and little prior
probability there) do not underflow. [inference] At such a score, typically the highest or the
lowest one, the posterior depends on the tails of the two base distributions however small the
precisions are. Quantiles are found by bisection in $y$ (to $10^{-9}$). The mean is integrated piecewise
with 16 Gauss–Legendre nodes between break points: the possible scores of Y, the kinks of
$G_{0Y}$, and the quantiles of $e_Y(x)$ at 13 levels, so that $H_x$ varies little within a
piece. The range $[y_{\min}, y_{\max}]$ is the union of the range of the scores of Y and the
support of $G_{0Y}$; for a normal base it ends at the quantiles $10^{-12}$ and $1 - 10^{-12}$ of
$G_{0Y}$. Degenerate cases: if $a_Y(y) = 0$, $F_Y(y) = 0$ with probability 1 and $H_x(y) = 0$; if
$b_Y(y) = 0$, $H_x(y) = 1$. If $a_X(x) = 0$ or $b_X(x) = 0$ at a possible score of X, $F_X(x)$ is
0 or 1 with probability 1 and the equating function is not defined there:
`SpecificationError`.

**Decision** (owner, 2026-12-31): three properties of this implementation are accepted as they
are. (1) A score of X at which $F_X(x)$ is 0 or 1 with probability 1 is an error
(`SpecificationError`), for example with `UniformMixtureBase.from_distribution()` of a sample
whose lowest or highest possible score was not observed. (2) At the highest and the lowest
score the result depends on the tails of the base distributions, and with a normal base the
credible interval can extend beyond the range of the scores of Y; the result is not truncated
to that range, and the guide says so. (3) The computing time (about 4 s for 41 scores, longer
with large precisions; §7) is accepted.

**Theorem 1** [paper]. With $m_X, m_Y \to \infty$ and the base distributions set to those that a
method assumes, linear, mean and percentile-rank (equipercentile) equating are special cases:
$G_{0X} = N(\mu_X, \sigma_X^2)$ and $G_{0Y} = N(\mu_Y, \sigma_Y^2)$ for linear equating, the same
with $\sigma_X = \sigma_Y$ for mean equating, and for equipercentile equating the mixtures
$G_{0X} = \sum_k g_X(x^*_k)\, \mathrm{Uniform}(x^*_k - \tfrac12, x^*_k + \tfrac12)$ over the
possible scores (the printed weight $g_X(\cdot; \varphi(\theta))$ is read as $g_X(x^*_k)$,
[inference]). The proof shows only that the posterior concentrates on the base distributions;
where $\mu$, $\sigma$ and $g$ come from, the rate, and fixed $n$ are [not stated].
[inference] With $n$ fixed, $E[F_X(x) \mid \text{data}] - G_{0X}(x) = \tfrac{n}{m + n}
[\hat F_X(x) - G_{0X}(x)]$ and the posterior standard deviation is $O(m^{-1/2})$, so
$e_Y(x) \to G_{0Y}^{-1}(G_{0X}(x))$. The estimated classical functions are reproduced when the
base distributions are set from the samples (the prior then depends on the data); this is what
T11 tests against `equate()`. As $m \to 0$ the posterior is the Bayesian bootstrap of the
empirical distributions.

**Decision** (owner, 2026-12-31; public API). The precisions and the base distributions have no
defaults (the article gives none):

```python
result = fe.dirichlet_process_equate(
    x,
    y,
    precision_x=5.0,
    precision_y=5.0,
    base_x=fe.NormalBase(mean=20.0, sd=8.0),  # or fe.NormalBase.from_distribution(x)
    base_y=fe.UniformMixtureBase.from_distribution(y),
    credible_level=0.95,
)
result.scores, result.equated  # the possible scores of X and the posterior means (§4.17)
result.table  # score, equated (posterior mean), median, lower, upper
result.transform([10.0, 10.5])  # posterior mean at any score (§4.17)
result.posterior_cdf(score, values)  # H_x(y)
```

- `x`, `y`: `ScoreDistribution` (two independent samples; the only design).
- `NormalBase(mean, sd)`; `UniformMixtureBase(scores, probabilities)` with equally spaced
  scores, each component uniform on the score plus or minus half the increment (the article has
  consecutive integers). `from_distribution()` takes the moments (`ddof`) or the relative
  frequencies of a sample.
- The possible scores of X are equated. No random numbers are used.
- [inference] A score of Y with base probability 0 gives a flat piece of $G_{0Y}$; the
  generalised inverse then returns its lower end, which can differ from `equate()`'s
  equipercentile convention (the mean of the upper and lower percentile). The comparison of T11
  uses distributions with positive frequencies.

Not covered: the bivariate Bernstein polynomial model of the same article (its appendix II),
the joint posterior of the function at several scores, designs other than two independent
samples.

### 4.16 Bayesian nonparametric equating: the latent model (E13)

Source: Varas, González & Quintana (2020), main text (OnlineFirst version) and online appendix
(appendix G: the sampler), read by the owner's side, which supplied the formulas with equations
16–19, all steps of appendix G and the statements on the thresholds checked against the page
images; not read here. The marks [paper], [inference], [not stated] are as in §4.15.

**Model** [paper, eqs. 2, 6–15]. Equivalent groups; X and Y are fitted separately with the same
model. A score with categories $\delta_0 < \dots < \delta_C$ is the interval of a continuous
latent variable: $X_i = \delta_h \iff Z_i \in (\gamma_h, \gamma_{h+1}]$. The thresholds are fixed,
equally spaced between $\gamma_0 = -10$ and $\gamma_{C+1} = 10$ [inference:
$\gamma_k = -10 + 20k / (C + 1)$]. $Z$ has a truncated Dirichlet process mixture of normals with
$N = C + 1$ components:

$$
Z_i \mid K_i \sim N(\mu_{K_i}, 1 / s_{K_i}), \qquad \Pr(K_i = l) = p_l, \qquad
p_k = V_k \prod_{l < k} (1 - V_l), \quad V_l \sim \mathrm{Beta}(1, M),\ V_N = 1,
$$

$$
\mu_l \mid s_l \sim N(\lambda, \tau / s_l), \quad s_l \sim \mathrm{Gamma}(\alpha_0, \beta), \quad
\lambda \sim N(q_0, Q_0), \quad \tau \sim \mathrm{IG}(w_0, W_0), \quad
\beta \sim \mathrm{Gamma}(c_0, C_0), \quad M \sim \mathrm{Gamma}(a_0, b_0) .
$$

The parametrisation is [not stated]. [inference] The printed updates of $\tau$, $\lambda$ and
$\beta$ agree with one reading only, used here: the second argument of $N$ is a variance, the
article's $\sigma_l^2$ is a precision (written $s_l$ here), Gamma has shape and rate, IG shape and
scale. Hyperparameters [paper]: $\alpha_0 = 3$, $q_0 = 0$, $Q_0 = 49$, $w_0 = 3$, $W_0 = 49$,
$c_0 = 20$, $a_0 = 4$, $b_0 = 2$; $C_0$ is 2 in the model section and 10 in the application.

**Decision** (owner, 2026-12-31): in the likelihood, the sampler and the classification of
equation 19 the two outer thresholds are $\mp\infty$ (the article says $\mp\infty$ in one place
and $\mp 10$ in another; with $\mp 10$ the category probabilities do not sum to 1). The values
$\mp 10$ are used only to place the scores on the latent scale. Tests with different numbers of
categories are refused (`SpecificationError`; not treated in the article).
**Decision** (implementation): $C_0 = 2$ by default; all hyperparameters can be changed
(`LatentPrior`; its argument names are in §4.17).

**Sampler** (appendix G; blocked Gibbs sampler of Ishwaran & James, 2001). With $n_l$ the number
of observations in component $l$, $\bar z_l$ their mean and $SS_l$ their sum of squared
deviations:

1. $Z_i \sim N(\mu_{K_i}, 1 / s_{K_i})$ truncated to $(\gamma_{h_i}, \gamma_{h_i + 1}]$. [paper]
2. $\Pr(K_i = l) \propto p_l\, N(z_i \mid \mu_l, 1 / s_l)$. [paper]
3. $V_k \sim \mathrm{Beta}(1 + n_k,\ M + \sum_{l > k} n_l)$, $k < N$; $V_N = 1$. [paper]
4. Empty component: $s_l \sim \mathrm{Gamma}(\alpha_0, \beta)$, $\mu_l \sim N(\lambda, \tau / s_l)$
   [paper]. Occupied component, [inference] (corrections of the printed formulas):

$$
s_l \sim \mathrm{Gamma}\Bigl(\alpha_0 + \frac{n_l}{2},\
\beta + \frac{SS_l}{2} + \frac{n_l (\bar z_l - \lambda)^2}{2 (n_l \tau + 1)}\Bigr), \qquad
\mu_l \mid s_l \sim N\Bigl(\frac{\lambda / \tau + n_l \bar z_l}{n_l + 1 / \tau},\
\frac{1}{s_l (n_l + 1 / \tau)}\Bigr) .
$$

   The article prints the variance of $\mu_l$ as $\sigma_l^2 (n + 1/\tau)^{-1}$, which multiplies
   by the precision where it must divide, and a Gamma update with shape $(n + 1)/2 + \alpha_0$
   and rate $\beta + (n - 1) s^2 / 2 + \tfrac{n}{n + 1} (\bar z - \lambda)^2 / 2$, which mixes the
   update given $\mu$ (shape $\alpha_0 + (n + 1)/2$) with the update that integrates $\mu$ out
   (the rate, where $n / (n + 1)$ is right for $\tau = 1$ only). The mean of $\mu_l$ is as
   printed.
5. $\tau \sim \mathrm{IG}\bigl(w_0 + N/2,\ W_0 + \tfrac12 \sum_l s_l (\mu_l - \lambda)^2\bigr)$.
   [paper]
6. $\lambda \sim N(m, v)$, $v = (\sum_l s_l / \tau + 1 / Q_0)^{-1}$,
   $m = v\,(q_0 / Q_0 + \sum_l \mu_l s_l / \tau)$. [paper]
7. $\beta \sim \mathrm{Gamma}(c_0 + N \alpha_0,\ C_0 + \sum_l s_l)$. [paper]
8. $M \sim \mathrm{Gamma}\bigl(a_0 + N - 1,\ b_0 - \sum_{k < N} \log(1 - V_k)\bigr)$. [inference]
   The article prints $\log(1 - p_j)$ in the rate; the conditional distribution has $V_j$.

The sums of steps 5–7 run over all $N$ components. The conditional distributions of steps 3–8
are tested against numerical normalisation, the printed forms of steps 4 and 8 are shown not to
agree, and the whole sampler is tested with the joint-distribution test of Geweke (2004) (T12).

**From the draws to equated scores** [paper, eqs. 16–19]. For draw $t$,
$F_Z^{(t)}(z) = \sum_k p_k^{(t)} \Phi\bigl((z - \mu_k^{(t)}) \sqrt{s_k^{(t)}}\bigr)$ and
$\varphi^{(t)} = F_{Z_Y}^{-1(t)} \circ F_{Z_X}^{(t)}$, the draws of X and Y paired by their
index. A score of X is placed on the latent scale at $\delta^*_h$, and
$Z^*_{Y,h} = \{\varphi^{(t)}(\delta^*_h)\}_t$. The discrete equated score is the category of Y
whose interval holds most of these values (eq. 19); the SEE is their standard deviation; the
point estimate of the latent function is their mean, with a 95% HPD interval.

- [paper] $\delta^*_h = \Delta (\delta_h - \delta_0) + \gamma_0$ with
  $\Delta = (\gamma_C - \gamma_0) / (\delta_C - \delta_0)$, which is $\gamma_h$, the **left end**
  of the interval of score $h$. The article's simulation evaluates the true function at the
  **midpoint**. [inference] With the left end and equal latent distributions of X and Y,
  $\varphi(\gamma_h) = \gamma_h$ lies on the border between two categories of Y and equation 19
  is close to a coin toss (tested, T12).
  **Decision** (owner, 2026-12-31): the default is the midpoint,
  $\delta^*_h = (\gamma_h + \gamma_{h+1}) / 2$ with the finite $\mp 10$ at the ends;
  `position="left"` gives the printed form.
- **Decisions** (implementation; [not stated] in the article). The inverse of the mixture
  distribution function is found by bisection (to $10^{-10}$). Ties in equation 19 go to the
  lower category. The standard deviation has divisor $T - 1$. The HPD interval is the shortest
  interval that holds the given share of the draws. The equated scores need not be monotone in
  the score.
- The SEE of the article is on the latent scale, where one category is $20 / (C + 1)$ wide.
  **Decision** (owner, 2026-12-31; it replaces the earlier decision of the same day, which
  added a column `see_score` beside a latent `see`): the result has `see`, the SEE in units of
  the scores of Y (the latent SEE times the increment of the scores of Y over $20 / (C + 1)$),
  as `see` of the other results, and `latent_see`, the SEE of the article. `see` is an
  extension that is not in the article. The names of the quantities on the two scales are in
  §4.17.
- **Decision** (owner, 2026-12-31): `n_iterations=6000`, `n_burn_in=3000`, `thinning=5`,
  `n_chains=3` by default (the article's simulation: 60,000, 30,000, 25 and 3; its settings for
  the application and its starting values are [not stated]). The default is smaller so that an
  ordinary call takes tens of seconds, not minutes (measured in §7); the result reports, for every score, the
  potential scale reduction factor $\hat R$ (split chains) and the effective sample size of
  $\varphi(\delta^*_h)$ (Gelman et al., 2013, section 11.4–11.5: formulas from the book as
  commonly stated, text not consulted), and a `ConvergenceWarning` is issued when $\hat R > 1.1$.
  **Decision** (owner, 2026-12-31): the two diagnostics stay although the text of the book was
  not consulted; they are an extension that is not in the article, validated against values
  known from theory (independent draws, an AR(1) series; T12), and a caller who gets the warning
  raises the number of iterations.
  Starting values are drawn from the prior, with $Z$ at the midpoints of its intervals. Random
  numbers come from `rng`; chain $c$ of X and chain $c$ of Y are paired.

```python
result = fe.latent_equate(x, y, rng=1)  # prior=fe.LatentPrior(...), position="midpoint", ...
result.scores, result.equated  # the possible scores of X and their equated scores (§4.17)
result.table  # score, equated, see, latent_score, latent_equated, latent_see, latent_lower,
# latent_upper, r_hat, effective_sample_size
result.x_probabilities, result.y_probabilities  # posterior means of the category probabilities
```

Validation has no reference in R (`SNSequate::BNP.eq` on CRAN is an empty stub) and no numbers in
the article: theory, recovery of known latent distributions from simulated data, and
reproducibility with the same seed (T12).

Not covered: the model with covariates of González, Barrientos & Quintana (2015); different
numbers of categories; designs other than equivalent groups; estimation of the thresholds.

### 4.17 Names and result objects of the Bayesian nonparametric methods

**Decision** (owner, 2026-12-31): two irregularities of the public API of §4.15 and §4.16 are
removed before the first release that contains them, without a deprecation period (the two
methods have not been released). The names and the shape below were proposed by the
implementation and are **decided** (owner, 2026-12-31), with one change: the scale of `see`
in `LatentEquatingResult` (below).

**Names of the hyperparameters.** `LatentPrior` took the symbols of the article as argument
names, and three pairs differed only in the case of a letter (`q0`/`Q0`, `w0`/`W0`, `c0`/`C0`),
against PEP 8 and easy to mistype without an error. The new names are the parameter that the
prior belongs to, followed by the role of the hyperparameter:

| Argument | Symbol | Prior | Default |
|---|---|---|---|
| `precision_shape` | $\alpha_0$ | $s_l \sim \mathrm{Gamma}(\alpha_0, \beta)$, shape | 3 |
| `lambda_mean` | $q_0$ | $\lambda \sim N(q_0, Q_0)$, mean | 0 |
| `lambda_variance` | $Q_0$ | variance | 49 |
| `tau_shape` | $w_0$ | $\tau \sim \mathrm{IG}(w_0, W_0)$, shape | 3 |
| `tau_scale` | $W_0$ | scale | 49 |
| `beta_shape` | $c_0$ | $\beta \sim \mathrm{Gamma}(c_0, C_0)$, shape | 20 |
| `beta_rate` | $C_0$ | rate | 2 |
| `mass_shape` | $a_0$ | $M \sim \mathrm{Gamma}(a_0, b_0)$, shape | 4 |
| `mass_rate` | $b_0$ | rate | 2 |

The old names are not kept. The table is repeated in the docstring of `LatentPrior` and in the
reference.

**Shape of the results.** `EquatingResult`, `KernelEquatingResult` and
`CompositeEquatingResult` have the fields `scores` and `equated`, the method `transform()` and
the property `table`; the two results of §4.15 and §4.16 had only a field `table`. They get the
same members where the model defines them:

- `DirichletProcessEquatingResult`: fields `scores`, `equated` (the posterior mean, the point
  estimate of the article), `median`, `lower`, `upper`; `table` is a property built from them,
  with the same columns as before. `transform(values)` returns the posterior mean of
  $e_Y(x) = F_Y^{-1}(F_X(x))$ at any real $x$: the posterior of $F_X(x)$ is
  $\mathrm{Beta}(a_X(x), b_X(x))$ with $a_X(x) = m_X G_{0X}(x) + n_X \hat F_X(x)$ at every real
  $x$ (§4.15), so the function is defined by the model and at a possible score it equals
  `equated`. [inference] Between two possible scores $\hat F_X$ is constant and only $G_{0X}$
  moves, so the function is not the interpolation by percentile ranks of `EquatingResult`: it
  jumps at the observed scores of X and with a small precision it is nearly a step function.
  Outside the range of the scores it follows the base distribution; where
  $a_X(x) = 0$ or $b_X(x) = 0$ (for example below the support of a `UniformMixtureBase`) it is
  not defined and `SpecificationError` is raised. Every value costs one numerical integration
  (about 0.1 s).
- `LatentEquatingResult`: fields `scores`, `equated` (equation 19) and one field per column of
  the table; `table` is a property. **No `transform()`** (decided): the model is defined for
  the ordered categories, a value between two possible scores has no position on the latent
  scale in the article ([not stated]), and equation 19 returns a score of form Y, not a value
  between scores. A `transform()` that accepts only the possible scores of X and looks
  `equated` up was considered and is not added.
- **Scales in `LatentEquatingResult`** (decision of the owner, 2026-12-31). A name without a
  prefix is in units of the scores, as in the other results; a quantity on the latent scale
  has the prefix `latent_`:

  | Field (column of `table`) | Scale | Meaning |
  |---|---|---|
  | `scores` (`score`) | score | Possible scores of X |
  | `equated` | score | Equation 19 |
  | `see` | score | `latent_see` times the increment of the scores of Y over $20 / (C + 1)$; not in the article |
  | `latent_scores` (`latent_score`) | latent | $\delta^*_h$ |
  | `latent_equated` | latent | Mean of the draws of $\varphi(\delta^*_h)$ |
  | `latent_see` | latent | Standard deviation of the draws: the SEE of the article |
  | `latent_lower`, `latent_upper` | latent | HPD interval of $\varphi(\delta^*_h)$ |
  | `r_hat`, `effective_sample_size` | none | Diagnostics of the draws; not in the article |

  The earlier names `see` (latent), `see_score`, `lower` and `upper` are not kept (the method
  has not been released). No interval in units of the scores is added. [inference] Two could
  be written down, and neither is in the article: the interval of the scores of Y that
  equation 19 assigns to the single draws, which is a set of discrete scores; and the latent interval passed through the linear map that
  `see` uses, which presents an interval between scores although the model gives a value
  between two scores no meaning. The article reports its intervals on the latent scale.
  `equated` and `latent_equated` are not the same quantity on two scales: `equated` is the
  category that holds most of the draws (equation 19), `latent_equated` the mean of the draws;
  the names follow the rule of the prefix, and the difference is stated in the docstring and
  the reference.
- Not changed (decided; what follows is a possibility, not a plan): `average_equatings()`, `compose_equatings()` and
  `population_invariance()` accept `EquatingResult`, `KernelEquatingResult` and (the first two)
  `CompositeEquatingResult`. `DirichletProcessEquatingResult` could be accepted by all three,
  since they need only `scores`, `equated`, `transform()` and the two score distributions;
  `LatentEquatingResult` could be accepted only where the possible scores are used (an average
  or the population invariance at the possible scores, not a link in the middle of a chain).
  The standard error of a difference and the bootstrap do not apply to either.

## 5. Public API sketch

```python
import flexpyequate as fe

x = fe.ScoreDistribution.from_scores(x_scores, score_range=(0, 40))
y = fe.ScoreDistribution.from_frequencies(scores=range(41), frequencies=y_counts)
xy = fe.BivariateScoreDistribution.from_scores(
    x_scores, y_scores, x_range=(0, 40), y_range=(0, 40)
)  # single group

result = fe.equate(x, y, method="equipercentile")  # EG
result = fe.equate(xy, method="linear")  # SG: one bivariate distribution
result.table  # DataFrame: score, equated
result.moments  # DataFrame: mean, sd, skewness, kurtosis of X, Y and equated X
result.transform(x_new)  # equate arbitrary (also non-integer) scores

smooth_x = fe.presmooth(x, degree=6)  # LoglinearResult
smooth_xy = fe.presmooth(xy, degree=(4, 4), cross_terms=[(1, 1)])
smooth_x.distribution  # ScoreDistribution with the fitted frequencies
# Choice of the model and diagnostics (E9, §4.11)
models = [fe.presmooth(x, degree=d) for d in range(1, 9)]
fe.compare_presmoothing(models)  # DataFrame: one row per model
chosen = fe.select_presmoothing(models, criterion="aic")  # "bic", "caic", "likelihood_ratio"
chosen.index, chosen.model, chosen.comparison
fe.presmooth(x, degree=4, indicators=[0, (5, 10, 15)])  # indicator terms
smooth_x.freeman_tukey_residuals
smooth_xy.distribution.conditional_moments(given="y")  # compare with smooth_xy.observed
smooth_x.fit_statistics  # Series: likelihood_ratio, pearson, freeman_tukey, aic, ...
smooth_x.c_matrix  # C with Cov(r_hat) = C C' / N

ke = fe.kernel_equate(smooth_x, smooth_y)  # Gaussian kernel, penalty bandwidths
ke = fe.kernel_equate(x, y, bandwidth_x=0.6, bandwidth_y=0.6)  # observed distributions
ke.table  # DataFrame: score, equated, see
ke.continuized  # DataFrame: form, score, probability, cdf, density
ke.bandwidth_x, ke.bandwidth_y
ke.percent_relative_error
fe.penalty_bandwidth(smooth_x, penalty_weight=1.0)

sg = fe.kernel_equate(smooth_xy)  # single group: one joint distribution
cb = fe.kernel_equate(smooth_12, smooth_21, design="counterbalanced")
pse = fe.kernel_equate(smooth_xa, smooth_ya, design="post_stratification", synthetic_weight=0.5)
ce = fe.kernel_equate(smooth_xa, smooth_ya, design="chained")
ce.anchor_bandwidths, ce.chain_percent_relative_error
linear = fe.kernel_equate(smooth_xa, smooth_ya, design="post_stratification", linear=True)
pse.standard_error_of_difference(linear)
ce.standard_error_of_difference(pse)  # DataFrame: score, difference, seed

# Non-equivalent groups: form X with the anchor, form Y with the anchor.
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

# Standard errors of equating (E7).
fe.equate(x, y, method="linear", standard_error="analytic").table  # score, equated, see
fe.equate(xa, ya, method="tucker", standard_error="analytic_normal").see
boot = fe.equate(
    xa,
    ya,
    method="chained_equipercentile",
    standard_error=fe.Bootstrap(rng=20261125, n_replications=1000),
)
boot.see, boot.bootstrap_mean, boot.n_replications

# Other kernels and bandwidth rules (E7).
fe.kernel_equate(smooth_x, smooth_y, kernel="logistic")
fe.kernel_equate(smooth_x, smooth_y, kernel="uniform", bandwidth_x=1.0, bandwidth_y=1.0)
fe.penalty_bandwidth(smooth_x, kernel="logistic")
fe.kernel_equate(smooth_x, smooth_y, bandwidth_method="double_smoothing")  # or "rule_of_thumb",
ke.kernel, ke.bandwidth_method  # "cross_validation"
# Small-sample methods (E8). A method with options is an object; its name is short for the
# object with default options.
fe.equate(xa, ya, method="nominal_weights", standard_error="analytic")  # fe.NominalWeights()
items = fe.NominalWeights(n_items_x=36, n_items_y=36, n_items_anchor=12)
nw = fe.equate(xa, ya, method=items, synthetic_weight=1.0)
nw.method, nw.method_options, nw.details  # "nominal_weights", items, NominalWeightsDetails(...)
arc = fe.equate(x, y, method="circle_arc")  # fe.CircleArc(): simplified arc, ends of the scales
arc = fe.equate(x, y, method=fe.CircleArc(arc="symmetric", low_point=(8, 8)))
arc.details.low_point, arc.details.midpoint, arc.details.high_point
arc.details.center, arc.details.radius
fe.equate(xa, ya, method=fe.CircleArc(midpoint="chained_linear"))
fe.equate(xa, ya, method=fe.CircleArc(midpoint=items))  # nominal weights middle point
fe.equate(xa, ya, method="tucker", identity_weight=0.5)  # synthetic function
fe.equate(x, y, method="circle_arc", standard_error=fe.Bootstrap(rng=1))
```

- **Decision** (owner, 2026-12-30): a method that takes options is specified by a frozen
  dataclass, a method without options by a string. `fe.CircleArc(arc="simplified", midpoint=None,
  low_point=None, high_point=None)` and `fe.NominalWeights(n_items_x=None, n_items_y=None,
  n_items_anchor=None)` are keyword-only and check what can be checked without the data when
  they are created (`SpecificationError`); what depends on the data is checked in `equate()`.
  The reasons: an option cannot be passed to a method it does not belong to, and adding a
  method does not add arguments to `equate()`. Arguments that several methods share
  (`ddof`, `synthetic_weight`, `anchor`, `identity_weight`, the standard-error arguments) stay
  on `equate()`. The arguments of E1–E7 (`anchor`, `n_replications`, `rng`) and the result
  fields of E1–E7 move to the same form in 0.2.0: §5.1.
- `EquatingResult.method` is always the name of the method (a string). `method_options` is the
  specification that was passed (`CircleArc`, `NominalWeights`; for the two short strings the
  object they stand for; `None` for methods without options), not the resolved values.
  `details` holds what the method used after resolving its defaults from the data, in a frozen
  dataclass per method: `CircleArcDetails(arc, midpoint_method, low_point, midpoint,
  high_point, center, radius, midpoint_details)` and `NominalWeightsDetails(n_items_x,
  n_items_y, n_items_anchor)`; `None` for the other methods. `midpoint_details` is the
  `NominalWeightsDetails` of a nominal weights middle point. `identity_weight` stays on the result; the
  result fields of E1–E7 (`gamma`, `synthetic_moments`, `anchor`, ...) move to `details` (§5.1).
- All arguments after the data are keyword-only. Options are `Literal` strings in lower
  snake_case: `method="identity" | "mean" | "linear" | "equipercentile"` (EG, SG) and
  `"tucker" | "levine_observed" | "levine_true" | "braun_holland" | "chained_linear" |
  "frequency_estimation" | "chained_equipercentile"` (NEAT); `"nominal_weights"` (NEAT) and
  `"circle_arc"` (every design) from §4.10.
- Results are frozen dataclasses (`EquatingResult`, `LoglinearResult`, `KernelEquatingResult`)
  holding NumPy arrays (read-only) and exposing DataFrames as properties.
- Errors are `flexpyequate.errors` classes: `ScoreDistributionError` (invalid scores or
  frequencies), `SpecificationError` (inconsistent arguments), `ConvergenceWarning`,
  `SparseDataWarning`.
- Names are Python names; the R name is given in the docstring where it helps (`ddof=1` ↔ R
  `equate`'s variance, `penalty_weight` ↔ `kequate`'s `KPEN`).
- `standard_error="analytic" | "analytic_normal" | Bootstrap(rng=..., n_replications=...)` for
  `equate()` (§5.1); `kernel="gaussian" | "logistic" | "uniform"` and
  `bandwidth_method="penalty" | "rule_of_thumb" | "double_smoothing" | "cross_validation"` for
  `kernel_equate()` (§4.8, §4.9).
- Small-sample options (§4.10): `CircleArc(arc="simplified" | "symmetric",
  midpoint="nominal_weights" | "tucker" | "levine_observed" | "braun_holland" | "chained_mean" |
  "chained_linear" | NominalWeights(...), low_point=(x, y), high_point=(x, y))`,
  `NominalWeights(n_items_x, n_items_y, n_items_anchor)`, and `identity_weight` of `equate()`.
  R's names (`simple`, `chainmidp`, `lowp`, `highp`, `wc`) are not used.
- Evaluation (§4.12): `Bootstrap(criterion=...)` with `bootstrap_bias` and `bootstrap_rmse`;
  `standard_error_of_difference(x, y, methods=(m1, m2), standard_error=...)`;
  `population_invariance(total, subgroups, weights=None)`; `average_equatings(functions,
  weights=None)` and `compose_equatings(links)`.
- Covariates (§4.13): `kernel_equate(x, y, design="covariates", synthetic_weight=w)` with joint
  distributions of the score and the index of the covariate combination;
  `presmooth(joint, degree=(6, 0), cross_terms=(), additional_terms={name: array})`.

### 5.1 Method and standard-error objects for E1–E7 (0.2.0)

**Decision** (owner, 2026-12-30): the arguments and result fields of v0.1.0 that belong to one
method move to the form of the previous decision, with a deprecation period. The signatures of
0.2.0:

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
    # deprecated in 0.2.0, removed in 0.3.0:
    anchor=None, n_replications=None, rng=None,   # and standard_error="bootstrap"
) -> EquatingResult

fe.LevineObserved(*, anchor)                 # anchor: "internal" | "external", required
fe.LevineTrue(*, anchor)
fe.Bootstrap(*, rng, n_replications=1000)    # rng: numpy.random.Generator | int, required
fe.CircleArc(*, arc="simplified", midpoint=None, low_point=None, high_point=None)
    # midpoint: one of the six strings | NominalWeights | LevineObserved
fe.NominalWeights(*, n_items_x=None, n_items_y=None, n_items_anchor=None)

# result.details, one frozen dataclass per method (None for the methods not listed)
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

KernelEquatingResult.standard_error_of_difference(other)   # seed(other) deprecated
```

| v0.1.0 | 0.2.0 |
|---|---|
| `method="levine_observed", anchor="internal"` | `method=LevineObserved(anchor="internal")` |
| `method="levine_true", anchor="external"` | `method=LevineTrue(anchor="external")` |
| `CircleArc(midpoint="levine_observed")` with `anchor=` (never released) | `CircleArc(midpoint=LevineObserved(anchor=...))` |
| `standard_error="bootstrap", n_replications=B, rng=seed` | `standard_error=Bootstrap(rng=seed, n_replications=B)` |
| `result.synthetic_weight`, `result.anchor`, `result.gamma`, `result.synthetic_moments`, `result.anchor_distributions` | the same names on `result.details` |
| `kernel_result.seed(other)` | `kernel_result.standard_error_of_difference(other)` |

- **Which arguments move.** `anchor` belongs to the two Levine methods only, so it becomes an
  option of `LevineObserved` and `LevineTrue`. It has no default (§4.6), hence the objects have
  no default form and the strings `"levine_observed"` and `"levine_true"` are not short for
  anything: in 0.2.0 they work only with the deprecated `anchor=`, and in 0.3.0 they are
  refused with a message that names the objects. `n_replications` and `rng` belong to the
  bootstrap only, so they become `Bootstrap`, a specification of the standard error; `rng` is
  required (§4.8), so `"bootstrap"` is not short for anything either and leaves the choices of
  `standard_error` in 0.3.0. **Decision** (owner, 2026-12-30): it is accepted that the strings
  `"levine_observed"` and `"levine_true"` as `method` and `"bootstrap"` as `standard_error`
  cannot be used from 0.3.0 on. Methods without options stay strings (`"tucker"`,
  `"analytic"`, ...). `ddof`, `synthetic_weight` and `identity_weight` are shared by several
  methods and stay on `equate()`.
- **`design`.** `equate()` takes `design` as `kernel_equate()` does, with the same rule: the
  design follows from the inputs when they determine it, and a `design` that is given must
  agree with them (`SpecificationError` otherwise). For `equate()` the inputs always determine
  the design, so the argument only states and checks it. The names are those of
  `EquatingResult.design`. `kernel_equate()` keeps its own names for two joint distributions
  (`"counterbalanced"`, `"chained"`, `"post_stratification"`), which are designs together with
  a method. **Decision** (owner, 2026-12-30): whether the two sets of names are unified is
  decided in E11, the extension of kernel equating (§8).
- **Which result fields move.** The fields that only some equating methods fill:
  `synthetic_weight`, `anchor`, `gamma`, `synthetic_moments`, `anchor_distributions`. They go to
  `details` under the same names, in one class per method that holds exactly the fields the
  method has. `synthetic_moments` is `None` where a method supplies only the middle point of a
  circle arc (`CircleArcDetails.midpoint_details`), and it is left out of the comparison of two
  details objects (a `DataFrame` has no single truth value). `method_options` of a Levine
  method is its object, also when the deprecated form was used.
- **What stays.** `slope`, `intercept`, `ddof`, `identity_weight`, and the fields of the
  standard error (`see`, `standard_error_method`, `n_replications`, `bootstrap_mean`): the last two
  belong to the bootstrap, not to an equating method, and `details` describes the equating
  method. **Decision** (owner, 2026-12-30): `n_replications` and `bootstrap_mean` do not move,
  because they belong to the standard error, not to the method. The name of the method in the
  result stays a string (`"bootstrap"` for `Bootstrap`); its field is `standard_error_method`
  (below).
- **Deprecation.** In 0.2.0 the old arguments, the string `"bootstrap"`, the old result fields
  and `seed()` work as before and issue a `DeprecationWarning` that names the replacement.
  Giving the old and the new form together (`LevineObserved(...)` with `anchor=`,
  `Bootstrap(...)` with `rng=` or `n_replications=`) is a `SpecificationError`. They are
  removed in 0.3.0 (schedule confirmed by the owner, 2026-12-30). One minor version is enough because the library is at 0.x with one
  release so far, and every replacement is a mechanical rewrite of the call.
- `seed()` is renamed `standard_error_of_difference()`: `seed` reads as the seed of a random
  number generator. The column `seed` of the returned table keeps its name (the abbreviation
  SEED of the literature).
- **Name of the method of the standard error.** **Decision** (owner, 2026-12-31): the two
  meanings of `standard_error` are separated, in the form A below. `standard_error` of `equate()` and of
  `standard_error_of_difference()` is the argument that chooses how the standard error is
  computed, and the values are in `see`; the field `EquatingResult.standard_error` held the
  name of the method (`"analytic"`, `"analytic_normal"`, `"bootstrap"`), where a reader
  expects the values. Form A (decided): the result gets the field
  `standard_error_method` with that name; `EquatingResult.standard_error` becomes a property
  that returns the same string with a `DeprecationWarning` in 0.2.0 and is removed in 0.3.0,
  like the other deprecated fields. Its value does not change in 0.2.0, so that code that
  reads it keeps working; the name is not reused for the values in 0.3.0 either (`see` holds
  them), so that no version changes the meaning of the name silently. The argument
  `standard_error=` and the field `see` do not change. Form B (not taken): the same
  with the name `see_method`, which pairs with `see`; A was chosen because the field
  reports the value of the argument `standard_error`. Accepted consequence of A:
  `dataclasses.replace(result, standard_error=...)` no longer works (the name is not a field);
  results are built by `equate()`, and building one by hand is not a documented use. The
  other results have no such field: `KernelEquatingResult` has `see` and the method
  `standard_error_of_difference()`, the composite and the Bayesian results have neither.
- **Internal functions.** **Decision** (owner, 2026-12-31): four functions that were defined
  without a leading underscore in public modules but are not exported and not documented get
  one: `percentile_rank_proportion` and `percentile_from_proportion` (`distributions.py`),
  `loglinear_c_matrix` and `saturated_c_matrix` (`presmoothing.py`). They are in no `__all__`
  and in no document of v0.1.0 (README, this document), so there is no deprecation period
  (accepted by the owner: code that imported them directly gets an `ImportError`). Names
  without an underscore inside the private modules (`_neat`, `_small_sample`,
  `_standard_errors`) stay: the module name marks them as internal.
- Presmoothing (§4.11): `presmooth(..., indicators=[score | (score, ...), ...])`,
  `compare_presmoothing(models) -> DataFrame`, `select_presmoothing(models, *,
  criterion="aic" | "bic" | "caic" | "likelihood_ratio", significance_level=0.05) ->
  PresmoothingSelection(index, model, criterion, significance_level, comparison)` (a frozen
  dataclass), `LoglinearResult.freeman_tukey_residuals`, `fit_statistics["bic"]` and `["caic"]`,
  `BivariateScoreDistribution.conditional_moments(*, given="x" | "y") -> DataFrame`. R's names
  (`scorefun`, `stepup`, `compare`, `choose`, `choosemethod`, `chip`) are not used.

## 6. Layout

```
pyproject.toml          hatchling + hatch-vcs (version from the repository tag)
README.md, README.ja.md
docs/DESIGN.md, DESIGN.ja.md
src/flexpyequate/
  distributions.py    ScoreDistribution, BivariateScoreDistribution (conditional_moments())
  equating.py         equate(), EquatingResult
  methods.py          method objects (CircleArc, NominalWeights, LevineObserved, LevineTrue),
                      Bootstrap, and the details classes
  _neat.py            formulas for non-equivalent groups with an anchor test
  _small_sample.py    circle-arc and nominal weights formulas
  _standard_errors.py delta-method standard errors of the traditional methods
  presmoothing.py     presmooth(), LoglinearResult, compare_presmoothing(),
                      select_presmoothing(), PresmoothingSelection
  kernel.py           kernel_equate(), KernelEquatingResult
  errors.py
tests/                unit tests, R comparison tests, reference/*.json
validation/r/equate_*.R reference generators (not run in CI)
```

## 7. Validation plan

**Decision** (owner, 2026-12-30; principle 1 of §1): a case is completed by one of two kinds
of validation, named in the column "Validation" of the table of cases.

- **R**: numerical comparison with an R reference. Used whenever R has a reference.
- **Theory**: no R reference exists. The tests compare with theoretical values (closed forms,
  special cases, limits) and with computations on synthetic data (an independent delta method
  with numerical derivatives over all cell probabilities; simulation from a known population).
  These tests live in `tests/test_*.py` without a reference file.

Reference values come from R and are committed as JSON under `tests/reference/`; each file records
the R and package versions. CI does not run R. To regenerate, run from the repository root:

```bash
Rscript validation/r/equate_e1_reference.R
Rscript validation/r/equate_e2_reference.R
Rscript validation/r/equate_e3_reference.R
Rscript validation/r/equate_e4_reference.R
Rscript validation/r/equate_e5_reference.R
Rscript validation/r/equate_e6_reference.R
Rscript validation/r/equate_e7_standard_errors_reference.R  # ~10 min (equate::bootstrap)
Rscript validation/r/equate_e7_kernel_reference.R           # reads the E3 and E6 files
Rscript validation/r/equate_e8_reference.R                  # ~1 min (equate::bootstrap)
Rscript validation/r/equate_e9_reference.R
Rscript validation/r/equate_e10_reference.R                 # ~2 min (equate::bootstrap)
Rscript validation/r/equate_e11_reference.R                 # ~1.5 min
Rscript validation/r/equate_e12_reference.R                 # needs the CRAN package betafunctions
```

The two E7 generators read their data from the committed E1, E3, E4 and E6 reference files, so
those must be generated first.

### Cases

| ID | Contents | Reference | Validation | MS |
|---|---|---|---|---|
| Q1 | Mean and linear equating, EG (`ACTmath`, simulated forms with different lengths and increments) and SG (bivariate simulated) | `equate::equate(type = "mean", sx = 1, sy = 1)`, `equate(type = "linear")` | R | E1 |
| Q2 | Percentile ranks and equipercentile equating, EG and SG, including distributions with zero frequencies inside and at the ends, and non-unit score increments | `equate::px`, `equate::equate(type = "equipercentile")`; an independent R implementation of Kolen & Brennan ch. 2 without rounding | R | E1 |
| Q3 | Log-linear presmoothing: univariate (degrees 2–8), bivariate with and without cross terms; equipercentile equating of the smoothed distributions | `stats::glm(family = poisson)` with a strict tolerance; `equate::presmoothing(smoothmethod = "loglinear")`; `equate(..., smoothmethod = "loglinear")` | R | E2 |
| Q4 | Kernel equating, EG: continuized CDFs, equated scores, SEE, PRE with given bandwidths; with presmoothing (three data sets) and without (one) | `kequate::kequate("EG", ...)`; `SNSequate::ker.eq`; an independent R implementation with a strict root tolerance and a finite-difference SEE | R | E3 |
| Q5 | Penalty function values and penalty bandwidths ($K = 0$ and $K = 1$) | `kequate` (`KPEN = 0`), `SNSequate::bandwidth`, independent R implementation | R | E3 |
| Q6 | Tucker, Levine observed score, Braun–Holland (four synthetic weights each), Levine true score, chained linear; internal anchor (`KBneat`) and external anchor (simulated, unequal sample sizes and form lengths) | `equate::equate(type = "linear", method = "tucker" / "levine" / "braun/holland" / "chained", lts = )`; the Kolen & Brennan formulas written out in R with population moments | R | E4 |
| Q7 | Frequency estimation (four synthetic weights) and chained equipercentile equating on `KBneat` and the simulated external-anchor data; both methods on `KBneat` presmoothed with a bivariate log-linear model | `equate::equate(type = "equipercentile", method = "frequency estimation" / "chained", smoothmethod = )`; Kolen & Brennan written out in R without rounding | R | E5 |
| Q8 | Kernel equating for SG (presmoothed and observed), CB (three pairs of weights), NEAT PSE (three weights) and NEAT CE: equated scores, SEE, linear version and SEED between kernel and linear, PRE, penalty bandwidths | `kequate::kequate("SG" / "CB" / "NEAT_PSE" / "NEAT_CE", ...)`; the design functions written out in R with a finite-difference SEE over all cell probabilities | R | E6 |
| Q9 | Analytic standard errors: mean and linear equating, EG (three data sets) and SG; Lord's standard error of equipercentile equating, EG; Tucker and Levine observed score (three synthetic weights), Levine true score, chained linear and Braun–Holland on `KBneat` (internal anchor) and the simulated external-anchor data; distribution-free and normal-theory versions | `equate::equate(..., verbose = TRUE)$concordance$se` (linear and equipercentile EG; Tucker, Levine observed, chained: `se.g` and `se.n`), also with all frequencies times 1e6; the delta method written out in R with finite-difference Jacobians with respect to all cell probabilities (and to the moments, for the normal-theory version) | R | E7 |
| Q10 | Bootstrap standard errors (2000 replications): linear and equipercentile, EG and SG; Tucker, chained linear, frequency estimation and chained equipercentile | `equate::bootstrap(reps = 2000)`: **statistical** comparison of two Monte Carlo estimates (R's random numbers cannot be reproduced); unit tests against the analytic standard errors and of the resampling mechanics | R | E7 |
| Q11 | Logistic and uniform kernels in every design (EG, SG, CB with two pairs of weights, PSE with two weights, CE): continuized CDF and density, equated scores, SEE, SEED against the Gaussian linear function, PRE; penalty values and penalty bandwidths | `kequate::kequate(..., kernel = "logistic" / "uniform")`, `kequate:::PEN`; `SNSequate::bandwidth(kert = "logis" / "unif")`; the general-kernel continuization written out in R with a finite-difference SEE | R | E7 |
| Q12 | Rule-of-thumb, double-smoothing and leave-one-out cross-validation bandwidths (eight distributions with 9 to 41 possible scores); criterion values on a grid; end to end for EG and CE | `kequate:::bandwidth.select("altopt" / "DS" / "CV")`, `kequate:::DS`, `kequate:::CV`, `kequate(..., DS = TRUE)`, `kequate(..., CV = TRUE)`; the criteria written out in R | R | E7 |
| Q13 | Nominal weights mean equating with four synthetic weights: `KBneat` (internal anchor) and simulated data with an external anchor and forms of different length | `equate::equate(type = "mean", method = "nominal weights", ws = , sx = 1, sy = 1)`; the formulas of §4.10 written out in R | R | E8 |
| Q14 | Circle-arc equating, simplified and symmetric: EG (`ACTmath`; simulated forms of different length, also with the end points at the chance scores), SG, and NEAT with the six middle-point methods (`KBneat`, external anchor) | `equate::equate(type = "circle-arc", simple = , method = , chainmidp = , lowp = , highp = )`; the formulas of §4.10 written out in R (plain form, without the rearrangement of the simplified arc) | R | E8 |
| Q15 | Synthetic function with identity weights 0.25, 0.5 and 0.9: linear, equipercentile and circle-arc equating (EG), Tucker, nominal weights and chained equipercentile equating (`KBneat`) | `equate::composite(list(identity, equating), wc = c(w_I, 1 - w_I))`; the weighted average written out in R | R | E8 |
| Q16 | Bootstrap standard errors (2000 replications): nominal weights; circle-arc for EG and with the Tucker middle point | `equate::bootstrap(reps = 2000)`, statistical comparison as in Q10; with `identity_weight` the bootstrap standard error must be $(1 - w_I)$ times the one without (same seed, unit test) | R | E8 |
| T1 | Analytic standard error of nominal weights mean equating (three synthetic weights, `ddof` 0 and 1) | No R reference. Closed form: variance of a sum of four sample means; the delta method written out with numerical derivatives over all cell probabilities; simulation from known populations (4000 samples); bootstrap | Theory | E8 |
| T2 | Analytic standard error of circle-arc equating, simplified and symmetric: EG, SG, and NEAT with the six middle-point methods | No R reference. Derivative of the arc against finite differences, at the middle point ($g = (-e'(x_M), 1)$), at the end points (zero) and in the limit of a middle point on the line; closed form for EG; the delta method written out with numerical derivatives over all cell probabilities; $\mathrm{SE} \propto N^{-1/2}$; simulation from known populations (3000 samples); bootstrap | Theory | E8 |
| T3 | Analytic standard error with `identity_weight` (0, 0.25, 0.9, 1) for every method that has one | No R reference. Exact identity $\mathrm{SE} = (1 - w_I)\,\mathrm{SE}_0$; the delta method on the cells; bootstrap | Theory | E8 |
| T4 | Circle-arc equating: the numerical example of Livingston & Kim (2009, pp. 334–336), end points (5, 5) and (20, 20), middle point (12, 14); scores outside the end points (custom end points inside the score range) | No R reference for these. Literature: transformed points (5, 0), (12, 2), (20, 0), center (12.5, −13), radius $\sqrt{225.25}$. Outside the end points: the lines of §4.10 written out in R (`independent`) and by hand in unit tests; `equate` agrees only where the scale ends lie on $\ell$ | Theory | E8 |
| Q17 | Comparison and choice of univariate log-linear models, degrees 1–8 (`ACTmath` X and Y) and 1–6 (simulated, $N = 150$): $G^2$, AIC, BIC, CAIC, sequential likelihood-ratio tests, the model chosen by AIC, BIC, CAIC and the likelihood-ratio rule (levels 0.05, 0.001 and `equate`'s default) | `stats::glm` with a strict tolerance (`deviance`, `logLik`, `AIC`); `equate::presmoothing(compare = TRUE)` and `(choose = TRUE, choosemethod = "aic" / "chi", chip = )`; differences of deviances and `pchisq` written out in R. BIC: rebuilt from R's log-likelihood and number of parameters with $\log N$ (R's own BIC uses $\log K$ and is checked to differ by exactly $p(\log K - \log N)$). CAIC: rebuilt in the same way; `equate`'s CAIC column, which differs by the form and by one parameter (known differences) | R | E9 |
| Q18 | Indicator terms: two single scores (`ACTmath` X); the score 0, and the score 0 with a term shared by the multiples of 5 (simulated with rounding to multiples of 5) | `stats::glm` with indicator columns; `equate::presmoothing(scorefun = )` | R | E9 |
| Q19 | Freeman–Tukey residuals of all models of Q17 and Q20 | `kequate::FTres` | R | E9 |
| Q20 | Bivariate models of `KBneat` form X with its anchor (five nested models): comparison table, choice, conditional mean, variance, skewness and kurtosis of each score given the other, observed and fitted | `stats::glm`; `kequate::cdist`; by hand as in Q17 | R | E9 |
| T5 | Indicator terms: fitted equals observed frequency at a single score, totals over a shared set, preserved moments; refusal of a set with zero frequency. BIC $-$ AIC $= p(\log N - 2)$, CAIC $-$ BIC $= p$, and the literature form $G^2 +$ penalty differs from the returned one by $-2\ell_{\mathrm{sat}}$ for every model. Choice of the model: data simulated from a known log-linear population of degree 3 ($N = 200000$), BIC and the likelihood-ratio rule choose degree 3. Conditional moments: closed forms for a product distribution (equal to the marginal moments) and a hand-computed table | No R reference needed; unit tests | Theory | E9 |
| Q21 | Bootstrap bias and RMSE with a criterion: linear equating against the equipercentile function, and the reverse (`ACTmath`) | `equate::bootstrap(crit = , eqs = TRUE)`: the mean, standard error, bias and RMSE computed from R's own replications (exact); with 2000 replications, statistical comparison as in Q10 | R | E10 |
| Q22 | Bootstrap SEED (2000 replications): linear against equipercentile (EG), Tucker against chained linear, frequency estimation against chained equipercentile (`KBneat`) | `equate::bootstrap(args = list(two methods), eqs = TRUE)`: standard deviation of the differences of the two methods on the same bootstrap samples; statistical comparison | R | E10 |
| Q23 | Weighted averages: three methods with unequal weights (EG), Tucker with chained equipercentile (`KBneat`); at the possible scores and at scores in between | `equate::composite(list, wc = )`; `equate(scores, y = composite)` | R | E10 |
| Q24 | Chains through a third form (three simulated forms of different length): linear with linear, equipercentile with equipercentile, linear with equipercentile, and a chain of three links | `equate(equate(x, y)$concordance$yx, y = equate(y, z))` | R | E10 |
| Q25 | Population invariance: RMSD and REMSD for two and three subgroups, mean, linear and equipercentile equating (simulated, EG), default and given weights | The formulas of §4.12 written out in R on the equatings of `equate` | R | E10 |
| Q26 | Kernel equating with covariates: two covariates (one ordered, one nominal; 12 combinations), log-linear models with factor terms and interactions; fitted probabilities, $r$ and $s$, equated scores, SEE, linear function and SEED, PRE, penalty bandwidths; three weights, Gaussian, logistic and uniform kernels (simulated) | `glm` (Poisson); `kequate("NEC", ...)`; the design function and a numerical delta method written out in R |
| Q27 | Four-parameter beta binomial presmoothing: estimates from four moments (Lord's $k = 0$ and $k > 0$), the three-moment solution when the four-moment one is not valid, fitted probabilities, Lord's $k$ from a reliability (`ACTmath` forms X and Y; simulated, 30 items) | `betafunctions::HB.beta.tp.fit`, `dBetaBinom`, `dBetacBinom`, `Lords.k`; `SNSequate::BB.smooth(nparm = 4)` with the frequencies times 1e3 |
| T6 | Analytic SEED of the traditional methods: all pairs of moment methods in EG, SG and with an anchor test, distribution-free and normal-theory; equipercentile against identity, mean, linear and circle arc (EG) | No R reference. $\mathrm{SEED}(m, m) = 0$; $\mathrm{SEED}(m, \text{identity}) = \mathrm{SE}(m)$ for the moment methods; closed form for linear against mean equating; the moment and the cell version agree; the closed form of the variance of equipercentile equating of §4.12; the delta method written out with numerical derivatives over all cell probabilities; simulation from known populations; the bootstrap SEED | Theory | E10 |
| T7 | Population invariance: the parallel-linear case | Closed forms of Dorans & Holland (2000, theorem 2) for several and for two subpopulations; zero when the subgroup functions equal the total one; a hand-computed example | Theory | E10 |
| T8 | Averages and chains | Slope and intercept of averages and chains of linear functions; the average with the identity equals `identity_weight`; a chain with the identity; `transform()` between possible scores | Theory | E10 |
| T9 | Kernel equating with covariates | The same numbers as `"post_stratification"` on the same tables; covariates independent of the score give the observed margins for every $w$; $w = 1$ and $w = 0$ by hand; SEE without presmoothing against a numerical delta method on the cells; `additional_terms` that repeat the polynomial columns reproduce the polynomial fit; a model with an indicator for every covariate combination reproduces the observed covariate margin |
| T10 | Four-parameter beta binomial model | The fitted probabilities equal the integral of the model (adaptive quadrature with the end-point singularities as weights) and, for limits 0 and 1, the beta binomial distribution; the true-score moments of a model distribution are recovered from its factorial moments ($k = 0$ and $k > 0$); the parameters of a model distribution are recovered, also on the boundary; four (or three) moments of the observed distribution are kept; the three-moment solution minimises the distance of the kurtoses; Lord's $k$ is 0 at KR-21 and consistent with the true-score variance of Hanson's equation 4 |
| T11 | Equating with independent Dirichlet processes (§4.15) | The integral over $u$ equals adaptive quadrature and simulation, and is 1/2 for equal distributions, also for distributions concentrated at 0 or 1; the posterior distribution function equals a simulation of the posterior (Dirichlet distribution on a fine partition); the jump at an observed score is the point mass of the article, and the point masses sum to 1 only as $m \to 0$; mean and quantiles are consistent with the distribution function; large precisions give linear, mean and equipercentile equating of `equate()` with an error proportional to $n / m$; small precisions give the Bayesian bootstrap (simulated) |
| T12 | Latent model (§4.16) | The conditional distributions of steps 3–8 equal the numerically normalised densities, and the forms printed for steps 4 and 8 do not; joint-distribution test of the whole sampler (Geweke, 2004): with data redrawn from the model at every sweep the parameters keep their prior means and variances; latent values stay in the interval of their score; the inverse of the mixture distribution function; $\hat R$ and the effective sample size for independent and autoregressive series; recovery of the category probabilities and of the latent equating function from simulated data (normal and bimodal latent distributions); the same data for both forms give the identity with midpoints and a coin toss with left ends; the same seed gives the same result |
| T13 | Rounding and underflow (§4.1, §4.4, §4.5, §4.14) | Equipercentile equating equals rational arithmetic on simulated samples with zero frequencies; kernel equating of reversed scores is the reversal, equated scores and SEE, also in the upper tail, and equated scores for the chained design; information criteria are finite where fitted frequencies underflow; binomial distributions are refused and near-binomial ones fitted |

### Tolerances (maximum absolute difference unless stated)

| Quantity | Reference | Tolerance |
|---|---|---|
| Moments, mean / linear equated scores, slope, intercept | `equate` (`ddof=1`) | 1e-10 |
| Percentile ranks | `equate::px` | 1e-12 |
| Equipercentile equated scores | independent R implementation | 1e-10 |
| Equipercentile equated scores (ranks strictly between 0 and 1) | `equate` | 1e-7 |
| NEAT linear methods: slope, intercept, $\gamma$, synthetic means and SDs | `equate` (`ddof=1`); independent R implementation (`ddof=0`) | 1e-10 |
| Frequency-estimation synthetic probabilities | independent R implementation | 1e-13 |
| Frequency estimation and chained equipercentile equated scores | independent R implementation | 1e-10 |
| Frequency estimation and chained equipercentile equated scores (ranks strictly between 0 and 1) | `equate` | 5e-7 |
| The same on presmoothed joint distributions (tables smoothed by `equate`, and end to end) | `equate` | 5e-6 |
| Presmoothed frequencies, relative | `glm` (`epsilon = 1e-13`) | 1e-8 |
| Presmoothed frequencies, relative | `equate::presmoothing` (default `glm` tolerance) | 1e-5 |
| $G^2$, Pearson and Freeman–Tukey $\chi^2$, log-likelihood, AIC (relative) | `glm` | 1e-7 |
| Equipercentile equating of presmoothed distributions | `equate` | 1e-5 |
| Covariance of the fitted probabilities $CC^\top/N$ (relative to its largest entry) | `kequate` | 1e-9 |
| Kernel CDFs $F_h$, $G_h$; density | `kequate`; independent R implementation | 1e-12 |
| Kernel equated scores | independent R implementation | 1e-9 |
| Kernel equated scores | `kequate` without its variance factor | 1e-6 |
| SEE (relative) | `kequate` without its variance factor; independent finite-difference SEE | 1e-6 |
| PRE | `kequate` without its variance factor | 1e-5 |
| Penalty values (relative) | independent R implementation | 1e-10 |
| Bandwidth, $K = 0$ | `kequate` without its variance factor | 1e-6 |
| Bandwidth, $K = 0$ and $K = 1$ | independent R implementation | 1e-6 |
| Bandwidth, $K = 0$ and $K = 1$ | `SNSequate` | 1e-3 |
| Kernel equated scores / SEE (relative) | `SNSequate::ker.eq` | 1e-4 / 1e-4 |
| SG, CB, PSE, CE: kernel equated scores; SEE (relative) | independent R implementation | 1e-9; 1e-6 |
| SG, CB, PSE, CE: kernel equated scores; SEE (relative); PRE; bandwidths ($K = 0$) | `kequate` without its variance factor | 1e-6; 1e-6; 1e-5; 1e-6 |
| SG, CB, PSE, CE: linear equated scores; linear SEE and SEED kernel vs linear (relative) | `kequate` without its variance factor | 1e-6; 1e-5 |
| Kernel equated scores / SEE (relative) / bandwidth | ordinary `kequate` call | 5e-3 / 1e-3 / 1e-4 |
| Linear SE, EG (`ddof=1`), relative | `equate` | 1e-10 |
| Chained linear SE, distribution-free and normal-theory, relative | `equate` | 1e-10 |
| Tucker, Levine observed-score SE, both versions, relative | `equate` with frequencies times 1e6 | 1e-8 |
| The same (`ddof=0` and `ddof=1`), relative | ordinary `equate` call | 2e-3 |
| Mean, linear (EG, SG), Tucker, Levine observed and true score, chained linear, Braun–Holland SE; normal-theory versions; relative | independent R implementation (finite differences) | 1e-8 |
| Lord's SE of equipercentile equating, EG (absolute and relative) | `equate` | 1e-6 |
| Bootstrap SE (2000 replications), relative, each score / mean over scores | `equate::bootstrap` (2000 replications) | 0.12 / 0.06 (statistical) |
| Logistic, uniform kernel: CDF, density | independent R implementation | 1e-12 |
| Logistic, uniform kernel, all designs: equated scores; SEE (relative) | independent R implementation | 1e-9; 1e-6 |
| Logistic, uniform kernel, all designs: equated scores; SEE (relative); SEED against the Gaussian linear function (relative); PRE | `kequate` without its variance factor | 1e-6; 1e-6; 1e-5; 5e-5 |
| Penalty values, logistic and uniform kernel (relative) | `kequate:::PEN` ($K = 0$); independent R implementation ($K = 0, 1$) | 1e-10 |
| Penalty bandwidth, logistic and uniform kernel | `kequate` ($K = 0$); independent R implementation | 1e-6 |
| Penalty bandwidth, logistic and uniform kernel ($K = 1$) | `SNSequate::bandwidth` | 1e-5 |
| Double-smoothing and cross-validation criterion values (relative) | `kequate:::DS`, `kequate:::CV`; independent R implementation | 1e-10 |
| Double-smoothing bandwidth | `kequate` without its variance factor; independent R implementation | 1e-6 |
| Cross-validation bandwidth | `kequate` without its variance factor; independent R implementation | 1e-5 |
| Rule-of-thumb bandwidth (relative) | `kequate` after its factor $\sqrt{N/(N-1)}$; independent R implementation | 1e-10 |
| Double smoothing, cross-validation end to end (EG, CE): equated scores; SEE (relative) | `kequate(..., DS = TRUE / CV = TRUE)` without its variance factor | 1e-5; 1e-5 |
| Nominal weights: intercept, $\gamma$, synthetic means, equated scores | `equate`; independent R implementation | 1e-10 |
| Circle-arc: middle point; equated scores | `equate`; independent R implementation | 1e-10; 1e-9 |
| Circle-arc: center and radius (relative) | `equate`; independent R implementation | 1e-9 |
| Synthetic function: equated scores (linear, circle-arc, Tucker, nominal weights) | `equate::composite`; independent R implementation | 1e-9 |
| Synthetic function: equated scores (equipercentile methods, ranks strictly between 0 and 1) | `equate::composite` | 1e-6 |
| Bootstrap SE of the small-sample methods (2000 replications, relative): each score / mean over scores | `equate::bootstrap` (2000 replications) | 0.12 / 0.06 (statistical) |
| Theory: nominal weights SE (relative); circle-arc SE for EG (relative) | closed forms | 1e-12 |
| Theory: derivative of the arc with respect to the middle point | finite differences | 1e-6 |
| Theory: SE of the small-sample methods, all designs and middle points (`ddof=0`) | delta method with numerical derivatives over the cell probabilities | 1e-6 |
| Theory: SE with `identity_weight` (relative) | $(1 - w_I)$ times the SE without | 1e-13 |
| Theory: SE against the standard deviation over samples from known populations (relative) | simulation, $R$ samples | $5/\sqrt{2R}$ for the nominal weights (exact formula); $5/\sqrt{2R} + 0.03$ for circle-arc |
| Theory: SE against the bootstrap (1500 replications, relative) | bootstrap | $5/\sqrt{3000} + 0.03$ |

Observed differences are well inside these: about 1e-8 for the SEE and 2e-7 for the equated
scores against `kequate` (the latter is `kequate`'s root tolerance).

Measured in E7 (largest over all cases):

| Quantity | Reference | Measured |
|---|---|---|
| Linear SE, EG, `ddof=1` (relative) | `equate` | 1.9e-14 |
| Chained linear SE (relative) | `equate` | 3.6e-15 |
| Tucker, Levine observed-score SE (relative) | `equate`, frequencies times 1e6 | 8.1e-10 |
| Tucker, Levine observed-score SE (relative) | ordinary `equate` | 7.6e-4 (`ddof=0`), 3.4e-4 (`ddof=1`) |
| All delta-method SEs, both versions (relative) | independent R implementation | 4.3e-10 |
| SG linear SE under normality (relative) | closed form $\sigma_Y^2(1-\rho)[z^2(1+\rho)+2]/N$ | 4.6e-15 |
| Lord's SE (absolute; relative) | `equate` | 1.4e-7; 1.7e-7 |
| Bootstrap SE, linear methods (relative, worst score) | `equate::bootstrap` | 0.054 |
| Bootstrap SE, equipercentile methods, percentile rank 2–98 (relative, worst score) | `equate::bootstrap` | 0.074 |
| Bootstrap SE, mean over scores (relative, worst case) | `equate::bootstrap` | 0.038 |
| Logistic / uniform kernel: equated scores; SEE (relative) | independent R implementation | 4.4e-11; 1.3e-9 |
| Logistic / uniform kernel: equated scores; SEE (relative); SEED (relative); PRE | `kequate` without its variance factor | 5.5e-7; 1.5e-7; 5.3e-8; 9.3e-6 |
| Penalty values (relative) | `kequate:::PEN`; independent | 2.4e-13 |
| Penalty bandwidths, logistic / uniform | `kequate`; independent; `SNSequate` | 1.3e-8; 7.4e-9; 6.6e-9 |
| Double-smoothing, cross-validation criterion values (relative) | `kequate`; independent | 9.8e-15 |
| Double-smoothing bandwidth | `kequate`; independent | 1.8e-8; 9.4e-9 |
| Cross-validation bandwidth | `kequate`; independent | 2.6e-7; 1.3e-6 |
| Rule-of-thumb bandwidth (relative) | `kequate`; independent | 2.5e-13; 4.9e-15 |
| End to end (EG, CE): equated scores; SEE (relative) | `kequate(DS = TRUE / CV = TRUE)` | 7.7e-7; 7.2e-7 |

Measured in E8 (largest over all cases):

| Quantity | Reference | Measured |
|---|---|---|
| Nominal weights: intercept, $\gamma$, synthetic means, equated scores | `equate`; independent R implementation | 5.3e-14 |
| Circle-arc: middle point | `equate`; independent R implementation | 5.3e-14 |
| Circle-arc: equated scores | `equate`; independent R implementation | 1.8e-12; 1.9e-12 |
| Circle-arc: center and radius (relative) | `equate`; independent R implementation | 5.8e-14 |
| Synthetic function: equated scores (linear, circle-arc, Tucker, nominal weights) | `equate::composite`; independent R implementation | 5.7e-14; 6.4e-14 |
| Synthetic function: equated scores (equipercentile, chained equipercentile) | `equate::composite` | 7.2e-8 |
| Bootstrap SE (relative): worst score; mean over scores, worst case | `equate::bootstrap` | 0.034; 0.032 |
| Theory: SE of the small-sample methods, 21 cases | delta method with numerical derivatives over the cells | 2.2e-8 |
| Theory: nominal weights SE (relative) | simulation, 4000 samples (Monte Carlo SE 1.1%) | 0.031 (0.002 with 40000 samples) |
| Theory: circle-arc SE, EG, simplified; symmetric (relative, worst score) | simulation, 3000 samples | 0.012; 0.021 |
| Theory: SE (relative): worst score; mean over scores, worst case | bootstrap, 1500 replications | 0.027; 0.019 |

Measured in E9 (largest over all cases):

| Quantity | Reference | Measured |
|---|---|---|
| Fitted frequencies (relative): univariate; with indicator terms; bivariate (cells above 1e-12) | `glm` (`epsilon = 1e-13`) | 1.9e-10; 1.4e-10; 3.5e-10 |
| Fitted frequencies with indicator terms (relative) | `equate::presmoothing(scorefun = )` | 5.8e-10 |
| $G^2$, Pearson and Freeman–Tukey chi-squares, AIC (relative) | `glm` | 1.1e-11 |
| BIC with the number of examinees (relative) | rebuilt in R from `logLik` | 6.2e-15 |
| CAIC (relative): as returned; in the form $G^2 +$ penalty | rebuilt in R from `logLik`; from `deviance` | 6.0e-15; 2.4e-14 |
| `equate`'s CAIC column minus $G^2 + p\,(1 + \log N)$, against $1 + \log N$ | `equate::presmoothing(compare = TRUE)` | 4.3e-11 |
| $\Delta G^2$; p-values (relative) | differences of deviances and `pchisq` in R | 3.1e-12; 2.6e-13 |
| $G^2$, AIC, Freeman–Tukey chi-square; p-values above 1e-12 (relative) | `equate::presmoothing(compare = TRUE)` | 5.0e-10; 2.4e-11 |
| Chosen model: AIC, likelihood-ratio rule (three levels), BIC, CAIC | `equate` (`choose = TRUE`; for the CAIC the smallest value of its column); by hand in R | identical in all cases |
| Freeman–Tukey residuals | `kequate::FTres` | 1.4e-10 |
| Conditional mean, variance, skewness, kurtosis (relative above 1): observed; fitted | `kequate::cdist` | 1.3e-13; 1.4e-11 |

Measured in E10 (largest over all cases):

| Quantity | Reference | Measured |
|---|---|---|
| Mean, standard error, bias and RMSE computed from R's own bootstrap replications | `equate::bootstrap(crit = , eqs = TRUE)` | 5.0e-14 |
| Bootstrap bias (2000 replications each, central scores): linear against the equipercentile criterion; the reverse | `equate::bootstrap(crit = )` | 0.005; 0.019 (Monte Carlo) |
| Bootstrap RMSE, ratio to R minus 1: largest; mean | `equate::bootstrap(crit = )` | 0.058; 0.020 (Monte Carlo) |
| Bootstrap SEED, ratio to R minus 1, largest and mean: linear against equipercentile; Tucker against chained linear; frequency estimation against chained equipercentile | SD of the differences of `equate::bootstrap(args = , eqs = TRUE)` | 0.032 and −0.002; 0.046 and −0.018; 0.060 and −0.001 (Monte Carlo) |
| Weighted averages: at the possible scores; between them (ranks strictly between 0 and 1) | `equate::composite`, `equate(scores, y = composite)` | 2.9e-8; 1.3e-8 |
| Chains: linear links only; with equipercentile links | `equate(scores, y = equating)` | 5.0e-14; 1.1e-8 |
| RMSD and REMSD: mean and linear equating; equipercentile equating | Dorans & Holland (2000) written out in R on `equate`'s equatings | 1.7e-15; 4.2e-9 |
| Analytic SEED against the delta method with numerical derivatives over all cells (relative), 37 pairs of moment methods in three designs | Theory (T6) | within 2e-5 (the accuracy of the finite differences) |
| Analytic SEED against simulation (4000 samples; linear against mean, linear and circle arc against equipercentile) | Theory (T6) | within 6 % (Monte Carlo) |

Tolerances of the E10 tests: 1e-11 for the summaries of R's replications; for the bootstrap
comparisons the ratios of Q10 (12 %, mean 6 %) and, for the bias, five Monte Carlo standard
errors; 5e-7 for averages and chains; 5e-8 for RMSD and REMSD.

Measured in E11 (largest over all cases; one data set with 12 combinations of two covariates):

| Quantity | Reference | Measured |
|---|---|---|
| Fitted cell probabilities of the models with factor terms and interactions (relative); $G^2$ (relative) | `glm` (`epsilon = 1e-13`) | 1.2e-13; 1.6e-15 |
| $r$, $s$ (relative) | design function written out in R; `kequate("NEC")` at $w = 1/2$ | 7.9e-14 |
| Equated scores; SEE (relative): four weights, three kernels, without presmoothing | independent implementation in R (finite-difference SEE) | 9.1e-14; 7.3e-10 |
| Equated scores; SEE (relative): Gaussian, logistic and uniform kernels at $w = 1/2$ | `kequate("NEC")`, sample sizes times 1e8 | 2.3e-7; 3.7e-8 |
| Linear function; its SEE and the SEED (relative); PRE; penalty bandwidths | `kequate("NEC")`, sample sizes times 1e8 | 1.6e-7; 2.4e-8; 2.1e-6; 1.5e-8 |
| Equated scores; SEE (relative) | ordinary `kequate("NEC")` call ($N / (N - 1)$ factor) | 9.9e-6; 1.3e-5 |

Tolerances of the E11 tests: those of Q8.

Measured in E12 (largest over all cases):

| Quantity | Reference | Measured |
|---|---|---|
| $\alpha$, $\beta$, $l$, $u$ from four moments (relative), $k = 0$ and $k > 0$ | `betafunctions::HB.beta.tp.fit` | 1.4e-13 |
| $\alpha$, $\beta$, $l$, $u$ (relative), four-moment and three-moment solution; fitted probabilities | `SNSequate::BB.smooth`, frequencies times 1e3 | 3.7e-7; 1.3e-8 |
| Probabilities for given parameters, shape parameters above 1, 30 items ($k = 0$ and $k = 2$) | `betafunctions::dBetaBinom`, `dBetacBinom` | 1.6e-16 |
| Probabilities for given parameters, a shape parameter below 1, or 60 items | the same (its probabilities sum to $1 - 2 \times 10^{-6}$ and $1 - 10^{-7}$) | 1.1e-6; 3.6e-8 |
| Probabilities against the integral of the model (theory, T10) | adaptive quadrature | 3.7e-16 |
| Lord's $k$ from a reliability (relative), with the variance of divisor $N - 1$ | `betafunctions::Lords.k` | 6.7e-15 |

Tolerances of the E12 tests: 1e-10 (relative) for the estimates against `betafunctions`; 2e-6
(relative) and 1e-7 against `SNSequate` (the multiplier 1e3 leaves $N / (N - 1)$ within 3e-7 of
1); 1e-14 for the probabilities, 2e-6 where `betafunctions` itself is inaccurate; 1e-12
(relative) for Lord's $k$.

Measured in E13 (no reference in R; theory and synthetic data):

| Quantity | Reference | Measured |
|---|---|---|
| IDP: $\Pr(B_Y \ge B_X)$, seven parameter sets (T11) | adaptive quadrature | below 1e-7 |
| IDP: posterior mean against `equate()`, precisions $10^5$ and $10^6$ (11 scores, $n \approx 300$) | linear, mean, equipercentile | below 2e-3 at $10^6$; ratio of the two errors 10 within 25% |
| IDP: posterior mean against `equate()`, precision $10^{10}$ (21 scores, $n \approx 800$) | linear; equipercentile | 1.3e-7; 9.9e-8 |
| IDP: posterior distribution function | simulation of the posterior, 40,000 draws | within 0.012 |
| Latent model: prior means of $M$, $\beta$, $\lambda$, $\log\tau$, $\log s_2$, $\Pr(V_1 < 1/2)$ in the joint-distribution test, 60,000 sweeps | prior | all within 4 standard errors (batch means) |
| Latent model: category probabilities, 9 categories, $n = 1500$, normal and bimodal latent distributions | true probabilities | 0.007 and 0.019 (1.8 standard errors of a proportion each) |
| Latent model: latent equating function at the inner scores | true function | within 1.5 SEE; discrete equated scores equal to equation 19 with the true function at all 9 scores |
| Latent model: same data for both forms, left ends | 1/2 | share of draws above the border 0.45–0.55 |

The recovery runs use 2 chains of 2,400 iterations (burn-in 1,200, thinning 3); there the
smallest effective sample size was 13 (largest $\hat R$ 1.09) with the bimodal distribution,
so runs of that length are too short for that case, and the diagnostics say so. With the
defaults, 21 scores and $n = 1450$ per form (unimodal), a call took 27 s, the largest
$\hat R$ was 1.02 and the smallest effective sample size 243 of 1,800 draws.

**Bootstrap agreement with R is statistical, not numerical.** R's and NumPy's random number
generators differ, so the two bootstrap standard errors are two Monte Carlo estimates of the
same quantity; with $B = 2000$ replications each their ratio has a standard deviation of about
$1/\sqrt{B} = 2.2\%$ per score. The bootstrap is validated in three ways: (a) against the
analytic standard errors for eight method and design combinations (1500 replications,
tolerance five Monte Carlo standard errors plus 3%), (b) by a deterministic test that writes
the documented resampling out (multinomial counts, X's sample first, then Y's, standard
deviation with divisor $B - 1$) and reproduces `see` and `bootstrap_mean` to rounding error
from the same seed, for EG, SG and the anchor-test design, and (c) against
`equate::bootstrap` within the tolerances above.

### Known differences from the R packages

- **`equate` divides variances by $N - 1$**; Kolen & Brennan use $N$. `ddof=1` reproduces
  `equate`; the default is `ddof=0`.
- **`equate`'s `type = "mean"`** has slope (range of Y) / (range of X), which is 1 only when the
  two forms have the same score range. flexpyequate's mean equating has slope 1 (ch. 2 of
  Kolen & Brennan); the reference values are generated with `sx = 1, sy = 1`.
- **`equate`'s Braun–Holland (and frequency-estimation) synthetic distributions** mix the two
  populations as counts, $w\,n_1(x, v) + (1 - w)\,n_1(x, v)\,n_2(v)/n_1(v)$, so the weight of
  population 1 is in effect $wN_1/(wN_1 + (1 - w)N_2)$ instead of $w$ (with the default $w$:
  $N_1^2/(N_1^2 + N_2^2)$). flexpyequate mixes probabilities, as in Kolen & Brennan; `equate` is
  reproduced by passing the effective weight as `synthetic_weight` (intercept difference 0.02 for
  $N_1 = 1200$, $N_2 = 2000$). Its synthetic standard deviations also divide by the total count
  minus 1, which cancels in the slope.
- **`equate` rounds** percentile ranks and cumulative proportions to 10 decimals inside its
  equipercentile routine. The rounding error (up to 5e-11) is divided by a relative frequency, so
  agreement is limited to about 1e-8; hence the unrounded independent R implementation for the
  tight check.
- **Percentile rank exactly 0 or 1**: `equate` returns the end of the Y range
  ($y_1 - \delta/2$ or $y_K + \delta/2$). Kolen & Brennan's definition, followed here, is the mean
  of the upper and lower percentiles, which differs when Y has no observations at that end (ACT
  mathematics, $x = 0$: 0.0 instead of −0.5). The comparison with `equate` leaves these scores
  out; the independent implementation covers them.
- **`kequate` multiplies the variance by $N/(N - 1)$** in the continuization
  ($a_X^2 = \sigma_X^2/(\sigma_X^2 + h_X^2)$) while keeping the derivative formulas of von Davier
  et al., which assume $\sigma_X^2 = \sum_j r_j (x_j - \mu_X)^2$. flexpyequate follows the book
  (as `SNSequate` does). For the tight comparison `kequate` is called with probability vectors and
  sample sizes multiplied by $10^{8}$, which makes the factor negligible, and its SEE is rescaled
  by $10^{4}$ (the SEE is exactly proportional to $N^{-1/2}$). A second comparison uses the
  ordinary `kequate` call with tolerances that cover the factor (it moved the equated scores by
  up to 1.2e-3 with $N \approx 600$ and a bandwidth of 2).
- **`kequate`'s counterbalanced design** has one weight `wcb` and forms
  $r = w r_1 + (1 - w) r_2$, $s = w s_1 + (1 - w) s_2$, but its SEE weights the Y margins the
  other way round ($1 - w$ for the first sample). The SEE therefore belongs to the equating
  function only for $w = 1/2$: with `wcb = 0.3` it differs from the finite-difference SEE by up
  to 29% in the reference data, while flexpyequate's agrees to 1e-6. flexpyequate has two
  weights, $(w_X, w_Y)$; `kequate` is compared at $(1/2, 1/2)$.
- **`kequate` solves $G_h(y) = F_h(x)$ with `uniroot(tol = 1e-6)`**, which limits agreement of the
  equated scores to about 1e-6.
- **`kequate`'s second penalty term** also counts scores at which the density has a local maximum
  ($f' > 0$ on the left and $< 0$ on the right), unlike ch. 4 of the book and `SNSequate`.
  flexpyequate follows the book; with $K = 0$ (`kequate`'s default) the term does not enter.
  flexpyequate's default is $K = 1$, as in the book.
- **`kequate` and `SNSequate` assume scores 0, 1, 2, …**; other score scales are covered by the
  equivariance unit test only.
- **`SNSequate::ker.eq`** searches the equated score in $(-1, 101)$ and fails when a score
  equates below −1 (one of the two cases tried); its bandwidths come from `optim()` started at
  0.65.
- **`equate`'s standard errors for Tucker and Levine observed-score equating** are computed from
  population (divisor $N$) variances and covariances, but with $\gamma$, the synthetic means and
  the synthetic standard deviations of its equating function, which uses $N - 1$. The mixture
  changes the standard error by about $1/N$ in relative terms (7.6e-4 at most in the reference
  data), whichever `ddof` flexpyequate uses. With all frequencies multiplied by $10^6$ (and the
  result by $10^3$) the two forms coincide and the agreement is 1e-9. Chained linear equating
  is not affected (ratios within one population).
- **`equate` has no analytic standard errors** for mean equating, the single-group design,
  Levine true-score equating, the Braun–Holland method and the equipercentile anchor-test
  methods (its functions for the first two return `NULL`). flexpyequate's are checked against
  the independent finite-difference implementation, and the last group is bootstrap only.
- **`equate`'s standard error of equipercentile equating** has no score increment in it, so for
  a form Y with increment $\delta_Y \ne 1$ it is in units of the increment; flexpyequate
  multiplies by $\delta_Y$. Percentile ranks are rounded to 10 decimals (agreement 2e-7).
- **`equate::bootstrap` and the ends of the score range**: `equate` and flexpyequate define the
  equipercentile equivalent differently where the percentile rank is 0 or 1 (above), which
  shows in the bootstrap standard errors of the lowest and highest scores (ratios down to 0.48
  in the reference data). The comparison uses the scores with percentile rank between 2 and
  98. For frequency estimation `equate`'s effective synthetic weight (above) is passed.
- **`kequate`'s penalty for the logistic kernel** multiplies the derivative of the density by an
  extra factor $1/(a h)$; it is positive, so the sign and the penalty are unaffected.
- **`kequate` restricts the bandwidth search** to $(0, 4)$ (to $(0, 2.618)$ for the uniform
  kernel) with `optimize()`, a local search; flexpyequate searches a grid on $(0.05, 10)$
  increments first (double smoothing: up to the pilot bandwidth 4). The selected bandwidths
  agreed in all reference cases.
- **`kequate`'s `altopt`** (rule of thumb) takes effect on the bandwidth only together with
  `CV = TRUE` in version 1.6.4, and it switches to a different derivative $\partial F/\partial
  r$ that accounts for $h \propto \hat\sigma$. Differentiating $F$ with $h = c\sigma$ gives the
  term $\tfrac12 a\,z_j^2 \sum_k x_k r_k \phi(R_k)/(a h)$ where `kequate` has the same without
  the factor $a$, and its equivalent-groups code passes the mean of X for form Y. That SEE is
  therefore not used as a reference; only the bandwidth is compared.
- **`kequate`'s `CV`** is a leave-one-out criterion over score points, not the split-sample
  likelihood cross-validation of Liang & von Davier (2014). `kequate`'s `DS` returns the
  squared-difference term only (as a mean; the minimizer is that of the sum).
- A two-point finite difference with step 1e-6 is not accurate enough for the independent SEE
  where a score probability is about 5e-6 (error 1.4e-3); the generator uses a five-point stencil
  with step 1e-7.
- **`equate`'s nominal weights** take $\gamma$ as the ratio of the highest possible scores,
  `max(scales(x)) / max(scales(v))`, not of the numbers of items. The two agree for number-right
  scores starting at 0; flexpyequate takes the numbers of items (`NominalWeights`), by default the
  number of score steps. As for the other mean equatings, `type = "mean"` has slope
  (range of Y)/(range of X), so the references pass `sx = 1, sy = 1`.
- **`equate`'s circle-arc equating with an anchor test** takes the middle point from its own
  synthetic means; for `method = "braun/holland"` these carry the effective weight described
  above. `method = "frequency estimation"` stops with an error in version 2.0.9 and is not a
  `midpoint` here. `chainmidp = "mean"` is `midpoint="chained_mean"`, `chainmidp = "linear"` is
  `"chained_linear"`.
- **Outside the end points `equate` continues the line $\ell$ through them**; flexpyequate joins
  the low point to the lowest possible scores (Livingston & Kim, 2009, p. 332) and the high
  point to the highest possible scores (§4.10). The two agree when those scale ends lie on
  $\ell$, as in the reference case with the low point at (6, 7) and the high point at the top
  of the scale. In the case with end points (6, 7) and (28, 33) on forms of 30 and 35 items
  they differ at the scores 0–5 and 29–30, by up to 0.36 (at $x = 30$: `equate` 35.36, above the
  highest possible score; flexpyequate 35). There the comparison with `equate` is limited to
  the scores between the end points and the rest is compared with the independent R
  implementation.
- **`equate`'s circle arc is not checked.** When the middle point is too far from the line
  through the end points (§4.10) `equate` returns the half-circle that misses the end points:
  with the points $(0, 0)$, $(2, 9)$, $(10, 10)$ it gives 4.71 (simplified) and 6.43 (symmetric)
  at $x = 0$. flexpyequate raises `SpecificationError`. When the middle point lies exactly on
  the line, `equate`'s simplified arc returns $x$ instead of the line (they differ when the two
  scales differ: 12 instead of 14 at the middle of scales 0–30 and 0–35), and its symmetric arc
  stops with "system is exactly singular"; flexpyequate returns the line. The second case
  occurs in bootstrap samples of small data sets, which is why the symmetric bootstrap
  reference uses `ACTmath`.
- **`equate` has no standard error** for circle-arc equating, for the nominal weights method or
  for composites (the `concordance` has no `se` column), so flexpyequate's analytic
  standard errors of these are validated against theory (cases T1–T3) and its bootstrap
  against `equate::bootstrap`.
- **`equate`'s BIC uses the number of cells.** `equate`'s table takes `BIC()` of the Poisson
  `glm`, $-2\ell + p \log K$ with $K$ the number of cells (41 for `ACTmath`). flexpyequate uses
  the number of examinees, $-2\ell + p \log N$ (§4.11). The two can choose
  different models: for `ACTmath` form X, degrees 1–8, `equate` chooses degree 6 and
  flexpyequate degree 4.
- **`equate`'s likelihood-ratio rule has a different default level**: $1 - 0.95^{1/(M - 1)}$ for
  $M$ models (0.0073 for eight). flexpyequate's `significance_level` is the level of each test
  and defaults to 0.05; `equate` is reproduced by passing its level.
- **`equate`'s CAIC counts one parameter more and has the other form**: its column is
  $G^2 + (1 + \log N)(p + 1)$ with $N$ the number of examinees (`deviance + (1 + log(N)) *
  (rank + 1)`), where Liu & Kolen (2019) and flexpyequate have $p$. The column differs from
  flexpyequate's `likelihood_ratio` plus $p\,(1 + \log N)$ by exactly $1 + \log N$ for every
  model, so the model with the smallest value is the same. `equate` cannot choose by it
  (`choosemethod = "caic"` is refused by `loglinear()`).
- **The columns CR and GM of `equate`'s table** are not provided, and neither is a choice by
  them.
- **`glm` replaces fitted frequencies below the machine epsilon (2.2e-16) by the machine
  epsilon** ("fitted rates numerically 0 occurred"). In four of the five bivariate models of
  `KBneat`, 12 to 15 of the 481 cells are affected; flexpyequate returns the fitted values themselves
  (down to 1e-21). The comparison of the fitted frequencies has an absolute tolerance of
  1e-15 for this reason.
- **An indicator term for a set with zero observed frequency** makes `glm` return fitted
  frequencies near zero with a warning ("fitted rates numerically 0 occurred"); the
  maximum-likelihood estimate does not exist. flexpyequate raises `SpecificationError`.
- **`kequate::cdist`** computes the conditional variance as $E[X^2] - \mu^2$, flexpyequate as
  $E[(X - \mu)^2]$; the two differ by rounding error only.
- **`equate::composite`** averages `equate` objects; its identity component is the line through
  the end points of the two scales. The references use forms with the same score scale, where
  that line is $x$.
- **`equate::bootstrap`** returns bias and RMSE only with `crit`; flexpyequate takes the function
  estimated from the whole sample as the criterion when none is given (§4.12). Albano (2016,
  appendix D) writes the standard error with the divisor $R$ and $\mathrm{RMSE}^2 =
  \mathrm{bias}^2 + \mathrm{SE}^2$; the package divides the standard error by $R - 1$, so
  $\mathrm{RMSE}^2 = \mathrm{bias}^2 + \frac{R - 1}{R}\mathrm{SE}^2$, as in flexpyequate.
- **`equate::composite`** does not require the weights to sum to 1; `average_equatings()` does.
  Its symmetric weights (`symmetric = TRUE`) are not provided (§4.12).
- **`equate`'s mean equating** multiplies by the ratio of the score ranges (E1); in a chain
  through forms of different length the reference uses `sx = 1, sy = 1`.
- **The standard error of equipercentile equating** (Lord, 1982; also R `equate`) has $p(1 - p)$
  in the term of form X, where the delta method on the score probabilities (Moses & Zhang, 2011),
  which the SEED uses, has $F(x_{j^*-1}) + r_{j^*}/4 - p^2$ (§4.12). In a simulation the
  latter agrees with the standard deviation of the equated scores.
- **`kequate("NEC", ...)`** has no weight for the synthetic population; its score probabilities
  are those of $w = 1/2$ (found by solving the design function for $w$). flexpyequate's default
  is $w = N_P / (N_P + N_Q)$, as for post-stratification; pass `synthetic_weight=0.5` to
  reproduce `kequate`.
- **`SNSequate::BB.smooth(nparm = 4)`** computes the variance with the divisor $N - 1$ (and
  the skewness and kurtosis unchanged); flexpyequate uses the divisor $N$. With `ACTmath` the
  parameters differ by 2e-4 (relative). It does not use its argument `rel` with `nparm = 4`
  (the result is the same for `rel = 0` and `rel = 0.8`). For the simulated data set of Q27,
  whose four-moment solution is valid, it returns another solution ($l = 0.24$), whose fitted
  distribution has kurtosis 2.574 where the observed one has 2.546; flexpyequate and
  `betafunctions` reproduce the four moments. That case is not compared with `SNSequate`.
- **`betafunctions::HB.beta.tp.fit`** returns the four-moment solution without checking it
  (upper limit 1.014 for form X of `ACTmath`) unless `failsafe = TRUE`, which then fits a
  two-parameter model; flexpyequate fits three moments (Hanson, 1991). **`Lords.k`** uses the
  variance with the divisor $N - 1$. **`dBetaBinom` and `dBetacBinom`** integrate numerically
  and are off by up to 1e-6 when a shape parameter is below 1.

## 8. Planned milestones (E9–E13)

E9 (§4.11) and E10 (§4.12) are implemented, and of E11 the design with covariates (§4.13); the two kernels of E11 are not (the sources could not be obtained, §4.13). Of E12 the beta binomial model is implemented (§4.14); cubic-spline postsmoothing is not (the sources could not be obtained, §4.14). E13 is implemented (§4.15, §4.16; the model with covariates is postponed, below). Each milestone gets its own section in §4 (formulas, sources, decisions) before
any code (§1). The column "Reference" is the result of a survey of the installed packages
(R 4.6.2, `equate` 2.0.9, `kequate` 1.6.4, `SNSequate` 1.3-5; `betafunctions` for E12); the survey of E9–E13 was cut
short, and "not checked" means exactly that.

**Decision** (owner, 2026-12-30): the milestones are done in the order of their numbers, E9 →
E10 → E11 → E12 → E13.

| | Content | Reference |
|---|---|---|
| E9 | Presmoothing: choice of the degree of the log-linear model (stepwise comparison, AIC, BIC), indicator terms for particular scores, Freeman–Tukey residuals, fit diagnostics for bivariate models (conditional moments) | `equate::presmoothing` (`stepup`, `compare`, `choose`, `scorefun`), `kequate::FTres`, `kequate::cdist`: run. `SNSequate::gof`: not checked. `equate`'s BIC uses the number of cells, not of examinees |
| E10 | Evaluation: SEED of the traditional methods, bias and RMSE of the bootstrap, population invariance (RMSD, REMSD), chains and weighted averages of equating functions | `equate::bootstrap(crit=)`, `equate::composite`, `kequate::genseed`, `SNSequate::SEED`: run. SEED of methods other than kernel equating and the invariance indices: no reference in R (theory or synthetic data, §1) |
| E11 | Kernel equating: non-equivalent groups with covariates, Epanechnikov and adaptive kernels | `kequate("NEC", ...)` (input: aggregated frequencies), `SNSequate::ker.eq` with `kert="epan"` and `"adap"`: run |
| E12 | Cubic-spline postsmoothing; presmoothing with the four-parameter beta binomial (strong true score) model | Cubic spline: no reference in R. Beta binomial: `SNSequate::BB.smooth`, CRAN `betafunctions` (the two differ; the causes are in §7, known differences) |
| E13 | Bayesian nonparametric equating | `SNSequate::BNP.eq` on CRAN is an empty stub; the implementation exists only in the GitHub version (not built). Karabatsos & Walker (2009) and Varas et al. (2020): no implementation found on CRAN |

**Decision** (owner, 2026-12-30): whether `kernel_equate()` takes the design names of `equate()`
is decided in E11, in its section of §4 (§5.1).

**Decision** (owner, 2026-12-30): in E13 the model of Varas, González & Quintana (2020) and the
model of Karabatsos & Walker (2009) come first. The model with covariates of González,
Barrientos & Quintana (2015) is postponed, and with it the decision on how examinee-level input
is passed (the library takes score distributions so far). The three articles are in the
References.

## References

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
  Springer. (Read as ETS RR-08-12.)
- Liang, T., & von Davier, A. A. (2014). Cross-validation: An alternative bandwidth selection
  method in kernel equating. *Applied Psychological Measurement, 38*, 281–295.
- Liou, M., & Cheng, P. E. (1995). Asymptotic standard error of equipercentile equating.
  *Journal of Educational and Behavioral Statistics, 20*, 259–286.
- Kolen, M. J. (1984). Effectiveness of analytic smoothing in equipercentile equating.
  *Journal of Educational Statistics, 9*(1), 25–44. https://doi.org/10.3102/10769986009001025
  (Not obtained.)
- Lord, F. M. (1950). *Notes on comparable scales for test scores* (ETS RB-50-48).
- Lord, F. M. (1965). A strong true-score theory, with applications. *Psychometrika, 30*(3),
  239–270. https://doi.org/10.1007/BF02289490 (Not read; cited through Hanson, 1991.)
- Lord, F. M. (1982). The standard error of equipercentile equating. *Journal of Educational
  Statistics, 7*, 165–174.
- Wallin, G., Häggström, J., & Wiberg, M. (2021). How important is the choice of bandwidth in
  kernel equating? *Applied Psychological Measurement, 45*, 518–535.
- Zu, J., & Yuan, K.-H. (2012). Standard error of linear observed-score equating for the NEAT
  design with nonnormally distributed data. *Journal of Educational Measurement, 49*, 190–213.
- Brennan, R. L., Wang, T., Kim, S., & Seol, J. (2009). *Equating recipes* (CASMA Monograph
  No. 1). University of Iowa. (Not obtained.)
- Golub, G. H., & Welsch, J. H. (1969). Calculation of Gauss quadrature rules. *Mathematics of
  Computation, 23*(106), 221–230.
- Hanson, B. A. (1991). *Method of moments estimates for the four-parameter beta compound
  binomial model and the calculation of classification consistency indexes* (ACT Research
  Report 91-5). American College Testing. https://files.eric.ed.gov/fulltext/ED344945.pdf
  (Equations 1–24 read in the scan at ERIC, 2026-12-31.)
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
  very small samples. *Educational and Psychological Measurement, 72*, 608–628. (Checked, 2026-12-30.)
- Dorans, N. J., & Holland, P. W. (2000). Population invariance and the equatability of tests:
  Basic theory and the linear case. *Journal of Educational Measurement, 37*(4), 281–306.
  doi:10.1111/j.1745-3984.2000.tb01088.x (Read as ETS RR-00-19, doi:10.1002/j.2333-8504.2000.tb01842.x;
  the equation numbers are those of the report. Bibliography checked at Crossref, 2026-12-30.)
- Moses, T., & Zhang, W. (2011). Standard errors of equating differences: Prior developments,
  extensions, and simulations. *Journal of Educational and Behavioral Statistics, 36*(6),
  779–803. doi:10.3102/1076998610396892 (Read as ETS RR-10-25, "Research on standard errors of
  equating differences", doi:10.1002/j.2333-8504.2010.tb02232.x; the journal article was not
  consulted. Checked at Crossref, 2026-12-30.)
- von Davier, A. A., Holland, P. W., & Thayer, D. T. (2004b). The chain and post-stratification
  methods for observed-score equating: Their relationship to population invariance. *Journal
  of Educational Measurement, 41*(1), 15–32. doi:10.1111/j.1745-3984.2004.tb01156.x (Not
  consulted; checked at Crossref, 2026-12-30.)
- Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.
  doi:10.1007/978-1-4899-4541-9 (Not consulted; checked at Crossref, 2026-12-30.)
- Holland, P. W., & Strawderman, W. E. (2011). How to average equating functions, if you must.
  In A. A. von Davier (Ed.), *Statistical models for test equating, scaling, and linking*
  (pp. 89–107). Springer. (Not consulted; cited through Albano, 2016.)
- Kim, S., von Davier, A. A., & Haberman, S. (2008). Small-sample equating using a synthetic
  linking function. *Journal of Educational Measurement, 45*, 325–342. (Not consulted; cited through Albano, 2016.)
- Kim, S., & Livingston, S. A. (2010). Comparisons among small sample equating methods in a
  common-item design. *Journal of Educational Measurement, 47*, 286–298. (Checked, 2026-12-30.)
- Livingston, S. A., & Kim, S. (2008). Small-sample equating by the circle-arc method. *ETS
  Research Report Series, 2008*(2). https://doi.org/10.1002/j.2333-8504.2008.tb02125.x
  (Bibliographic data from Crossref; the text was not consulted, cited through Kim &
  Livingston, 2010.)
- Livingston, S. A., & Kim, S. (2009). The circle-arc method for equating in small samples.
  *Journal of Educational Measurement, 46*, 330–343. (Checked, 2026-12-30.)
- Liu, C., & Kolen, M. J. (2020). A new statistic for selecting the smoothing parameter for
  polynomial loglinear equating under the random groups design. *Journal of Educational
  Measurement, 57*(3), 458–479. https://doi.org/10.1111/jedm.12257 (Published online 2019 and cited as Liu & Kolen, 2019. Volume, issue and pages from Crossref; equations 2–4 checked against the owner's copy of the article, 2026-12-30.)
- Bozdogan, H. (1987). Model selection and Akaike's Information Criterion (AIC): The general
  theory and its analytical extensions. *Psychometrika, 52*(3), 345–370.
  https://doi.org/10.1007/BF02294361 (Bibliographic data from Crossref; the text was not consulted, cited through Liu & Kolen, 2019, and Holland & Thayer, 2000.)
- Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on
  Automatic Control, 19*(6), 716–723. (Not consulted; the definition of the AIC.)
- Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics, 6*(2),
  461–464. (Not consulted; the definition of the BIC.)
- Karabatsos, G., & Walker, S. G. (2009). A Bayesian nonparametric approach to test equating.
  *Psychometrika, 74*(2), 211–232. https://doi.org/10.1007/s11336-008-9096-6
- González, J., Barrientos, A. F., & Quintana, F. A. (2015). Bayesian nonparametric estimation
  of test equating functions with covariates. *Computational Statistics & Data Analysis, 89*,
  222–244. https://doi.org/10.1016/j.csda.2015.03.012
- Varas, I. M., González, J., & Quintana, F. A. (2020). A Bayesian nonparametric latent approach
  for score distributions in test equating. *Journal of Educational and Behavioral Statistics,
  45*(6), 639–666. https://doi.org/10.3102/1076998620907381
  (The three articles of E13, §8: bibliographic data checked by the owner against Paperpile and
  Crossref, 2026-12-30. Karabatsos & Walker (2009) and Varas et al. (2020) with its online
  appendix were read on the owner's side, which supplied the formulas of §4.15 and §4.16;
  González et al. (2015) was not consulted.)
- Ishwaran, H., & James, L. F. (2001). Gibbs sampling methods for stick-breaking priors.
  *Journal of the American Statistical Association, 96*(453), 161–173. (Not consulted; cited by
  Varas et al., 2020, for the sampler.)
- Geweke, J. (2004). Getting it right: Joint distribution tests of posterior simulators.
  *Journal of the American Statistical Association, 99*(467), 799–804. (Not consulted; the idea
  of the test of T12. Bibliographic data from memory.)
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013).
  *Bayesian data analysis* (3rd ed.). CRC Press. (Not consulted; $\hat R$ and the effective
  sample size of §4.16 are written from the commonly stated form and checked against theory,
  T12.)
- Wiberg, M., & Bränberg, K. (2015). Kernel equating under the non-equivalent groups with
  covariates design. *Applied Psychological Measurement, 39*(5), 349–361.
  doi:10.1177/0146621614567939 (read as the PubMed Central full text, PMC5978600; equation
  numbers count its display equations. Checked at Crossref, 2026-12-31)
- Cid, J. A., & von Davier, A. A. (2015). Examining potential boundary bias effects in kernel
  smoothing on equating: An introduction for the adaptive and Epanechnikov kernels. *Applied
  Psychological Measurement, 39*(3), 208–222. doi:10.1177/0146621614555901 (main text read at
  PubMed Central, PMC5978534; the online appendices with the formulas were not obtained.
  Checked at Crossref, 2026-12-31)
- González, J., & von Davier, A. A. (2017). An illustration of the Epanechnikov and adaptive
  continuization methods in kernel equating. In L. A. van der Ark, M. Wiberg, S. A. Culpepper,
  J. A. Douglas, & W.-C. Wang (Eds.), *Quantitative psychology* (pp. 253–262). Springer.
  doi:10.1007/978-3-319-56294-0_23 (not obtained. Checked at Crossref, which has no editors;
  the editors are from the reference list of Wallin et al., 2021. 2026-12-31)
- Bränberg, K., & Wiberg, M. (2011). Observed score linear equating with covariates. *Journal
  of Educational Measurement, 48*(4), 419–440. doi:10.1111/j.1745-3984.2011.00153.x (not
  obtained, not used. Checked at Crossref, 2026-12-31)
- Reinsch, C. H. (1967). Smoothing by spline functions. *Numerische Mathematik, 10*, 177–183.
  (Not obtained.)
- Wang, T., & Kolen, M. J. (1994). *A quadratic curve equating method to equate the first three
  moments in equipercentile equating* (ACT Research Report 94-2). American College Testing.
