# Theory

English | [日本語](theory.ja.md)

The definitions behind flexpyequate, in brief: what an equating function is, how each method
computes it, and where the standard errors come from. Each section ends with a pointer to the
[user guide](guide.md) section that shows the code. For full treatments see the references at
the end (Kolen & Brennan, 2014; von Davier, Holland & Thayer, 2004).

1. [Score distributions and percentile ranks](#1-score-distributions-and-percentile-ranks)
2. [Mean, linear and equipercentile equating](#2-mean-linear-and-equipercentile-equating)
3. [Linear methods with an anchor test](#3-linear-methods-with-an-anchor-test)
4. [Equipercentile methods with an anchor test](#4-equipercentile-methods-with-an-anchor-test)
5. [Methods for small samples](#5-methods-for-small-samples)
6. [Log-linear presmoothing](#6-log-linear-presmoothing)
7. [The four-parameter beta binomial model](#7-the-four-parameter-beta-binomial-model)
8. [Kernel equating](#8-kernel-equating)
9. [Standard errors of equating](#9-standard-errors-of-equating)
10. [Evaluating equating functions](#10-evaluating-equating-functions)
11. [Bayesian nonparametric equating](#11-bayesian-nonparametric-equating)

**Notation.** Form X has the possible scores $x_j$, $j = 1, \dots, J$, equally spaced with
increment $\delta$; form Y has $y_k$, $k = 1, \dots, K$. $n_j$ is the frequency of $x_j$,
$N = \sum_j n_j$ the sample size, $r_j = n_j / N$ and $s_k$ the score probabilities of X and Y,
$F$ and $G$ their cumulative distribution functions, $\mu_X$ and $\sigma_X^2$ the mean and
variance of X. The equating function $e_Y(x)$ puts a score of form X on the scale of form Y.

## 1. Score distributions and percentile ranks

Moments use the population form $\sigma_X^2 = \sum_j r_j (x_j - \mu_X)^2$ unless the sample
form (divisor $N - 1$) is asked for.

A discrete score is treated as spread uniformly over
$[x_j - \delta/2,\ x_j + \delta/2)$ (Kolen & Brennan, 2014, ch. 2). With $x^*$ the possible
score nearest to $x$, the **percentile rank** of $x$, written as a proportion, is

$$P(x) = F(x^* - \delta) + \frac{x - (x^* - \delta/2)}{\delta}\,\bigl[F(x^*) - F(x^* - \delta)\bigr]$$

between $x_1 - \delta/2$ and $x_J + \delta/2$, 0 below and 1 above. The **percentile** is its
inverse. Where a run of zero frequencies makes $F$ flat the inverse is not unique, and two
versions are defined,

$$P^{-1}_U(p) = x^*_U - \frac{\delta}{2} + \delta\,\frac{p - F(x^*_U - \delta)}{F(x^*_U) - F(x^*_U - \delta)},
\qquad x^*_U = \min\{x_j : F(x_j) > p\},$$

$$P^{-1}_L(p) = x^*_L + \frac{\delta}{2} + \delta\,\frac{p - F(x^*_L)}{F(x^*_L + \delta) - F(x^*_L)},
\qquad x^*_L = \max\{x_j : F(x_j) < p\},$$

with $P^{-1}(p) = \tfrac12\,[P^{-1}_U(p) + P^{-1}_L(p)]$, the middle of the flat stretch.

Guide: [score distributions](guide.md#2-score-distributions).

## 2. Mean, linear and equipercentile equating

For equivalent groups, and for the two margins of a single group (Kolen & Brennan, 2014,
ch. 2):

$$\text{mean:}\quad e_Y(x) = x - \mu_X + \mu_Y, \qquad
\text{linear:}\quad e_Y(x) = \frac{\sigma_Y}{\sigma_X}(x - \mu_X) + \mu_Y,$$

$$\text{equipercentile:}\quad e_Y(x) = Q^{-1}\bigl(P(x)\bigr),$$

with $P$ the percentile-rank function of X and $Q^{-1}$ the percentile function of Y of
section 1. Equipercentile equated scores lie in $[y_1 - \delta_Y/2,\ y_K + \delta_Y/2]$.

Guide: [equivalent groups](guide.md#3-equivalent-groups), [single group](guide.md#5-single-group).

## 3. Linear methods with an anchor test

Population 1 takes form X and the anchor V, population 2 takes form Y and V (Kolen & Brennan,
2014, ch. 4). The Tucker and the Levine observed-score methods equate linearly in a
**synthetic population** $T = w_1 P_1 + w_2 P_2$, $w_1 + w_2 = 1$, in which

$$\mu_s(X) = \mu_1(X) - w_2 \gamma_1 [\mu_1(V) - \mu_2(V)], \qquad
\mu_s(Y) = \mu_2(Y) + w_1 \gamma_2 [\mu_1(V) - \mu_2(V)],$$

$$\sigma_s^2(X) = \sigma_1^2(X) - w_2 \gamma_1^2 [\sigma_1^2(V) - \sigma_2^2(V)] + w_1 w_2 \gamma_1^2 [\mu_1(V) - \mu_2(V)]^2,$$

$$\sigma_s^2(Y) = \sigma_2^2(Y) + w_1 \gamma_2^2 [\sigma_1^2(V) - \sigma_2^2(V)] + w_1 w_2 \gamma_2^2 [\mu_1(V) - \mu_2(V)]^2 .$$

The methods differ in $\gamma_1$ (and $\gamma_2$, likewise from Y and V in population 2):

| Method | $\gamma_1$ |
|---|---|
| Tucker | $\sigma_1(X, V) / \sigma_1^2(V)$ |
| Levine, internal anchor | $\sigma_1^2(X) / \sigma_1(X, V)$ |
| Levine, external anchor | $[\sigma_1^2(X) + \sigma_1(X, V)] / [\sigma_1^2(V) + \sigma_1(X, V)]$ |

Levine true-score equating and chained linear equating use no synthetic population:

$$e_Y(x) = \frac{\gamma_2}{\gamma_1}[x - \mu_1(X)] + \mu_2(Y) + \gamma_2[\mu_1(V) - \mu_2(V)],$$

$$e_Y(x) = \mu_2(Y) + \frac{\sigma_2(Y)}{\sigma_2(V)}\Bigl[\mu_1(V) + \frac{\sigma_1(V)}{\sigma_1(X)}(x - \mu_1(X)) - \mu_2(V)\Bigr].$$

The Braun–Holland method is linear equating with the means and standard deviations of the
synthetic distributions of section 4.

Guide: [linear methods](guide.md#linear-methods).

## 4. Equipercentile methods with an anchor test

**Frequency estimation** (Kolen & Brennan, 2014, ch. 5) assumes that the distribution of a
form given the anchor score is the same in both populations. With $f_1(x \mid v)$ and
$g_2(y \mid v)$ those conditional distributions and $h_1$, $h_2$ the anchor distributions,
the synthetic distributions are

$$f_s(x) = w_1 f_1(x) + w_2 \sum_v f_1(x \mid v)\, h_2(v), \qquad
g_s(y) = w_1 \sum_v g_2(y \mid v)\, h_1(v) + w_2\, g_2(y),$$

and the equating function is the equipercentile function between them.

**Chained equipercentile** equating equates X to the anchor in population 1 and the anchor to Y
in population 2,

$$e_Y(x) = Q_2^{-1}\Bigl(H_2\bigl(H_1^{-1}(P_1(x))\bigr)\Bigr),$$

with $P_1$, $H_1$ the percentile-rank functions of X and V in population 1 and $H_2$, $Q_2$
those of V and Y in population 2.

Guide: [equipercentile methods](guide.md#equipercentile-methods).

## 5. Methods for small samples

**Nominal weights mean equating** (Babcock, Albano & Raymond, 2012) is mean equating in the
synthetic population of section 3, with the regression slopes replaced by ratios of test
lengths: $\gamma_1 = K_X / K_V$ and $\gamma_2 = K_Y / K_V$, where $K_X$, $K_Y$ and $K_V$ are
the numbers of items of the two forms and the anchor. No variance or covariance is estimated:

$$e_Y(x) = x - \mu_s(X) + \mu_s(Y).$$

**Circle-arc equating** (Livingston & Kim, 2009) takes as equating function an arc of a circle
through three points: a low point $(x_L, y_L)$ and a high point $(x_H, y_H)$ that do not depend
on the data, and a middle point $(x_M, y_M)$ estimated from the data (for equivalent groups
$(\mu_X, \mu_Y)$). With $\ell(x)$ the line through the two end points, the *simplified* arc is
that line plus an arc through $(x_L, 0)$, $(x_M, y_M^*)$ and $(x_H, 0)$, where
$y_M^* = y_M - \ell(x_M)$:

$$e_Y(x) = \ell(x) + y_c^* \pm \sqrt{r^{*2} - (x - x_c^*)^2},$$

with $(x_c^*, y_c^*)$ and $r^*$ the center and radius of that circle and the sign of $y_M^*$.
The *symmetric* arc is the circle through the three points themselves,
$e_Y(x) = y_c \pm \sqrt{r^2 - (x - x_c)^2}$ (the names are those of Kim & Livingston, 2010).

**Averaging with the identity** (the synthetic function of Kim, von Davier & Haberman, 2008):
$e(x) = w_I\, x + (1 - w_I)\, e_Y(x)$ for any equating function $e_Y$.

Guide: [methods for small samples](guide.md#methods-for-small-samples).

## 6. Log-linear presmoothing

A polynomial log-linear model for the frequencies of one score (Holland & Thayer, 2000),

$$\log(N r_j) = \beta_0 + \sum_{i=1}^{C} \beta_i\, x_j^{\,i},$$

and for the joint distribution of two scores, with cross terms $(a, b)$,

$$\log(N p_{jk}) = \beta_0 + \sum_{i=1}^{C_X} \beta_{Xi}\, x_j^{\,i} + \sum_{i=1}^{C_Y} \beta_{Yi}\, y_k^{\,i}
+ \sum_{(a,b)} \beta_{ab}\, x_j^{\,a} y_k^{\,b},$$

are fitted by maximum likelihood. The fitted distribution has the same first $C$ moments as the
observed one (and the cross moments $E[X^a Y^b]$ of the cross terms). An indicator term
$\beta_S\, 1\{x_j \in S\}$ for a set $S$ of scores makes the fitted total over $S$ equal to the
observed one.

With observed frequencies $n_j$, fitted frequencies $m_j$, log-likelihood $\ell$ and $p$
parameters (the intercept included), the Freeman–Tukey residuals and the information criteria
are

$$\mathrm{FT}_j = \sqrt{n_j} + \sqrt{n_j + 1} - \sqrt{4 m_j + 1},$$

$$\mathrm{AIC} = -2\ell + 2p, \qquad \mathrm{BIC} = -2\ell + p \log N, \qquad
\mathrm{CAIC} = -2\ell + p\,(1 + \log N),$$

with $N$ the number of examinees (Liu & Kolen, 2019).

The covariance matrix of the fitted probabilities, which the standard errors of kernel equating
need, is $C C^\top / N$ with the C-matrix of Holland & Thayer (1987).

Guide: [log-linear presmoothing](guide.md#8-log-linear-presmoothing).

## 7. The four-parameter beta binomial model

A strong true-score model for a number-correct score on $K$ items (Lord, 1965, as restated by
Hanson, 1991). The proportion-correct true score $\tau$ has a beta distribution on an interval
$(l, u)$, $0 \le l < u \le 1$,

$$\Pr(X = i) = \int_l^u \Pr(X = i \mid \tau, k)\, g(\tau \mid \alpha, \beta, l, u)\, d\tau,
\qquad
g(\tau \mid \alpha, \beta, l, u) =
\frac{(\tau - l)^{\alpha - 1} (u - \tau)^{\beta - 1}}{(u - l)^{\alpha + \beta - 1} B(\alpha, \beta)},$$

and the score given $\tau$ follows Lord's two-term approximation to the compound binomial
distribution, which is the binomial distribution when Lord's $k$ is 0. The four parameters are
estimated by the method of moments: the first four moments of the true score follow from the
factorial moments of the observed score, and $\alpha$, $\beta$, $l$, $u$ are chosen to
reproduce them. When that solution is not valid (a limit outside $[0, 1]$, for example), three
moments are fitted and the lower limit is chosen so that the kurtosis comes as close as
possible.

Guide: [the four-parameter beta binomial model](guide.md#the-four-parameter-beta-binomial-model).

## 8. Kernel equating

Kernel equating (von Davier, Holland & Thayer, 2004) has five steps: presmoothing, estimation
of the score probabilities $r$ and $s$ for the design, continuization, equating, and the
standard error of equating.

**Continuization.** With a kernel that has distribution function $K$, density $k$ and variance
$\sigma_V^2$ (the Gaussian kernel: $\Phi$, $\phi$, 1), a bandwidth $h_X > 0$ and
$a_X^2 = \sigma_X^2 / (\sigma_X^2 + \sigma_V^2 h_X^2)$,

$$F_{h}(x) = \sum_j r_j\, K\bigl(R_{jX}(x)\bigr), \qquad
R_{jX}(x) = \frac{x - a_X x_j - (1 - a_X)\mu_X}{a_X h_X}.$$

The continuous distribution has the mean and variance of the discrete one for every bandwidth.
The logistic kernel has $K(z) = 1 / (1 + e^{-z})$ and $\sigma_V^2 = \pi^2 / 3$, the uniform
kernel is uniform on $(-1/2, 1/2)$ with $\sigma_V^2 = 1/12$ (Lee & von Davier, 2011).

**Bandwidth.** By default the bandwidth minimizes

$$\mathrm{PEN}(h) = \sum_j \bigl(r_j - f_h(x_j)\bigr)^2 + \kappa \sum_j A_j (1 - B_j),$$

where $f_h$ is the density of $F_h$ and the second term counts the scores around which the
density is U-shaped; $\kappa$ is `penalty_weight`.

**Equating.** $e_Y(x) = G_{h_Y}^{-1}\bigl(F_{h_X}(x)\bigr)$. As the bandwidths grow, the
function tends to the linear equating function.

**Designs.** Each design gives $r$ and $s$ as functions of the estimated joint probabilities:
the two margins for a single group; weighted means of the margins of the two samples for the
counterbalanced design; for post-stratification with $T = wP + (1 - w)Q$ and anchor margins
$t_P$, $t_Q$,

$$r_j = \sum_l \Bigl[w + (1 - w)\frac{t_{Ql}}{t_{Pl}}\Bigr] p_{jl}, \qquad
s_k = \sum_l \Bigl[(1 - w) + w\frac{t_{Pl}}{t_{Ql}}\Bigr] q_{kl}.$$

The design with covariates (Wiberg & Bränberg, 2015) is the same with the combinations of
covariate values in place of the anchor scores. Chained equating continuizes four
distributions, X and the anchor in $P$ ($F_P$, $H_P$) and the anchor and Y in $Q$ ($H_Q$,
$G_Q$):

$$e_Y(x) = G_Q^{-1}\Bigl(H_Q\bigl(H_P^{-1}(F_P(x))\bigr)\Bigr).$$

**Standard error.** By the delta method the standard error of equating is the norm of a vector,
$\mathrm{SEE}_Y(x) = \lVert J_{e_Y}(x)\, J_{DF}\, C \rVert$, with $J_{e_Y}$ the derivatives of
the equating function with respect to $r$ and $s$, $J_{DF}$ the Jacobian of the design function
and $C$ the C-matrices of the independent samples. The standard error of the difference
between two equating functions estimated from the same data is the norm of the difference of
their vectors. The **percent relative error** compares the first ten moments of the equated
scores with those of Y: $\mathrm{PRE}(p) = 100\,[\mu_p(e_Y(X)) - \mu_p(Y)] / \mu_p(Y)$.

Guide: [kernel equating](guide.md#9-kernel-equating).

## 9. Standard errors of equating

**Delta method.** Mean and linear equating and the linear methods with an anchor test are
functions $e_Y(x) = c(\theta) + b(\theta)\, x$ of the means, variances and covariances $\theta$
of the samples, so

$$\mathrm{SE}[\hat e_Y(x)]^2 = g(x)^\top \Omega\, g(x), \qquad g(x) = \nabla c + x\,\nabla b,
\qquad \Omega = \operatorname{Cov}(\hat\theta)$$

(Kolen & Brennan, 2014, ch. 7). $\Omega$ is either the covariance matrix of sample moments
without an assumption about the distribution, or the one under normality. For linear equating
of equivalent groups the first gives the formula of Braun & Holland (1982),

$$\mathrm{SE}^2 = \sigma_Y^2\Bigl\{\frac{1}{N_X} + \frac{1}{N_Y}
+ \Bigl[\frac{\mathrm{sk}(X)}{N_X} + \frac{\mathrm{sk}(Y)}{N_Y}\Bigr] z
+ \Bigl[\frac{\mathrm{ku}(X) - 1}{4N_X} + \frac{\mathrm{ku}(Y) - 1}{4N_Y}\Bigr] z^2\Bigr\},
\qquad z = \frac{x - \mu_X}{\sigma_X},$$

with sk the skewness and ku the kurtosis, and the second
$\sigma_Y^2 (1/N_X + 1/N_Y)(1 + z^2/2)$. The Braun–Holland method is differentiated with
respect to the cell probabilities of the two joint distributions.

**Equipercentile equating of equivalent groups** (Lord, 1982). With $p = P(x)$,
$y^*_U = \min\{y_k : G(y_k) > p\}$, $G_0 = G(y^*_U - \delta_Y)$ and $g = G(y^*_U) - G_0$,

$$\mathrm{SE}^2 = \frac{\delta_Y^2}{g^2}\Bigl\{\frac{p(1 - p)}{N_X}
+ \frac{1}{N_Y}\Bigl[G_0 - p^2 + \frac{(p - G_0)^2}{g}\Bigr]\Bigr\}.$$

**Bootstrap.** Each replication draws as many examinees as the sample has, with replacement,
from every sample (the cells of a joint distribution are drawn, so the dependence between the
two scores is kept) and equates the bootstrap samples with the same method. The standard error
is the standard deviation of the equated scores over the replications.

Guide: [standard errors of equating](guide.md#7-standard-errors-of-equating).

## 10. Evaluating equating functions

**Bias and RMSE.** With $\hat e_b(x)$ the equated scores of bootstrap replication
$b = 1, \dots, B$, $\bar e(x)$ their mean and $e^c(x)$ a criterion function,

$$\mathrm{bias}(x) = \bar e(x) - e^c(x), \qquad
\mathrm{RMSE}(x) = \sqrt{\frac{1}{B} \sum_b \bigl[\hat e_b(x) - e^c(x)\bigr]^2}.$$

**Difference between two methods.** For two equating functions estimated from the same
samples, with $\delta$ the statistics both are computed from and $\Sigma_\delta$ their
covariance matrix (Moses & Zhang, 2011),

$$\mathrm{SEED}(x)^2 = \Bigl[\frac{\partial e_1(x)}{\partial \delta} -
\frac{\partial e_2(x)}{\partial \delta}\Bigr] \Sigma_\delta
\Bigl[\frac{\partial e_1(x)}{\partial \delta} - \frac{\partial e_2(x)}{\partial \delta}\Bigr]^\top .$$

**Population invariance** (Dorans & Holland, 2000). A population $P$ is divided into
subpopulations $P_j$ with weights $w_j$; $e_P$ is the equating function computed in $P$ and
$e_{P_j}$ the one computed in $P_j$. With $\sigma_{YP}$ the standard deviation of Y in $P$,

$$\mathrm{RMSD}(x) = \frac{\sqrt{\sum_j w_j\,[e_{P_j}(x) - e_P(x)]^2}}{\sigma_{YP}}, \qquad
\mathrm{REMSD} = \frac{\sqrt{\sum_j w_j\, E_P\{[e_{P_j}(X) - e_P(X)]^2\}}}{\sigma_{YP}},$$

where $E_P$ averages over the distribution of X in $P$.

Guide: [evaluating equating functions](guide.md#11-evaluating-equating-functions).

## 11. Bayesian nonparametric equating

**Independent Dirichlet processes** (Karabatsos & Walker, 2009). The two distribution functions
have independent priors $F_X \sim \mathrm{DP}(m_X, G_{0X})$ and
$F_Y \sim \mathrm{DP}(m_Y, G_{0Y})$, with precision $m$ and base distribution $G_0$. Given $n$
scores with empirical distribution function $\hat F$, the value of $F$ at a point has a beta
distribution, $F_X(x) \sim \mathrm{Beta}(a_X(x), b_X(x))$ with

$$a_X(x) = m_X G_{0X}(x) + n_X \hat F_X(x), \qquad
b_X(x) = m_X [1 - G_{0X}(x)] + n_X [1 - \hat F_X(x)],$$

and likewise for Y. The equating function is $e_Y(x) = F_Y^{-1}(F_X(x))$, and its posterior
distribution function at a score $x$ is

$$H_x(y) = \Pr\bigl(e_Y(x) \le y \mid \text{data}\bigr)
= \int_0^1 \bigl[1 - I_u(a_Y(y), b_Y(y))\bigr]\, \beta\bigl(u; a_X(x), b_X(x)\bigr)\, du,$$

with $I$ the regularised incomplete beta function and $\beta(\cdot\,; a, b)$ the beta density.
flexpyequate computes the posterior mean, median and credible interval from $H_x$ by numerical
integration.

**Latent mixture model** (Varas, González & Quintana, 2020). A score with $C + 1$ categories is
the interval in which a continuous latent variable $Z$ falls; the thresholds are fixed. $Z$
follows a Dirichlet process mixture of normal distributions, truncated to $C + 1$ components,

$$Z_i \mid K_i \sim N(\mu_{K_i}, 1 / s_{K_i}), \qquad \Pr(K_i = l) = p_l, \qquad
p_k = V_k \prod_{l < k} (1 - V_l), \quad V_l \sim \mathrm{Beta}(1, M),$$

with priors on the component means and precisions and on $M$. The model is fitted to each form
with a blocked Gibbs sampler (Ishwaran & James, 2001). For every draw the equipercentile
function between the two latent distributions, $\varphi = F_{Z_Y}^{-1} \circ F_{Z_X}$, is
evaluated at the positions of the form-X scores on the latent scale. The equated score is the
form-Y score whose interval holds most of these values, and its standard error is their
standard deviation.

Guide: [Bayesian nonparametric equating](guide.md#10-bayesian-nonparametric-equating).

## References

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

The other articles cited on this page are listed in the [user guide](guide.md#references).
