# flexpyequate E11 reference values (docs/DESIGN.md §7, case Q26): kernel equating for
# non-equivalent groups with covariates (Wiberg & Bränberg, 2015), with log-linear models
# that have factor terms and interactions.
# Run from the repository root:  Rscript validation/r/equate_e11_reference.R   (about a minute)
# Writes tests/reference/e11_covariates.json. CI does not run R.
#
# References (as in equate_e6_reference.R):
# - "glm": fitted cell probabilities of the Poisson log-linear models.
# - "kequate_book": kequate("NEC", ...) with probability matrices, design matrices and sample
#   sizes times 1e8 (removes its N / (N - 1) variance factor); SEE and SEED multiplied by 1e4.
# - "kequate_default": the ordinary call with glm objects.
# - "independent": the design function (Wiberg & Bränberg, 2015, eq. 13) and the continuization
#   written out below, uniroot(tol = 1e-14), and a SEE from a finite-difference Jacobian with
#   respect to every cell probability.
suppressMessages({
  library(kequate)
  library(jsonlite)
})

strict <- glm.control(epsilon = 1e-13, maxit = 200)
BIG <- 1e8

# ----------------------------------------------------------------- independent implementation
kernel_cdf_of <- function(kernel) {
  switch(kernel,
         gaussian = list(cdf = pnorm, variance = 1),
         logistic = list(cdf = plogis, variance = pi^2 / 3),
         uniform = list(cdf = function(z) pmin(pmax(z + 0.5, 0), 1), variance = 1 / 12))
}
kernel_cdf <- function(v, scores, p, h, kernel) {
  k <- kernel_cdf_of(kernel)
  mu <- sum(scores * p)
  s2 <- sum((scores - mu)^2 * p)
  a <- sqrt(s2 / (s2 + k$variance * h^2))
  vapply(v, function(z) sum(p * k$cdf((z - a * scores - (1 - a) * mu) / (a * h))), numeric(1))
}
kernel_quantile <- function(u, scores, p, h, kernel) {
  vapply(u, function(target) {
    uniroot(function(z) kernel_cdf(z, scores, p, h, kernel) - target,
            c(min(scores) - 100, max(scores) + 100), tol = 1e-14)$root
  }, numeric(1))
}
# Rows: scores; columns: combinations of covariates.
design_nec <- function(P, Q, w) {
  tp <- colSums(P)
  tq <- colSums(Q)
  list(r = as.vector(P %*% (w + (1 - w) * tq / tp)),
       s = as.vector(Q %*% ((1 - w) + w * tp / tq)))
}
equate_nec <- function(P, Q, w, xs, ys, hx, hy, kernel = "gaussian") {
  d <- design_nec(P, Q, w)
  kernel_quantile(kernel_cdf(xs, xs, d$r, hx, kernel), ys, d$s, hy, kernel)
}
cell_covariance <- function(p, dm, n) {
  W <- diag(p) - tcrossprod(p)
  if (is.null(dm)) return(W / n)
  B <- qr.Q(qr(cbind(1, dm)))[, -1, drop = FALSE]
  W %*% B %*% solve(t(B) %*% W %*% B, t(B) %*% W) / n
}
delta_variance <- function(f, m, covariance, step = 1e-7) {
  jac <- sapply(seq_along(m), function(i) {
    at <- function(t) { mm <- m; mm[i] <- mm[i] + t; f(mm) }
    (-at(2 * step) + 8 * at(step) - 8 * at(-step) + at(-2 * step)) / (12 * step)
  })
  rowSums((jac %*% covariance) * jac)
}

# ----------------------------------------------------------------- data
# Two covariates: a grade with four ordered levels (1..4) and a kind of education with three
# nominal levels. Combination index (0-based): 3 * (grade - 1) + (education - 1).
set.seed(20261231)
simulate <- function(n, mean_ability, n_items, difficulty, p_education) {
  theta <- rnorm(n, mean_ability)
  grade <- pmin(pmax(round(2.5 + 0.9 * theta + rnorm(n, sd = 0.8)), 1), 4)
  education <- sample(1:3, n, replace = TRUE, prob = p_education)
  score <- rbinom(n, n_items, plogis(theta + 0.25 * (education - 2) - difficulty))
  list(score = score, grade = grade, education = education)
}
xs <- 0:20
ys <- 0:22
cells <- expand.grid(education = 1:3, grade = 1:4)  # education fastest: index 3 (g - 1) + (e - 1)
tabulate_cells <- function(d, scores) {
  index <- 3 * (d$grade - 1) + (d$education - 1)
  m <- unclass(table(factor(d$score, levels = scores), factor(index, levels = 0:11)))
  dimnames(m) <- NULL
  m
}
p_table <- tabulate_cells(simulate(3000, 0, 20, 0, c(0.5, 0.3, 0.2)), xs)
q_table <- tabulate_cells(simulate(2600, 0.35, 22, 0.1, c(0.3, 0.3, 0.4)), ys)

# Log-linear model: powers of the score (4), powers of the grade (2), factor(education), and
# the products score:grade, score:factor(education), grade:factor(education). Cells in
# column-major order (score fastest), as kequate wants.
smooth_cells <- function(m, scores) {
  frame <- data.frame(n = as.vector(m), score = rep(scores, times = 12),
                      grade = rep(cells$grade, each = length(scores)),
                      education = factor(rep(cells$education, each = length(scores))))
  fit <- glm(n ~ I(score) + I(score^2) + I(score^3) + I(score^4) + I(grade) + I(grade^2) +
               education + I(score):I(grade) + I(score):education + I(grade):education,
             family = poisson, data = frame, x = TRUE, control = strict)
  stopifnot(fit$converged)
  list(glm = fit, P = matrix(fitted(fit) / sum(m), nrow = length(scores)),
       dm = fit$x[, -1, drop = FALSE], n = sum(m))
}
sp <- smooth_cells(p_table, xs)
sq <- smooth_cells(q_table, ys)
cov_p <- cell_covariance(as.vector(sp$P), sp$dm, sp$n)
cov_q <- cell_covariance(as.vector(sq$P), sq$dm, sq$n)

h <- c(x = 0.61, y = 0.57)
book <- function(fit) {
  list(equated = fit@equating$eqYx, see = fit@equating$SEEYx * sqrt(BIG),
       seed_linear = fit@equating$SEEDYx * sqrt(BIG), linear_equated = fit@equating$eqYxLIN,
       linear_see = fit@equating$SEEYxLIN * sqrt(BIG), pre = fit@PRE$PREYx)
}
independent <- function(w, kernel, hx, hy) {
  fp <- function(P) equate_nec(P, sq$P, w, xs, ys, hx, hy, kernel)
  fq <- function(Q) equate_nec(sp$P, Q, w, xs, ys, hx, hy, kernel)
  list(equated = fp(sp$P),
       see = sqrt(delta_variance(fp, sp$P, cov_p) + delta_variance(fq, sq$P, cov_q)))
}
# kequate("NEC") has no weight argument. Its score probabilities are those of w = 1/2 (checked
# below by solving the design function for w).
w_kequate <- 0.5
fit <- kequate("NEC", xs, ys, sp$P, sq$P, sp$dm, sq$dm, sp$n * BIG, sq$n * BIG,
               hx = h["x"], hy = h["y"])
auto <- kequate("NEC", xs, ys, sp$P, sq$P, sp$dm, sq$dm, sp$n * BIG, sq$n * BIG)
default <- kequate("NEC", xs, ys, sp$glm, sq$glm, hx = h["x"], hy = h["y"])
d <- design_nec(sp$P, sq$P, w_kequate)
solved <- optimize(function(w) sum((design_nec(sp$P, sq$P, w)$r - fit@scores$X$r)^2), c(0, 1),
                   tol = 1e-12)$minimum
stopifnot(abs(solved - w_kequate) < 1e-6,
          max(abs(d$r - fit@scores$X$r)) < 1e-12, max(abs(d$s - fit@scores$Y$s)) < 1e-12)
gaussian <- list(
  weight = w_kequate, r = d$r, s = d$s,
  kequate_book = c(book(fit), list(penalty_bandwidth_x = auto@h$hx,
                                   penalty_bandwidth_y = auto@h$hy)),
  kequate_default = list(equated = default@equating$eqYx, see = default@equating$SEEYx),
  independent = independent(w_kequate, "gaussian", h["x"], h["y"]))
cat("gaussian done\n")

# Other weights: the independent implementation only.
# The last one is N_P / (N_P + N_Q), the default of flexpyequate.
weights <- lapply(c(0, 0.3, 1, sp$n / (sp$n + sq$n)), function(w) {
  d <- design_nec(sp$P, sq$P, w)
  list(weight = w, r = d$r, s = d$s, independent = independent(w, "gaussian", h["x"], h["y"]))
})
cat("weights done\n")

# Other kernels (kequate: slog = 1, bunif = 0.5, the kernels of flexpyequate).
h_other <- list(logistic = c(x = 0.5, y = 0.45), uniform = c(x = 1.2, y = 1.1))
kernels <- lapply(names(h_other), function(kernel) {
  hh <- h_other[[kernel]]
  fit <- kequate("NEC", xs, ys, sp$P, sq$P, sp$dm, sq$dm, sp$n * BIG, sq$n * BIG,
                 hx = hh["x"], hy = hh["y"], kernel = kernel)
  list(kernel = kernel, bandwidth_x = unname(hh["x"]), bandwidth_y = unname(hh["y"]),
       kequate_book = list(equated = fit@equating$eqYx, see = fit@equating$SEEYx * sqrt(BIG)),
       independent = independent(w_kequate, kernel, hh["x"], hh["y"]))
})
cat("kernels done\n")

# Without presmoothing: observed proportions and the multinomial covariance (independent only;
# kequate computes no SEE for unsmoothed data outside the EG design).
keep <- colSums(p_table) > 0 & colSums(q_table) > 0
stopifnot(all(keep))
P_obs <- p_table / sum(p_table)
Q_obs <- q_table / sum(q_table)
fp <- function(P) equate_nec(P, Q_obs, 0.5, xs, ys, h["x"], h["y"])
fq <- function(Q) equate_nec(P_obs, Q, 0.5, xs, ys, h["x"], h["y"])
unsmoothed <- list(
  weight = 0.5, equated = fp(P_obs),
  see = sqrt(delta_variance(fp, P_obs, cell_covariance(as.vector(P_obs), NULL, sum(p_table))) +
               delta_variance(fq, Q_obs, cell_covariance(as.vector(Q_obs), NULL, sum(q_table)))))

out <- list(
  meta = list(
    generator = "validation/r/equate_e11_reference.R",
    r_version = R.version.string,
    kequate_version = as.character(packageVersion("kequate")),
    sample_size_factor = BIG,
    note = paste("Matrices have the score in rows and the combination of covariates in columns;",
                 "combination index = 3 * (grade - 1) + (education - 1). kequate_book: sample",
                 "sizes times 1e8, SEE and SEED rescaled. independent: finite-difference SEE.")
  ),
  x_scores = xs, y_scores = ys,
  grade = cells$grade, education = cells$education,
  x_frequencies = p_table, y_frequencies = q_table,
  score_degree = 4,
  x_fitted_probabilities = sp$P, y_fitted_probabilities = sq$P,
  x_deviance = deviance(sp$glm), y_deviance = deviance(sq$glm),
  n_parameters = length(coef(sp$glm)),
  bandwidth_x = unname(h["x"]), bandwidth_y = unname(h["y"]),
  gaussian = gaussian, weights = weights, kernels = kernels, unsmoothed = unsmoothed
)
path <- "tests/reference/e11_covariates.json"
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE), path)
cat("wrote", path, "\n")
report <- function(label, k, i) {
  cat(sprintf("%-10s |kequate - independent| equated %.1e  see rel %.1e\n", label,
              max(abs(k$equated - i$equated)), max(abs(k$see / i$see - 1))))
}
report("gaussian", gaussian$kequate_book, gaussian$independent)
for (case in kernels) report(case$kernel, case$kequate_book, case$independent)
