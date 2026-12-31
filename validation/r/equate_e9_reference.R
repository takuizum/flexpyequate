# flexpyequate E9 reference values (docs/DESIGN.md §4.11 and §7, cases Q17-Q20):
# comparison and choice of log-linear models, indicator terms, Freeman-Tukey residuals and
# conditional moments of bivariate distributions.
# Run from the repository root:  Rscript validation/r/equate_e9_reference.R
# Writes tests/reference/e9_presmoothing.json. CI does not run R.
#
# References:
# - stats::glm(family = poisson) with a strict convergence tolerance (epsilon = 1e-13): fitted
#   frequencies, deviance, logLik, AIC, BIC, df. Tight.
# - equate::presmoothing(compare = TRUE / choose = TRUE / scorefun = ): the table of models, the
#   chosen model and the fit with indicator columns. glm's default tolerance. Looser.
# - kequate::FTres and kequate::cdist: Freeman-Tukey residuals and conditional moments.
# - "by hand" in R: differences of deviances, pchisq, and the BIC with the number of examinees.
suppressMessages({
  library(equate)
  library(kequate)
  library(jsonlite)
})

strict <- glm.control(epsilon = 1e-13, maxit = 200)

model_summary <- function(fit) {
  n <- fit$y
  m <- fitted(fit)
  ll <- as.numeric(logLik(fit))
  k <- attr(logLik(fit), "df")
  list(fitted = unname(m),
       converged = fit$converged,
       n_parameters = k,
       degrees_of_freedom = df.residual(fit),
       log_likelihood = ll,
       likelihood_ratio = deviance(fit),
       pearson = sum((n - m)^2 / m),
       freeman_tukey = sum((sqrt(n) + sqrt(n + 1) - sqrt(4 * m + 1))^2),
       aic = AIC(fit),
       bic_cells = BIC(fit),                    # R: sample size = number of cells
       n_cells = nobs(fit),
       bic_examinees = -2 * ll + k * log(sum(n)), # by hand: sample size = number of examinees
       caic_examinees = -2 * ll + k * (1 + log(sum(n))), # by hand (Liu & Kolen, 2019, eq. 4)
       # The form of the article, G2 + penalty, with the deviance of glm.
       caic_g2_form = deviance(fit) + k * (1 + log(sum(n))),
       freeman_tukey_residuals = as.numeric(FTres(n, m)))
}

# Sequential comparison of nested models, by hand: difference of deviances, pchisq.
sequential <- function(fits) {
  dev <- sapply(fits, deviance)
  df <- sapply(fits, df.residual)
  d_dev <- c(NA, -diff(dev))
  d_df <- c(NA, -diff(df))
  list(difference = d_dev, difference_df = d_df,
       p_value = pchisq(d_dev, d_df, lower.tail = FALSE))
}

# The model that R's rule picks: the last one that is significantly better than the one before.
last_significant <- function(p, level) {
  hit <- which(p < level)
  if (length(hit) == 0) 1 else max(hit)
}

# ---- Q17: univariate, degrees 1..8 -------------------------------------------------------------
univariate_case <- function(name, scores, freq, max_degree, note = "") {
  tab <- as.freqtab(cbind(scores, freq))
  fits <- lapply(1:max_degree, function(d) {
    glm(freq ~ poly(scores, d), family = poisson, control = strict)
  })
  models <- lapply(seq_along(fits), function(d) {
    out <- model_summary(fits[[d]])
    out$degree <- d
    out
  })
  seq_tab <- sequential(fits)
  atab <- presmoothing(tab, smoothmethod = "loglinear", degrees = max_degree, compare = TRUE)
  chip_default <- 1 - (1 - 0.05)^(1 / (max_degree - 1))
  chosen <- function(method, ...) {
    attr(presmoothing(tab, smoothmethod = "loglinear", degrees = max_degree, choose = TRUE,
                      choosemethod = method, ...), "model")
  }
  aic <- sapply(models, function(m) m$aic)
  bic_n <- sapply(models, function(m) m$bic_examinees)
  caic_n <- sapply(models, function(m) m$caic_examinees)
  list(name = name, note = note, scores = scores, frequencies = freq, n = sum(freq),
       models = models, sequential = seq_tab,
       equate_table = list(likelihood_ratio = atab[, "Resid. Dev"], aic = atab[, "AIC"],
                           bic_cells = atab[, "BIC"],
                           # equate: deviance + (1 + log(N)) * (rank + 1)
                           caic_one_more_parameter = atab[, "CAIC"],
                           difference = atab[, "Deviance"],
                           difference_df = atab[, "Df"], p_value = atab[, "Pr(>Chi)"],
                           freeman_tukey = atab[, "FT"]),
       # 1-based model numbers, as R counts them.
       choice = list(
         aic_equate = chosen("aic"), aic_glm = which.min(aic),
         bic_cells_equate = chosen("bic"),
         bic_examinees_by_hand = which.min(bic_n),
         caic_examinees_by_hand = which.min(caic_n),
         caic_equate_column = which.min(atab[, "CAIC"]),
         likelihood_ratio_equate_default = chosen("chi"),
         likelihood_ratio_default_level = chip_default,
         likelihood_ratio_equate_0.05 = chosen("chi", chip = 0.05),
         likelihood_ratio_by_hand_0.05 = last_significant(seq_tab$p_value, 0.05),
         likelihood_ratio_equate_0.001 = chosen("chi", chip = 0.001),
         likelihood_ratio_by_hand_0.001 = last_significant(seq_tab$p_value, 0.001)))
}

tabulate_scores <- function(v, scores) as.numeric(table(factor(v, levels = scores)))

univariate <- list()
univariate[[1]] <- univariate_case("act_math_x", ACTmath$scale, ACTmath$xcount, 8,
                                   note = "equate::ACTmath form X")
univariate[[2]] <- univariate_case("act_math_y", ACTmath$scale, ACTmath$ycount, 8,
                                   note = "equate::ACTmath form Y")
set.seed(905)
scores <- 0:30
univariate[[3]] <- univariate_case(
  "small_sample", scores, tabulate_scores(rbinom(150, 30, rbeta(150, 5, 3)), scores), 6,
  note = "scores 0..30, N = 150, zero frequencies")

# ---- Q18: indicator terms ----------------------------------------------------------------------
indicator_case <- function(name, scores, freq, degree, indicators, note = "") {
  tab <- as.freqtab(cbind(scores, freq))
  columns <- lapply(indicators, function(set) as.numeric(scores %in% set))
  names(columns) <- paste0("ind", seq_along(columns))
  data <- data.frame(f = freq, columns)
  rhs <- paste(c(sprintf("poly(scores, %d)", degree), names(columns)), collapse = " + ")
  fit <- glm(as.formula(paste("f ~", rhs)), family = poisson, data = data, control = strict)
  out <- model_summary(fit)
  # equate: raw powers and the same indicator columns as its score function.
  powers <- sapply(1:degree, function(p) scores^p)
  colnames(powers) <- paste0("p", 1:degree)
  scorefun <- data.frame(powers, columns)
  out$equate_fitted <- as.numeric(presmoothing(tab, smoothmethod = "loglinear",
                                               scorefun = scorefun))
  c(list(name = name, note = note, scores = scores, frequencies = freq, degree = degree,
         indicators = indicators), out)
}

set.seed(906)
teeth_scores <- 0:40
teeth <- rbinom(3000, 40, rbeta(3000, 6, 5))
# Scores that are multiples of 5 are over-represented (rounding), and so is the score 0.
teeth <- ifelse(runif(3000) < 0.15, 5 * round(teeth / 5), teeth)
teeth[1:40] <- 0
teeth_freq <- tabulate_scores(teeth, teeth_scores)
indicators <- list(
  indicator_case("act_math_x_two_scores", ACTmath$scale, ACTmath$xcount, 3, list(5, 20),
                 note = "one term for the score 5 and one for the score 20"),
  indicator_case("teeth_zero", teeth_scores, teeth_freq, 4, list(0),
                 note = "one term for the score 0"),
  indicator_case("teeth_group", teeth_scores, teeth_freq, 4, list(0, seq(5, 40, by = 5)),
                 note = "one term for the score 0 and one shared by the multiples of 5")
)

# ---- Q19, Q20: bivariate (KBneat form X with its internal anchor) -------------------------------
xs <- 0:36
as <- 0:12
joint <- unclass(table(factor(KBneat$x[, 1], levels = xs), factor(KBneat$x[, 2], levels = as)))
dimnames(joint) <- NULL
# Row-major cells (X slowest), as flexpyequate flattens the table.
cells <- data.frame(x = rep(xs, each = length(as)), a = rep(as, times = length(xs)),
                    n = as.vector(t(joint)))
bivariate_model <- function(formula, degree, cross_terms) {
  fit <- glm(formula, family = poisson, data = cells, control = strict)
  out <- model_summary(fit)
  est <- matrix(out$fitted, nrow = length(xs), byrow = TRUE)
  out$fitted <- est
  out$freeman_tukey_residuals <- matrix(out$freeman_tukey_residuals, nrow = length(xs),
                                        byrow = TRUE)
  out$degree <- degree
  out$cross_terms <- cross_terms
  cd <- cdist(est, joint, xs, as)
  # est1: X given each anchor score (rows = anchor scores); est2: anchor given each X score.
  out$conditional_moments <- list(x_given_y = cd@est1, y_given_x = cd@est2)
  list(fit = fit, out = out)
}
bivariate <- list(
  bivariate_model(n ~ poly(x, 2) + poly(a, 2), c(2, 2), list()),
  bivariate_model(n ~ poly(x, 2) + poly(a, 2) + I(x * a), c(2, 2), list(c(1, 1))),
  bivariate_model(n ~ poly(x, 3) + poly(a, 3) + I(x * a), c(3, 3), list(c(1, 1))),
  bivariate_model(n ~ poly(x, 3) + poly(a, 3) + I(x * a) + I(x^2 * a) + I(x * a^2),
                  c(3, 3), list(c(1, 1), c(2, 1), c(1, 2))),
  bivariate_model(n ~ poly(x, 4) + poly(a, 4) + I(x * a) + I(x^2 * a) + I(x * a^2),
                  c(4, 4), list(c(1, 1), c(2, 1), c(1, 2)))
)
bivariate_fits <- lapply(bivariate, function(b) b$fit)
bivariate_models <- lapply(bivariate, function(b) b$out)
bivariate_seq <- sequential(bivariate_fits)
observed_cd <- cdist(joint, joint, xs, as)
bivariate_choice <- list(
  aic_glm = which.min(sapply(bivariate_models, function(m) m$aic)),
  bic_examinees_by_hand = which.min(sapply(bivariate_models, function(m) m$bic_examinees)),
  caic_examinees_by_hand = which.min(sapply(bivariate_models, function(m) m$caic_examinees)),
  likelihood_ratio_by_hand_0.05 = last_significant(bivariate_seq$p_value, 0.05))

out <- list(
  meta = list(
    generator = "validation/r/equate_e9_reference.R",
    r_version = R.version.string,
    equate_version = as.character(packageVersion("equate")),
    kequate_version = as.character(packageVersion("kequate")),
    glm_epsilon = strict$epsilon,
    note = paste("models come from stats::glm with epsilon = 1e-13; equate_table, equate_fitted",
                 "and the *_equate choices from equate (glm default tolerance); bic_examinees,",
                 "sequential and the *_by_hand choices are written out in this script.",
                 "Model numbers in 'choice' are 1-based. NaN is written as null.")
  ),
  univariate = univariate,
  indicators = indicators,
  bivariate = list(name = "kb_neat_x", x_scores = xs, y_scores = as, joint_frequencies = joint,
                   n = sum(joint), models = bivariate_models, sequential = bivariate_seq,
                   choice = bivariate_choice,
                   observed_conditional_moments = list(x_given_y = observed_cd@obs1,
                                                       y_given_x = observed_cd@obs2))
)
path <- "tests/reference/e9_presmoothing.json"
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), path)
cat("wrote", path, "\n")
for (case in univariate) {
  cat(sprintf("%-12s N = %d, cells = %d, converged %s\n", case$name, case$n,
              case$models[[1]]$n_cells, all(sapply(case$models, function(m) m$converged))))
  print(unlist(case$choice))
  bic_r <- sapply(case$models, function(m) m$bic_cells)
  cat(sprintf("  max |equate BIC - glm BIC(cells)| = %.2e; BIC(cells) - BIC(examinees), model 1: %.4f\n",
              max(abs(case$equate_table$bic_cells - bic_r)),
              bic_r[1] - case$models[[1]]$bic_examinees))
}
for (case in indicators) {
  cat(sprintf("%-22s converged %s  max rel |equate - glm| = %.2e\n", case$name, case$converged,
              max(abs(case$equate_fitted / case$fitted - 1))))
}
cat("bivariate converged", sapply(bivariate_models, function(m) m$converged), "\n")
print(unlist(bivariate_choice))
print(bivariate_seq)
