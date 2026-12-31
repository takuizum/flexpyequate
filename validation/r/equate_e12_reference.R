# flexpyequate E12 reference values (docs/DESIGN.md §4.14 and §7, case Q27): presmoothing with
# the four-parameter beta binomial model.
# Run from the repository root:  Rscript validation/r/equate_e12_reference.R
# Writes tests/reference/e12_beta_binomial.json. CI does not run R.
# Needs the CRAN packages equate (data), SNSequate and betafunctions.
#
# References:
# - betafunctions::HB.beta.tp.fit: method-of-moments estimates from four moments (no check of
#   the limits, so its upper limit can exceed 1), for Lord's k = 0 and k > 0.
# - betafunctions::dBetaBinom and dBetacBinom: observed-score probabilities for given
#   parameters, binomial and two-term compound binomial.
# - betafunctions::Lords.k: Lord's k from a reliability.
# - SNSequate::BB.smooth(nparm = 4): estimates and fitted probabilities, including the case in
#   which the four-moment solution is not valid. It uses the variance with divisor N - 1, so it
#   is called with all frequencies multiplied by 1e3, which brings the factor N / (N - 1) to
#   within 3e-7 of 1 (a larger multiplier exhausts the memory in BB.smooth).
#   Lords.k also uses the divisor N - 1; the JSON holds the mean and that variance.
suppressMessages({
  library(equate)
  library(SNSequate)
  library(betafunctions)
  library(jsonlite)
})

big <- 1e3

one_case <- function(freq, lord_k = 0, reliability = NULL) {
  n_items <- length(freq) - 1
  scores <- 0:n_items
  raw <- rep(scores, freq)
  out <- list(frequencies = freq, n_items = n_items)
  if (!is.null(reliability)) {
    lord_k <- Lords.k(raw, n_items, reliability)
    out$reliability <- reliability
    out$mean <- mean(raw)
    out$variance_n_minus_1 <- var(raw)
  }
  out$lord_k <- lord_k
  hb <- HB.beta.tp.fit(raw, n_items, lord_k)
  out$four_moments <- list(alpha = hb$alpha, beta = hb$beta, lower = hb$l, upper = hb$u)
  if (lord_k == 0) {
    sns <- BB.smooth(as.freqtab(cbind(scores, freq * big)), nparm = 4, rel = 0)
    out$snsequate <- list(alpha = sns$parameters[1], beta = sns$parameters[2],
                          lower = sns$parameters[3], upper = sns$parameters[4],
                          probabilities = as.numeric(sns$prob.est))
  }
  out
}

probabilities <- function(n_items, lord_k, lower, upper, alpha, beta) {
  scores <- 0:n_items
  p <- if (lord_k == 0) {
    dBetaBinom(scores, n_items, lower, upper, alpha, beta)
  } else {
    dBetacBinom(scores, n_items, lord_k, lower, upper, alpha, beta)
  }
  list(n_items = n_items, lord_k = lord_k, lower = lower, upper = upper, alpha = alpha,
       beta = beta, probabilities = as.numeric(p))
}

act_x <- as.numeric(as.freqtab(ACTmath[, 1:2]))
act_y <- as.numeric(as.freqtab(ACTmath[, c(1, 3)]))
set.seed(20261231)
simulated <- tabulate(rbinom(5000, 30, rBeta.4P(5000, 0.25, 0.9, 3, 2)) + 1, 31)

out <- list(
  meta = list(
    generated = format(Sys.time(), "%Y-%m-%d"),
    r = R.version.string,
    equate = as.character(packageVersion("equate")),
    SNSequate = as.character(packageVersion("SNSequate")),
    betafunctions = as.character(packageVersion("betafunctions")),
    frequency_multiplier = big
  ),
  cases = list(
    act_x = one_case(act_x),
    act_y = one_case(act_y),
    simulated = one_case(simulated),
    simulated_k2 = one_case(simulated, lord_k = 2),
    act_y_reliability = one_case(act_y, reliability = 0.9),
    act_x_reliability = one_case(act_x, reliability = 0.88)
  ),
  probabilities = list(
    probabilities(30, 0, 0.25, 0.9, 3, 2),
    probabilities(40, 0, 0.1, 1, 0.9, 1.8),
    probabilities(40, 0, 0, 0.95, 4.5, 0.7),
    probabilities(30, 2, 0.25, 0.9, 3, 2),
    probabilities(60, 3.5, 0.15, 0.85, 2.2, 3.1)
  )
)
write_json(out, "tests/reference/e12_beta_binomial.json", digits = NA, auto_unbox = TRUE,
           pretty = TRUE)
