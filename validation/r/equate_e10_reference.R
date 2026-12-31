# flexpyequate E10 reference values (docs/DESIGN.md §7, cases Q21-Q25): evaluation of equating
# functions -- bootstrap bias and RMSE, bootstrap SEED of the traditional methods, weighted
# averages and chains of equating functions, population invariance (RMSD, REMSD).
# Run from the repository root:  Rscript validation/r/equate_e10_reference.R   (about 2 minutes)
# Writes tests/reference/e10_evaluation.json. CI does not run R.
#
# References:
# - R `equate` (Albano, 2016): bootstrap(crit = , eqs = TRUE), bootstrap(args = list(...)) with
#   two methods on the same bootstrap samples, composite(), and equate(scores, y = equating)
#   to convert arbitrary scores.
# - Population invariance has no implementation in R: the formulas of Dorans & Holland (2000,
#   eqs. 2 and 3), with X equated to Y, are written out below on the equatings of `equate`.
suppressMessages({
  library(equate)
  library(jsonlite)
})

BOOTSTRAP_REPS <- 2000
SMALL_REPS <- 40

act_x <- as.freqtab(ACTmath[, 1:2])
act_y <- as.freqtab(ACTmath[, c(1, 3)])
kb_x <- freqtab(KBneat$x, scales = list(0:36, 0:12))
kb_y <- freqtab(KBneat$y, scales = list(0:36, 0:12))
margin_counts <- function(tab) as.numeric(margin(tab))
joint_counts <- function(tab) matrix(as.numeric(tab), nrow = nrow(tab))

# ----------------------------------------------------------------- Q21: bias and RMSE
act_linear <- equate(act_x, act_y, type = "linear")
act_equip <- equate(act_x, act_y, type = "equipercentile")
bias_case <- function(name, type, criterion, reps, keep) {
  fit <- bootstrap(act_x, act_y, type = type, reps = reps, crit = criterion, eqs = TRUE)
  out <- list(name = name, method = type, criterion = criterion, reps = reps,
              mean = fit$mean, se = fit$se, bias = fit$bias, rmse = fit$rmse)
  if (keep) out$replications <- t(fit$eqs)  # rows: replications
  out
}
set.seed(20261231)
bias_cases <- list(
  bias_case("linear_small", "linear", act_equip$concordance$yx, SMALL_REPS, TRUE),
  bias_case("linear_vs_equipercentile", "linear", act_equip$concordance$yx, BOOTSTRAP_REPS, FALSE),
  bias_case("equipercentile_vs_linear", "equipercentile", act_linear$concordance$yx,
            BOOTSTRAP_REPS, FALSE)
)

# ----------------------------------------------------------------- Q22: bootstrap SEED
seed_case <- function(name, data, x, y, first, second, ...) {
  fit <- bootstrap(x, y, args = list(first = first$equate, second = second$equate),
                   reps = BOOTSTRAP_REPS, eqs = TRUE, ...)
  difference <- fit$eqs$first - fit$eqs$second
  list(name = name, data = data, first = first$method, second = second$method,
       reps = BOOTSTRAP_REPS, seed = apply(difference, 1, sd),
       se_first = fit$se[, "first"], se_second = fit$se[, "second"])
}
set.seed(20261232)
seed_cases <- list(
  seed_case("linear_equipercentile", "act", act_x, act_y,
            list(method = "linear", equate = list(type = "linear")),
            list(method = "equipercentile", equate = list(type = "equipercentile"))),
  seed_case("tucker_chained_linear", "kb", kb_x, kb_y,
            list(method = "tucker", equate = list(type = "linear", method = "tucker")),
            list(method = "chained_linear", equate = list(type = "linear", method = "chained"))),
  seed_case("frequency_estimation_chained_equipercentile", "kb", kb_x, kb_y,
            list(method = "frequency_estimation",
                 equate = list(type = "equipercentile", method = "frequency estimation")),
            list(method = "chained_equipercentile",
                 equate = list(type = "equipercentile", method = "chained")))
)

# ----------------------------------------------------------------- Q23: weighted averages
BETWEEN <- c(0.5, 3.25, 10.75, 19.5, 27.1, 35.9)
average_case <- function(name, data, methods, equatings, weights) {
  fit <- composite(equatings, wc = weights, symmetric = FALSE)
  list(name = name, data = data, methods = methods, weights = weights,
       equated = fit[[1]]$concordance$yx,
       between = BETWEEN, between_equated = equate(BETWEEN, y = fit))
}
average_cases <- list(
  average_case("act_three_methods", "act", c("linear", "equipercentile", "mean"),
               list(act_linear, act_equip, equate(act_x, act_y, type = "mean")),
               c(0.5, 0.3, 0.2)),
  average_case("kb_tucker_chained_equipercentile", "kb", c("tucker", "chained_equipercentile"),
               list(equate(kb_x, kb_y, type = "linear", method = "tucker"),
                    equate(kb_x, kb_y, type = "equipercentile", method = "chained")),
               c(0.4, 0.6))
)

# ----------------------------------------------------------------- Q24: chains
set.seed(20261233)
simulate_form <- function(n, items, mean_logit) {
  ability <- rnorm(n)
  difficulty <- seq(-1.5, 1.5, length.out = items) - mean_logit
  probability <- plogis(outer(ability, difficulty, "-"))
  rowSums(matrix(runif(n * items), n, items) < probability)
}
form_x <- freqtab(simulate_form(1500, 20, 0.2), scales = 0:20)
form_y <- freqtab(simulate_form(1400, 25, 0.0), scales = 0:25)
form_z <- freqtab(simulate_form(1600, 30, -0.3), scales = 0:30)
form_w <- freqtab(simulate_form(1300, 22, 0.1), scales = 0:22)
chain_forms <- list(x = margin_counts(form_x), y = margin_counts(form_y),
                    z = margin_counts(form_z), w = margin_counts(form_w))
chain_case <- function(name, forms, types) {
  tabs <- list(x = form_x, y = form_y, z = form_z, w = form_w)[forms]
  scores <- scales(tabs[[1]])
  for (link in seq_along(types)) {
    # equate's mean equating rescales by the score ranges unless sx = sy = 1 (see E1).
    fit <- if (types[link] == "mean") {
      equate(tabs[[link]], tabs[[link + 1]], type = "mean", sx = 1, sy = 1)
    } else {
      equate(tabs[[link]], tabs[[link + 1]], type = types[link])
    }
    scores <- equate(scores, y = fit)
  }
  list(name = name, forms = forms, methods = types, equated = scores)
}
chain_cases <- list(
  chain_case("linear_linear", c("x", "y", "z"), c("linear", "linear")),
  chain_case("equipercentile_equipercentile", c("x", "y", "z"),
             c("equipercentile", "equipercentile")),
  chain_case("linear_equipercentile", c("x", "y", "z"), c("linear", "equipercentile")),
  chain_case("three_links", c("x", "y", "z", "w"), c("equipercentile", "linear", "mean"))
)

# ----------------------------------------------------------------- Q25: population invariance
# Dorans & Holland (2000), with X equated to Y:
#   RMSD(x) = sqrt(sum_j w_j [e_Pj(x) - e_P(x)]^2) / sd_YP
#   REMSD   = sqrt(sum_j w_j E_P{[e_Pj(X) - e_P(X)]^2}) / sd_YP,  E_P over X in P.
population_sd <- function(scores, counts) {
  p <- counts / sum(counts)
  sqrt(sum(p * (scores - sum(p * scores))^2))
}
ind_invariance <- function(total, groups, weights, x_counts, y_scores, y_counts) {
  mean_square <- rep(0, length(total))
  for (j in seq_along(groups)) mean_square <- mean_square + weights[j] * (groups[[j]] - total)^2
  sd_y <- population_sd(y_scores, y_counts)
  list(rmsd = sqrt(mean_square) / sd_y,
       remsd = sqrt(sum(x_counts / sum(x_counts) * mean_square)) / sd_y, sd_y = sd_y)
}
set.seed(20261234)
group_sizes <- list(two = c(900, 1300), three = c(700, 1100, 500))
group_shift <- list(two = c(-0.4, 0.3), three = c(-0.5, 0.0, 0.6))
# Form Y is harder for the higher groups, so that the equating depends on the group.
invariance_data <- lapply(names(group_sizes), function(name) {
  lapply(seq_along(group_sizes[[name]]), function(j) {
    n <- group_sizes[[name]][j]
    shift <- group_shift[[name]][j]
    list(x = margin_counts(freqtab(simulate_form(n, 20, shift), scales = 0:20)),
         y = margin_counts(freqtab(simulate_form(n + 50, 20, 0.6 * shift - 0.1), scales = 0:20)))
  })
})
names(invariance_data) <- names(group_sizes)
as_tab <- function(counts) as.freqtab(cbind(0:20, counts))
invariance_cases <- list()
for (name in names(invariance_data)) {
  groups <- invariance_data[[name]]
  x_total <- Reduce(`+`, lapply(groups, function(g) g$x))
  y_total <- Reduce(`+`, lapply(groups, function(g) g$y))
  default_weights <- sapply(groups, function(g) sum(g$x)) / sum(x_total)
  given_weights <- if (name == "two") c(0.5, 0.5) else c(0.2, 0.5, 0.3)
  for (type in c("mean", "linear", "equipercentile")) {
    total <- equate(as_tab(x_total), as_tab(y_total), type = type)$concordance$yx
    by_group <- lapply(groups, function(g) equate(as_tab(g$x), as_tab(g$y), type = type)$concordance$yx)
    invariance_cases[[length(invariance_cases) + 1]] <- list(
      name = paste(name, type, sep = "_"), data = name, method = type,
      default_weights = default_weights, given_weights = given_weights,
      default = ind_invariance(total, by_group, default_weights, x_total, 0:20, y_total),
      given = ind_invariance(total, by_group, given_weights, x_total, 0:20, y_total)
    )
  }
}

# ----------------------------------------------------------------- output
reference <- list(
  meta = list(
    r_version = R.version.string,
    equate_version = as.character(packageVersion("equate")),
    bootstrap_reps = BOOTSTRAP_REPS,
    note = paste("equate: R equate. Linear and mean equating use ddof = 1 (R's var).",
                 "Population invariance: Dorans & Holland (2000) written out in R.")
  ),
  data = list(
    act = list(x = margin_counts(act_x), y = margin_counts(act_y)),
    kb = list(x = joint_counts(kb_x), y = joint_counts(kb_y)),
    chain = chain_forms,
    invariance = invariance_data
  ),
  bias_cases = bias_cases, seed_cases = seed_cases, average_cases = average_cases,
  chain_cases = chain_cases, invariance_cases = invariance_cases
)
dir.create("tests/reference", showWarnings = FALSE, recursive = TRUE)
write_json(reference, "tests/reference/e10_evaluation.json", digits = NA, auto_unbox = TRUE,
           pretty = FALSE)
cat("Wrote tests/reference/e10_evaluation.json\n")
for (case in bias_cases) {
  cat(sprintf("%-28s max |bias| %.4f  max rmse %.4f\n", case$name, max(abs(case$bias)),
              max(case$rmse)))
}
for (case in seed_cases) cat(sprintf("%-46s max seed %.4f\n", case$name, max(case$seed)))
for (case in invariance_cases) cat(sprintf("%-22s remsd %.5f\n", case$name, case$default$remsd))
