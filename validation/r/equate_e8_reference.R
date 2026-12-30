# flexpyequate E8 reference values (docs/DESIGN.md §7, cases Q13-Q16): small-sample methods --
# nominal weights mean equating, circle-arc equating (simplified and symmetric) and the synthetic
# function (weighted average of an equating function and the identity).
# Run from the repository root:  Rscript validation/r/equate_e8_reference.R   (about 1 minute)
# Writes tests/reference/e8_small_sample.json. CI does not run R.
#
# Two references:
# - R `equate` (Albano, 2016): equate(type = "mean", method = "nominal weights"),
#   equate(type = "circle-arc", simple = , method = , chainmidp = ), composite(), bootstrap().
#   For the Braun-Holland middle point, equate's synthetic distributions carry the effective
#   weight ws * N1 / (ws * N1 + (1 - ws) * N2) (see equate_e4_reference.R); it is recorded as
#   `braun_holland_weight` and passed to flexpyequate.
# - `ind_*()` below: the formulas of DESIGN.md §4.10 (taken from Albano, 2016) written out with
#   population moments and probability weights. The simplified arc is evaluated in its plain
#   form y_c + sign * sqrt(r^2 - (x - x_c)^2), not in the rearranged form flexpyequate uses.
suppressMessages({
  library(equate)
  library(jsonlite)
})

BOOTSTRAP_REPS <- 2000
IDENTITY_WEIGHTS <- c(0.25, 0.5, 0.9)

# ----------------------------------------------------------------- independent implementation
ind_line <- function(x, low, high) low[2] + (high[2] - low[2]) / (high[1] - low[1]) * (x - low[1])

# Outside the end points: below the low point the line from the lowest possible scores to the
# low point (Livingston & Kim, 2009, p. 332); above the high point the line from the high point
# to the highest possible scores. equate continues the line through the two end points instead.
ind_outside <- function(xs, low, high, scale_low, scale_high) {
  out <- ind_line(xs, low, high)
  if (scale_low[1] < low[1]) out[xs < low[1]] <- ind_line(xs[xs < low[1]], scale_low, low)
  if (scale_high[1] > high[1]) out[xs > high[1]] <- ind_line(xs[xs > high[1]], high, scale_high)
  out
}

ind_circle_arc <- function(xs, low, mid, high, arc, scale_low = low, scale_high = high) {
  line <- ind_line(xs, low, high)
  inside <- xs >= low[1] & xs <= high[1]
  ystar <- mid[2] - ind_line(mid[1], low, high)
  sgn <- sign(ystar)
  if (arc == "symmetric") {
    a <- rbind(c(2 * (low[1] - high[1]), 2 * (low[2] - high[2])),
               c(2 * (mid[1] - high[1]), 2 * (mid[2] - high[2])))
    b <- c(low[1]^2 - high[1]^2 + low[2]^2 - high[2]^2,
           mid[1]^2 - high[1]^2 + mid[2]^2 - high[2]^2)
    center <- solve(a, b)
    r <- sqrt((center[1] - low[1])^2 + (center[2] - low[2])^2)
    curve <- center[2] + sgn * sqrt(pmax(r^2 - (xs - center[1])^2, 0))
  } else {
    xc <- (high[1]^2 - low[1]^2) / (2 * (high[1] - low[1]))
    yc <- (low[1]^2 * (high[1] - mid[1]) - (mid[1]^2 + ystar^2) * (high[1] - low[1]) +
             high[1]^2 * (mid[1] - low[1])) / (2 * ystar * (low[1] - high[1]))
    center <- c(xc, yc)
    r <- sqrt((xc - low[1])^2 + yc^2)
    curve <- line + yc + sgn * sqrt(pmax(r^2 - (xs - xc)^2, 0))
  }
  list(equated = ifelse(inside, curve, ind_outside(xs, low, high, scale_low, scale_high)),
       midpoint = unname(mid), center = unname(center),
       radius = unname(r))
}

group_moments <- function(joint, total_scores, anchor_scores) {
  p <- joint / sum(joint)
  px <- rowSums(p)
  pv <- colSums(p)
  mx <- sum(total_scores * px)
  mv <- sum(anchor_scores * pv)
  list(mx = mx, mv = mv, vx = sum((total_scores - mx)^2 * px),
       vv = sum((anchor_scores - mv)^2 * pv),
       cxv = sum(outer(total_scores - mx, anchor_scores - mv) * p))
}
ind_gamma <- function(g, method, internal, k_total, k_anchor) {
  if (method == "nominal_weights") k_total / k_anchor
  else if (method == "tucker") g$cxv / g$vv
  else if (internal) g$vx / g$cxv
  else (g$vx + g$cxv) / (g$vv + g$cxv)
}
ind_synthetic_means <- function(g1, g2, gamma1, gamma2, w1) {
  c(g1$mx - (1 - w1) * gamma1 * (g1$mv - g2$mv), g2$mx + w1 * gamma2 * (g1$mv - g2$mv))
}
ind_braun_holland_means <- function(joint1, joint2, xs, ys, w1) {
  p1 <- joint1 / sum(joint1)
  p2 <- joint2 / sum(joint2)
  h1 <- colSums(p1)
  h2 <- colSums(p2)
  stopifnot(all(h1 > 0), all(h2 > 0))
  fs <- w1 * rowSums(p1) + (1 - w1) * as.vector(sweep(p1, 2, h1, "/") %*% h2)
  gs <- w1 * as.vector(sweep(p2, 2, h2, "/") %*% h1) + (1 - w1) * rowSums(p2)
  c(sum(xs * fs), sum(ys * gs))
}
ind_midpoint <- function(method, g1, g2, joint1, joint2, xs, ys, w1, internal, k) {
  if (method == "chained_mean") return(c(g1$mx, g2$mx + g1$mv - g2$mv))
  if (method == "chained_linear") return(c(g1$mx, g2$mx + sqrt(g2$vx / g2$vv) * (g1$mv - g2$mv)))
  if (method == "braun_holland") return(ind_braun_holland_means(joint1, joint2, xs, ys, w1))
  ind_synthetic_means(g1, g2, ind_gamma(g1, method, internal, k[1], k[3]),
                      ind_gamma(g2, method, internal, k[2], k[3]), w1)
}

# ----------------------------------------------------------------- equate
equate_arc <- function(...) {
  eq <- equate(..., type = "circle-arc")
  list(equated = eq$concordance$yx,
       midpoint = c(eq$points["x", "mid"], eq$points["y", "mid"]),
       center = unname(eq$coefficients[c("xcenter", "ycenter")]),
       radius = unname(eq$coefficients["r"]))
}
equate_synthetic <- function(xt, yt, eq_args, identity_weight) {
  identity <- if (missing(yt)) equate(xt, type = "identity") else equate(xt, yt, type = "identity")
  fit <- if (missing(yt)) do.call(equate, c(list(xt), eq_args))
         else do.call(equate, c(list(xt, yt), eq_args))
  stopifnot(isTRUE(all.equal(identity$concordance$yx, identity$concordance$scale)))
  composite(list(identity, fit), wc = c(identity_weight, 1 - identity_weight),
            verbose = FALSE)[, 1]
}
bootstrap_se <- function(...) {
  fit <- bootstrap(..., reps = BOOTSTRAP_REPS)
  list(reps = BOOTSTRAP_REPS, se = as.numeric(fit$se), mean = as.numeric(fit$mean))
}
moments_of <- function(scores, frequencies) {
  p <- frequencies / sum(frequencies)
  m <- sum(scores * p)
  c(m, sqrt(sum((scores - m)^2 * p)))
}

# ----------------------------------------------------------------- equivalent groups, single group
arc_configs <- function(xs, ys, extra = list()) {
  base <- list(list(name = "score_range", low = c(min(xs), min(ys)), high = c(max(xs), max(ys))))
  c(base, extra)
}

eg_case <- function(name, xs, fx, ys, fy, note, extra_points = list(), synthetic = FALSE) {
  xt <- as.freqtab(cbind(xs, fx))
  yt <- as.freqtab(cbind(ys, fy))
  mx <- moments_of(xs, fx)
  my <- moments_of(ys, fy)
  mid <- c(mx[1], my[1])
  arcs <- list()
  for (config in arc_configs(xs, ys, extra_points)) {
    for (arc in c("simplified", "symmetric")) {
      arcs[[length(arcs) + 1]] <- list(
        points = config$name, arc = arc, low_point = config$low, high_point = config$high,
        equate = equate_arc(xt, yt, simple = arc == "simplified", lowp = config$low,
                            highp = config$high),
        independent = ind_circle_arc(xs, config$low, mid, config$high, arc,
                                     c(min(xs), min(ys)), c(max(xs), max(ys))))
    }
  }
  out <- list(name = name, note = note, design = "equivalent_groups", x_scores = xs,
              y_scores = ys, x_frequencies = fx, y_frequencies = fy, circle_arc = arcs)
  if (synthetic) {
    slope <- my[2] / mx[2]
    linear <- my[1] - slope * mx[1] + slope * xs
    arc <- ind_circle_arc(xs, c(min(xs), min(ys)), mid, c(max(xs), max(ys)), "simplified")$equated
    out$synthetic <- unlist(lapply(IDENTITY_WEIGHTS, function(w) list(
      list(method = "linear", identity_weight = w,
           equate = equate_synthetic(xt, yt, list(type = "linear"), w),
           independent = (1 - w) * linear + w * xs,
           note = "equate: N - 1 variances (ddof = 1); independent: ddof = 0"),
      list(method = "equipercentile", identity_weight = w,
           equate = equate_synthetic(xt, yt, list(type = "equipercentile"), w)),
      list(method = "circle_arc", identity_weight = w,
           equate = equate_synthetic(xt, yt, list(type = "circle-arc"), w),
           independent = (1 - w) * arc + w * xs))), recursive = FALSE)
  }
  out
}

sg_case <- function(name, data, xs, ys, note) {
  xt <- freqtab(data, scales = list(xs, ys), design = "sg")
  joint <- unclass(table(factor(data[, 1], levels = xs), factor(data[, 2], levels = ys)))
  dimnames(joint) <- NULL
  mid <- c(moments_of(xs, rowSums(joint))[1], moments_of(ys, colSums(joint))[1])
  low <- c(min(xs), min(ys))
  high <- c(max(xs), max(ys))
  arcs <- lapply(c("simplified", "symmetric"), function(arc) list(
    points = "score_range", arc = arc, low_point = low, high_point = high,
    equate = equate_arc(xt, simple = arc == "simplified"),
    independent = ind_circle_arc(xs, low, mid, high, arc)))
  list(name = name, note = note, design = "single_group", x_scores = xs, y_scores = ys,
       joint_frequencies = joint, circle_arc = arcs)
}

# ----------------------------------------------------------------- anchor test
neat_case <- function(name, xdata, ydata, xs, ys, vs, internal, note, synthetic = FALSE) {
  xt <- freqtab(xdata, scales = list(xs, vs))
  yt <- freqtab(ydata, scales = list(ys, vs))
  joint1 <- unclass(table(factor(xdata[, 1], levels = xs), factor(xdata[, 2], levels = vs)))
  joint2 <- unclass(table(factor(ydata[, 1], levels = ys), factor(ydata[, 2], levels = vs)))
  dimnames(joint1) <- dimnames(joint2) <- NULL
  n1 <- sum(joint1)
  n2 <- sum(joint2)
  g1 <- group_moments(joint1, xs, vs)
  g2 <- group_moments(joint2, ys, vs)
  k <- c(max(xs), max(ys), max(vs))  # number-right scores from 0: K = highest score
  low <- c(min(xs), min(ys))
  high <- c(max(xs), max(ys))
  equate_method <- c(nominal_weights = "nominal weights", tucker = "tucker",
                     levine_observed = "levine", braun_holland = "braun/holland")
  chained_pair <- function(midpoint_method, chainmidp) {
    mid <- ind_midpoint(midpoint_method, g1, g2, joint1, joint2, xs, ys, NA, internal, k)
    lapply(c("simplified", "symmetric"), function(arc) list(
      midpoint_method = midpoint_method, arc = arc,
      equate = equate_arc(xt, yt, simple = arc == "simplified", method = "chained",
                          chainmidp = chainmidp),
      independent = ind_circle_arc(xs, low, mid, high, arc)))
  }
  weights <- lapply(list(-1, 1, 0.5, 0.2), function(ws) {
    w1 <- if (ws == -1) n1 / (n1 + n2) else ws
    bh_weight <- w1 * n1 / (w1 * n1 + (1 - w1) * n2)
    nominal <- equate(xt, yt, type = "mean", method = "nominal weights", ws = ws, sx = 1, sy = 1)
    stopifnot(isTRUE(all.equal(unname(nominal$coefficients["slope"]), 1)))
    means <- ind_midpoint("nominal_weights", g1, g2, joint1, joint2, xs, ys, w1, internal, k)
    arcs <- unlist(lapply(names(equate_method), function(method) {
      weight <- if (method == "braun_holland") bh_weight else w1
      mid <- ind_midpoint(method, g1, g2, joint1, joint2, xs, ys, weight, internal, k)
      lapply(c("simplified", "symmetric"), function(arc) list(
        midpoint_method = method, arc = arc,
        equate = equate_arc(xt, yt, simple = arc == "simplified",
                            method = equate_method[[method]], ws = ws, internal = internal),
        independent = ind_circle_arc(xs, low, mid, high, arc)))
    }), recursive = FALSE)
    list(weight = w1, braun_holland_weight = bh_weight,
         nominal_weights = list(
           equate = list(intercept = unname(nominal$coefficients["intercept"]),
                         gamma = unname(nominal$gamma), synthetic_mean = nominal$synthstats$mean,
                         equated = nominal$concordance$yx),
           independent = list(intercept = means[2] - means[1], gamma = c(k[1], k[2]) / k[3],
                              synthetic_mean = means, equated = xs - means[1] + means[2])),
         circle_arc = arcs)
  })
  out <- list(name = name, note = note, anchor = if (internal) "internal" else "external",
              x_scores = xs, y_scores = ys, anchor_scores = vs, n_items = k,
              x_joint_frequencies = joint1, y_joint_frequencies = joint2, weights = weights,
              circle_arc_chained = c(chained_pair("chained_mean", "mean"),
                                     chained_pair("chained_linear", "linear")))
  if (synthetic) {
    w1 <- n1 / (n1 + n2)
    gt <- c(ind_gamma(g1, "tucker", internal), ind_gamma(g2, "tucker", internal))
    dm <- g1$mv - g2$mv
    dv <- g1$vv - g2$vv
    ms <- ind_synthetic_means(g1, g2, gt[1], gt[2], w1)
    slope <- sqrt((g2$vx + w1 * gt[2]^2 * dv + w1 * (1 - w1) * gt[2]^2 * dm^2) /
                    (g1$vx - (1 - w1) * gt[1]^2 * dv + w1 * (1 - w1) * gt[1]^2 * dm^2))
    tucker <- ms[2] - slope * ms[1] + slope * xs
    nm <- ind_midpoint("nominal_weights", g1, g2, joint1, joint2, xs, ys, w1, internal, k)
    out$synthetic <- unlist(lapply(IDENTITY_WEIGHTS, function(w) list(
      list(method = "tucker", identity_weight = w,
           equate = equate_synthetic(xt, yt, list(type = "linear", method = "tucker"), w),
           independent = (1 - w) * tucker + w * xs,
           note = "equate: ddof = 1; independent: ddof = 0"),
      list(method = "nominal_weights", identity_weight = w,
           equate = equate_synthetic(xt, yt, list(type = "mean", method = "nominal weights",
                                                  sx = 1, sy = 1), w),
           independent = (1 - w) * (xs - nm[1] + nm[2]) + w * xs),
      list(method = "chained_equipercentile", identity_weight = w,
           equate = equate_synthetic(xt, yt, list(type = "equipercentile", method = "chained"),
                                     w)))), recursive = FALSE)
  }
  out
}

# ----------------------------------------------------------------- data
set.seed(20261230)
act_scores <- ACTmath[, 1]
# Q14-b: small samples, forms of different length; the form-Y items are easier, so that the
# middle point lies above the line through the end points (ACTmath: below).
small_x <- rbinom(80, 30, plogis(rnorm(80, 0.1, 0.9)))
small_y <- rbinom(100, 35, plogis(rnorm(100, 0.6, 0.9)))
small_fx <- as.vector(table(factor(small_x, levels = 0:30)))
small_fy <- as.vector(table(factor(small_y, levels = 0:35)))
# Q14-c: single group.
theta <- rnorm(150)
sg_data <- cbind(x = rbinom(150, 20, plogis(0.9 * theta - 0.2)),
                 y = rbinom(150, 20, plogis(0.9 * theta + 0.3)))
# Q13-b / Q14-e: the external-anchor data of equate_e4_reference.R.
set.seed(20261127)
simulate <- function(n, n_items, n_anchor, shift) {
  theta <- rnorm(n, shift, 1)
  cbind(total = rbinom(n, n_items, plogis(0.9 * theta + 0.2)),
        anchor = rbinom(n, n_anchor, plogis(0.8 * theta)))
}
external_x <- simulate(1200, 30, 12, 0.25)
external_y <- simulate(2000, 35, 12, -0.1)

set.seed(20261231)
eg_cases <- list(
  eg_case("act_math", act_scores, ACTmath[, 2], act_scores, ACTmath[, 3],
          note = "equate::ACTmath; middle point below the line", synthetic = TRUE),
  eg_case("small_unequal_length", 0:30, small_fx, 0:35, small_fy,
          note = "N = 80 and 100; X 0..30, Y 0..35; middle point above the line",
          extra_points = list(
            list(name = "chance_low_point", low = c(6, 7), high = c(30, 35)),
            list(name = "both_points_inside", low = c(6, 7), high = c(28, 33)))))
sg_cases <- list(sg_case("single_group", sg_data, 0:20, 0:20, note = "N = 150, forms 0..20"))
neat_cases <- list(
  neat_case("kb_neat", KBneat$x, KBneat$y, 0:36, 0:36, 0:12, internal = TRUE,
            note = "equate::KBneat, internal anchor", synthetic = TRUE),
  neat_case("external_anchor", external_x, external_y, 0:30, 0:35, 0:12, internal = FALSE,
            note = "external anchor 0..12; X 0..30 (N = 1200), Y 0..35 (N = 2000)"))

# ----------------------------------------------------------------- bootstrap (Q16)
kb_x <- freqtab(KBneat$x, scales = list(0:36, 0:12))
kb_y <- freqtab(KBneat$y, scales = list(0:36, 0:12))
small_xt <- as.freqtab(cbind(0:30, small_fx))
small_yt <- as.freqtab(cbind(0:35, small_fy))
bootstraps <- list(
  list(name = "nominal_weights", data = "kb_neat", method = "nominal_weights",
       equate = bootstrap_se(kb_x, kb_y, type = "mean", method = "nominal weights", sx = 1,
                             sy = 1)),
  list(name = "circle_arc_tucker", data = "kb_neat", method = "circle_arc", midpoint = "tucker",
       arc = "simplified",
       equate = bootstrap_se(kb_x, kb_y, type = "circle-arc", method = "tucker")),
  list(name = "circle_arc_small", data = "small_unequal_length", method = "circle_arc",
       arc = "simplified", equate = bootstrap_se(small_xt, small_yt, type = "circle-arc")),
  # Symmetric arc: not on the small data. A bootstrap sample whose middle point falls exactly
  # on the line through the end points (means k/80 and m/100 with m/100 = (35/30) k/80) stops
  # equate with "system is exactly singular".
  list(name = "circle_arc_act_symmetric", data = "act_math", method = "circle_arc",
       arc = "symmetric",
       equate = bootstrap_se(as.freqtab(ACTmath[, 1:2]), as.freqtab(ACTmath[, c(1, 3)]),
                             type = "circle-arc", simple = FALSE)))

out <- list(
  meta = list(
    generator = "validation/r/equate_e8_reference.R",
    r_version = R.version.string,
    equate_version = as.character(packageVersion("equate")),
    bootstrap_reps = BOOTSTRAP_REPS,
    note = paste("equate: R equate. independent: the formulas of DESIGN.md section 4.10",
                 "written out with population moments. circle-arc `center` and `radius` are",
                 "those of the circle in the formula (for the simplified arc, the circle through",
                 "(x_L, 0), (x_M, y_M*), (x_H, 0)). Braun-Holland middle points use",
                 "braun_holland_weight.")
  ),
  eg_cases = eg_cases, sg_cases = sg_cases, neat_cases = neat_cases, bootstraps = bootstraps
)
path <- "tests/reference/e8_small_sample.json"
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), path)
cat("wrote", path, "\n")

gap <- function(a, b) max(abs(unlist(a) - unlist(b)))
for (case in c(eg_cases, sg_cases)) {
  for (arc in case$circle_arc) {
    cat(sprintf("%-22s %-18s %-10s max|equate - independent| = %.2e  mid = (%.4f, %.4f)\n",
                case$name, arc$points, arc$arc, gap(arc$equate$equated, arc$independent$equated),
                arc$independent$midpoint[1], arc$independent$midpoint[2]))
  }
}
for (case in neat_cases) {
  for (w in case$weights) {
    cat(sprintf("%-16s w1 = %.4f nominal: %.2e\n", case$name, w$weight,
                gap(w$nominal_weights$equate$equated, w$nominal_weights$independent$equated)))
    for (arc in w$circle_arc) {
      cat(sprintf("    %-16s %-10s %.2e\n", arc$midpoint_method, arc$arc,
                  gap(arc$equate$equated, arc$independent$equated)))
    }
  }
  for (arc in case$circle_arc_chained) {
    cat(sprintf("    %-16s %-10s %.2e\n", arc$midpoint_method, arc$arc,
                gap(arc$equate$equated, arc$independent$equated)))
  }
}
