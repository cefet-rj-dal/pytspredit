#!/usr/bin/env Rscript
# Parity reference for the AN-shift gearbox (ts_an), causal envelope
# (an_envelope_bounds / apply_an_envelope), and PACF significance lag detector
# (detect_lags / ts_lagmap("pacf_sig")).
# Mirrors ts_an.R, ts_an_envelope.R, ts_lagmap.R + tslagutils.R, exporting
# develop/parity/an_ref.json. Run from the repo root with tspredit loaded:
#   /c/R/R-4.5.0/bin/Rscript.exe develop/parity/an.R
suppressWarnings(suppressMessages({
  library(daltoolbox)
  if (requireNamespace("pkgload", quietly = TRUE) && dir.exists("../tspredit")) {
    pkgload::load_all("../tspredit", quiet = TRUE)
  } else {
    library(tspredit)
  }
  if (!requireNamespace("jsonlite", quietly = TRUE)) stop("jsonlite not installed")
  library(jsonlite)
}))

y_tsd <- read.csv("src/pytspredit/data/tsd.csv")$y
sw <- 10L
w_tsd <- ts_data(y_tsd, sw)

# Deterministic positive multiplicative-like series (no RNG drift)
t_idx <- seq_len(80L)
y_pos <- exp(seq(log(10), log(200), length.out = 80L)) * (1 + 0.08 * sin(t_idx * 0.7))
w_pos <- ts_data(y_pos, sw)

as_rows <- function(m) {
  m <- as.matrix(m)
  lapply(seq_len(nrow(m)), function(i) as.numeric(m[i, ]))
}

gears <- c("S", "L", "D")
gear_tr <- list()
gear_clamped <- list()
for (g in gears) {
  obj <- daltoolbox::fit(ts_an(horizon = 1L, gear = g, margin = 0.1, envelope = TRUE), w_pos)
  tr <- transform(obj, w_pos)
  gear_tr[[g]] <- as_rows(tr)
  extreme_hi <- rep(1000, nrow(tr))
  gear_clamped[[g]] <- as.numeric(inverse_transform(obj, tr, extreme_hi))
}

auto_short <- daltoolbox::fit(ts_an(horizon = 1L), w_pos)
auto_long <- daltoolbox::fit(ts_an(horizon = 12L), w_pos)
ve_pos <- variance_exponent(y_pos, m = 7L)

env_bounds <- an_envelope_bounds(y_tsd[1:30], horizon = 3L)
env_clipped <- apply_an_envelope(c(-10, 0.2, 10), y_tsd[1:30], horizon = 3L)

io_tsd <- ts_projection(w_tsd)
lm_sig <- daltoolbox::fit(ts_lagmap(method = "pacf_sig"), io_tsd$input, io_tsd$output)

ref <- list(
  y_tsd = as.numeric(y_tsd),
  y_pos = as.numeric(y_pos),
  sw = sw,
  gears = gears,
  gear_tr = gear_tr,
  gear_clamped = gear_clamped,
  auto_short_gear = auto_short$gear,
  auto_long_gear = auto_long$gear,
  admissible_pos = an_admissible(y_pos),
  admissible_tsd = an_admissible(y_tsd),
  ve_pos_pi_hat = unname(ve_pos[["pi_hat"]]),
  ve_pos_se = unname(ve_pos[["se"]]),
  env_bounds = as.numeric(env_bounds),
  env_clipped = as.numeric(env_clipped),
  detect_lags_tsd = as.integer(detect_lags(y_tsd, max_lag = 7L)),
  pacf_sig_lags = as.integer(lm_sig$lags)
)

writeLines(toJSON(ref, digits = NA, auto_unbox = TRUE),
           "develop/parity/an_ref.json")
cat("wrote develop/parity/an_ref.json\n")
