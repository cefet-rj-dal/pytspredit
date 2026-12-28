#!/usr/bin/env Rscript
# Parity reference for TsTune / TsIntegtune (hardening pass, parity_result.md §8).
# Uses deterministic ts_knn over a well-separated hyperparameter grid on frozen
# tsd.csv so both R and Python select the same optimal configuration despite
# differing CV fold-partition RNGs. Exports develop/parity/tuning_ref.json.
# Run from the repo root:
#   /c/R/R-4.5.0/bin/Rscript.exe develop/parity/tuning.R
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

y <- read.csv("src/pytspredit/data/tsd.csv")$y
sw <- 10L
w <- ts_data(y, sw)
samp <- ts_sample(w, test_size = 5L)
io_tr <- ts_projection(samp$train)
io_te <- ts_projection(samp$test)

set.seed(1L)
tune <- ts_tune(
  input_size = c(2L, 5L),
  base_model = ts_knn(ts_norm_gminmax()),
  folds = 3L,
  ranges = list(k = c(1L, 7L))
)
best_tune <- daltoolbox::fit(tune, x = io_tr$input, y = io_tr$output)
pred_tune <- as.numeric(predict(best_tune, x = io_te$input[1, , drop = FALSE], steps_ahead = 5L))

set.seed(1L)
itune <- ts_integtune(
  input_size = c(3L, 5L),
  base_model = ts_knn(),
  folds = 3L,
  ranges = list(k = c(1L, 7L)),
  preprocess = list(ts_norm_gminmax(), ts_norm_swminmax()),
  augment = list(ts_aug_none())
)
best_itune <- daltoolbox::fit(itune, x = io_tr$input, y = io_tr$output)
pred_itune <- as.numeric(predict(best_itune, x = io_te$input[1, , drop = FALSE], steps_ahead = 5L))

ref <- list(
  input = as.numeric(y),
  sw = sw,
  test_size = 5L,
  tune = list(
    selected_k = as.integer(best_tune$k),
    selected_input_size = as.integer(best_tune$input_size),
    pred = pred_tune
  ),
  integtune = list(
    selected_k = as.integer(best_itune$k),
    selected_input_size = as.integer(best_itune$input_size),
    pred = pred_itune
  )
)

writeLines(toJSON(ref, digits = NA, auto_unbox = TRUE),
           "develop/parity/tuning_ref.json")
cat("wrote develop/parity/tuning_ref.json\n")
