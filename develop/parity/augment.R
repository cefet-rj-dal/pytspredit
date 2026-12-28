#!/usr/bin/env Rscript
# Parity reference for the TsAug* family (hardening pass, parity_result.md §8).
# Deterministic augmenters (none/flip/stretch/shrink/wormhole) are compared
# VALUE-WISE (tol <= 1e-9). Stochastic augmenters (jitter/awareness/awaresmooth)
# are evidenced under an agreeing regime (shape, learned noise scale sd, target
# preservation, finiteness). Exports develop/parity/augment_ref.json.
# Run from the repo root:
#   /c/R/R-4.5.0/bin/Rscript.exe develop/parity/augment.R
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

as_rows <- function(m) {
  m <- as.matrix(m)
  lapply(seq_len(nrow(m)), function(i) as.numeric(m[i, ]))
}

det_builders <- list(
  none     = function() ts_aug_none(),
  flip     = function() ts_aug_flip(),
  stretch  = function() ts_aug_stretch(),
  shrink   = function() ts_aug_shrink(),
  wormhole = function() ts_aug_wormhole()
)

det_out <- list()
for (nm in names(det_builders)) {
  obj <- daltoolbox::fit(det_builders[[nm]](), w)
  tr <- transform(obj, w)
  det_out[[nm]] <- as_rows(tr)
}

set.seed(1L)
jit_obj <- daltoolbox::fit(ts_aug_jitter(), w)
jit_tr <- transform(jit_obj, w)

set.seed(1L)
aw_obj <- daltoolbox::fit(ts_aug_awareness(factor = 1), w)
aw_tr <- transform(aw_obj, w)

set.seed(1L)
aws_obj <- daltoolbox::fit(ts_aug_awaresmooth(factor = 1), w)
aws_tr <- transform(aws_obj, w)

ref <- list(
  input = as.numeric(y),
  sw = sw,
  det_names = names(det_builders),
  det = det_out,
  jitter = list(
    nrow = nrow(jit_tr),
    ncol = ncol(jit_tr),
    sd = as.numeric(jit_obj$sd)
  ),
  awareness = list(
    nrow = nrow(aw_tr),
    ncol = ncol(aw_tr)
  ),
  awaresmooth = list(
    nrow = nrow(aws_tr),
    ncol = ncol(aws_tr)
  )
)

writeLines(toJSON(ref, digits = NA, auto_unbox = TRUE),
           "develop/parity/augment_ref.json")
cat("wrote develop/parity/augment_ref.json\n")
