#!/usr/bin/env Rscript
## Part B — Bayesian GLM with left censoring (stan/glm_censored.stan), fitted on a
## reduced training subset, evaluated on the test block.
##
##   Rscript learn/fit_stan_glm.R                     # defaults below
##   Rscript learn/fit_stan_glm.R n_train=150 chains=4 iter=1000
##
## Models (same subset of n_train individuals drawn in the TRAIN blocks):
##   0. Chem only       : chemistry + sex (reference: what the substance alone explains)
##   1. MIND baseline   : buffers 20/100/500 m (habitat area, hedge length, observed PPP,
##                        organic ratio) + chemistry + sex
##   2. JEPA-Stan       : the 8 dimensions s_hat of the frozen JEPA (one fit per seed)
##                        + chemistry + sex
## Plus, for comparison, the supervised CNN of Part A (point prediction + Tobit sigma),
## scored with the same metrics on the same test block.
## Backend: cmdstanr if installed, otherwise rstan (same .stan file).

suppressPackageStartupMessages({ library(posterior) })

here <- local({
  a <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", a[grep("^--file=", a)])
  if (length(f)) dirname(normalizePath(f)) else getwd()
})
opt <- list(meta = file.path(here, "..", "data", "metadata.csv"),
            out = file.path(here, "outputs"), n_train = 200, seed = 20261203,
            test_blocks = "7", val_blocks = "6", chains = 4, iter = 1000, backend = "auto")
for (kv in commandArgs(trailingOnly = TRUE)) {
  k <- sub("=.*", "", kv); v <- sub("^[^=]*=", "", kv)
  opt[[k]] <- if (k %in% c("n_train", "seed", "chains", "iter")) as.numeric(v) else v
}
test_blocks <- as.integer(strsplit(opt$test_blocks, ",")[[1]])
val_blocks <- as.integer(strsplit(opt$val_blocks, ",")[[1]])
emb_file <- file.path(opt$out, "jepa_embeddings.csv")
sup_file <- file.path(opt$out, "supervised_predictions.csv")

## ------------------------------------------------------------------ data
d <- read.csv(opt$meta)
cat("Part B — censored Bayesian GLM\n")
cen <- d$is_censored == 1
dev_lod <- max(abs(d$log_conc_obs[cen] - log(d$lod[cen])))
cat(sprintf("  convention check: censored rows have log_conc_obs = log(lod) (max |diff| = %.1e); ",
            dev_lod), sprintf("lod is on the natural scale (range %.3g-%.3g)\n", min(d$lod), max(d$lod)))
stopifnot(dev_lod < 1e-6, all(d$lod > 0))

train_pool <- which(!(d$block %in% c(test_blocks, val_blocks)))
test <- which(d$block %in% test_blocks)
set.seed(opt$seed)
tr <- sort(sample(train_pool, min(opt$n_train, length(train_pool))))
cat(sprintf("  train subset: %d individuals drawn in blocks %s (%.0f%% censored); test: %d individuals of block(s) %s\n",
            length(tr), paste(sort(unique(d$block[train_pool])), collapse = ","), 100 * mean(cen[tr]),
            length(test), paste(test_blocks, collapse = ",")))

chem <- data.frame(logKow = d$logKow, logKoa = d$logKoa, log_DT50 = log(d$DT50_days),
                   sex_M = as.numeric(d$sex == "M"))
if (length(unique(d$species)) > 1) {
  chem <- cbind(chem, model.matrix(~ species - 1, d)[, -1, drop = FALSE])
}
buf_cols <- grep("^(habitat_area_m2|hedge_length_m|ppp_obs_mean|organic_ratio)_", names(d), value = TRUE)
mind <- d[, buf_cols]
for (k in grep("^(habitat_area|hedge_length|ppp_obs)", buf_cols, value = TRUE)) mind[[k]] <- log1p(mind[[k]])

## ------------------------------------------------------------------ backend
use_cmdstanr <- opt$backend %in% c("auto", "cmdstanr") && requireNamespace("cmdstanr", quietly = TRUE) &&
  !inherits(try(cmdstanr::cmdstan_version(), silent = TRUE), "try-error")
if (opt$backend == "cmdstanr" && !use_cmdstanr) stop("cmdstanr / CmdStan not available")
stan_file <- file.path(here, "stan", "glm_censored.stan")
if (use_cmdstanr) {
  cat("  backend: cmdstanr", as.character(cmdstanr::cmdstan_version()), "\n")
  mod <- cmdstanr::cmdstan_model(stan_file)
} else {
  suppressPackageStartupMessages(library(rstan))
  cat("  backend: rstan", as.character(packageVersion("rstan")),
      "(cmdstanr not installed; same .stan file)\n")
  rstan_options(auto_write = TRUE)
  t0 <- Sys.time()
  mod <- stan_model(stan_file)
  cat(sprintf("  compiled in %.0f s\n", as.numeric(difftime(Sys.time(), t0, units = "secs"))))
}

## ------------------------------------------------------------------ helpers
stdz <- function(X, rows) {
  X <- as.matrix(X)
  m <- colMeans(X[rows, , drop = FALSE]); s <- apply(X[rows, , drop = FALSE], 2, sd)
  keep <- s > 1e-12
  sweep(sweep(X[, keep, drop = FALSE], 2, m[keep]), 2, s[keep], "/")
}

fit_glm <- function(X, label) {
  X <- stdz(X, tr)
  sd_data <- list(N = length(tr), K = ncol(X), X = X[tr, , drop = FALSE], y = d$log_conc_obs[tr],
                  cens = as.integer(cen[tr]), log_lod = log(d$lod[tr]),
                  N_test = length(test), X_test = X[test, , drop = FALSE], y_test = d$log_conc_obs[test],
                  cens_test = as.integer(cen[test]), log_lod_test = log(d$lod[test]),
                  y_loc = mean(d$log_conc_obs[tr]), y_scale = sd(d$log_conc_obs[tr]))
  t0 <- Sys.time()
  if (use_cmdstanr) {
    f <- mod$sample(data = sd_data, chains = opt$chains, parallel_chains = min(opt$chains, 4),
                    iter_warmup = opt$iter / 2, iter_sampling = opt$iter / 2, seed = opt$seed,
                    refresh = 0, show_messages = FALSE)
    dr <- f$draws(c("alpha", "beta", "sigma", "mu_test", "y_test_rep", "log_lik_test"))
    n_div <- sum(f$diagnostic_summary(quiet = TRUE)$num_divergent)
  } else {
    f <- sampling(mod, data = sd_data, chains = opt$chains, cores = min(opt$chains, 4),
                  iter = opt$iter, seed = opt$seed, refresh = 0)
    dr <- as_draws_array(as.array(f, pars = c("alpha", "beta", "sigma", "mu_test", "y_test_rep",
                                               "log_lik_test")))
    n_div <- get_num_divergent(f)
  }
  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  par <- subset_draws(dr, variable = c("alpha", "beta", "sigma"))
  sm <- summarise_draws(par, "rhat", "ess_bulk", "ess_tail")
  diag <- data.frame(model = label, K = ncol(X), max_rhat = max(sm$rhat), min_ess_bulk = min(sm$ess_bulk),
                     min_ess_tail = min(sm$ess_tail), divergences = n_div, seconds = round(secs, 1))
  mu <- as_draws_matrix(subset_draws(dr, variable = "mu_test"))
  yr <- as_draws_matrix(subset_draws(dr, variable = "y_test_rep"))
  ll <- as_draws_matrix(subset_draws(dr, variable = "log_lik_test"))
  list(diag = diag, metrics = score(colMeans(mu), apply(yr, 2, quantile, 0.05), apply(yr, 2, quantile, 0.95),
                                    apply(ll, 2, function(v) max(v) + log(mean(exp(v - max(v))))), label))
}

score <- function(mu, lo, hi, lpd, label) {
  yt <- d$log_conc_true[test]; yo <- d$log_conc_obs[test]; ct <- cen[test]; ll <- log(d$lod[test])
  cov_obs <- ifelse(ct, lo <= ll, lo <= yo & yo <= hi)     # censored: interval reaches below log(lod)
  data.frame(model = label,
             rmse_true = sqrt(mean((mu - yt)^2)),
             spearman_true = cor(mu, yt, method = "spearman"),
             coverage90_obs = mean(cov_obs),
             coverage90_true = mean(lo <= yt & yt <= hi),
             lpd_mean = mean(lpd))
}

## ------------------------------------------------------------------ fits
res <- list(); dg <- list()
add <- function(r) { res[[length(res) + 1]] <<- r$metrics; dg[[length(dg) + 1]] <<- r$diag }
cat("  fitting: chem only\n");      add(fit_glm(chem, "Stan: chem + sex only"))
cat("  fitting: MIND baseline\n");  add(fit_glm(cbind(mind, chem), "Stan: MIND buffers + chem"))
if (file.exists(emb_file)) {
  e <- read.csv(emb_file)
  for (s in sort(unique(e$seed))) {
    es <- e[e$seed == s, ]
    es <- es[match(d$id, es$id), grep("^shat_", names(es))]
    cat(sprintf("  fitting: JEPA-Stan seed %d\n", s))
    add(fit_glm(cbind(es, chem), sprintf("Stan: JEPA s_hat (seed %d) + chem", s)))
  }
} else cat("  (no", emb_file, ": run train_jepa.py first)\n")

## supervised CNN (Part A), same metrics; interval from its Tobit sigma
if (file.exists(sup_file)) {
  sp <- read.csv(sup_file)
  for (k in unique(paste(sp$target, sp$seed))) {
    s <- sp[paste(sp$target, sp$seed) == k, ]
    s <- s[match(d$id[test], s$id), ]
    if (s$target[1] == "obs") {
      mu <- s$pred; sg <- s$sigma
      yo <- d$log_conc_obs[test]; ct <- cen[test]; ll <- log(d$lod[test])
      lpd <- ifelse(ct, pnorm(ll, mu, sg, log.p = TRUE), dnorm(yo, mu, sg, log = TRUE))
      res[[length(res) + 1]] <- score(mu, qnorm(0.05, mu, sg), qnorm(0.95, mu, sg), lpd,
                                      sprintf("CNN supervised, Tobit on obs (seed %d), all train blocks", s$seed[1]))
    } else {
      r <- score(s$pred, NA, NA, NA, sprintf("CNN supervised on log_conc_true (control, seed %d)", s$seed[1]))
      r$coverage90_obs <- NA; r$coverage90_true <- NA; r$lpd_mean <- NA
      res[[length(res) + 1]] <- r
    }
  }
}

tab <- do.call(rbind, res); diag <- do.call(rbind, dg)
write.csv(tab, file.path(opt$out, "results_table.csv"), row.names = FALSE)
write.csv(diag, file.path(opt$out, "stan_diagnostics.csv"), row.names = FALSE)
cat("\n  MCMC diagnostics\n"); print(format(diag, digits = 3), row.names = FALSE)
cat(sprintf("\n  Test block(s) %s: %d individuals, %.0f%% censored (metrics vs log_conc_true unless noted)\n",
            paste(test_blocks, collapse = ","), length(test), 100 * mean(cen[test])))
print(format(tab, digits = 3), row.names = FALSE)
cat("\n  coverage90_obs: share of test samples whose observation (or, if censored, the region below",
    "the LOD) falls in the 90% predictive interval; lpd_mean: mean log predictive density, censoring",
    "included (higher is better).\n")
