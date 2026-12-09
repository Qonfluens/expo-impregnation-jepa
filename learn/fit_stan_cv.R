#!/usr/bin/env Rscript
## Part B on the block-wise cross-validation of learn/run_cv.py: censored Bayesian
## GLMs (stan/glm_censored.stan) for every fold and label budget, plus the
## supervised CNN scored with the same metrics.
##
##   Rscript learn/fit_stan_cv.R                       # every finished fold of learn/outputs_cv
##   Rscript learn/fit_stan_cv.R folds=0,1 chains=4 iter=1000
##
## Label subsets: learn/outputs_cv/fold_k/label_subsets.csv (budget N = first N by rank),
## shared with the CNN. Models (covariates are standardised on the labelled subset):
##   label-budget curve (every N)      chem; MIND (12 buffers, 20/100/500 m); JEPA honest (each seed);
##                                     MIND + substance buffers (ppp_sub_mean_r), when the data have them
##   N = 200 only                      substance one-hot (what the substance identity explains);
##                                     MIND local (20 and 100 m only: same extent as the 128 m patch);
##                                     JEPA privileged (positive control); JEPA multi-scale (512 m);
##                                     MIND + JEPA honest (complementarity);
##                                     oracle exposure (true mean external exposure) and
##                                     oracle exposure + TK (true ke, khair): ceilings, not models.
## Every model except "substance" also has chemistry + sex.
## Results per fold are cached in fold_k/stan_results.csv (delete it to refit).
## Outputs: cv_results.csv, cv_stan_diagnostics.csv, cv_summary.csv in the CV folder.

suppressPackageStartupMessages({ library(posterior) })

here <- local({
  a <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", a[grep("^--file=", a)])
  if (length(f)) dirname(normalizePath(f)) else getwd()
})
opt <- list(meta = file.path(here, "..", "data", "metadata.csv"), cv = file.path(here, "outputs_cv"),
            budgets = "50,100,200,400,800,0", ref_budget = 200, folds = "", seed = 20261203,
            chains = 4, iter = 1000)
for (kv in commandArgs(trailingOnly = TRUE)) {
  k <- sub("=.*", "", kv); v <- sub("^[^=]*=", "", kv)
  opt[[k]] <- if (k %in% c("ref_budget", "seed", "chains", "iter")) as.numeric(v) else v
}
budgets <- as.integer(strsplit(opt$budgets, ",")[[1]])

d <- read.csv(opt$meta)
if (length(unique(d$species)) > 1)
  stop("several species in the metadata: this script has no species covariate yet (see fit_stan_glm.R)")
cen <- d$is_censored == 1
stopifnot(max(abs(d$log_conc_obs[cen] - log(d$lod[cen]))) < 1e-6, all(d$lod > 0))
row_of <- setNames(seq_len(nrow(d)), d$id)

## covariate blocks (raw; standardised per fit on the labelled subset)
chem <- cbind(logKow = d$logKow, logKoa = d$logKoa, log_DT50 = log(d$DT50_days), sex_M = as.numeric(d$sex == "M"))
subst <- cbind(model.matrix(~ substance, d)[, -1, drop = FALSE], sex_M = as.numeric(d$sex == "M"))
buf_cols <- grep("^(habitat_area_m2|hedge_length_m|ppp_obs_mean|organic_ratio)_", names(d), value = TRUE)
mind <- as.matrix(d[, buf_cols])
for (k in grep("^(habitat_area|hedge_length|ppp_obs)", buf_cols)) mind[, k] <- log1p(mind[, k])
mind_local <- mind[, grep("_(20|100)$", buf_cols), drop = FALSE]
sub_cols <- grep("^ppp_sub_mean_", names(d), value = TRUE)          # substance-specific map (optional)
mind_sub <- if (length(sub_cols)) cbind(mind, log1p(as.matrix(d[, sub_cols]))) else NULL
oracle <- cbind(log_ext = log(d$ext_exposure_mean))
oracle_tk <- cbind(oracle, log_ke = log(d$ke_per_h), log_khair = log(d$khair_per_h))

## backend (same choice as fit_stan_glm.R)
use_cmdstanr <- requireNamespace("cmdstanr", quietly = TRUE) &&
  !inherits(try(cmdstanr::cmdstan_version(), silent = TRUE), "try-error")
stan_file <- file.path(here, "stan", "glm_censored.stan")
if (use_cmdstanr) {
  mod <- cmdstanr::cmdstan_model(stan_file)
} else {
  suppressPackageStartupMessages(library(rstan))
  rstan_options(auto_write = TRUE)
  mod <- stan_model(stan_file)
}
cat("Part B (CV) — backend:", if (use_cmdstanr) "cmdstanr" else paste("rstan", packageVersion("rstan")), "\n")

stdz <- function(X, rows) {
  X <- as.matrix(X)
  m <- colMeans(X[rows, , drop = FALSE]); s <- apply(X[rows, , drop = FALSE], 2, sd)
  keep <- s > 1e-12
  sweep(sweep(X[, keep, drop = FALSE], 2, m[keep]), 2, s[keep], "/")
}

score <- function(test, mu, lo, hi, lpd) {
  yt <- d$log_conc_true[test]; yo <- d$log_conc_obs[test]; ct <- cen[test]; ll <- log(d$lod[test])
  cov_obs <- ifelse(ct, lo <= ll, lo <= yo & yo <= hi)
  sb <- d$substance[test]
  within <- sapply(split(seq_along(test), sb), function(j)
    if (length(j) > 5) cor(mu[j], yt[j], method = "spearman") else NA)
  w <- table(sb)[names(within)]
  data.frame(rmse_true = sqrt(mean((mu - yt)^2)),
             spearman_true = cor(mu, yt, method = "spearman"),
             spearman_within_substance = sum(within * w, na.rm = TRUE) / sum(w[!is.na(within)]),
             coverage90_obs = mean(cov_obs), coverage90_true = mean(lo <= yt & yt <= hi),
             width90 = mean(hi - lo), lpd_mean = mean(lpd))
}

fit_glm <- function(X, tr, test) {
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
    f <- suppressWarnings(sampling(mod, data = sd_data, chains = opt$chains, cores = min(opt$chains, 4),
                                   iter = opt$iter, seed = opt$seed, refresh = 0))
    dr <- as_draws_array(as.array(f, pars = c("alpha", "beta", "sigma", "mu_test", "y_test_rep", "log_lik_test")))
    n_div <- get_num_divergent(f)
  }
  sm <- summarise_draws(subset_draws(dr, variable = c("alpha", "beta", "sigma")), "rhat", "ess_bulk", "ess_tail")
  mu <- as_draws_matrix(subset_draws(dr, variable = "mu_test"))
  yr <- as_draws_matrix(subset_draws(dr, variable = "y_test_rep"))
  ll <- as_draws_matrix(subset_draws(dr, variable = "log_lik_test"))
  m <- score(test, colMeans(mu), apply(yr, 2, quantile, 0.05), apply(yr, 2, quantile, 0.95),
             apply(ll, 2, function(v) max(v) + log(mean(exp(v - max(v))))))
  cbind(m, K = ncol(X), max_rhat = max(sm$rhat), min_ess_bulk = min(sm$ess_bulk),
        min_ess_tail = min(sm$ess_tail), divergences = n_div,
        seconds = round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 1))
}

fold_dirs <- list.files(opt$cv, pattern = "^fold_[0-9]+$", full.names = TRUE)
fold_dirs <- fold_dirs[file.exists(file.path(fold_dirs, "done.json"))]
if (nzchar(opt$folds)) {
  keep <- paste0("fold_", strsplit(opt$folds, ",")[[1]])
  fold_dirs <- fold_dirs[basename(fold_dirs) %in% keep]
}
if (!length(fold_dirs)) stop("no finished fold in ", opt$cv, ": run learn/run_cv.py first")

all_res <- list()
for (fd in fold_dirs) {
  cache <- file.path(fd, "stan_results.csv")
  k <- as.integer(sub("fold_", "", basename(fd)))
  if (file.exists(cache)) {
    cat(sprintf("fold %d: cached\n", k)); all_res[[fd]] <- read.csv(cache); next
  }
  ls_ <- read.csv(file.path(fd, "label_subsets.csv"))
  ls_ <- ls_[order(ls_$rank), ]
  pool <- row_of[as.character(ls_$id)]
  test <- which(d$block == k)
  emb <- read.csv(file.path(fd, "jepa_embeddings.csv"))
  jepa <- function(variant, seed) {
    e <- emb[emb$variant == variant & emb$seed == seed, ]
    X <- matrix(NA_real_, nrow(d), 8)
    X[row_of[as.character(e$id)], ] <- as.matrix(e[, grep("^shat_", names(e))])
    X
  }
  seeds_h <- sort(unique(emb$seed[emb$variant == "honest"]))
  curve <- c(list(chem = chem, mind = cbind(mind, chem)),
             setNames(lapply(seeds_h, function(s) cbind(jepa("honest", s), chem)),
                      paste0("jepa_honest_s", seeds_h)))
  if (!is.null(mind_sub)) curve$mind_sub <- cbind(mind_sub, chem)
  ref <- list(substance = subst, mind_local = cbind(mind_local, chem),
              mind_plus_jepa_honest = cbind(mind, jepa("honest", seeds_h[1]), chem),
              oracle_exposure = cbind(oracle, chem), oracle_exposure_tk = cbind(oracle_tk, chem))
  if (any(emb$variant == "privileged")) ref$jepa_privileged <- cbind(jepa("privileged", 0), chem)
  if (any(emb$variant == "multiscale")) ref$jepa_multiscale <- cbind(jepa("multiscale", 0), chem)
  jobs <- list()
  for (N in budgets) {
    n <- if (N <= 0 || N >= length(pool)) length(pool) else N
    for (m in names(curve)) jobs[[length(jobs) + 1]] <- list(model = m, n = n, X = curve[[m]])
    if (n == opt$ref_budget) for (m in names(ref)) jobs[[length(jobs) + 1]] <- list(model = m, n = n, X = ref[[m]])
  }
  res <- list()
  for (j in jobs) {
    tr <- sort(pool[seq_len(j$n)])
    r <- fit_glm(j$X, tr, test)
    res[[length(res) + 1]] <- cbind(fold = k, model = paste0("stan_", j$model), n_labels = j$n,
                                    censored_train = mean(cen[tr]), r)
    cat(sprintf("fold %d  %-28s N=%4d  RMSE %.2f  Spearman %.3f  within %.3f  cov90 %.2f  lpd %.2f  (%.0f s, Rhat %.3f, div %d)\n",
                k, j$model, j$n, r$rmse_true, r$spearman_true, r$spearman_within_substance,
                r$coverage90_true, r$lpd_mean, r$seconds, r$max_rhat, r$divergences))
  }
  ## supervised CNN (Tobit), same test block and metrics
  cp <- file.path(fd, "cnn_predictions.csv")
  if (file.exists(cp)) {
    pr <- read.csv(cp)
    for (n in sort(unique(pr$n_labels))) {
      s <- pr[pr$n_labels == n, ]
      s <- s[match(d$id[test], s$id), ]
      mu <- s$pred; sg <- s$sigma
      yo <- d$log_conc_obs[test]; ct <- cen[test]; ll <- log(d$lod[test])
      lpd <- ifelse(ct, pnorm(ll, mu, sg, log.p = TRUE), dnorm(yo, mu, sg, log = TRUE))
      r <- score(test, mu, qnorm(0.05, mu, sg), qnorm(0.95, mu, sg), lpd)
      res[[length(res) + 1]] <- cbind(fold = k, model = "cnn_tobit", n_labels = n, censored_train = NA, r,
                                      K = NA, max_rhat = NA, min_ess_bulk = NA, min_ess_tail = NA,
                                      divergences = NA, seconds = NA)
    }
  }
  res <- do.call(rbind, res)
  write.csv(res, cache, row.names = FALSE)
  all_res[[fd]] <- res
}

tab <- do.call(rbind, all_res)
write.csv(tab[, !(names(tab) %in% c("K", "max_rhat", "min_ess_bulk", "min_ess_tail", "divergences", "seconds"))],
          file.path(opt$cv, "cv_results.csv"), row.names = FALSE)
dg <- tab[!is.na(tab$max_rhat), c("fold", "model", "n_labels", "K", "max_rhat", "min_ess_bulk",
                                  "min_ess_tail", "divergences", "seconds")]
write.csv(dg, file.path(opt$cv, "cv_stan_diagnostics.csv"), row.names = FALSE)

## summary: mean and SD over folds (JEPA seeds kept separate)
mets <- c("rmse_true", "spearman_true", "spearman_within_substance", "coverage90_true", "width90", "lpd_mean")
key <- paste(tab$model, tab$n_labels)
summ <- do.call(rbind, lapply(split(tab, key), function(x) {
  out <- data.frame(model = x$model[1], n_labels = x$n_labels[1], n_folds = nrow(x))
  for (m in mets) { out[[paste0(m, "_mean")]] <- mean(x[[m]]); out[[paste0(m, "_sd")]] <- sd(x[[m]]) }
  out
}))
summ <- summ[order(summ$model, summ$n_labels), ]
write.csv(summ, file.path(opt$cv, "cv_summary.csv"), row.names = FALSE)
cat(sprintf("\nMCMC: max Rhat %.3f, min bulk ESS %.0f, min tail ESS %.0f, divergences %d over %d fits\n",
            max(dg$max_rhat), min(dg$min_ess_bulk), min(dg$min_ess_tail), sum(dg$divergences), nrow(dg)))
print(format(summ[, c("model", "n_labels", "n_folds", "rmse_true_mean", "spearman_true_mean",
                      "spearman_within_substance_mean", "coverage90_true_mean", "lpd_mean_mean")],
             digits = 3), row.names = FALSE)
