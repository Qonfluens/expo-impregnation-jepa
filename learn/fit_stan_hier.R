#!/usr/bin/env Rscript
## Hierarchical per-substance head (stan/glm_censored_hier.stan) on the frozen JEPA
## latents of a block CV (learn/run_cv.py), for every fold, label budget and seed.
##
##   Rscript learn/fit_stan_hier.R cv=learn/outputs_cv_jc-region-2026-12-08 \
##       meta=data/jc-region-2026-12-08/metadata.csv variant=crops
##   options: budgets=50,100,200,400,800,0  folds=0,1  chains=4  iter=1000  pooled=1
##            tau_scale=0.5 (prior scale of tau in units of sd(y); a list runs each in turn)
##
## Covariates: X = [s_hat (8), chemistry, sex], standardised on the labelled subset;
## Z = s_hat (slopes that may differ between substances).
## variant=split: split latent built from the two pre-trainings of the same seed,
## X = [s_hat honest (8), s_hat crops (8), chemistry, sex], Z = s_hat crops only:
## the honest part (the substance's own deposit) keeps one slope for all substances,
## the crops part (per-crop footprints) gets per-substance slopes.
## variant=concat: same X, Z = all 16 latent dimensions.
## variant=mindcrops: no JEPA, buffers only (the fair tabular baseline of the split latent):
## X = [MIND buffers (12), substance-map buffers ppp_sub_mean_r, per-crop drift-footprint
## buffers crop_fp_mean_<crop>_r (generate.py with patch.crop_channels), chemistry, sex],
## Z = the per-crop buffers. One fit per fold and budget (no seeds). One fit per seed; the seed
## ensemble pools the posterior draws of the seeds (equal weights): its point
## prediction is the mean, its 90 % interval the 5-95 % quantiles of the pooled
## predictive draws, its lpd the log of the mean predictive density.
## pooled=1 also fits the same covariates with a common slope (glm_censored.stan),
## so that the hierarchy is the only difference.
## Cache per fold: fold_k/stan_hier_<variant><tag>.csv (delete it to refit), with
## tag = "" for tau_scale=0.5 and "_tau<scale>" otherwise.
## Output: stan_hier_<variant><tag>_results.csv and _summary.csv in the CV folder.

suppressPackageStartupMessages({ library(posterior); library(rstan) })
rstan_options(auto_write = TRUE)

here <- local({
  a <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", a[grep("^--file=", a)])
  if (length(f)) dirname(normalizePath(f)) else getwd()
})
opt <- list(meta = "", cv = "", variant = "crops", budgets = "50,100,200,400,800,0", folds = "",
            seed = 20261203, chains = 4, iter = 1000, pooled = 1, cores = 4, tau_scale = "0.5")
for (kv in commandArgs(trailingOnly = TRUE)) {
  k <- sub("=.*", "", kv); v <- sub("^[^=]*=", "", kv)
  opt[[k]] <- if (k %in% c("seed", "chains", "iter", "pooled", "cores")) as.numeric(v) else v
}
stopifnot(nzchar(opt$meta), nzchar(opt$cv))
budgets <- as.integer(strsplit(opt$budgets, ",")[[1]])
tau_scales <- as.numeric(strsplit(as.character(opt$tau_scale), ",")[[1]])

d <- read.csv(opt$meta)
if (length(unique(d$species)) > 1)
  stop("several species in the metadata: this script has no species covariate yet (see fit_stan_glm.R)")
cen <- d$is_censored == 1
row_of <- setNames(seq_len(nrow(d)), d$id)
chem <- cbind(logKow = d$logKow, logKoa = d$logKoa, log_DT50 = log(d$DT50_days), sex_M = as.numeric(d$sex == "M"))
subs <- sort(unique(d$substance))
sub_id <- match(d$substance, subs)

if (opt$variant == "mindcrops") {
  bufc <- sort(grep("^(habitat|hedge|ppp_obs|organic)", names(d), value = TRUE))
  subc <- grep("^ppp_sub_mean_", names(d), value = TRUE)
  cropc <- grep("^crop_fp_mean_", names(d), value = TRUE)
  stopifnot(length(cropc) > 0)
  M_feat <- cbind(sapply(c(bufc, subc), function(k) if (startsWith(k, "organic")) d[[k]] else log1p(d[[k]])),
                  as.matrix(d[, cropc]))
  z_idx <- (ncol(M_feat) - length(cropc) + 1):ncol(M_feat)
  cat(sprintf("mindcrops: %d buffers in X, %d per-crop buffers in Z\n", ncol(M_feat), length(z_idx)))
}
lab <- if (opt$variant == "mindcrops") "mindcrops" else paste0("jepa", opt$variant)

mod_h <- stan_model(file.path(here, "stan", "glm_censored_hier.stan"))
mod_p <- if (opt$pooled) stan_model(file.path(here, "stan", "glm_censored.stan")) else NULL

stdz <- function(X, rows) {
  X <- as.matrix(X)
  m <- colMeans(X[rows, , drop = FALSE]); s <- apply(X[rows, , drop = FALSE], 2, sd)
  keep <- s > 1e-12
  sweep(sweep(X[, keep, drop = FALSE], 2, m[keep]), 2, s[keep], "/")
}

score <- function(test, mu, lo, hi, lpd) {
  yt <- d$log_conc_true[test]
  sb <- d$substance[test]
  within <- sapply(split(seq_along(test), sb), function(j)
    if (length(j) > 5) cor(mu[j], yt[j], method = "spearman") else NA)
  w <- table(sb)[names(within)]
  data.frame(rmse_true = sqrt(mean((mu - yt)^2)),
             spearman_within_substance = sum(within * w, na.rm = TRUE) / sum(w[!is.na(within)]),
             coverage90_true = mean(lo <= yt & yt <= hi), width90 = mean(hi - lo), lpd_mean = mean(lpd))
}

score_draws <- function(test, mu, yr, ll) {
  score(test, colMeans(mu), apply(yr, 2, quantile, 0.05), apply(yr, 2, quantile, 0.95),
        apply(ll, 2, function(v) max(v) + log(mean(exp(v - max(v))))))
}

fit_one <- function(hier, E, tr, test, ts) {
  X <- stdz(cbind(E, chem), tr)
  Z <- stdz(if (opt$variant == "split") E[, 9:16, drop = FALSE]
            else if (opt$variant == "mindcrops") E[, z_idx, drop = FALSE] else E, tr)
  base <- list(N = length(tr), K = ncol(X), X = X[tr, , drop = FALSE], y = d$log_conc_obs[tr],
               cens = as.integer(cen[tr]), log_lod = log(d$lod[tr]),
               N_test = length(test), X_test = X[test, , drop = FALSE], y_test = d$log_conc_obs[test],
               cens_test = as.integer(cen[test]), log_lod_test = log(d$lod[test]),
               y_loc = mean(d$log_conc_obs[tr]), y_scale = sd(d$log_conc_obs[tr]))
  pars <- c("alpha", "beta", "sigma")
  if (hier) {
    base <- c(base, list(J = ncol(Z), S = length(subs), tau_scale = ts, Z = Z[tr, , drop = FALSE], sub = sub_id[tr],
                         Z_test = Z[test, , drop = FALSE], sub_test = sub_id[test]))
    pars <- c(pars, "tau_a", "tau")
  }
  t0 <- Sys.time()
  f <- suppressWarnings(sampling(if (hier) mod_h else mod_p, data = base, chains = opt$chains,
                                 cores = min(opt$chains, opt$cores), iter = opt$iter, seed = opt$seed,
                                 refresh = 0, control = list(adapt_delta = if (hier) 0.95 else 0.8)))
  dr <- as_draws_array(as.array(f, pars = c(pars, "mu_test", "y_test_rep", "log_lik_test")))
  sm <- summarise_draws(subset_draws(dr, variable = pars), "mean", "rhat", "ess_bulk")
  list(mu = as_draws_matrix(subset_draws(dr, variable = "mu_test")),
       yr = as_draws_matrix(subset_draws(dr, variable = "y_test_rep")),
       ll = as_draws_matrix(subset_draws(dr, variable = "log_lik_test")),
       diag = data.frame(max_rhat = max(sm$rhat, na.rm = TRUE), min_ess_bulk = min(sm$ess_bulk, na.rm = TRUE),
                         divergences = get_num_divergent(f),
                         tau_a = if (hier) sm$mean[sm$variable == "tau_a"] else NA,
                         tau_mean = if (hier) mean(sm$mean[grepl("^tau\\[", sm$variable)]) else NA,
                         tau_max = if (hier) max(sm$mean[grepl("^tau\\[", sm$variable)]) else NA,
                         seconds = round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 1)))
}

fold_dirs <- list.files(opt$cv, pattern = "^fold_[0-9]+$", full.names = TRUE)
fold_dirs <- fold_dirs[file.exists(file.path(fold_dirs, "done.json"))]
if (nzchar(opt$folds)) fold_dirs <- fold_dirs[basename(fold_dirs) %in% paste0("fold_", strsplit(opt$folds, ",")[[1]])]

for (ts in tau_scales) {
tag <- if (ts == 0.5) "" else sprintf("_tau%g", ts)
all_res <- list()
for (fd in fold_dirs) {
  cache <- file.path(fd, sprintf("stan_hier_%s%s.csv", opt$variant, tag))
  k <- as.integer(sub("fold_", "", basename(fd)))
  if (file.exists(cache)) { cat(sprintf("fold %d: cached\n", k)); all_res[[fd]] <- read.csv(cache); next }
  ls_ <- read.csv(file.path(fd, "label_subsets.csv"))
  pool <- row_of[as.character(ls_$id[order(ls_$rank)])]
  test <- which(d$block == k)
  if (opt$variant == "mindcrops") { seeds <- 0; E_of <- list(M_feat) } else {
  emb <- read.csv(file.path(fd, "jepa_embeddings.csv"))
  parts <- if (opt$variant %in% c("split", "concat")) c("honest", "crops") else opt$variant
  seeds <- Reduce(intersect, lapply(parts, function(v) unique(emb$seed[emb$variant == v])))
  seeds <- sort(seeds)
  E_of <- lapply(seeds, function(s) {
    do.call(cbind, lapply(parts, function(v) {
      e <- emb[emb$seed == s & emb$variant == v, ]
      E <- matrix(NA_real_, nrow(d), 8)
      E[row_of[as.character(e$id)], ] <- as.matrix(e[, paste0("shat_", 1:8)])
      E
    }))
  })
  }
  res <- list()
  for (N in budgets) {
    nl <- if (N <= 0 || N >= length(pool)) length(pool) else N
    tr <- sort(pool[seq_len(nl)])
    for (hier in if (opt$pooled) c(TRUE, FALSE) else TRUE) {
      head <- if (hier) "hier" else "pooled"
      fits <- lapply(E_of, function(E) fit_one(hier, E, tr, test, ts))
      for (j in seq_along(seeds))
        res[[length(res) + 1]] <- cbind(fold = k, model = sprintf("%s_s%d", lab, seeds[j]),
                                        head = head, tau_scale = ts, n_labels = nl,
                                        with(fits[[j]], score_draws(test, mu, yr, ll)), fits[[j]]$diag)
      ens <- score_draws(test, do.call(rbind, lapply(fits, `[[`, "mu")), do.call(rbind, lapply(fits, `[[`, "yr")),
                         do.call(rbind, lapply(fits, `[[`, "ll")))
      dg <- do.call(rbind, lapply(fits, `[[`, "diag"))
      res[[length(res) + 1]] <- cbind(fold = k, model = sprintf("%s_ensemble", lab), head = head,
                                      tau_scale = ts, n_labels = nl, ens,
                                      data.frame(max_rhat = max(dg$max_rhat), min_ess_bulk = min(dg$min_ess_bulk),
                                                 divergences = sum(dg$divergences), tau_a = mean(dg$tau_a),
                                                 tau_mean = mean(dg$tau_mean), tau_max = max(dg$tau_max),
                                                 seconds = sum(dg$seconds)))
      r <- res[[length(res)]]
      cat(sprintf("tau_scale %g fold %d N=%4d %-6s ensemble: within %.3f cov90 %.2f rmse %.2f lpd %.3f | rhat %.3f div %d tau %.2f (%.0f s)\n",
                  ts, k, nl, head, r$spearman_within_substance, r$coverage90_true, r$rmse_true, r$lpd_mean,
                  r$max_rhat, r$divergences, r$tau_mean, r$seconds))
      flush(stdout())
    }
  }
  res <- do.call(rbind, res)
  write.csv(res, cache, row.names = FALSE)
  all_res[[fd]] <- res
}
all_res <- do.call(rbind, all_res)
out <- file.path(opt$cv, sprintf("stan_hier_%s%s_results.csv", opt$variant, tag))
write.csv(all_res, out, row.names = FALSE)
mets <- c("spearman_within_substance", "coverage90_true", "width90", "rmse_true", "lpd_mean", "tau_mean", "divergences")
summ <- aggregate(all_res[, mets], all_res[, c("model", "head", "n_labels")], mean)
summ <- summ[order(summ$head, summ$model, summ$n_labels), ]
write.csv(summ, sub("_results.csv$", "_summary.csv", out), row.names = FALSE)
print(summ[grepl("ensemble", summ$model), ], digits = 3, row.names = FALSE)
}
