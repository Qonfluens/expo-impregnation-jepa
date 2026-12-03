// Bayesian Gaussian GLM on log hair concentration with LEFT censoring at the LOD.
//
// Convention of metadata.csv (checked in fit_stan_glm.R): `lod` is on the
// natural scale, `log_conc_obs` = log(lod) when is_censored = 1. The model
// therefore receives log_lod = log(lod):
//   observed  : y_i ~ normal(mu_i, sigma)
//   censored  : y_i < log_lod_i, contribution normal_lcdf(log_lod_i | mu_i, sigma)
// mu = alpha + X beta, X standardised on the training subset.
// Works with cmdstanr (CmdStan >= 2.33) and rstan >= 2.32 (array syntax).
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;                         // log_conc_obs (= log_lod when censored)
  array[N] int<lower=0, upper=1> cens;
  vector[N] log_lod;
  int<lower=0> N_test;
  matrix[N_test, K] X_test;
  vector[N_test] y_test;               // log_conc_obs of the test block
  array[N_test] int<lower=0, upper=1> cens_test;
  vector[N_test] log_lod_test;
  real y_loc;                          // prior location of alpha (train mean of y)
  real<lower=0> y_scale;               // prior scale (train SD of y)
}
transformed data {
  int N_obs = N - sum(cens);
  int N_cen = sum(cens);
  array[N_obs] int i_obs;
  array[N_cen] int i_cen;
  {
    int a = 1;
    int b = 1;
    for (i in 1:N) {
      if (cens[i] == 1) { i_cen[b] = i; b += 1; }
      else { i_obs[a] = i; a += 1; }
    }
  }
}
parameters {
  real alpha;
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  vector[N] mu = alpha + X * beta;
  alpha ~ normal(y_loc, 2 * y_scale);
  beta ~ normal(0, y_scale);           // weakly informative on standardised covariates
  sigma ~ exponential(1 / y_scale);
  y[i_obs] ~ normal(mu[i_obs], sigma);
  target += normal_lcdf(log_lod[i_cen] | mu[i_cen], sigma);
}
generated quantities {
  vector[N_test] mu_test = alpha + X_test * beta;
  vector[N_test] y_test_rep;           // latent (uncensored) predictive draw
  vector[N_test] log_lik_test;         // pointwise predictive log density, censoring included
  for (j in 1:N_test) {
    y_test_rep[j] = normal_rng(mu_test[j], sigma);
    if (cens_test[j] == 1)
      log_lik_test[j] = normal_lcdf(log_lod_test[j] | mu_test[j], sigma);
    else
      log_lik_test[j] = normal_lpdf(y_test[j] | mu_test[j], sigma);
  }
}
