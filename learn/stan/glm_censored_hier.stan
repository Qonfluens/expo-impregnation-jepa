// Censored Gaussian GLM with substance-specific slopes, partially pooled.
//
// Same likelihood and conventions as glm_censored.stan (left censoring at log_lod).
//   mu_i = alpha + a[s_i] + X_i beta + Z_i delta[s_i]
//   a[s]        ~ normal(0, tau_a)              substance intercepts
//   delta[s, k] ~ normal(0, tau[k])             deviation of substance s from the common slope beta[k]
// X: all covariates (standardised); Z: the covariates whose slope may differ between
// substances (here the JEPA latent; chemistry is constant within a substance, so a
// per-substance chemistry slope would only duplicate the intercept).
// The shrinkage tau is estimated: tau[k] -> 0 means "same slope for every substance",
// a large tau[k] means "this feature matters differently for different substances".
// The fixed-tau MAP head of eval_seeds.py (--inter, tau = 0.5) is the special case
// with tau known. Non-centred parameterisation (delta = tau .* z) to avoid the funnel.
data {
  int<lower=1> N;
  int<lower=1> K;
  int<lower=1> J;                      // columns of Z
  int<lower=1> S;                      // substances
  matrix[N, K] X;
  matrix[N, J] Z;
  array[N] int<lower=1, upper=S> sub;
  vector[N] y;
  array[N] int<lower=0, upper=1> cens;
  vector[N] log_lod;
  int<lower=0> N_test;
  matrix[N_test, K] X_test;
  matrix[N_test, J] Z_test;
  array[N_test] int<lower=1, upper=S> sub_test;
  vector[N_test] y_test;
  array[N_test] int<lower=0, upper=1> cens_test;
  vector[N_test] log_lod_test;
  real y_loc;
  real<lower=0> y_scale;
  real<lower=0> tau_scale;             // prior scale of tau, in units of y_scale (default 0.5)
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
  real<lower=0> tau_a;
  vector[S] z_a;
  vector<lower=0>[J] tau;
  matrix[S, J] z;
}
transformed parameters {
  vector[S] a = tau_a * z_a;
  matrix[S, J] delta = z * diag_matrix(tau);
}
model {
  vector[N] mu = alpha + a[sub] + X * beta + rows_dot_product(Z, delta[sub]);
  alpha ~ normal(y_loc, 2 * y_scale);
  beta ~ normal(0, y_scale);
  sigma ~ exponential(1 / y_scale);
  tau_a ~ normal(0, y_scale);          // half-normal
  tau ~ normal(0, tau_scale * y_scale);  // half-normal: most features expected to share their slope
  z_a ~ std_normal();
  to_vector(z) ~ std_normal();
  y[i_obs] ~ normal(mu[i_obs], sigma);
  target += normal_lcdf(log_lod[i_cen] | mu[i_cen], sigma);
}
generated quantities {
  vector[N_test] mu_test = alpha + a[sub_test] + X_test * beta + rows_dot_product(Z_test, delta[sub_test]);
  vector[N_test] y_test_rep;
  vector[N_test] log_lik_test;
  for (j in 1:N_test) {
    y_test_rep[j] = normal_rng(mu_test[j], sigma);
    if (cens_test[j] == 1)
      log_lik_test[j] = normal_lcdf(log_lod_test[j] | mu_test[j], sigma);
    else
      log_lik_test[j] = normal_lpdf(y_test[j] | mu_test[j], sigma);
  }
}
