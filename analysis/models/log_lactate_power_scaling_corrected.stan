data {
  int<lower=1> N;
  int<lower=1> J;
  int<lower=1> P;
  vector[N] y_log;
  array[N] int<lower=1, upper=J> participant;
  matrix[N, P] X;
  real alpha_prior_mean;
  real<lower=0> alpha_prior_sd;
  vector<lower=0>[P] beta_prior_sd;
  real<lower=0> person_prior_sd;
  real<lower=0> residual_prior_sd;
  real<lower=0> prior_power;
  real<lower=0> likelihood_power;
  int<lower=0, upper=1> prior_only;
}
parameters {
  real alpha;
  vector[P] beta;
  real<lower=1e-6> sigma_person;
  real<lower=1e-6> sigma_residual;
  vector[J] z_person;
}
transformed parameters {
  vector[J] person_effect = sigma_person * z_person;
  vector[N] mu_log = alpha + X * beta;
  for (n in 1:N) mu_log[n] += person_effect[participant[n]];
}
model {
  // Top-level priors: the only prior contributions that are powered.
  target += prior_power * normal_lpdf(alpha | alpha_prior_mean, alpha_prior_sd);
  target += prior_power * normal_lpdf(beta | rep_vector(0, P), beta_prior_sd);
  target += prior_power * normal_lpdf(sigma_person | 0, person_prior_sd);
  target += prior_power * normal_lpdf(sigma_residual | 0, residual_prior_sd);

  // Conditional random-effect distribution: deliberately unscaled.
  z_person ~ std_normal();

  // Observation likelihood: independently power-scaled.
  if (!prior_only) {
    target += likelihood_power * normal_lpdf(y_log | mu_log, sigma_residual);
  }
}
generated quantities {
  real vpc = square(sigma_person) /
    (square(sigma_person) + square(sigma_residual));
  real log_prior_top =
    normal_lpdf(alpha | alpha_prior_mean, alpha_prior_sd) +
    normal_lpdf(beta | rep_vector(0, P), beta_prior_sd) +
    normal_lpdf(sigma_person | 0, person_prior_sd) +
    normal_lpdf(sigma_residual | 0, residual_prior_sd);
  real log_random_effect_distribution = normal_lpdf(z_person | 0, 1);
  real log_likelihood = normal_lpdf(y_log | mu_log, sigma_residual);
}
