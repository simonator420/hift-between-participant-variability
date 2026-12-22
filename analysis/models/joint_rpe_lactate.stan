data {
  int<lower=1> N;
  int<lower=1> J;
  int<lower=2> K;
  int<lower=1> P_rpe;
  int<lower=1> P_lactate;
  array[N] int<lower=1, upper=K> y_rpe;
  vector[N] y_lactate;
  array[N] int<lower=1, upper=J> participant;
  matrix[N, P_rpe] X_rpe;
  matrix[N, P_lactate] X_lactate;
}
parameters {
  vector[P_rpe] beta_rpe;
  vector[P_lactate] beta_lactate;
  ordered[K - 1] cutpoints;
  vector<lower=0>[2] sigma_person;
  real<lower=0> sigma_lactate;
  cholesky_factor_corr[2] L_person;
  matrix[2, J] z_person;
}
transformed parameters {
  matrix[2, J] person_effect = diag_pre_multiply(sigma_person, L_person) * z_person;
  vector[N] eta_rpe = X_rpe * beta_rpe;
  vector[N] mu_lactate = X_lactate * beta_lactate;
  for (n in 1:N) {
    eta_rpe[n] += person_effect[1, participant[n]];
    mu_lactate[n] += person_effect[2, participant[n]];
  }
}
model {
  beta_rpe ~ normal(0, 1);
  beta_lactate ~ normal(0, 1);
  cutpoints ~ normal(0, 2.5);
  sigma_person ~ student_t(3, 0, 1);
  sigma_lactate ~ student_t(3, 0, 1);
  L_person ~ lkj_corr_cholesky(2);
  to_vector(z_person) ~ std_normal();
  y_rpe ~ ordered_logistic(eta_rpe, cutpoints);
  y_lactate ~ normal(mu_lactate, sigma_lactate);
}
generated quantities {
  corr_matrix[2] Omega_person = multiply_lower_tri_self_transpose(L_person);
  real rho_rpe_lactate = Omega_person[1, 2];
  real vpc_rpe = square(sigma_person[1]) /
    (square(sigma_person[1]) + square(pi()) / 3);
  real vpc_lactate = square(sigma_person[2]) /
    (square(sigma_person[2]) + square(sigma_lactate));
}
