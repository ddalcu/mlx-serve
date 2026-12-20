const uint i = thread_position_in_grid.x;
decay[i] = nc_decay(float(x[i]), bias[i % H], exp_a[i % H], -20.0f);
beta[i] = nc_beta(float(x[i]));
