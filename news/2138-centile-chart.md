- **Choose drmTMB response centiles with `rule=:drmtmb` (#2138).**
  `centile_chart` and `centile_data` now handle count, proportion, ordinal,
  skew-normal, lognormal, Gamma and Tweedie fits, and either Gaussian margin.
  Calls with a fitted table keep Julia's Gaussian and Student defaults.
