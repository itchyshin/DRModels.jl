- **Gaussian REML `objective_at` recomputes the GLS mean at the queried variance parameters (refs #1976).**
  Changing `sigma` or a random-effect SD on a Gaussian REML fit now scores the
  restricted likelihood at the GLS mean of that covariance, matching the direct
  restricted likelihood. ML queries and explicit mean overrides are unchanged,
  and REML still refuses mean labels. This leaves #1976 open.
