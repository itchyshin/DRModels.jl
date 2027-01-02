- **Fixed-effect zero-inflated Poisson no longer clips the zero-inflation logit at ±30.** The
  likelihood now scores the full logit, as `drmTMB` does. Fits whose zero-inflation logits stay within ±30
  are unchanged; beyond that range the objective and gradient can differ.
