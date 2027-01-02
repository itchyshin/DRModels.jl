- **`profile_curve` measures deviance from the lowest objective on the grid.**
  The deviance was measured from the fitted point, with small accepted
  improvements clipped to zero; it now matches drmTMB. Values differ only when a
  grid point lies below the fitted objective, by about the size of that gap.
