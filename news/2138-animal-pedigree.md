- **`animal()` Gaussian routes now accept `pedigree = ...` tables (#2138).**
  Univariate `Gaussian()` fits with `animal(...)` now accept `pedigree = ped`
  (a `Tables.jl` table with `id`, `dam`, and `sire` columns; unknown parents
  `missing`, `nothing`, `""`, or `"0"`), topologically sorting individuals in
  any row order, building the exact tabular additive relationship matrix with
  inbreeding, and matching measured IDs by label while preserving relatedness
  through unmeasured ancestors, matching `drmTMB::animal(..., pedigree = ...)`.
