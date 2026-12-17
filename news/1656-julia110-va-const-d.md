<!-- slop-ok: NEWS fragments use the repository-required bold lead format -->
- **Julia 1.10 shard 3 no longer redefines `Main.D` in the VA test.** The Poisson VA ELBO test now uses a specific module alias instead of the generic `D` constant, avoiding a collision with earlier files included into the same test process (#1656).
