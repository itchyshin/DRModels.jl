# Find a drmTMB call in Julia

Start with [the R and Julia vocabulary](rosetta.md). To look up a
particular call, search this page for its R name. For instance, use
`drm` for `drmTMB` and `loglikelihood` for `logLik`. R often registers
several methods under one name. The class below each R name identifies
which fit or result the method uses.

```@raw html
<script setup>
import FunctionMap from './assets/FunctionMap.vue'
import mapRows from './assets/drm-function-map.json'
import functionMap from './assets/drm-function-map.tsv?url'
import juliaNames from './assets/drm-julia-names.tsv?url'
</script>
<p><a :href="functionMap" download="drm-function-map.tsv">Download the table with test file names (TSV)</a>.</p>
```

## Reading the comparisons

The reference is drmTMB `99bb72f653ab`. The 79 exports and 130 registered
methods give 209 rows. A generic and one of its methods can refer to the
same operation.

All 163 calls in the core and R–Julia bridge review have a checked
result or an approved difference for the models listed.
[Issue 2138](https://github.com/itchyshin/DRModels.jl/issues/2138)
lists another 46 specialist calls. The counts below cover
all 209 rows.

- **Done (163)** means a tested match, an alias, or an approved
  difference for the stated scope. A shared refusal also counts.
- **Partial (43)** means a Julia route exists but some checks
  or behavior remain open.
- **No match (3)** means no Julia counterpart has been verified.

In the download, the first test file in each Evidence cell covers the
example on the audited comparison revision. Some paths are specific to that revision. Other files cover related checks and differences.
The cited test gives the absolute tolerance (`atol`) and, where used,
the relative tolerance (`rtol`). An exact label check says nothing
about numerical agreement on other models.
See [the detailed comparisons](drmtmb-parity.md) for
additional models and their limits.

## Which Julia names do I need?

Start with `drm` and the usual model methods. For a fitted model,
`coef`, `stderror`, `vcov`, `confint` and `predict` cover most reporting.
Use `loglikelihood`, `aic`, `bic`, `nobs` and `dof` for fit statistics.

The four Julia reference chapters on model specification, fitting,
structured effects and visualization list 143 functions and 17
constructors that users call. The pinned R help pages list 102 calls
when each generic counts once. Of the 160 Julia names, 74 occur
literally in the R help inventory. The remaining names fall into
three groups.

- **32 counterparts.**
  For example, `drm` fits a model and `aic` reports R’s `AIC`.
- **21 additional ways
  to do a shared operation.** For example, `qq_data` returns the values
  used by `qq_plot`.
- **33 Julia extras at the R pin.** Examples include
  `gradient` and `hessian`. The R help at `58d51ecda9ef` adds
  `truncated_poisson`, bringing that count to 103 and giving
  `TruncatedPoisson` a counterpart there.

```@raw html
<p><a :href="juliaNames" download="drm-julia-names.tsv">Download the 86 Julia names with their roles (TSV)</a>.</p>
```

These counts describe the names in the reference pages. For model
support and numerical agreement, check the example for the fitted
class in the table below.

## Function map

Search by either language and open a row for details.

```@raw html
<FunctionMap :rows="mapRows" r-package="drmTMB" julia-package="DRModels.jl" />
```
