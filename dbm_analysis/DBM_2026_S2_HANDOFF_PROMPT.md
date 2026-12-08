# 2026-S2 DBM-analysis hand-off

You are working in `cat_learn_auto_2026_s2`. This repository has received a
reusable DBM analysis setup. It is a starting point, not evidence that the S2
data have the same structure as the source experiments.

## Study context

Data collection is ongoing. The intended S2 design is four initial lab days,
then 12 at-home days, followed by one final lab day. Analyse every complete,
valid currently available session; do not exclude a participant just because
their later sessions have not yet been collected. State the current coverage
in all validation summaries.

The probe schedule was trial-matched to the 2026-S1 group to preserve an
illusion of randomness despite the changed S2 schedule. Probes are expected
roughly every 1,750 trials, but this is only a design note: inspect the S2
CSV fields and actual trial/phase values to determine the exact locations and
intended segment sizes. Do not infer probes from a fixed global trial range.

## What the transferred pipeline should preserve

- One unified interface: `--context lab|home`; do not create separate fitting
  scripts for lab and home.
- The 12 DBMs: random and biased guessers, unidimensional rules, GLC, and GCC
  variants.
- DBM fitting by planned trial block, BIC model selection, reproducible stable
  per-group seeds, and one optimizer worker per local chunk.
- GCC is rule-based for family summaries and recovery.
- Fit metadata contain context, participant, session, phase, block,
  condition, `n_trials`, and all model results.
- The result loader retains guessing winners and records BIC ties. Never
  silently remove low-performing participant/sessions.
- Recovery is a separate simulation-and-refit check run after empirical fits
  and rerun after model-family or fit-configuration changes.
- Plotting remains flat/top-level so it can be run section-by-section in a
  REPL.

## Required audit before implementation

1. Locate the actual lab and at-home source directories (S2 may use
   `ii_task/` rather than the paths used by the transferred code).
2. Inspect a representative and complete set of CSVs: schema, subject and
   session identifiers, parts/restarts, trial counts, phase/probe markers,
   probe condition coding, duplicates, missing responses, and any task files
   that are not the categorisation task.
3. Establish, from the files, the valid expected length and block structure
   for each lab and at-home session. Preserve original chronological order
   when combining multipart sessions.
4. Report exact files/sessions and evidence before applying any exclusion,
   metadata repair, timeout rule, or deduplication. Do not reuse perc-specific
   corrections, exclusions, block counts, probe maps, or condition mappings.
5. Keep the four initial lab days, 12 home days, and final lab day distinct in
   the timeline logic. Use current available data only, but make the plotting
   schedule expand cleanly as later sessions arrive.

## Probe and transition analysis

Use the explicit S2 phase/probe indicator if present. After the audit, fit
probe trials according to their actual intended segmentation. If a transition
heatmap is appropriate, compare a clearly defined normal-training window
immediately preceding each probe only after verifying that it is meaningful
for the S2 schedule. Document the chosen comparison before implementing it.

## Execution order

1. Audit and adapt `trial_data.py`.
2. Print and verify generated fitting-input group counts and block sizes.
3. Fit lab data first, using three local chunks and one optimizer worker per
   chunk unless instructed otherwise; then fit at-home data the same way.
4. Merge and validate fit chunks (all expected groups, model count per group,
   and `n_trials`).
5. Run and merge recovery separately for each context, keeping its outputs
   separate from empirical fits and from any other study.
6. Generate S2-prefixed figures only after S2 fits/recovery exist. Never mix
   results, fits, recovery tables, or figures from perc, 2026-S1, or 2025-S2.

Keep progress reports concise during long fitting runs. Explain decisions with
the file/session evidence that supports them.
