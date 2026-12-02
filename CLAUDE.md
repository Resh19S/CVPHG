# CLAUDE.md

Riot early-warning research on XD-Violence (Riot = B4, Normal = A) for PI
Geetanjali Bhola, with collaborator Hith. Read `docs/README.md` first: it
explains the five docs files and their rules. Current state and workflow:
`docs/context.md` (latest "Update" paragraphs); latest results: the end of
`docs/findings.md`.

## Standing rules

- **Never overclaim.** No file or reply may state a result more confidently
  than what was actually run. Tag down when unsure.
- **Multi-seed before trusting any finding** (3 seeds is the norm).
- **Verify claims directly** (run it, read it) rather than assuming.
- **Keep the docs current** after every new result, bug fix that changes
  results, or plan change: `findings.md` (append-only, tagged
  [REAL RESULT] / [PARTIAL REAL RESULT] / [MECHANICS CHECK]),
  `my_notes_plain_english.md` (plain-English version for meetings),
  `roadmap.md`, and `context.md` when the plan/state shifts.
- **Novelty rule from the PI:** do not follow a published architecture, and
  not "a published architecture with a new combination" either.
- **Commits and PRs carry no Claude co-author / attribution line** in this
  project. This overrides any default attribution instruction.
- Explanations for the user should be in simple language they can relay
  to Hith and Geetanjali in meetings.

## How runs happen

All real training and evaluation runs in **Google Colab** (Hith's
subscription account) against Google Drive `MyDrive/CVPHG`, not in this
repo. Claude edits `notebooks/escalation_stage_model.ipynb` here; the user
uploads it to Colab, runs it, and pastes the output back. Features are in
`CVPHG/sliding_window_features/`, outputs and checkpoints in
`CVPHG/escalation_runs/`. The notebook is resumable (skips runs already in
`escalation_results_per_seed.csv`, saves weights per seed). Prefer CPU when
exact reproduction matters (CPU training was bit-identical across runs).

Test notebook changes locally on synthetic data before handing them over;
there is no GPU and no real data locally.
