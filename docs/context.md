# Project Context

*Update this file only when the plan, scope, or dataset situation actually
changes — not after every code change or pipeline run. For that, see
`findings.md`.*

## PI and broader direction

PI: **Geetanjali Bhola** (University of Delhi, Faculty of Technology). This
work extends a previously published stampede-detection paper (CNN-LSTM +
Farneback optical flow, *Scientific Reports*, 2026), which classified crowd
states into a 4-class risk taxonomy (normal/moderate/dense/risky) using
hand-crafted motion features.

The new project phase moves toward **multimodal zero-shot learning (ZSL)**
for crowd analysis:
- Adding **audio** as a second modality (not yet started).
- An activity-pattern angle connected to group-activity-recognition
  literature (CVPR-adjacent).
- Eventual dataset plan involves real-world protest footage referred to
  internally as **"the CJP dataset"**. Anonymization/ethics considerations
  have been flagged separately by the team and are explicitly **out of
  scope** for the current scaffold work.

## Why riot/protest detection before fire

The idea that got traction with Geetanjali: protests can escalate — a
peaceful protest turns violent, and the crowd sometimes retaliates by
setting vehicles on fire. Fire in this context is framed as a potential
**leading indicator of escalation** (ideally detected as, or before, it
starts), tying into the same "anticipate before full crowd panic" logic as
the original stampede-detection work.

**Hith's call:** perfect riot/protest detection first; add fire /
burning-vehicle as a second phase only once the base capability is solid.
All current scaffolding is structured (config-driven class list in
`src/config.py`) so a `fire` / `burning_vehicle` class can be added later
without refactoring extraction, classification, or evaluation code — but it
has **not** been added yet, by design.

## Major pivot 2026-11-09 — PI review: architecture not novel, reframe to escalation prediction

Geetanjali reviewed the fusion-architecture work (98.35% clip-level
accuracy, 85.45% apples-to-apples frame-level AP, both logged in
`docs/findings.md`) and gave two notes: (1) the architecture itself is
not novel/publishable — frozen-backbone feature fusion is already
published on this exact dataset (VadCLIP, AnomalyCLIP, CLIP-TSA all do
this on XD-Violence); (2) she wants a live color-coded risk indicator
(green/normal, amber/building, red/happening) as a video plays.

**Key realization (not hers, ours, worth remembering):** these two notes
are the same problem, not two separate ones. The current architecture
classifies a whole pre-trimmed clip with a single label — it has no
notion of *time*, which is both why it reads as a commodity re-skin of
published methods and why it can't naturally produce a live-updating
indicator. The fix for "not novel" and the fix for "I want a gradient"
are the same fix: model risk as it evolves across a video instead of
once per clip.

**New direction, confirmed via research before committing (see
`docs/roadmap.md`'s 2026-11-09 entry for full citations):** reframe as
**ordinal escalation-stage prediction over sliding time-windows**
(Normal -> Escalating -> Critical per window, not one label per clip),
trained weakly-supervised (MIL, video-level labels only — XD-Violence's
official training split has no frame-level labels, only the 101
official test-split riot clips do, via `annotations.txt`), evaluated with
a **lead-time / earliness metric** adapted from the early time-series
classification and action-anticipation literature (Minimum Observation
Ratio; harmonic-mean(accuracy, 1-earliness)) against those real
annotated onsets. A CVPR 2023 paper explicitly names "XD-Violence and
UCF-Crime are not designed for anticipation" as an open problem — this
combination (ordinal staging + crowd-scale riot specifically + XD-Violence
+ formal earliness metric) does not appear to already exist. Full
verdict and the near-miss prior art checked against: `docs/roadmap.md`.

**This does not discard the fusion work** — DINOv2 and OpenCLIP (the two
branches confirmed to carry real signal) carry over as the per-window
feature extractors. What's replaced is the task formulation (whole-clip
binary label -> per-window ordinal trajectory) and the training paradigm
(direct supervision -> weakly-supervised MIL, since per-window labels
don't exist for the training set). LK, RF-DETR, and VideoMAE are not
carried into this pipeline, consistent with the ablation findings.

**Known methodological risk to guard against, not just note:** a 2026
preprint ("Pre-Event Separability in Weakly-Supervised Violence
Detection") found that 39-91% of apparent pre-event separability on
XD-Violence/UCF-Crime survives from non-content source artifacts
(editorial title cards, platform watermarks) rather than genuine early
signal. Any claimed early-detection result from this pipeline needs the
same kind of pre-onset-artifact check before being trusted.

**Update 2026-11-16 — architecture built; plan changed in two ways.**
1. *Sequencing:* the user chose to build the novel architecture directly
   instead of a plain baseline first (window extraction was too slow to
   spend a round-trip on a baseline alone). The baseline survives as one
   arm of the same notebook, so the control is not lost.
2. *Mechanism 2 changed form:* from an adversarial regulariser to a
   structural one — escalation evidence is computed only from how a
   window differs from the running mean of its own clip, so anything
   constant across a clip cancels by construction. Reason and limits:
   `docs/roadmap.md`, "Architecture as built 2026-11-16".

The model (`notebooks/escalation_stage_model.ipynb`) is **built and
tested on synthetic data only**. No real-data result exists yet. Two
dataset facts found while designing it shape how any result must be
reported (`docs/findings.md`, 2026-11-16): only 25 of the 101 annotated
riot test clips have more than 5 s of calm footage before the riot
(59 start mid-riot), and riot clips are 95% YouTube while normal clips
are about half movies.

**Update 2026-12-03 — real results exist; where things stand.** The
model has run on real XD-Violence (official split, 3 seeds per arm;
`docs/findings.md` 2026-11-17 to 2026-11-30). Detection of riots in
progress is strong for every arm (~0.95-0.96 frame AP). The early-warning
claim for the `full` arm is **open**: at matched false-alarm rates it
warns early on ~2-3 more of the 25 eligible onsets than the baseline, but
only one of its three seeds had saved weights, so this is being
re-checked. The teacher-student variant (`distill`) was a negative result.

**Update 2026-12-03 (plan) — longer warnings for a live camera.** Per Hith:
drop distill/GAN, improve `full`, and aim for warnings tens of seconds
ahead (live-camera use case: alert security in time to act), accepting
partial hit rates. Order: confirm `full` on 3 seeds -> measure lead-time
curve in absolute seconds -> get onsets for more riot clips (HIVAU-70k
lead) -> train for longer horizons. Data search and feasibility notes:
`docs/roadmap.md`, "Plan agreed 2026-12-03".

**Update 2026-12-06 — state after the lead-time runs and HIVAU-70k.**
`full` reacts ~1-3 onsets of 25 sooner than the baseline inside 0-30 s, but
gives no more warning at >= 5 s at matched false alarms per hour; about a
quarter of riots get 5-10 s warning from any arm (findings 2026-12-04).
HIVAU-70k supplies onsets for all 384 train riot clips (findings
2026-12-06): 38 onsets with >= 30 s calm in total, up from 8. Next: spot-
check those train onsets, then a cross-validated lead-time setup using them.

**Update 2026-12-08 — HIVAU retraining set up.** New notebook
`notebooks/escalation_hivau_cv.ipynb`: grouped 3-fold CV on the train split
with HIVAU onsets, 4 arms (baseline, full, baseline_sup, full_sup), lead-time
read on ~114 held-out onsets plus the official test. GPU is fine here (no
exact-reproduction requirement). Outputs in `CVPHG/escalation_runs/hivau_cv/`.

**Update 2026-12-10 — HIVAU CV result.** Onset labels lift long-range
warning sharply for the plain model (`baseline_sup`: 43% >= 30 s on 30
held-out onsets at 2 FA/h), but mostly via recognising riot footage from the
start (62% on from first window; no within-video rise). `full_sup` is the
most build-up-like but warns less and is weak on test (findings 2026-12-10).
Open: what the early alarms see (visual check), and false alarms on peaceful
crowds (no data yet; MSV-PG on request).

**Update 2026-12-15 — workstream 1 result (A2 / B4 / B5).** A frozen
5-second footage classifier (`scene_only`) out-warns every trained arm at
matched false-alarm episodes; "score must rise" (B4) gives `full` nothing
and costs the plain model short-lead warnings; scene x build-up fusion (B5)
behaves like `baseline_sup`. Two metric problems found: the episode-based
false-alarm count favours scores that stay on for whole calm videos, and
the pooled build-up AUROC leaks between-video differences (a frozen score
gets 0.67). Step 5b (eval only) added to fix both; run it before trusting
the `scene_only` margin. Next after that: audio (C7).

**Update 2026-12-15 — Step 5b.** Scored by share of calm time in alarm, the
trained arms tie the 5-second footage recogniser at 5–10 s and trail it at
30 s; all strong arms are "on from start" on 61–82% of onsets; no arm shows a
reliable within-video rise before onset (within-video AUROC ~0.43–0.63).
Working conclusion: video features on XD-Violence give recognition, not
prediction. "Our model reads the build-up" is no longer supported. Next:
audio (C7), crowd motion (C8), peaceful-crowd data.

**Update 2026-12-16 — audio (C7) dropped.** PI decision: surveillance
cameras usually have no audio, so audio is out of scope. No audio notebook.
Remaining open directions: crowd movement (C8), peaceful-crowd data (D11,
MSV-PG pending); on hold: B6, C9, D10. Waiting on the user's pick of what
comes next.

**Update 2026-12-16 — C8 crowd movement built.** User decision after Step 5b
("first approach failed to surpass"): try crowd movement. New
`notebooks/crowd_motion_extraction.ipynb` (CPU, resumable) writes per-window
movement features to `CVPHG/motion_features/`; `escalation_hivau_cv.ipynb`
then trains 3 motion arms (9 runs) and scores 2 post-hoc references.
Mechanics-checked on synthetic data only.

**Update 2026-12-16 — C8 first result.** Movement-only arms raise no usable
alarms (absolute movement level does not separate riot from calm videos) but
are the first arms with a within-video rise before onset on both dev and test
(`motion_sup` 0.70 / 0.63, never on from start); mixing with video loses it.
Possible confounds: camera operator motion, late onset labels, small n.
Follow-up added (not yet run): Step 5c per-feature rise, `motionnocam_sup`,
`motionfull_sup` (escalation net on movement).

**Update 2026-12-17 — C8 follow-up.** The movement rise leans on camera
motion: without camera features `motionnocam_sup` is 0.59 dev / 0.50 test;
camera speed is the most consistent single riser. On handheld XD footage
crowd and camera-operator movement cannot be separated; fixed-camera data is
needed to test crowd movement. Next step not yet picked by the user.

**Update 2026-12-18 — project goal changed (Hith, relayed by the user).**
The goal is now **a publishable research paper** ("we're not here to find
something new, we're here to publish"), on whatever the work can honestly
support. The PI's novelty rule (no published architecture, not a published
architecture in a new combination) is not withdrawn by this; check with
Geetanjali if a paper direction would conflict with it. The never-overclaim
rule still applies to anything written for the paper. The user described the
results to Hith as "mildly better"; the logged results (findings 2026-12-15 to
2026-12-17) are mostly negative or unestablished, so any paper must state
them as such.

**How runs happen (workflow, not obvious from the code):** all real
training/evaluation runs in Google Colab on Hith's subscription account,
against Google Drive folder `MyDrive/CVPHG` (shared with that account, plus
a My Drive shortcut named `CVPHG`). Features: `CVPHG/sliding_window_features/`
(1385 clips, done). Outputs/checkpoints: `CVPHG/escalation_runs/`. The
notebook `notebooks/escalation_stage_model.ipynb` is resumable (skips runs
already in its CSV, saves weights per seed). Claude prepares/edits the
notebook in this repo; the user uploads it to Colab, runs it, and pastes
the printed output back. CPU training was exactly reproducible across
runs; GPU (L4 preferred when T4 is unavailable) is faster but not
bit-identical.

## XD-Violence status

**Status as of 2026-09-18: riot (B4) class obtained. Normal/negative class
not yet pulled.**

The dataset's own site (https://roc-ng.github.io/XD-Violence/) is still
gated behind a request form / OneDrive-style manual bulk download — that
part of the earlier assessment was correct. What changed: a public,
ungated HuggingFace mirror of the same dataset was found
(`jherng/xd-violence`), serving individual files over plain HTTPS with no
auth and no request process. Verified directly (not assumed): two sample
files test-downloaded successfully (200 OK, valid MP4) before committing to
a full pull.

**What's actually in hand now:** all 485 riot (B4)-labeled clips across the
full dataset (train + test splits combined; verified against every video
directory in the HF repo, not just a subset), 9.78 GiB total, downloaded via
`notebooks/xdviolence_riot_pull.ipynb` and validated 485/485 clean — exists
on disk, correct size, opens in OpenCV, first frame readable. Stored on
Google Drive at `My Drive/CVPHG/xdviolence_riot/` (not local, and not yet
copied into this project's `data/` directory), alongside
`manifest_xdviolence_riot.csv` (id/label/split/size/url).

**Not yet done:** the Normal/negative class from XD-Violence itself hasn't
been pulled — the same HF-mirror approach should work for it (list the
video dirs, filter for the `A` label code instead of `B4`), just not run
yet. Until that happens, real-riot-vs-real-normal evaluation still needs
either the RLVS `NonViolence` stand-in (see below) or a fresh XD-Violence
Normal pull.

The two stand-in datasets used while XD-Violence access was blocked are now
partially superseded on the positive-class side:
1. **RLVS** (Real Life Violence Situations, via Kaggle) — its `Violence →
   riot` proxy mapping was already superseded (see `findings.md`); its
   `NonViolence` clips remain the only real negative class currently paired
   with real riot footage, pending an XD-Violence Normal pull. **Local
   copy deleted 2026-09-14** (freed ~152 MiB) — would need
   re-downloading via `scripts/build_rlvs_manifest.py` if used again.
2. **US Capitol riot footage** (Kaggle `jpmiller/protests-against-police-
   violence`) — was the real riot-positive stand-in; now superseded by the
   actual XD-Violence riot (B4) clips above as the primary riot source.
   **Local copy deleted 2026-09-14** (freed ~4.7 GiB) — would need
   re-downloading via `scripts/build_capitol_manifest.py` if used again
   (e.g. as a secondary/cross-dataset check).

**Update this section the moment** the XD-Violence Normal class is pulled,
or the riot clips are copied from Drive into this project's `data/`
directory, since either changes what "the real benchmark" actually is.

## Supervised fusion track (added 2026-09-19)

Alongside the zero-shot CLIP work above (which continues as-is, not
replaced), the project now also has a **supervised** track: motion branch
(Lucas-Kanade optical flow) + visual branch (RF-DETR detection + DINOv2 +
VideoMAE embeddings) fused and fed to a trainable classifier head (MLP
first, Transformer later). This was a deliberate scope decision, confirmed
with the user 2026-09-19 — not an accidental drift from the zero-shot
framing. Full decision record, including the RF-DETR/YOLO and MLP/
Transformer sequencing and the still-unresolved "Protest" class data-source
gap, is in `docs/roadmap.md` under "Up next — supervised fusion pipeline".

## Compute environment

Local: dual-boot Fedora/Windows laptop, AMD GPU (no CUDA) — pipeline runs on
CPU locally. Written to also run unmodified in Google Colab (GPU runtime,
Colab Pro) for heavier future passes (full untrimmed XD-Violence, audio
processing). As of 2026-09-11, every real-data pass run so far (RLVS,
Capitol) has been small enough to run comfortably on the local CPU in under
a minute — Colab has not actually been needed yet.

**Project location (moved 2026-09-12):** the project now lives at
`/home/resh/projects/CV research hith` on the Linux (`/home`) filesystem,
**not** `/mnt/windows/projects/CV research hith`. It was moved because the
Windows mount (`/mnt/windows`, NTFS, 334G total) ran down to ~6.7GB free
partway through scaling up the Capitol riot-clip download; `/home` has
~91GB free as of the move. The old `/mnt/windows/...` copy was deleted
after verifying an identical `rsync` copy — it no longer exists. **If a
future session finds itself operating under `/mnt/windows/...`, that's
stale — the real project is under `/home/resh/projects/...`.**

Practical consequences of the move, already handled but worth knowing:
- The Python venv does **not** survive a directory move (absolute paths
  baked into `.venv/bin/activate`) — it was recreated from scratch at the
  new location (`python3 -m venv .venv && pip install -r requirements.txt`).
  If the project moves again, redo this rather than trying to move `.venv`.
- All manifest CSVs (`data/manifest*.csv`) store **absolute filepaths** —
  these were rewritten from the old `/mnt/windows/...` prefix to the new
  `/home/resh/...` prefix and verified (every row's file confirmed present
  at its new path). If paths ever go stale again after another move, fix
  the manifest CSVs' `filepath` column directly (a simple prefix swap) or
  regenerate via the `build_*_manifest.py` scripts.
- Kaggle credentials (`~/.kaggle/access_token`) live outside the project
  directory and were unaffected by the move.

## Published XD-Violence benchmarks vs. this project's task (added 2026-10-08)

**This project's accuracy numbers (currently ~97-98%) are not directly
comparable to published XD-Violence SOTA results (~85-87% AP), and
presenting them side by side without this context would be misleading.**
Checked directly (not assumed) via the actual comparison table in a 2023
paper ("Weakly-Supervised Video Anomaly Detection with Snippet Anomalous
Attention," arXiv:2309.16309) plus cross-checking other recent work —
current best found: DSANet at 86.95% AP; other recent methods (ReFLIP
85.81%, TCVADS 85.58%, VadCLIP 84.51%) cluster in the low-to-mid 80s.

**The published task is a different, harder problem, not a worse version
of the same one:**
- **Metric:** frame-level Average Precision (a precision-recall curve
  over every frame), not clip-level classification accuracy.
- **Classes:** all 6 XD-Violence violence classes (Abuse, Car Accident,
  Explosion, Fighting, Riot, Shooting) lumped together as one "abnormal"
  label against Normal — not Riot specifically vs. Normal.
- **Input:** the 800 official full **untrimmed** test videos — the model
  must locate *where* in a long, multi-scene video an anomaly occurs.
  This project classifies already-**pre-trimmed** clips, isolated to the
  event in advance.
- **Supervision:** published methods train **weakly-supervised** (only a
  video-level "contains an anomaly somewhere" label). This project
  trains on direct, already-correct clip-level labels.

**Update 2026-10-19 — 2 of these 3 gaps are now closed.** Per
`docs/findings.md` (2026-10-19 entry), `notebooks/apples_to_apples_eval.ipynb`
now: (1) uses XD-Violence's real official train/test split, not a random
resample, and (2) computes real frame-level Average Precision against the
dataset's own `annotations.txt` ground truth — same metric, same official
test files as published work. Result: **85.45% frame-level AP**, landing
inside the cluster of current published methods (VadCLIP 84.51%, TCVADS
85.58%, ReFLIP 85.81%, DSANet 86.95%).

**What's still NOT closed:** this remains Riot-only vs. Normal, not all 6
XD-Violence violence classes lumped as "abnormal" (the published task),
and uses a flat per-clip broadcast score rather than genuine temporal
localization within a video. The flat-broadcast approach lands close to
published numbers specifically because this project's clips are already
pre-trimmed to the event (~17% of test frames are anomalous, concentrated
in the riot clips) — a structural fact about the narrower task, not
evidence of real localization ability. See `results/
apples_to_apples_frame_level_ap.md` for the full explanation.

**What would be needed to close the remaining gap:** pull the other 5
anomaly classes, lump them with Riot as one "abnormal" label vs. Normal,
and train weakly-supervised (video-level labels only, MIL-style) instead
of direct clip-level supervision — a genuinely different training setup,
not a tweak. Not started, not currently planned unless explicitly
requested.

**How to talk about current results:** the clip-level accuracy numbers
(97-98%) are still "a strong result on a well-defined, narrower
sub-problem" — never "beats published SOTA." The frame-level AP number
(85.45%) is different: it's a genuine, same-metric, same-test-set
comparison, so it's fair to say it "lands in the same range as published
methods" — but always with the attached sentence that it's riot-only,
not all 6 classes, and uses flat-broadcast rather than true localization.
Never drop that sentence when either number comes up.
