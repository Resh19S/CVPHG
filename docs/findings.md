# Findings Log

Chronological, append-only. Never delete an entry — mark it superseded and
point to the entry that supersedes it. See `docs/README.md` for the
[MECHANICS CHECK] vs [REAL RESULT] tagging rule.

---

## 2026-09-11 — [MECHANICS CHECK] Synthetic dummy clips, 3-class zero-shot

**Dataset:** 6 synthetic OpenCV-generated clips (2 each: riot/normal/
fighting), `scripts/make_dummy_videos.py`. Colored-shape caricatures, not
real footage.

**Measured:** CLIP ViT-B-32 (openai weights) zero-shot classification
accuracy against `src/config.py` text prompts.

**Result:** 33.33% overall accuracy (2/6 correct).

**Caveat:** Purely validates that the pipeline (extract → embed → classify →
evaluate) runs end-to-end without errors. The accuracy number is
meaningless as a research result — synthetic colored circles have no
semantic relationship to real riot/fighting/normal content. Results:
`results/riot_zeroshot_baseline.md`.

**Status:** Not superseded — still the reference mechanics-check run for
this pipeline.

---

## 2026-09-11 — [MECHANICS CHECK] RLVS Violence→riot proxy + RLVS NonViolence→normal

**Dataset:** 100 real RLVS (Real Life Violence Situations) clips downloaded
via Kaggle (`mohamedmustafa/real-life-violence-situations-dataset`), 50/class.
Label mapping: `Violence → riot` (proxy), `NonViolence → normal` (real).

**Measured:** CLIP ViT-B-32 zero-shot accuracy, same 3-class prompt config.

**Result:** 2.00% overall accuracy (2/100 correct).
- riot: precision 0.00, recall 0.00 (all 50 true-riot/Violence clips
  predicted "fighting")
- normal: precision 1.00, recall 0.04 (46/50 true-normal clips ALSO
  predicted "fighting")

**Caveat (two distinct effects — do not conflate):**
1. *Expected label mismatch:* RLVS "Violence" is one-on-one/small-group
   street fighting, not crowd-scale riots — semantically closer to this
   project's `fighting` prompt class than to `riot`. The 0% riot
   recall/precision here reflects a labeling mismatch, not a CLIP failure.
2. *Unexpected prompt-calibration bias:* the `fighting` prompt set scores
   systematically higher in raw cosine similarity than `riot` or `normal`
   **regardless of actual clip content** — mean cosine sim across all 100
   clips: fighting 0.245 (σ=0.042) vs. riot 0.218 (σ=0.032) vs. normal 0.211
   (σ=0.026). This is a property of the `CLASS_PROMPTS["fighting"]` wording
   in `src/config.py`, not of this dataset. Not yet fixed as of this entry.

Results: `results/rlvs_zeroshot_realdata.md`,
`results/rlvs_zeroshot_realdata_predictions.csv`.

**Status:** The `Violence → riot` proxy mapping is **superseded** by the
2026-09-11 Capitol+RLVS entry below, which uses real riot footage for the
positive class instead. RLVS `NonViolence → normal` is **not superseded** —
still in active use as the real negative class. The prompt-calibration bias
found here is confirmed to persist in the entry below (same root cause).

---

## 2026-09-11 — [REAL RESULT] US Capitol riot footage + RLVS NonViolence — first real positive + real negative riot benchmark

**Dataset:**
- riot (positive, n=30): real US Capitol riot footage, Jan 6 2021, from
  Kaggle dataset `jpmiller/protests-against-police-violence`
  (`us_capitol/capitol_vids*` folders). Verified as genuine video content via
  direct inspection (opened with OpenCV: 608x1080 vertical mobile video,
  ~17s clips) and via the dataset's own metadata (keyword "video", capitol
  directory description explicitly mentions videos from Parler).
- normal (negative, n=50): real RLVS `NonViolence` clips (same source as
  the mechanics-check entry above). RLVS `Violence` clips deliberately
  excluded from this pairing (`scripts/build_protest_manifest.py`).

**Measured:** CLIP ViT-B-32 zero-shot accuracy, same 3-class prompt config,
80 total clips.

**Result:** 36.25% overall accuracy.
- riot: precision 0.93, recall 0.90, f1 0.92 (27/30 correct; 3 misclassified
  as "fighting")
- normal: precision 1.00, recall 0.04, f1 0.08 (2/50 correct; 46/50
  misclassified as "fighting")

Raw mean cosine similarity, split by true class:
- True riot clips: riot 0.259 > fighting 0.242 > normal 0.231 — riot prompt
  correctly wins on average.
- True normal clips: fighting 0.207 > riot 0.190 > normal 0.188 — fighting
  prompt incorrectly wins on average.

**Caveat (must be read together, not separately):**
1. This is tagged REAL RESULT because the riot-positive class is, for the
   first time, genuine riot footage rather than a proxy label — the
   riot-vs-other separation (0.93 precision / 0.90 recall) is a real,
   verified signal that zero-shot CLIP can distinguish real riot footage
   from other content.
2. It is **not yet** a full XD-Violence-equivalent benchmark: the negative
   class is RLVS `NonViolence`, a stand-in for "not a riot," not XD-Violence's
   own Normal class or genuine protest-that-stayed-peaceful footage. This
   should be re-run against XD-Violence's actual Normal class once obtained.
3. The `fighting`-prompt calibration bias identified in the RLVS-only entry
   above is confirmed to persist here, unrelated to which dataset supplies
   the clips — it is the dominant cause of the low overall accuracy number.
   Overall accuracy (36.25%) should NOT be read as "riot detection doesn't
   work" — riot detection is working; normal-scene rejection is broken by
   this specific, now twice-confirmed bias.
4. Not yet fixed as of this entry: `CLASS_PROMPTS["fighting"]` in
   `src/config.py` needs rebalancing/recalibration, or should be dropped
   entirely for a strict binary riot/normal classifier (this benchmark has
   no true "fighting" ground truth to justify keeping it active).

Results: `results/protest_zeroshot_realdata.md`,
`results/protest_zeroshot_realdata_predictions.csv`.

**Status:** Superseded for the riot-class question by the 2026-09-12 n=200
scale-up entry below (same pairing, 5x the riot clips). Its normal-class
numbers and overall-accuracy caveat are unchanged at n=200 and still stand
— not superseded.

---

## 2026-09-12 — [REAL RESULT] Scale-up check: 150 Capitol riot clips (5x) + 50 RLVS NonViolence

**Dataset:** Same pairing as the 2026-09-11 Capitol+RLVS entry above, riot
class expanded from 30 to 150 real US Capitol riot clips
(`scripts/build_capitol_manifest.py --max-clips 150`); normal class
unchanged at 50 real RLVS `NonViolence` clips.

**Measured:** CLIP ViT-B-32 zero-shot accuracy, same 3-class prompt config,
200 total clips. Purpose: check whether the riot precision/recall found at
n=30 holds up at 5x the sample size, or was a small-sample fluke.

**Result:** 71.00% overall accuracy.
- riot: precision 0.99, recall 0.93, f1 0.96 (140/150 correct; 10
  misclassified as "fighting")
- normal: precision 1.00, recall 0.04, f1 0.08 (2/50 correct — **identical**
  confusion counts to the n=80 entry, as expected: same 50 clips, same
  deterministic pipeline, confirms no run-to-run drift)

Raw mean cosine similarity on true-riot clips: riot 0.262 (σ=0.014) >
fighting 0.240 (σ=0.015) > normal 0.232 (σ=0.010) — closely matches the
n=30 statistics (riot 0.259, fighting 0.242, normal 0.231), i.e. stable
across sample size, not noise.

**Caveat (read together with the n=80 entry above, not in isolation):**
1. **The riot-detection result holds up, and arguably strengthens, at 5x
   scale** — precision actually improved (0.93→0.99) and recall held
   (0.90→0.93) going from 30 to 150 real clips. This is meaningful evidence
   the riot signal is robust, not a small-sample artifact.
2. The `fighting`-prompt calibration bias is unchanged and remains the
   single cause of the lower overall accuracy number — still not fixed as
   of this entry. Same residual caveat as the n=80 entry: normal class here
   is still RLVS `NonViolence`, a stand-in, not XD-Violence's own Normal
   class.
3. Overall accuracy (71%) is higher than the n=80 run's 36.25% purely
   because riot clips (which the model gets right 93-99% of the time) now
   make up 75% of the sample instead of 37.5% — this is a sample-composition
   effect, not model improvement. Do not report "accuracy went up" without
   this explanation; report the per-class precision/recall instead.

Results: `results/protest_zeroshot_realdata_150.md`,
`results/protest_zeroshot_realdata_150_predictions.csv`.

**Status:** Current best real-data benchmark for the riot/protest detection
task. Not yet superseded.

---

## 2026-09-18 — [MECHANICS CHECK] XD-Violence riot (B4) class acquired via public HF mirror

**What this is:** a data-acquisition/access check, not a model result — no
classifier was run against this data yet. Tagged mechanics-check because it
validates that the target dataset is actually obtainable and clean, which
every prior entry in this log has been blocked on.

**Access path:** XD-Violence's own site
(https://roc-ng.github.io/XD-Violence/) is still gated behind a request
form / OneDrive bulk download, confirmed directly. However, a public
HuggingFace mirror of the same dataset was found (`jherng/xd-violence`),
serving individual files over plain HTTPS with no auth or request process.
Verified directly before committing to a full pull: two sample files
(one movie-titled filename, one YouTube-ID-style filename) test-downloaded
successfully (200 OK, valid MP4 per `file`).

**Dataset survey (via the HF tree API, listing every video directory, not
assumed from documentation):** 4750 total video files across the 5 training
directories + `test_videos`; 485 carry a B4 (riot) label, including
combined-label cases like `label_B4-G-0` (a naive `label_B4` substring
filter would miss these — the filter used checks each hyphenated label
code). Riot-only subset: 9.78 GiB.

**Result:** all 485 riot clips downloaded via
`notebooks/xdviolence_riot_pull.ipynb` directly into Colab from the HF
mirror (no local machine, no OneDrive), saved to Google Drive at
`My Drive/CVPHG/xdviolence_riot/`. Validated 485/485 on every check: exists
on disk, correct size vs. manifest, opens in OpenCV, first frame readable.
Manifest (`manifest_xdviolence_riot.csv`, id/label/split/size/url) saved
alongside the clips.

**Caveat:** this is the riot/positive class only. The Normal/negative class
from XD-Violence itself has not been pulled yet (see `context.md`) — the
same HF-mirror approach should work (filter for the `A` label code instead
of `B4`), just not run. Until that happens, a real-riot-vs-real-normal
XD-Violence-native benchmark doesn't exist yet; the n=200 Capitol+RLVS
result above remains the best real-data benchmark for that comparison. The
clips also live on Google Drive, not yet copied into this project's local
`data/` directory.

**Status:** Not superseded. This is the first entry establishing that real
XD-Violence riot data is actually in hand, not just a stand-in.

---

## 2026-09-19 — [REAL RESULT] Supervised MLP fusion classifier, real XD-Violence riot vs. normal

**Dataset:** 970 real XD-Violence clips — 485 riot (B4), 485 normal (A),
both classes pulled from the same public HF mirror used in the entry
above (`notebooks/xdviolence_riot_pull.ipynb` /
`xdviolence_normal_pull.ipynb`), both seeded/deterministic samples. Unlike
every prior real-data entry in this log, both positive and negative class
come from the *same* source dataset — not a cross-dataset pairing (Capitol
riot vs. RLVS normal).

**Pipeline:** `notebooks/feature_extraction_fusion.ipynb` builds a 1544-dim
fused feature vector per clip — Lucas-Kanade optical flow summary stats (4
dims: mean/max magnitude, mean angle, mean tracked points) + RF-DETR
person/vehicle detection counts (4 dims) + DINOv2 frame embedding,
mean-pooled (768 dims) + VideoMAE clip embedding (768 dims). No fine-tuning
on DINOv2/VideoMAE — frozen pretrained backbones. `notebooks/
mlp_fusion_classifier.ipynb` trains an MLP (256,64 hidden units) on top,
80/20 stratified train/test split (776/194, balanced).

**Result:** 92.27% test accuracy. Per-class: normal precision 0.90 / recall
0.95 / f1 0.92; riot precision 0.95 / recall 0.90 / f1 0.92 (97 support
each). Confusion matrix: 92/97 normal correct (5 misclassified as riot),
87/97 riot correct (10 misclassified as normal). Full report:
`results/mlp_fusion_riot_normal.md`. Raw per-clip predictions CSV
currently lives only on Drive (`My Drive/CVPHG/fusion_features/results/
mlp_fusion_riot_normal_predictions.csv`) — not yet copied into this
project's local `results/` directory.

**Caveat (must be read together, not separately — see full list in the
results file):**
1. The MLP's internal validation split hit a perfect 1.0000 score during
   training (sklearn's `early_stopping` carves ~78 clips off the training
   set automatically). Test accuracy is 92.27%, not 100%, so this isn't
   necessarily a red flag, but it means **which branch is actually driving
   this result is not yet known** — an ablation (DINOv2+VideoMAE alone vs.
   LK+RF-DETR alone) has not been run. Do not present this as "fusion
   works" until that's checked; a single strong branch could plausibly
   explain most of the 92.27%.
2. Binary riot/normal only. The 3-class target (Normal/Protest/Riot) from
   the architecture this pipeline implements is still blocked — no data
   source identified for a peaceful-protest class (checked directly:
   Kaggle `jpmiller/protests-against-police-violence` is 744/748 files
   Capitol riot footage, confirmed via a live API query, not assumed).
3. This is a genuinely cleaner real-data setup than every prior entry in
   this log — both classes share one source dataset, reducing (not
   eliminating) the dataset-of-origin confound risk that the Capitol/RLVS
   pairing carried.

**Status:** Not superseded on the accuracy numbers (a different, larger,
imbalanced-scope run below reports its own numbers rather than replacing
these). Caveat 1's open question — which branch is actually driving this
— **is answered by the 2026-09-27 entry below.**

---

## 2026-09-27 — [REAL RESULT] Full-scope MLP + branch ablation — DINOv2 alone drives the result, LK/RF-DETR contribute nothing

**Dataset:** 2831 real XD-Violence clips — 485 riot (unchanged), 2346
normal (full class this time, not the capped 485-clip balanced sample —
direction from Hith's brother, to make results comparable to published
XD-Violence benchmarks that use the full dataset). ~4.8:1 imbalanced by
design. Same seed (42), same 80/20 stratified split as every other entry
in this log.

**Part A — full-fusion MLP at full scope:** 97.53% test accuracy, 95.24%
balanced accuracy (2264 train / 567 test). Per-class: normal precision
0.98 / recall 0.99 / f1 0.99 (470 support); riot precision 0.94 / recall
0.92 / f1 0.93 (97 support). Confusion matrix: 464/470 normal correct (6
misclassified as riot), 89/97 riot correct (8 misclassified as normal).
Full report: `results/mlp_fusion_full_scope.md`. Compared against the
2026-09-19 balanced-scope entry, **balanced accuracy improved** (92.27% →
95.24%) and riot recall held/improved (90% → 92%) — the extra real Normal
data appears to have genuinely helped, not just made the raw number look
better via class imbalance.

**Part B — branch ablation (answers the 2026-09-19 open question):**
same dataset/split, MLP retrained on different column subsets. Full
table: `results/branch_ablation_full_scope.md`.

| branch group | features | test accuracy | riot precision | riot recall |
|---|---|---|---|---|
| dinov2_only | 768 | **97.88%** | 0.947 | 0.928 |
| full_fusion | 1544 | 97.53% | 0.937 | 0.918 |
| dinov2_videomae | 1536 | 97.18% | 0.935 | 0.897 |
| videomae_only | 768 | 93.83% | 0.888 | 0.732 |
| lk_only | 4 | 82.89% | 0.000 | 0.000 |
| rfdetr_only | 4 | 82.89% | 0.000 | 0.000 |
| lk_rfdetr | 8 | 82.72% | 0.478 | 0.113 |

**Result — the open question is answered, and it's not the answer the
architecture assumed:**
1. **DINOv2 alone is the single best-performing group in the entire
   table** — it beats `full_fusion` (all four branches combined).
2. **LK and RF-DETR, as currently engineered (4 scalar summary stats
   each), carry zero riot-discriminating signal at this scale.**
   `lk_only` and `rfdetr_only` sit exactly at the trivial majority-class
   baseline (82.89% = 470/567, the Normal fraction of the test set) with
   riot precision/recall of 0.00/0.00 — the MLP is simply predicting
   "normal" for every clip when given only these features. `lk_rfdetr`
   combined barely moves off that baseline (11.3% riot recall).
3. **Adding branches on top of DINOv2 does not help, and costs a small
   amount** — `dinov2_videomae` and `full_fusion` both score below
   `dinov2_only` alone.

**Caveat (must be read together, not separately):**
1. This is a single 80/20 split, not cross-validated. The ~0.35-point gap
   between `dinov2_only` and `full_fusion` could plausibly be split-noise
   rather than a reproducible effect — treat the finding as "fusion
   doesn't clearly help" rather than "DINOv2 alone is definitively best"
   until a multi-seed check confirms it (queued in
   `notebooks/ablation_fusion_branches.ipynb`, not yet run).
2. This does not mean motion/detection signals are inherently useless for
   riot detection — it means *this specific 4-scalar-summary encoding* of
   them carries no signal at this scale. A richer representation (e.g.
   per-frame detection sequences instead of aggregated counts, denser
   motion descriptors) has not been tried.
3. Still binary riot/normal only — same Protest-class data gap as every
   prior entry.

**Status:** Not superseded, but caveat 1's specific claim ("DINOv2 alone
beats full fusion") is **revised** by the multi-seed check entry directly
below, run the same day — read the two together. First result in this
project to identify which branch is actually responsible for a fusion
classifier's accuracy, rather than assuming the whole architecture is
jointly responsible; that finding (DINOv2 dominant, LK/RF-DETR contribute
nothing) stands. Only the finer point of whether DINOv2 alone beats
full fusion is walked back.

---

## 2026-09-27 — [REAL RESULT] Multi-seed check: DINOv2-only vs. full-fusion gap is noise, not a real effect

**What this is:** the robustness check the entry above explicitly queued
before treating "DINOv2 alone beats full fusion" as settled. Same
2831-clip full-scope dataset, same two feature sets (`dinov2_only`,
`full_fusion`), retrained across 6 different train/test split seeds
(`notebooks/ablation_fusion_branches.ipynb`, Step 5) instead of the single
split used above.

**Result:**

| branch group | mean accuracy | std | per-seed accuracies |
|---|---|---|---|
| dinov2_only | 97.21% | ±0.85% | 0.9577, 0.9683, 0.9683, 0.9841, 0.9753, 0.9788 |
| full_fusion | 97.24% | ±0.65% | 0.9806, 0.9753, 0.9612, 0.9753, 0.9665, 0.9753 |

Mean gap: **-0.03 percentage points** (full_fusion very slightly ahead on
average now, effectively reversed from the single-split result).
Average per-seed std: 0.75 percentage points — the gap is smaller than
the run-to-run noise.

**Revised conclusion:** the single-split finding that "DINOv2 alone beats
full fusion" does not hold up — across seeds the two are statistically
indistinguishable (~97.2% either way). The correct, defensible statement
is: **DINOv2 is clearly the dominant contributor (LK/RF-DETR alone remain
at the trivial baseline per the entry above, unaffected by this check),
but adding VideoMAE/LK/RF-DETR on top of DINOv2 neither reliably helps nor
reliably hurts** — not "fusion is worse," not "fusion is better," just
not measurably different from DINOv2 alone at this scale, with this MLP,
on this split methodology.

**Caveat:** only `dinov2_only` and `full_fusion` were re-checked across
seeds (the two closest contenders) — `videomae_only`, `dinov2_videomae`,
and the degenerate LK/RF-DETR groups were not re-run multi-seed, since
their single-split gaps were large enough relative to typical noise here
(multiple points, not fractions of a point) to not be in question.

**Status:** Not superseded. Revises the specific "DINOv2 alone wins"
claim from the entry directly above — read together, not in isolation.

---

## 2026-10-08 — [REAL RESULT] OpenCLIP added — DINOv2+VideoMAE+OpenCLIP fusion confirmed to beat DINOv2 alone (multi-seed)

**What changed:** per two direct requests (2026-10-05) — (1) rewrite the
LK branch to fix two verified bugs (no resize before flow computation,
motion only sampled from the first ~2-3 seconds of each clip), and (2)
add OpenCLIP (ViT-L-14, `open_clip`) as a new frozen-backbone branch,
pure brainstorm on whether another model could match/surpass DINOv2.
This entry covers (2) and its downstream results. (1) is **prepared but
not completed** — see caveat below.

**Dataset:** same 2831-clip full-scope set (485 riot, 2346 normal) as the
2026-09-27 entries.

**Part A — OpenCLIP branch ablation (single 80/20 split):**

| branch group | features | test accuracy | riot precision | riot recall |
|---|---|---|---|---|
| full_fusion (dinov2+videomae+openclip) | 2304 | **98.41%** | 0.978 | 0.928 |
| dinov2_openclip | 1536 | 98.24% | 0.958 | 0.938 |
| openclip_only | 768 | 98.06% | 0.939 | 0.948 |
| dinov2_only | 768 | 97.88% | 0.947 | 0.928 |
| dinov2_videomae | 1536 | 97.18% | 0.935 | 0.897 |
| videomae_only | 768 | 93.83% | 0.888 | 0.732 |

`lk_only`/`rfdetr_only`/`lk_rfdetr` not evaluated this run — their
feature file was incomplete (see caveat 1 below) and deliberately
excluded rather than merged in, since the ablation notebook's merge+
`dropna()` would otherwise have silently shrunk every group's sample to
~237 clips.

**Part B — multi-seed confirmation (6 seeds):** this time the fusion
result holds up, unlike the 2026-09-27 single-split finding that didn't
survive multi-seed testing.

| group | mean accuracy | std |
|---|---|---|
| full_fusion (dinov2+videomae+openclip) | **98.35%** | ±0.33% |
| dinov2_only | 97.21% | ±0.85% |

Gap: 1.15 points, exceeding the ~0.59-point average per-seed noise —
full_fusion won every one of the 6 seeds. Full tables, per-seed numbers,
and interpretation: `results/full_fusion_dinov2_videomae_openclip.md`.

**Interpretation — this changes the architecture story, not just the
number:** the 2026-09-27 conclusion ("fusion doesn't reliably help over
DINOv2 alone") was specifically about a fusion that included two
dead-weight branches (LK, RF-DETR, both at the trivial baseline). Swap
those for a second strong backbone (OpenCLIP) instead of padding with
non-contributing branches, and fusion *does* reliably help — a
genuinely different, more encouraging result than "one model does
everything."

**Caveats (read together, not separately):**
1. **The LK rewrite (fix 1 from 2026-10-05) is incomplete, not
   abandoned.** The re-extraction run was paused at 237/2831 clips to
   prioritize OpenCLIP (interrupting Colab for GPU-queue reasons);
   the partial file was renamed `_incomplete_lk_rfdetr.csv` on Drive so
   it wouldn't get silently merged into other ablation runs. It can be
   resumed later by renaming it back to `features_lk_rfdetr.csv` and
   re-running `feature_extraction_fusion.ipynb` with
   `BRANCHES = {'lk', 'rfdetr'}` — the resumability logic will pick up
   from clip 238 onward. Whether the LK fix actually gets `lk_only` off
   its 82.89%/0% riot-recall floor is **still an open, unanswered
   question** — nothing in this entry resolves it.
2. **Only the 2-group comparison (`dinov2_only` vs. this `full_fusion`)
   was multi-seed confirmed.** Whether `openclip_only` or
   `dinov2_openclip` individually beat `dinov2_only` robustly, or
   whether VideoMAE's presence in the winning combination is doing real
   work vs. just along for the ride (it's the weakest branch alone,
   93.8%), is not yet checked.
3. **This result is still not comparable to published XD-Violence
   benchmarks**, now with real numbers behind that caveat (previously
   stated in `docs/roadmap.md`, 2026-09-26, without specifics). Verified
   via the actual comparison table in a 2023 paper plus cross-checking
   other recent work: published SOTA is ~85-87% **frame-level Average
   Precision**, measuring all 6 XD-Violence violence classes lumped as
   one "abnormal" label against Normal, evaluated on the **800 official
   full untrimmed test videos**, trained **weakly-supervised** (only
   video-level labels). This project measures **clip-level accuracy**,
   **Riot only** vs. **pure Normal**, on **pre-trimmed clips**, with
   **direct clip-level supervision** — a narrower, materially easier
   sub-problem. The 98.35% here is not "beating" published ~87% AP; it's
   a strong result on a different, easier task. Matching the published
   protocol (frame-level, 6-class-lumped, untrimmed, weakly-supervised)
   would be substantially more work than anything built so far.

**Status:** Not superseded. First confirmed (multi-seed-validated)
evidence in this project that fusion of two strong backbones beats a
single strong backbone — contrast directly with the 2026-09-27 entries,
where fusion-with-dead-weight-branches did not.

---

## 2026-10-09 — [REAL RESULT] LK rewrite completed — marginal improvement only, target not met

**What this answers:** the 2026-10-05 LK branch rewrite (resize fix +
3-window pooling, see the 2026-10-08 entry above for status) finished
re-extracting all 2831 clips. This entry reports what it actually changed.

**Result — full 5-branch ablation (single 80/20 split, all branches now
complete: LK-fixed, RF-DETR, DINOv2, VideoMAE, OpenCLIP):**

| branch group | accuracy before fix | accuracy after fix | riot recall before | riot recall after |
|---|---|---|---|---|
| lk_only | 82.89% | 83.25% | 0.0% | 4.1% (4/97) |
| rfdetr_only | 82.89% | 82.89% (unchanged, untouched) | 0.0% | 0.0% |
| lk_rfdetr | 82.72% | 83.77% | 11.3% | 7.2% (7/97) |

Full fusion with all 5 branches: 98.24% accuracy (riot precision=recall=
0.948) — statistically indistinguishable from the 3-branch
DINOv2+VideoMAE+OpenCLIP fusion from the entry above (98.24% vs. 98.35%,
well within the known ~0.3-0.85pp noise band), confirming LK/RF-DETR
still add essentially nothing to the fusion either way.

**Verdict: the fix helped marginally, but did not come close to the
~90% target raised when this was requested.** Riot recall for `lk_only`
moved from literally 0% to 4.1% — still catching almost no riot clips.
Worth stating plainly, not softened: **`lk_rfdetr` combined got *worse*
at the actual job (catching riots) despite higher raw accuracy** —
precision rose (0.478→0.778) while recall fell (11.3%→7.2%), net F1
0.183→0.131. Accuracy alone was misleading here; it went up because the
model got more conservative (guesses "riot" less often, slightly more
correct when it does), not because it got better at finding riots.

**Interpretation:** the resize and multi-window fixes were real, verified
bug fixes (worth having done regardless), but the underlying problem
wasn't primarily about those two bugs — sparse LK summary stats and
sparse RF-DETR counts, even cleaned up, still carry very little
riot-discriminating signal at this scale. Closing the gap to ~90% would
need a more invasive change (feeding the per-frame-pair sequence to a
small sequence model instead of collapsing to mean/max, or dense
Farneback flow instead of sparse LK) — not yet attempted.

**Status:** Not superseded. Confirms the dead-weight finding from the
2026-09-27 entries is not fully explained by the resize/window bugs —
those were real but not the dominant cause.

---

## 2026-10-19 — [REAL RESULT] First apples-to-apples result: official split + frame-level AP = 85.45%

**What this closes, per the plan to prioritize comparability:** two of
the three gaps flagged in `docs/context.md`'s "Published XD-Violence
benchmarks vs. this project's task" section. Built and run in
`notebooks/apples_to_apples_eval.ipynb`.

**Setup:** trained on XD-Violence's **official train split** (not a
random resample — the `split` column had been present in the data all
along but ignored by every prior entry in this log). Predicted
riot-probability for all 401 official test clips (101 riot, 300 normal).
Pulled real frame-level ground truth directly from the dataset's own
`annotations.txt`. Computed frame-level Average Precision (the actual
metric published papers use) via a flat per-clip broadcast score (every
frame of a clip gets that clip's single predicted probability — no true
temporal localization attempted).

**Result: 85.45% frame-level AP.** Lands inside the cluster of current
published methods: VadCLIP 84.51%, TCVADS 85.58%, ReFLIP 85.81%, DSANet
86.95% (sources: `docs/context.md`, 2026-10-08 entry). Full table and
discussion: `results/apples_to_apples_frame_level_ap.md`.

**Data quality note:** 100/101 riot test clips matched an annotation
entry; 1 (`v=aWPWHU8x6kE__#1_label_B4-0-0.mp4`) had no match and was
scored fully negative for its whole duration — a conservative error that
understates this AP slightly, not one that inflates it.

**Why this landed this close despite the flat-broadcast simplification —
a structural fact about the task as scoped, not evidence of true
localization ability:** published methods must find a violent moment
within long, untrimmed movies, where it may be a small fraction of the
runtime — flat broadcasting would badly hurt AP there. This project's
clips are already pre-trimmed to the event: 271,322 of 1,601,767 test
frames (~17%) are marked anomalous, concentrated in the 101 riot clips,
meaning each riot clip's anomalous interval already covers a large share
of its own duration. Broadcasting one score per clip loses much less
information in this setting than on full-length source movies.

**Caveat (must be read together, not separately — full version in the
results file):**
1. **Still Riot-only vs. Normal, not all 6 XD-Violence classes lumped as
   "abnormal."** The published numbers above are for detecting any of 6
   violence types; this is one type only. This is the one comparability
   gap NOT closed by this entry.
2. **Not weakly-supervised** — trained on direct clip-level labels, not
   the video-level-only MIL paradigm published methods use.
3. **No genuine temporal localization** — see the structural explanation
   above; this number does not demonstrate the model can find *where*
   within a video an anomaly occurs, only that it can rank whole clips
   correctly.
4. **How to state this out loud, every time:** "a real AP score, computed
   the same way published papers compute theirs, on the same official
   test files — on a narrower class scope, without temporal
   localization." Never "beats" or flatly "matches" published SOTA
   without that sentence attached.

**Status:** Not superseded. First result in this project computed on a
genuinely shared metric, official test set, and ground-truth source with
published work — closes 2 of 3 comparability gaps identified in
`docs/context.md` (2026-10-08). The remaining gap (all-6-classes-lumped,
weakly-supervised) is a separate, larger undertaking, not started.

---

## 2026-11-16 — [REAL RESULT] What the official annotations and file list say about riot onsets and sources (dataset facts, no model)

**Why this was run:** before designing the escalation-stage model, to
find out how much "calm before the riot" footage the evaluation set
actually contains, and how riot and normal clips differ in where they
come from. Computed directly from the official `annotations.txt`
(frame intervals, 24 fps) and the HF mirror's file listing — no model,
no features.

**Riot onsets (101 riot-labelled annotated test clips):**

| | clips |
|---|---|
| riot starts at frame 0 (no calm footage at all) | 59 |
| onset > 0 s | 42 |
| onset > 5 s | 25 |
| onset > 10 s | 16 |
| onset > 30 s | 8 |
| onset > 60 s | 2 |

- Median onset 0.0 s, mean 7.3 s, max 140.3 s. Median annotated riot
  duration 82.3 s; in 66 of 101 clips the riot covers more than 90% of
  the span up to its last annotated frame.
- 34 clips have more than one annotated interval; 56 later intervals in
  total, 45 of them preceded by a calm gap longer than 5 s. Those gaps
  are not obviously "calm → escalation" (they may be cuts between
  scenes), so they are reported separately, never pooled with first
  onsets.

**Sources (riot-only and pure-normal clips, both splits):**

| class | split | YouTube | movie |
|---|---|---|---|
| riot | train | 367 | 17 |
| riot | test | 93 | 8 |
| normal | train | 1071 | 975 |
| normal | test | 144 | 156 |

Riot clips are 95% YouTube; normal clips are ~52% YouTube. "Looks like a
film" is therefore close to a free "not a riot" signal — a shortcut
available to any model trained on this pair of classes, including every
earlier result in this log.

**What this changes:**
1. **Any lead-time claim rests on 25 clips** (16 if 10 s of calm is
   required). One clip is 4 percentage points. State `n` with every
   lead-time number.
2. It explains why the flat-broadcast score did so well on 2026-10-19:
   most riot clips are riot nearly throughout.
3. The 2026-10-19 entry's one unmatched clip
   (`v=aWPWHU8x6kE__#1_label_B4-0-0.mp4`) is explained: 14 entries in
   `annotations.txt` carry a stray `.mp4` in the name, this clip among
   them. It is the clip with the *longest* calm lead-in in the whole riot
   test set (140 s). Name matching is fixed in
   `escalation_stage_model.ipynb`; the 85.45% number itself has not been
   recomputed.

**Caveat:** onsets are in seconds assuming the dataset's 24 fps; clip
durations were not available locally, so "share of the clip that is
calm" is not computed here — only absolute seconds before onset.

**Status:** Not superseded.

---

## 2026-11-16 — [MECHANICS CHECK] Escalation-stage model code runs end to end on synthetic clips; each mechanism responds to the structure it was built for

**Not a research result. Synthetic data with planted structure, run
locally on CPU, to verify the code before it is run on real features.**
Nothing here says the model works on XD-Violence.

**What was run:** every code cell of
`notebooks/escalation_stage_model.ipynb` (only the Colab mount cell
swapped for local paths), on 560 generated clips in the real `.npz`
schema: a riot-content direction, a 10-second "precursor" ramp before
onset in 70% of the riot clips that have calm footage, 60% of riot clips
starting at frame 0, and two *static* per-clip signatures correlated with
the label (a "YouTube" one and a "news overlay" one). 4 arms × 2 seeds,
10 epochs.

**Observed (25 synthetic onsets with ≥5 s calm):**

| | baseline | ordinal_abs | full | full_adv |
|---|---|---|---|---|
| early warning @0.5 | 0.00 | 0.72 | 0.72 | 0.72 |
| median lead (s) @0.5 | — | 5.0 | 6.3 | 5.5 |
| normal videos with any alarm @0.5 | 0.00 | 0.00 | 0.00 | 0.00 |
| escalation AUC, far pre-onset, YouTube controls | — | 0.64 | 0.48 | 0.48 |
| critical AUC, far pre-onset | 0.43 | 0.50 | 0.47 | 0.65 |

- The ordinal arms raise amber before onset on exactly the share of
  clips that had a planted precursor (72% ≈ the planted 70%); the
  baseline never does.
- Clip-referencing removes the planted static signature from the
  escalation evidence (0.64 → 0.48, chance is 0.5).
- The medium adversary made the Critical pathway's far-pre-onset
  separability *worse* (0.65), i.e. it shifted reliance onto the other
  planted static cue. Logged as a caution for the real run.

**Also verified:** the reworked extraction notebook's single-pass reader
returns exactly the frames the old seek-per-window reader did (generated
videos, stub embedders), and its queue logic (riot → test normals →
capped train normals, resume, atomic writes). The batched DINOv2/OpenCLIP
embedders themselves were not run against the real models locally.

**Caveat:** planted signals are linear, clean and large. Real precursors,
if they exist, will be none of those. This entry licenses "the code does
what it is supposed to do", nothing more.

**Status:** Mechanics check only. To be followed by a [REAL RESULT] entry
once the notebook is run on the extracted features.

---

## 2026-11-17 — [PARTIAL REAL RESULT] Escalation-stage model, first real run (7 of 9 runs; full table lost to a Colab disconnect)

**Setup.** `escalation_stage_model.ipynb` on the extracted sliding-window
features (1,385 clips: riot 384 train / 101 test, normal 600 train / 300
test; official split). CPU runtime, 40 epochs. Colab disconnected during
`full` seed 1, before the results CSV was written (the notebook then only
saved at the end — since fixed: save after every run, weights for every
seed). Numbers below are transcribed from the printed per-run log lines, so
only the headline metrics exist; calibrated-threshold, YouTube-control and
escalation-AUC metrics were lost. Seed-0 weights for baseline, ordinal_abs
and full should survive on Drive and can be re-evaluated.

| arm (seeds) | frame AP | early @0.5 | premature | late | miss | normal-video FA | alarm AUC near | alarm AUC far |
|---|---|---|---|---|---|---|---|---|
| baseline (0,1,2) | .9672 / .9679 / .9644 | .28 / .32 / .28 | .08 / .08 / .12 | .56 / .56 / .56 | .08 / .04 / .04 | .02 / .05 / .02 | .880 / .878 / .856 | .760 / .766 / .755 |
| ordinal_abs (0,1,2) | .9582 / .9654 / .9605 | .32 / .20 / .20 | .20 / .20 / .24 | .44 / .52 / .52 | .04 / .08 / .04 | .02 / .03 / .03 | .949 / .950 / .954 | .818 / .884 / .864 |
| full (0 only) | .9513 | .40 | .16 | .40 | .04 | .18 | .858 | .660 |

Lead-time outcomes are over ~25 first onsets (one clip = 0.04).

**What this licenses.**
- Riot detection on the riot-vs-normal subset is high for all arms (frame
  AP 0.95–0.97). Not comparable to the earlier 85.45% (different features,
  model and scope) and not comparable to published full-XD-Violence AP.
- The ordinal stage filter alone (`ordinal_abs`) does **not** improve early
  warning over the baseline (0.24 vs 0.29 mean, within one clip), doubles
  premature alarms, and **increases** the far-pre-onset alarm AUC
  (0.76 → 0.86): its sharper near-onset AUC is mostly video-level
  (source/scene) recognition, not precursor detection.
- Far-pre-onset AUC ≈ 0.76 for the plain baseline confirms that every model
  flags riot videos ≥20 s before onset — the source shortcut is real.
- `full` (clip-referenced escalation pathway) seed 0: far AUC drops to 0.66
  and early warning rises to 0.40, **but** 18% of normal test videos raise
  an alarm (vs 2–5%). Single seed; at @0.5 more alarms mechanically buys
  more early warnings, so this is not yet evidence of a better detector.
  The fair test is early warning at a matched false-alarm rate (@cal),
  which was lost and must be re-run.

**Status:** Preliminary. Not citable as a success. Pending: `full` seeds
1–2, re-evaluation of seed-0 checkpoints to recover the @cal and
YouTube-control metrics, then baseline/ordinal_abs seeds 1–2 retrained.

---

## 2026-11-18 — [REAL RESULT] Escalation model `full` arm, 3 seeds (baseline/ordinal_abs seeds 1-2 still to re-run for the matched comparison)

Run on Hith's Colab account (CPU runtime), `RUN_ARMS=['full']`, resumable
notebook expected but the log lacks the `[saved]` markers, so the earlier
non-resumable version ran. Seed 0 was retrained rather than recovered (checkpoint was
not used) and reproduced the 2026-11-17 seed-0 numbers exactly, so CPU
training is deterministic at fixed seed. 852 train / 132 val / 401 test
clips (300 test normals); lead-time n = 25 first onsets.

| metric | full (mean ± std, 3 seeds) |
|---|---|
| frame AP / frame AUC / video AUC | 0.953 ± 0.002 / 0.992 / 0.999 |
| early @0.5 / premature / late / miss | 0.387 ± 0.050 / 0.147 / 0.413 / 0.053 |
| median lead @0.5 | 11.3 ± 4.7 s |
| normal videos with any alarm @0.5 | 0.122 ± 0.053 (4.3 ± 2.0 false alarms / hour) |
| calibrated threshold | 0.596 ± 0.350 |
| early @cal / premature / late / miss | 0.360 ± 0.000 / 0.147 / 0.440 / 0.053 |
| median lead @cal | 7.6 ± 1.3 s |
| normal videos with any alarm @cal | 0.110 ± 0.019 |
| alarm AUC near / far / far (YouTube controls) | 0.853 / 0.688 ± 0.023 / 0.690 ± 0.032 |
| escalation AUC near / far / far (YouTube) | 0.776 / 0.654 / 0.657 |
| critical AUC far | 0.750 ± 0.012 |
| raw-feature probe AUC near / far / near YT / far YT | 0.931 / 0.830 / 0.921 / 0.809 |

**What this licenses.**
- Over 3 seeds, `full` gives early warning on ~39% of onsets at @0.5 vs
  ~29% for the baseline (2026-11-17, headline numbers only), but with 12%
  of normal videos alarming vs 2-5%. Not a matched comparison: baseline
  @cal numbers were lost and must be re-run before any claim.
- Clip-referencing lowered the far-pre-onset alarm AUC (baseline 0.76 ->
  full 0.69), and the YouTube-only control gives the same value (0.69), so
  the remaining excess is **not** movie-vs-YouTube source. It is something
  else that distinguishes riot videos from normal videos long before onset.
- The raw-feature probe already separates far-pre-onset riot windows from
  normal windows at 0.83 (0.81 YouTube-only): riot videos differ from
  normal videos throughout, not only at onset. The escalation pathway,
  which only sees within-clip change, still reaches 0.65 far — so even
  "how the video changes" differs between riot and normal footage before
  any riot (plausibly handheld/crowd camera dynamics). Early-warning
  numbers on this dataset therefore cannot be read as pure precursor
  detection.
- The calibrated threshold varies wildly across seeds (std 0.35).

**Step 8 timelines (`full`, seed 0; the 8 riot test clips with the
longest calm lead-in; read by eye, qualitative only).**
- 1 textbook case (k_cvJa1kNaM): green, ~25 s amber, red at onset.
- 1 long amber run (~38 s) before onset (7zEFHKKBA0g): premature by the
  30 s definition.
- 3 clips go straight from green to red 4-26 s before the annotated onset,
  with at most a sliver of amber (aWPWHU8x6kE, ZCjNPgNu42g, YKtw6uLEGps).
  Either the model recognises riot-type footage before the annotated start,
  or annotators mark onset at the first physical violence while visible
  unrest begins earlier. Cannot be told apart from this data.
- 1 movie clip (Young.And.Dangerous.III) has a red false alarm ~25 s before
  onset and stays green through the first annotated interval.
- Most clips drop briefly to green/amber inside annotated riot intervals.
- Amber rarely appears as a sustained bridge between green and red; the
  banded transition only forces one step through amber, which the filter
  can pass in a single window.
- aWPWHU8x6kE (140 s lead-in; previously unmatched because of the stray
  `.mp4` in `annotations.txt`) is now matched and evaluated.

**Status:** Real but incomplete. Next: session 2 (baseline + ordinal_abs
seeds 1-2) to get @cal for all arms; only the @cal comparison at matched
normal-video alarm rate can support an early-warning claim.

---

## 2026-11-30 — [REAL RESULT] All four arms, 3 seeds: teacher–student `distill` does not help; `full` vs baseline still not a matched comparison

Same split and evaluation as 2026-11-18 (852 / 132 / 401 clips, 300 test
normals, lead-time n = 25 first onsets). Arms baseline, ordinal_abs, full,
distill, 3 seeds each, from the resumable notebook (commit 1aefd8a). The
`full` numbers equal the 2026-11-18 run. The teacher's offline line (the
smoother's own early/premature scores) was not pasted back, so the teacher
itself is unchecked.

| metric (mean ± std, 3 seeds) | baseline | ordinal_abs | full | distill |
|---|---|---|---|---|
| frame AP | 0.962 ± .004 | 0.962 ± .002 | 0.953 ± .002 | 0.961 ± .003 |
| early @0.5 | 0.280 ± .033 | 0.267 ± .050 | 0.387 ± .050 | 0.187 ± .038 |
| premature @0.5 | 0.080 | 0.280 ± .113 | 0.147 | 0.307 |
| late / miss @0.5 | 0.587 / 0.053 | 0.387 / 0.067 | 0.413 / 0.053 | 0.413 / 0.093 |
| normal videos alarming @0.5 | 0.026 | 0.046 | 0.122 ± .053 | 0.050 |
| calibrated threshold | 0.050 ± 0 (floor) | 0.200 | 0.596 ± .350 | 0.193 |
| early @cal | 0.267 ± .019 | 0.200 ± 0 | 0.360 ± 0 | 0.160 ± .033 |
| median lead @cal (s) | 13.5 | 10.2 | 7.6 | 16.3 |
| premature @cal | 0.093 | 0.400 | 0.147 | 0.347 |
| normal videos alarming @cal | 0.036 | 0.089 | 0.110 | 0.086 |
| alarm AUC near / far / far-YT | .883 / .758 / .759 | .949 / .840 / .813 | .853 / .688 / .690 | .881 / .732 / .728 |
| escalation AUC near / far | — | .949 / .841 | .776 / .654 | .561 / .617 |

Raw-feature probe unchanged: near 0.931 / far 0.830 (YouTube 0.921 / 0.809).

**What this licenses.**
- **`distill` is worse than `full` on the target metric.** Early warning
  @cal 0.16 (4 of 25 onsets) vs 0.36 (9 of 25), with premature @cal 0.35 vs
  0.15. Its amber channel carries almost no onset information (escalation
  AUC near 0.56, about chance), so the student's warnings come from the
  critical pathway firing early, not from an amber stage. Fewer normal-video
  alarms than `full` (0.05 vs 0.12 @0.5), but not fewer than the baseline.
  Cause unknown: candidates are (a) the teacher's smoothed posteriors put
  little or misplaced amber mass, (b) training the student on teacher targets
  from the same clips the teacher fit (no cross-fitting) passes on an
  over-confident teacher, (c) removing self-anticipation removed the only
  signal that shaped ε. Not separable without the teacher's offline line and
  a look at its posteriors.
- **`full` vs baseline is still not matched.** The baseline's calibrated
  threshold hit the 0.05 floor in all 3 seeds and still alarmed on only 3.6%
  of normal videos, against 11% for `full`. So @cal compares 0.27 early
  warning at 3.6% FA to 0.36 at 11% FA. The 0.36 vs 0.27 gap is about 2
  onsets out of 25, and `full` pays roughly 3x the false-alarm rate for it.
  No claim that `full` gives better early warning at equal false-alarm cost
  is supported. Needed: early warning vs normal-video FA swept over
  thresholds for every arm (a curve, read from saved checkpoints, no
  retraining).
- **ordinal_abs** reaches the highest near AUC (0.95) but also the highest
  far AUC (0.84, above the raw probe's 0.83) and 40% premature @cal: it
  separates riot videos from normal ones early, which is the shortcut, not
  a precursor.
- `full` remains the only arm whose far AUC (0.69) is clearly below the raw
  probe and baseline (0.76), i.e. the least driven by whole-video content.

**Status:** distill as built: negative result (3 seeds). Early-warning
claim for `full`: open, pending the threshold-sweep comparison.

---

## 2026-11-30 — [PARTIAL REAL RESULT] Early warning at matched false-alarm rate (Step 9 sweep) — `full` is ONE seed only

Notebook Step 9 (commit d3e9f93): for each saved checkpoint, the threshold is
set so that exactly 2/5/10/15/20% of the 300 **test** normal videos ever
alarm (an oracle threshold, fine for comparing arms, not a deployment
number). The 25 first onsets are scored at that threshold. Paired
bootstrap over onsets (each onset's early rate averaged over seeds, 5000
resamples).

**Caveat that governs everything below:** `full` seeds 1-2 have no saved
weights (they ran on the old notebook, which only saved seed 0), so `full`
is seed 0 alone. Its "± 0.000" is a single model, not stability.
baseline, ordinal_abs, distill: 3 seeds.

| normal videos alarming | baseline early | ordinal_abs | full (seed 0) | distill |
|---|---|---|---|---|
| 2% | 0.267 ± .019 | 0.333 ± .068 | 0.360 | 0.347 ± .050 |
| 5% | 0.267 ± .019 | 0.293 ± .105 | 0.400 | 0.213 ± .050 |
| 10% | 0.267 ± .019 | 0.187 ± .019 | 0.360 | 0.147 ± .019 |
| 15% | 0.267 ± .019 | 0.187 ± .019 | 0.400 | 0.187 ± .038 |
| 20% | 0.280 | 0.200 | 0.360 | 0.200 ± .033 |

Premature at the same levels: baseline 0.08-0.12; full 0.00 / 0.00 / 0.04 /
0.08 / 0.20; ordinal_abs 0.09-0.43; distill 0.09-0.39.

Difference vs baseline (95% bootstrap over the 25 onsets):
- full: +0.093 [-0.053, +0.240] at 2%, +0.133 [-0.040, +0.293] at 5%,
  +0.093 [-0.053, +0.240] at 10%, +0.133 [+0.027, +0.267] at 15%,
  +0.080 [-0.067, +0.240] at 20%. That is about +2 to +3 onsets out of 25.
- distill: -0.120 [-0.227, -0.040] at 10% (worse than baseline); other levels
  include 0.
- ordinal_abs: every interval includes 0 (marginally at 20%).

**What this licenses.**
- At equal false-alarm rates, `full` seed 0 gives early warning on 9-10 of
  25 onsets vs ~7 for the baseline, consistently across all five levels,
  and with **fewer** premature alarms than the baseline at 2-10%
  (0-1 vs 2-3 onsets). So the @cal gap of 2026-11-30 was not only from `full`
  alarming more.
- The gain is not statistically established: the interval excludes 0 at
  only 1 of 5 levels, and those 5 tests are not independent; with 5 looks,
  one marginal exclusion is weak evidence. It is also one seed against
  three, and the bootstrap ignores seed variance for `full`.
- `distill` and `ordinal_abs` show no gain over the baseline at matched
  false alarms; distill is worse at 10%.
- The thresholds are set on test normals, so these numbers are optimistic
  in absolute terms for every arm equally.

**Status:** partial. Next: the notebook now retrains `full` seeds 1-2 once
to save their weights (Step 9, first cell; on CPU they should reproduce the
CSV rows exactly), then re-run the sweep with 3 seeds for every arm.
**Status update 2026-12-04:** superseded by "Step 9 with 3 seeds for every
arm" (2026-12-04) below.

---

## 2026-12-04 — [PARTIAL REAL RESULT] `full` seeds 1-2 retrained to save weights: they do NOT reproduce the 2026-11-18 rows

Colab, Step 9 first cell (notebook at commit 724f1c2), `full` seeds 1 and 2
retrained because their weights were never saved. Runtime type not
recorded in the pasted output. The session disconnected after both
checkpoints were saved, so the Step 9 sweep has not run yet.

| | frame AP (old CSV -> retrained) | early @0.5 | normal-video FA @0.5 | epoch kept |
|---|---|---|---|---|
| full seed 1 | 0.9534 -> 0.9625 | 0.440 -> 0.280 | 0.140 -> 0.047 | 13 |
| full seed 2 | 0.9555 -> 0.9641 | 0.320 -> 0.400 | 0.050 -> 0.097 | 22 |

**Why they differ (likely cause, found by reading the code; not confirmed
by a controlled rerun):** commit 1aefd8a (distill arm) changed the loss so
the self-anticipation term is not computed at all during warm-up
(`if sched > 0 and ...`). Before, it was computed and multiplied by 0, so
the escalation pathway got a zero gradient and AdamW still applied weight
decay to it each step; now it gets no gradient and is skipped. Same seed,
different trajectory from epoch 9 on. The old seed-0 checkpoint was trained
before that change; seeds 1-2 now after it. (If the runtime was GPU,
non-determinism would add to this.)

**What this licenses.**
- Two trainings of the same arm and seed that differ only in a warm-up
  detail move early warning @0.5 by 4 onsets out of 25 (seed 1: 11 -> 7)
  and normal-video alarms by 2-3x. Single-model early-warning numbers on
  this dataset are fragile; the matched-FA sweep over 3 seeds is the only
  comparison worth reading.
- The `full` rows for seeds 1-2 in `escalation_results_per_seed.csv` now
  describe models whose weights do not exist. Steps 9-10 use the saved
  (retrained) checkpoints. The 2026-11-18 and 2026-11-30 tables are left
  as they were (they describe the old models).
- Frame AP is slightly higher for the retrained copies (0.963-0.964 vs
  0.953-0.956); not a meaningful change.

**Status:** partial. Next: rerun Steps 0-6, then 9 and the new Step 10 (no
training).

---

## 2026-12-04 — [MECHANICS CHECK] Step 10 (lead-time curve + within-video build-up test) runs on synthetic clips

Not a research result. Local CPU, synthetic clips in the real `.npz`
schema (390 clips, 32+32-d features, riot direction after onset, a planted
15 s ramp before onset in ~70% of riot clips with enough calm), arms
baseline and full, 2 seeds, 6 epochs. The whole notebook ran top to bottom
including resume, Step 9 and Step 10.

Checked: thresholds for 1/2/5 false alarms per hour land at or just under
target (0.72 / 1.80 / 4.67 per hour actual, limited by one episode =
0.36/h on 2.8 h of synthetic normal footage); per-L eligibility counts
shrink as L grows; the build-up test picks up the planted ramp in `full`'s
amber channel (within-video AUROC 0.68 vs 0.58-0.60 for the alarm score).
Absolute numbers are meaningless (tiny training).

**Status:** mechanics only.

---

## 2026-12-04 — [REAL RESULT] How far ahead (Step 10): at fixed false alarms per hour, `full` gives NO more warning than the baseline; 30 s+ is unmeasurable on this test set

Notebook Step 10 (commit c95e5ff), all four arms x 3 seeds from saved
checkpoints (`full` seeds 1-2 are the 2026-12-04 retrained models, seed 0
the original). Thresholds set on the 300 **test** normal videos (14.5 h) so
that alarm episodes are 1 / 2 / 5 per hour (actual 0.97 / 1.93 / 4.97):
oracle, equal for every arm, optimistic in absolute terms. "Warned >= L s"
= the alarm still on at the onset was raised at least L s before it (no
30 s premature cap). Each L only counts onsets with >= L s of calm, so the
columns have different n and are not cumulative. The Step 9 output of the
same session was not pasted back yet.

Share of first onsets warned at least L s ahead (mean ± std, 3 seeds):

| FA/h | arm | >=0s (25) | >=5s (25) | >=10s (16) | >=20s (11) | >=30s (8) | >=60s (2) | >=40% calm | on from start |
|---|---|---|---|---|---|---|---|---|---|
| 1 | baseline | .36 ± .03 | .24 ± .00 | .29 ± .03 | .06 ± .04 | 0 | 0 | .27 ± .02 | .08 |
| 1 | ordinal_abs | .43 ± .07 | .21 ± .05 | .23 ± .11 | .15 ± .04 | 0 | 0 | .32 ± .06 | .11 |
| 1 | full | .35 ± .04 | .15 ± .04 | .15 ± .03 | .06 ± .04 | 0 | 0 | .19 ± .02 | .05 |
| 1 | distill | .47 ± .05 | .29 ± .02 | .35 ± .03 | .18 ± .00 | .04 ± .06 | 0 | .41 ± .02 | .15 |
| 2 | baseline | .37 ± .04 | .27 ± .02 | .29 ± .03 | .06 ± .04 | 0 | 0 | .27 ± .02 | .11 |
| 2 | ordinal_abs | .51 ± .08 | .32 ± .03 | .31 ± .05 | .18 ± .00 | .04 ± .06 | 0 | .40 ± .06 | .23 |
| 2 | full | .41 ± .02 | .21 ± .02 | .23 ± .06 | .09 ± .00 | 0 | 0 | .20 ± .03 | .07 |
| 2 | distill | .49 ± .02 | .33 ± .02 | .38 ± .00 | .24 ± .04 | .12 ± .00 | 0 | .43 ± .02 | .32 |
| 5 | baseline | .39 ± .02 | .32 ± .06 | .31 ± .00 | .06 ± .04 | 0 | 0 | .29 ± .04 | .12 |
| 5 | ordinal_abs | .60 ± .11 | .39 ± .09 | .42 ± .11 | .24 ± .09 | .17 ± .16 | 0 | .49 ± .10 | .41 |
| 5 | full | .49 ± .08 | .27 ± .05 | .27 ± .06 | .12 ± .04 | 0 | 0 | .24 ± .07 | .08 |
| 5 | distill | .52 ± .00 | .33 ± .02 | .40 ± .03 | .24 ± .04 | .12 ± .00 | 0 | .45 ± .02 | .35 |

(>=50% calm column: within 0.00-0.08 of the >=40% column for every arm.)

Build-up test (no threshold; same riot video, last 10 s before onset vs
calm > 20 s before onset; the 8 onsets with >= 30 s calm):

| arm | score | AUROC | clips rising (of 8) | mean rise |
|---|---|---|---|---|
| baseline | alarm | 0.653 ± .044 | 3.3 | +0.132 |
| ordinal_abs | alarm / esc | 0.695 ± .031 / 0.685 ± .024 | 4.3 / 4.3 | +0.080 / -0.001 |
| full | alarm / esc | 0.698 ± .042 / 0.663 ± .019 | 5.7 / 5.0 | +0.298 / +0.156 |
| distill | alarm / esc | 0.700 ± .033 / 0.504 ± .028 | 4.7 / 3.7 | +0.076 / +0.040 |

**What this licenses.**
- **No lead-time advantage for `full` at matched false alarms per hour.**
  At >= 5 s and >= 10 s it is at or below the baseline at every level
  (e.g. 1/h: 0.15 vs 0.24 at >= 5 s, about 2 onsets of 25). This conflicts
  with the 2026-11-30 Step 9 picture (full ahead at matched share of
  normal *videos* alarming, seed 0 only). Two things changed at once: the
  false-alarm measure (episodes per hour vs videos ever alarming) and
  `full` seeds 1-2 (retrained models). Which one removes the gap is not
  separable until the Step 9 output of this session is read.
- **The arms that warn longest do it mostly by recognising the scene.**
  distill and ordinal_abs lead at >= 20-30 s and on the ">= 40% of calm"
  measure, but their alarm is already on in the first calm window for
  15-41% of onsets. Removing those onsets (they count as ">= 40%" by
  construction) leaves roughly 0.08-0.26 for every arm, no consistent
  winner. `full` has the lowest "on from start" (0.05-0.08), consistent
  with clip-referencing removing whole-video cues, but that has not turned
  into more warning.
- **>= 30 s and >= 60 s cannot be measured here**: n = 8 and n = 2 onsets.
  Every arm is 0-17% at 30 s and 0 at 60 s; one onset is 12.5 / 50 points.
- **Build-up test: scores do rise in the 10 s before onset, inside the same
  video, for every arm** (AUROC 0.65-0.70, 8 clips; `full` has the largest
  rise and most clips rising, within noise of the others). Unlike the VA30
  report (0.40-0.48 on fights), this is above 0.5, but: n = 8; the baseline
  shows it too, so it is not specific to the escalation design; and it
  cannot separate "build-up seen" from "unrest already visible before the
  annotated onset" (annotators may mark the first violent act). distill's
  amber channel is at chance (0.50), as in 2026-11-30.
- Hith's target (warned with >= 40% of calm left): baseline 27-29%,
  full 19-24%, ordinal_abs/distill 32-49% but mostly scene recognition.

**Status:** real, 3 seeds per arm, oracle thresholds, small n. The
early-warning advantage of `full` claimed as "encouraging" on 2026-11-30 is
**not supported** at matched false alarms per hour; final word after the
same-session Step 9 table.

---

## 2026-12-04 — [REAL RESULT] Step 9 with 3 seeds for every arm: `full`'s gain at matched share of alarming videos holds, but it is a gain in warnings under ~5 s

Same Colab session as the Step 10 entry above. Step 9 sweep, all arms 3
seeds (`full` seed 0 original, seeds 1-2 retrained 2026-12-04). Threshold
set so 2/5/10/15/20% of the 300 test normal videos ever alarm (oracle).
n = 25 first onsets; "early" = alarm on at onset, raised 0-30 s before it.

| normal videos alarming | baseline early | ordinal_abs | full | distill |
|---|---|---|---|---|
| 2% | .267 ± .019 | .333 ± .068 | .307 ± .050 | .347 ± .050 |
| 5% | .267 ± .019 | .293 ± .105 | .347 ± .038 | .213 ± .050 |
| 10% | .267 ± .019 | .187 ± .019 | .373 ± .019 | .147 ± .019 |
| 15% | .267 ± .019 | .187 ± .019 | .400 ± .000 | .187 ± .038 |
| 20% | .280 ± .000 | .200 ± .000 | .387 ± .019 | .200 ± .033 |

Premature: full 0.05-0.16, baseline 0.08-0.12, ordinal_abs 0.09-0.43,
distill 0.09-0.39.

full - baseline (95% bootstrap over onsets, seeds averaged): +0.040
[-0.080, +0.147] at 2%, +0.080 [-0.053, +0.213] at 5%, +0.107 [-0.000,
+0.227] at 10%, +0.133 [+0.013, +0.267] at 15%, +0.107 [-0.027, +0.253]
at 20%. distill - baseline: -0.120 [-0.227, -0.040] at 10%; ordinal_abs
all intervals include 0.

**What this licenses.**
- With 3 seeds, the 2026-11-30 single-seed picture holds: `full` catches
  ~1-3 more onsets of 25 inside the 0-30 s window than the baseline, with
  few premature alarms. Interval excludes 0 at one level (15%) and touches
  it at 10%; with 5 non-independent looks this stays weak evidence.
  So the retrained seeds did not remove the gain.
- **Reconciling with Step 10 (inference from the two tables, not measured
  directly):** at comparable false-alarm levels (2 /h ~ up to 10% of
  videos here; 300 videos, 14.5 h), `full` is ahead in Step 9 "early"
  (lead > 0) but at or behind the baseline in Step 10 "warned >= 5 s".
  Counting any lead including premature, the two are close in both
  (Step 9 at 10%: early+premature 0.45 vs 0.39; Step 10 at 2/h, >= 0 s:
  0.41 vs 0.37). So `full`'s extra warnings are most likely under ~5 s
  before the annotated onset: it fires slightly sooner around the onset
  (fewer "late"), it does not warn further ahead. Not yet confirmed per
  onset; a lead-time histogram per arm would confirm it.
- For the live-camera goal (security needs tens of seconds), a < 5 s gain
  is not useful warning, and it is within the range where annotation
  timing (when annotators mark the start) matters.
- distill: worse than baseline at 10% (interval excludes 0); confirmed
  negative.

**Status:** real, 3 seeds per arm. `full` = small gain in very-short-range
warning, weak statistically; no gain at >= 5 s (Step 10).

---

## 2026-12-06 — [REAL RESULT] HIVAU-70k gives event times for all 384 XD-Violence TRAIN riot clips: ~4.5x more onsets with long calm lead-in (dataset facts, no model)

Source: `pipixin321/HolmesVAU` (Holmes-VAU, CVPR 2025; MIT licence; commit
fdef61e, 2025-03-25), file `HIVAU-70k/raw_annotations/xd_database_train.json`
and `xd_database_test.json`. Event start/end in seconds per video. Official
test annotations compared from `Roc-Ng/XD-Violence/images/annotations.txt`
(the dataset website's own repo; the website itself is blocked from the
Claude session). Exported: `results/hivau70k_xd_riot_train_onsets.csv`
(384 rows: id, labels, duration, first onset, all events).

**Coverage.** All 384 train clips with a B4 label have events (374
riot-only, 10 riot + another class). Clip duration median 128 s.

**Riot onsets with calm footage before them (first event):**

| calm before riot | train (HIVAU) | test (official) | together |
|---|---|---|---|
| > 5 s | 114 | 25 | 139 |
| > 10 s | 71 | 16 | 87 |
| > 20 s | 45 | 11 | 56 |
| > 30 s | 30 | 8 | 38 |
| > 60 s | 14 | 2 | 16 |

29 of the 30 train onsets with >= 30 s calm are YouTube clips.

**Agreement with the official labels (test split only).** HIVAU's test
events are identical to the official annotations for all 99 riot-only test
clips (onset difference 0.0 s in every clip, frame-mask IoU >= 0.99). So
HIVAU **copied** the official test labels. This does NOT validate its train
labels, which HIVAU made itself ("manual video segmentation" per the
README).

**The train labels differ in style.** Median 3 events per riot clip (test:
mostly 1-2); between consecutive events the median gap is 1.5 s and 48% of
gaps are <= 0.1 s, i.e. one riot is cut into back-to-back segments. Only the
first onset matters for lead time, and it is plausible, but unverified.

**What this licenses.**
- Onsets for training clips now exist: 4-7x more onsets with >= 10-60 s
  calm than the test set alone. That makes a held-out tuning/dev set
  possible (no more tuning on the 25 test onsets) and supervision for
  longer horizons possible.
- 30-60 s results remain thin even pooled (38 / 16 onsets).
- Before use: spot-check a sample of train onsets by eye, and use grouped
  cross-validation by source video (models in the CSV were trained on
  these clips, so evaluating lead time on them in-sample is biased).

**Status:** not superseded. Train-label accuracy unverified.

---

## 2026-12-08 — [MECHANICS CHECK] `escalation_hivau_cv.ipynb` (HIVAU onsets, grouped 3-fold CV, onset-supervised arms) runs on synthetic clips

Not a research result. New notebook built from `escalation_stage_model.ipynb`
(model/loss code copied unchanged) plus: HIVAU-70k train onsets (events
merged across gaps <= 2 s), 3 folds over the official train split grouped
by source video, arms `baseline` / `full` (as before) and `baseline_sup` /
`full_sup` (told per window "riot now / riot within `sup_horizon_s`"),
lead-time evaluation on held-out folds (pooled) and on the official test.

Local CPU, synthetic clips in the real schema with HIVAU-style split events.
- Labels: back-to-back HIVAU events merge into one interval; "pre" windows
  sit exactly in the H s before onset (checked on a clip).
- First synthetic set (weak riot signal) was too hard: normal-video alarm
  p99 0.95-1.0 vs mean riot 0.61, so every arm was ~0 at any fixed false
  alarm rate. Harness problem, not a code problem.
- Strong synthetic set (planted 15 s ramp, sup_horizon_s = 15, 15 epochs):
  at 2 false alarms/h on held-out folds, `baseline` (video labels only)
  warns >= 5 s on 0%, `baseline_sup` 19%, `full` 64%, `full_sup` 63%;
  >= 20 s: ~0% for all (beyond the planted ramp, as it should be). Build-up
  AUROC 0.77-0.90. Resume, per-run saving, bootstrap and plots work.
- Which arm wins on synthetic data means nothing for real data.

**Status:** mechanics only. Real run pending (Colab GPU).

---

## 2026-12-10 — [REAL RESULT] HIVAU onsets + grouped 3-fold CV: onset labels raise long-range warning a lot, but the best arm gets there mostly by recognising riot footage from the start

`notebooks/escalation_hivau_cv.ipynb`, Colab GPU, 4 arms x 3 folds (folds by
source video over the official train split; HIVAU train onsets, events
merged across gaps <= 2 s; `sup_horizon_s` = 30). DEV = held-out folds
pooled, each onset scored once by the fold model that never saw it (n = 114
onsets with >= 5 s calm; 72 / 45 / 30 / 14 with >= 10 / 20 / 30 / 60 s).
TEST = official test, 3 fold models, mean ± std. Thresholds set on the
evaluated normals (dev: that fold's held-out train normals; test: test
normals) for 1 / 2 / 5 alarm episodes per hour: oracle, equal for all arms.
The HIVAU match line and fold counts were not pasted back.

DEV, 2 false alarms / hour, share of onsets warned at least L s ahead:

| arm | >=0s | >=5s | >=10s | >=20s | >=30s | >=60s | >=40% calm | on from start |
|---|---|---|---|---|---|---|---|---|
| baseline | .44 | .26 | .24 | .16 | .13 | .07 | .30 | .21 |
| full | .45 | .26 | .25 | .16 | .13 | .07 | .30 | .20 |
| baseline_sup | .68 | .54 | .57 | .53 | .43 | .36 | .67 | .62 |
| full_sup | .39 | .25 | .36 | .31 | .23 | .21 | .27 | .04 |

TEST, 2 false alarms / hour (actual 1.93):

| arm | >=5s (25) | >=10s (16) | >=20s (11) | >=30s (8) | >=40% calm | on from start |
|---|---|---|---|---|---|---|
| baseline | .13 ± .02 | .15 ± .03 | .06 ± .04 | 0 | .13 | .08 |
| full | .24 ± .03 | .29 ± .06 | .09 ± .00 | 0 | .20 | .09 |
| baseline_sup | .39 ± .05 | .42 ± .08 | .24 ± .04 | .21 ± .06 | .53 | .47 |
| full_sup | .11 ± .07 | .06 ± .09 | .03 ± .04 | 0 | .09 | .00 |

(1 and 5 FA/h keep the same ordering; full_sup on test is ~0 at 1 FA/h and
.32 >= 5 s at 5 FA/h.)

Paired bootstrap, DEV, 2 FA/h (95%): baseline_sup - baseline +0.27 to
+0.38 at every L (all exclude 0); full_sup - baseline_sup -0.20 to -0.28
(all exclude 0); full_sup - full +0.11 [+0.01, +0.22] at >= 10 s and +0.16
[+0.02, +0.29] at >= 20 s, includes 0 at 5 and 30 s; full - baseline ~0.

Build-up test (same video, last 10 s vs calm > 20 s before; dev 30 onsets):
baseline 0.59 (mean rise -0.003), full 0.56, baseline_sup 0.61 (16 of 30
rising, **mean rise -0.051**), full_sup **0.63, 21 of 30 rising, mean rise
+0.124** (highest). Test (8 onsets): 0.56-0.70, no clear order.

**What this licenses.**
- **Onset labels help a lot in raw numbers.** The plain model told when
  riots start (`baseline_sup`) warns >= 30 s ahead on 43% of 30 held-out
  onsets and >= 60 s on 36% of 14 at 2 false alarms/h, against 13% / 7%
  without the labels; on the official test 21% >= 30 s (8 onsets).
  Hith's ">= 40% of the calm period" target: 67% dev, 53% test.
- **But mostly by recognising the footage, not seeing a build-up.**
  `baseline_sup`'s alarm is on from the first window for 62% of dev onsets
  (47% test), and inside the same video its score does NOT rise before the
  riot (mean rise slightly negative). With a 30 s horizon, being on from the
  start is the trained target for onsets with < 30 s calm, so "on from
  start" overstates the shortcut for those; but for onsets with >= 60 s calm
  it warned >= 60 s ahead on 5 of 14, twice its training horizon. Whether
  that is generic protest-crowd footage recognition or real unrest before
  HIVAU's onset mark cannot be told without looking at the clips.
- **False-alarm rates are measured on XD-Violence normal videos (about half
  movies, few crowds).** A crowd recogniser would likely alarm far more on a
  peaceful concert or march; that rate is unmeasured (no peaceful-crowd data).
- **`full_sup` behaves most like a build-up detector** (rarely on from
  start; most clips rising before onset, largest rise) and beats `full` at
  10-20 s on dev, but it warns much less than `baseline_sup` at matched
  false alarms and is weak and unstable on the official test. Our
  escalation design does not win on warning numbers.
- `full` vs `baseline` without onset labels: no difference (consistent with
  2026-12-04).
- Caveats: one CV run (each dev onset scored by one model); HIVAU train
  onsets unverified; oracle thresholds; `sup_horizon_s` = 30 only, not tuned.

**Status:** real. Next: look at the long-calm clips (frames + alarm traces)
to see what `baseline_sup` alarms on early; get a peaceful-crowd set for
false alarms.

*Status update 2026-12-15:* the pooled build-up AUROCs above are not
evidence of build-up (a score frozen after 5 s gets 0.67 on test); read
clips rising / mean rise instead. See the 2026-12-15 workstream 1 entry.
The within-video AUROC (Step 5b) also does not support "`full_sup` reads
the build-up": 0.56 dev, 0.45 test.

---

## 2026-12-15 — [MECHANICS CHECK] scene-only reference, "score must rise" arms and fused arms run in `escalation_hivau_cv.ipynb` (synthetic)

Not a research result. Added A2 `scene_only` (logistic regression on the
first 5 s, frozen), B4 `baseline_rank` / `full_rank` (within-video rise
hinge on top of the `_sup` losses) and B5 `fused_sup` / `fused_rank`
(sqrt of scene x build-up alarm, post hoc). On the strong synthetic set:
resume skipped the 12 existing runs and trained only the 6 `_rank` runs;
the rank loss trains (0.25 -> 0.03-0.05); scene-only and fused predictions
are written and scored by the same Step 5 report and bootstrap.
`scene_only` is ~0 on synthetic data, as it should be: the synthetic clips
carry no footage-type cue. Numbers otherwise meaningless.

**Status:** mechanics only. Real run pending (only the 6 `_rank` runs train).

---

## 2026-12-15 — [REAL RESULT] Workstream 1 (A2 / B4 / B5): a frozen 5-second "what kind of footage is this" classifier out-warns every trained arm; "score must rise" and scene x build-up fusion add nothing

`notebooks/escalation_hivau_cv.ipynb`, Colab GPU, same folds / thresholds /
scoring as 2026-12-10 (the 12 earlier runs reused; 6 `_rank` runs new).
`scene_only` = logistic regression on the mean features of each video's
first 5 s, trained on the other folds, score frozen after 5 s (no
within-video change possible). `fused_*` = sqrt(`baseline_sup` alarm x
`full_sup` / `full_rank` alarm), post hoc. Thresholds: oracle, 1 / 2 / 5
alarm *episodes* per hour on the evaluated normals.

DEV pooled, 2 false-alarm episodes / hour, share of onsets warned >= L s:

| arm | >=5s (114) | >=10s (72) | >=20s (45) | >=30s (30) | >=60s (14) | on from start |
|---|---|---|---|---|---|---|
| scene_only | 0.65 | 0.72 | 0.71 | 0.67 | 0.64 | 0.76 |
| baseline_sup | 0.54 | 0.57 | 0.53 | 0.43 | 0.36 | 0.62 |
| fused_sup | 0.50 | 0.53 | 0.53 | 0.43 | 0.43 | 0.57 |
| fused_rank | 0.51 | 0.51 | 0.49 | 0.37 | 0.36 | 0.55 |
| baseline_rank | 0.42 | 0.47 | 0.47 | 0.40 | 0.36 | 0.33 |
| full_rank | 0.26 | 0.32 | 0.29 | 0.23 | 0.21 | 0.17 |
| full_sup | 0.25 | 0.36 | 0.31 | 0.23 | 0.21 | 0.04 |

TEST (25 onsets, 3 fold models), 2 FA/h, >= 5 s: scene_only 0.52 ± 0.00,
baseline_sup 0.39 ± 0.05, baseline_rank 0.39 ± 0.08, fused_sup 0.36 ± 0.03,
fused_rank 0.35 ± 0.04, full_rank 0.19 ± 0.05, full_sup 0.11 ± 0.07.

Paired bootstrap, DEV, 2 FA/h (95% interval):
- `baseline_sup` − `scene_only`: −0.11 [−0.18, −0.04] (>=5 s), −0.15 (>=10),
  −0.18 (>=20), −0.23 [−0.40, −0.10] (>=30). All exclude 0.
- `full_rank` − `full_sup`: +0.01 / −0.04 / −0.02 / 0.00; all include 0.
- `baseline_rank` − `baseline_sup`: −0.11 [−0.18, −0.04] (>=5), −0.10 (>=10,
  excludes 0); −0.07 and −0.03 at >=20 / >=30 (include 0).
- `fused_sup` − `baseline_sup`: −0.035 [−0.070, −0.009] (>=5); 0.00 at >=20
  and >=30. `fused_rank` − `baseline_sup`: all include 0, all <= 0.

Build-up (onsets with >= 30 s calm; dev n = 30, test n = 8): clips rising /
mean rise, dev: full_sup 21 / +0.124, baseline_rank 19 / +0.000, full_rank
18 / +0.048, baseline_sup 16 / −0.051, fused_sup 16 / +0.007, scene_only
16 / −0.001.

What this shows (and does not):
1. **A2:** at matched false-alarm *episodes*, a classifier that only looks
   at the first 5 s and never changes its mind warns earlier than every
   trained arm, and the gap to `baseline_sup` excludes 0 at every lead. So
   the long-lead numbers of `baseline_sup` (and of the fused arms) can be
   fully explained by footage-type recognition; none of them can be
   credited to seeing a build-up. **Caveat, found while reading this
   result:** the false-alarm metric counts episodes, and a score that is on
   for a whole calm video counts as one false alarm however long the video
   is. That favours constant scores like `scene_only`. Step 5b (added the
   same day, below) re-matches thresholds by share of calm time in alarm;
   until it is run, the size of `scene_only`'s lead is not a fair verdict.
2. **B4:** "score must rise" gives `full` nothing detectable (all intervals
   include 0). On `baseline_sup` it halves "on from start" (0.62 -> 0.33)
   and costs short-lead warnings (−0.11 at >=5 s, excludes 0) while >=20 /
   >=30 s are not detectably different; its clips-rising count goes up
   (16 -> 19 of 30) but its mean rise is 0.000. Observation only: it moves
   the plain model away from scene recognition somewhat, without showing a
   clear build-up.
3. **B5:** fusion behaves like `baseline_sup` (same long-lead shares, on
   from start 0.57, no mean rise). The scene part dominates; the build-up
   part adds no detectable warning. Not a gain.
4. **The pooled build-up AUROC is confounded:** `scene_only`, which cannot
   change inside a video after 5 s, scores pooled AUROC 0.671 ± 0.003 on
   test (0.536 dev). Pooling windows across videos lets between-video
   differences leak in. So the pooled AUROCs reported in Step 10
   (2026-12-04, 0.65–0.70) and 2026-12-10 are not evidence of build-up for
   any arm. Clips rising / mean rise (within video) remain valid; Step 5b
   adds a within-video AUROC.

Limits: oracle thresholds; normals are mostly films with few crowds, so
"false alarm" here says little about a real concert; HIVAU train onsets
unverified; 30 dev onsets with >= 30 s calm; `scene_only` is one simple
reference (logistic regression, 5 s), not the strongest possible.

**Status:** real for the episode-matched numbers. Fairness of the
`scene_only` comparison pending Step 5b.

*Status update 2026-12-15:* Step 5b run: scored by calm time, the trained
arms tie `scene_only` at 5–10 s and trail it at 30 s. See the Step 5b entry.

---

## 2026-12-15 — [MECHANICS CHECK] Step 5b (calm-time-matched thresholds, within-video build-up AUROC) runs on synthetic clips

Not a research result. Added Step 5b to `escalation_hivau_cv.ipynb` (eval
only, no training): (1) share of calm-video time in alarm, share of calm
videos alarming at all and for over half their length, at the Step 5
episode-matched thresholds; (2) lead tables and DEV paired bootstrap with
thresholds matched by share of calm time in alarm (5%, 10%); (3) build-up
AUROC computed per video then averaged. On the strong synthetic set: time
matching hits its target (test actual 0.049 / 0.100); `scene_only`'s
within-video AUROC is 0.496 / 0.498, as a no-change score should be (not
exactly 0.5 because it varies during the first 5 s). Numbers otherwise
meaningless.

**Status:** mechanics only. Real run pending.

---

## 2026-12-15 — [REAL RESULT] Step 5b: scored fairly, the trained models tie the 5-second footage recogniser at short leads but trail it at 30 s, and no model shows a reliable within-video rise before the riot

Same predictions as the workstream 1 entry; eval only (Step 5b of
`escalation_hivau_cv.ipynb`).

**(1) The episode count flattered `scene_only`.** At the 2 FA/h thresholds,
`scene_only` had its alarm on for 8.5% of calm-video time on dev (4.4%
test); the trained arms 0.3–0.8% (0.2–1.0% test), i.e. roughly 10x less.
At 5 FA/h: 27.6% vs 0.4–2.3%. `scene_only` keeps whole calm videos flagged
(7% of dev calm videos over half their length at 2 FA/h vs <= 1%).

**(2) Matched by share of calm time in alarm (5%), DEV pooled:**

| arm | >=5s (114) | >=10s (72) | >=20s (45) | >=30s (30) | >=60s (14) | on from start |
|---|---|---|---|---|---|---|
| scene_only | 0.63 | 0.72 | 0.71 | 0.67 | 0.64 | 0.77 |
| baseline_sup | 0.68 | 0.72 | 0.62 | 0.50 | 0.43 | 0.82 |
| fused_sup | 0.68 | 0.74 | 0.67 | 0.57 | 0.43 | 0.78 |
| baseline_rank | 0.65 | 0.68 | 0.60 | 0.53 | 0.57 | 0.79 |
| full_sup | 0.58 | 0.62 | 0.67 | 0.50 | 0.43 | 0.61 |
| full_rank | 0.58 | 0.58 | 0.56 | 0.40 | 0.36 | 0.64 |
| baseline | 0.53 | 0.44 | 0.38 | 0.27 | 0.29 | 0.47 |
| full | 0.38 | 0.36 | 0.29 | 0.20 | 0.07 | 0.35 |

Paired bootstrap (DEV, 5% calm time): `baseline_sup` − `scene_only` +0.05
[−0.02, +0.12] (>=5 s), 0.00 (>=10), −0.09 [−0.20, 0.00] (>=20), −0.17
[−0.30, −0.03] (>=30, excludes 0). `full_sup` − `baseline_sup` −0.11
[−0.18, −0.03] (>=5), then not detectable (>=10/20/30). `fused_sup` −
`baseline_sup` +0.04 [0.00, +0.11] (>=20), +0.07 [0.00, +0.17] (>=30):
lower bound at 0, not a detectable gain. `full_rank` − `full_sup` <= 0
throughout (−0.11 [−0.20, −0.02] at >=20). `baseline_sup` − `baseline`
+0.16 to +0.28, all exclude 0. TEST (25 onsets) shows the same ordering at
>=5 s (scene_only 0.52, baseline_sup 0.56, fused_sup 0.55, full_sup 0.44).

**(3) Within-video build-up AUROC (per video, averaged; constant = 0.5),
alarm score:** dev / test: scene_only 0.49 / 0.47, baseline 0.48 / 0.52,
full 0.43 / 0.57, baseline_sup 0.48 / 0.51, full_sup 0.56 / 0.45,
baseline_rank 0.56 / 0.63 ± 0.08, full_rank 0.56 / 0.43, fused_sup
0.52 / 0.48, fused_rank 0.51 / 0.48. `esc` score: full 0.51, full_sup
0.45, full_rank 0.48 (dev). n = 30 dev, 8 test videos.

What this shows:
1. Part of `scene_only`'s lead in the workstream 1 entry was the episode
   metric: it stays on far longer. Scored by calm time, the trained arms tie
   it at 5–10 s; it is still ahead at 30 s (excludes 0 for `baseline_sup`).
2. At these fair thresholds every strong arm is "on from the start" on
   61–82% of onsets. So whichever way we score, the long warnings are
   mostly footage recognition. Neither scoring is the full picture: at 5%
   calm time the trained arms may fire many short alarms (episodes per hour
   at this setting were not printed).
3. **No arm shows a reliable within-video rise before the riot.** Values
   sit around 0.43–0.63, and no arm is above 0.5 clearly on both dev and
   test except possibly `baseline_rank` (0.56 / 0.63 ± 0.08 on 8 test
   videos: weak, not established). This weakens the earlier reading that
   `full_sup` "reads the build-up": its 21 / 30 rising videos and +0.124
   mean rise (2026-12-10) come with a within-video AUROC of 0.56 dev and
   0.45 test.
4. B4 and B5: still no detectable gain.

Limits: oracle thresholds; normals mostly films; 30 dev / 8 test videos for
the build-up test; HIVAU train onsets unverified; one run of fold models
(3 folds, not 3 seeds per fold).

**Status:** real. Conclusion for now: with these video features on
XD-Violence we can show riot-footage recognition, not prediction of a
coming riot. Next: features carrying new information (audio C7, crowd
motion C8) and peaceful-crowd footage for false alarms.

---

## 2026-12-16 — [MECHANICS CHECK] C8 crowd-movement features (`crowd_motion_extraction.ipynb`) and motion arms in `escalation_hivau_cv.ipynb` run on synthetic data

Not a research result.

**Extraction** (new notebook, CPU only, resumable, parallel per clip): for each
existing 2 s video window (same start/end frames), ~5 frame pairs / s, 0.1 s
apart, grey at 320 px width; dense optical flow (OpenCV Farneback); camera
pan/zoom/rotation removed by a RANSAC similarity fit; pairs across editing
cuts skipped (histogram or 32x18 layout correlation < 0.5). 12 numbers per
window: camera speed / zoom; residual speed (mean, p90, its std, max p90);
moving share; direction coherence; direction entropy; radial (away from /
towards the moving area's centre); swirl; spatial unevenness. Cut counts are
saved but not given to the models (footage-type cue).

Synthetic dot-crowd videos (generated, mp4): still segment ~0 movement;
one-way walk coherence ~0.7 vs swirl ~0.13; swirl 0.05 vs 0.002 for a walk;
scatter radial +0.07 to +0.12 vs ~0 while walking; a camera pan shows as
camera speed (0.08) and drops to ~0.006 after it stops; the cut is detected.
Two design changes forced by the checks: (1) OpenCV DIS flow smeared moving
dots onto the still background (background error 0.5–1.7 px vs 0.14–0.33 px
for Farneback), so Farneback is used; (2) pixel-level divergence / curl
cancel on individual moving objects, replaced by radial / swirl about the
moving area's centre. Known limit: a dense crowd filling the frame and moving
one way is indistinguishable from a camera pan (shows up as camera speed).
Cost estimate from local timing (not measured on Colab): ~11 CPU-core-hours.

**CV notebook:** arms `motion_sup`, `motion_rank` (plain network on movement
only, HIVAU labels; + "score must rise"), `vidmo_sup` (video + movement);
`motion_scene_only` (first-5-s reference on movement); `fused_motion`
(sqrt(baseline_sup x motion_sup)). Movement inputs log-scaled, gaps
forward-filled, standardised per fold on that fold's training clips. On the
strong synthetic set with a planted pre-onset movement ramp and no clip-level
offset: the 18 existing runs are reused, only the 9 motion runs train;
motion arms find the ramp (within-video AUROC 0.999); `motion_scene_only`
stays at chance (0.494–0.500). Numbers otherwise meaningless.

**Status:** mechanics only. Real runs pending: extraction, then CV.

---

## 2026-12-16 — [REAL RESULT] C8 movement features extracted for all 1385 clips; riot clips move more, and so do their cameras (descriptive, no model)

`crowd_motion_extraction.ipynb` on Colab (High-RAM, 8 cores). All clips with
video window features done: riot 384 train / 101 test, normal 600 train /
300 test; 272,004 windows; windows without a usable frame pair 0.01–0.07%.

Median over clips of each clip's mean (normal vs riot): camera speed 0.031 vs
0.071 (2.3x); residual speed 0.045 vs 0.079; p90 speed 0.119 vs 0.195;
moving share 0.34 vs 0.50; coherence 0.50 vs 0.45; direction entropy 0.67 vs
0.73; swirl 0.016 vs 0.023; spatial unevenness 0.81 vs 0.73; radial ~0 both.

What this shows: riot clips have more, faster, less orderly movement, **and
much more camera movement**. Whole-clip averages mix three things: footage
type (shaky handheld YouTube vs steady film camera), riot vs calm footage,
and any pre-riot change. They are not evidence of early warning. The camera
speed gap in particular is a likely footage-type cue, which
`motion_scene_only` is there to measure.

**Status:** real, descriptive only. Next: motion arms in `escalation_hivau_cv.ipynb`.

---

## 2026-12-16 — [REAL RESULT] C8 first run: movement alone cannot raise usable alarms, but it is the first input whose score rises inside the video before the riot on both held-out and test riots

`escalation_hivau_cv.ipynb`, same folds / thresholds / scoring as before; new
arms `motion_sup`, `motion_rank` (plain network on the 12 movement features),
`vidmo_sup` (video + movement), post hoc `motion_scene_only` (first 5 s of
movement, frozen) and `fused_motion` (sqrt(baseline_sup x motion_sup)).

**Warning share (DEV, 114 / 72 / 45 / 30 onsets at >= 5 / 10 / 20 / 30 s):**
- At 2 false-alarm episodes / hour: `motion_sup` 0.00 at every lead,
  `motion_rank` 0.00, `motion_scene_only` 0.07–0.11. TEST: 0.00.
- At 5% of calm time in alarm: `motion_sup` 0.07 / 0.07 / 0.04 / 0.03 vs
  `motion_scene_only` 0.07 / 0.10 / 0.11 / 0.10 (difference 0.00 [−0.06,
  +0.06] at >= 5 s) vs `baseline_sup` 0.68 / 0.72 / 0.62 / 0.50 (−0.61
  [−0.70, −0.53]). TEST >= 5 s: 0.00 vs 0.56.
- `vidmo_sup` ≈ `baseline_sup` (all intervals at 5% calm time include 0;
  episode-matched −0.12 [−0.20, −0.05] at >= 5 s). `fused_motion` ≈
  `baseline_sup` (−0.04 to 0.00).
- `motion_scene_only` is weak (0.07 at 2 FA/h vs 0.65 for the video
  `scene_only`): movement over the first 5 s says little about which kind of
  footage it is, despite riot clips' cameras moving ~2x more on average.

**Within-video build-up AUROC (Step 5b, alarm score; dev 30 videos, test 8,
test = mean ± std over 3 fold models):**

| arm | dev | test | dev rising / mean rise | test mean rise | on from start (dev, 5% time) |
|---|---|---|---|---|---|
| motion_sup | **0.698** | **0.625 ± 0.021** | 21 / 30, +0.170 | +0.134 | 0.00 |
| motion_rank | 0.679 | 0.623 ± 0.047 | 20 / 30, +0.178 | +0.116 | 0.00 |
| baseline_rank | 0.559 | 0.633 ± 0.083 | 19 / 30, +0.000 | +0.042 | 0.79 |
| fused_motion | 0.619 | 0.511 ± 0.038 | 17 / 30, +0.052 | +0.027 | 0.76 |
| vidmo_sup | 0.588 | 0.499 ± 0.060 | 18 / 30, +0.065 | −0.038 | 0.80 |
| motion_scene_only | 0.487 | 0.542 ± 0.016 | — | — | 0.09 |
| baseline_sup | 0.483 | 0.511 ± 0.058 | 16 / 30, −0.051 | −0.055 | 0.82 |
| full_sup | 0.556 | 0.450 ± 0.098 | 21 / 30, +0.124 | +0.019 | 0.61 |

What this shows:
1. **As an alarm, movement alone fails**: it warns no more than its own
   first-5-s reference and far less than the video models. Its score rises
   within a video, but its level does not separate riot videos from calm
   ones (a busy calm street can move more than a protest before a riot).
2. **As a build-up signal, movement is the first input that holds up on both
   splits**: `motion_sup` / `motion_rank` are above 0.5 on dev (0.70 / 0.68)
   and test (0.63 / 0.62, small spread across fold models), never "on from
   the start", with a positive mean rise on both. The test riots use the
   official XD onsets, so this part does not depend on HIVAU's labels.
3. Mixing movement into the video model (`vidmo_sup`) or fusing it
   (`fused_motion`) loses the rise: the video part dominates.

Not shown, and could explain the rise: (a) the person filming starting to
move or run (camera features are inputs); (b) onset labels a little late, so
the "last 10 s" already holds riot movement; (c) only 30 + 8 videos; one
model per fold (3 fold models, not 3 seeds per fold). Step 5c (per-feature
rise) and `motionnocam_sup` were added to check (a).

**Status:** real; tagged as a first positive signal for build-up, not an
early-warning result. Next: Step 5c + `motionfull_sup` / `motionnocam_sup`.

*Status update 2026-12-17:* without camera features the rise does not hold
on test (0.50); see the 2026-12-17 entry. Not shown to be crowd movement.

---

## 2026-12-16 — [MECHANICS CHECK] C8 follow-up: `motionfull_sup`, `motionnocam_sup`, Step 5c per-feature rise (synthetic)

Not a research result. `motionfull_sup` = our escalation network (ordinal
stages + comparison with the video's own past) on movement only, HIVAU
labels; `motionnocam_sup` = plain network on movement without `cam_speed` /
`cam_zoom`; Step 5c = within-video AUROC of each raw movement feature on dev
(HIVAU onsets) and test (official onsets). On the synthetic set: only the 6
new runs train; Step 5c recovers exactly the planted features (speed, p90,
radial, swirl up to 0.79–0.999; coherence down to 0.02; unplanted ~0.5).

**Status:** mechanics only. Real run pending.

---

## 2026-12-17 — [REAL RESULT] C8 follow-up: the movement model's pre-riot rise leans on camera motion; without the camera features it does not hold on test

Same notebook and scoring; new `motionfull_sup` (escalation network on
movement), `motionnocam_sup` (movement minus `cam_speed` / `cam_zoom`), Step
5c (each raw movement feature's within-video AUROC; dev 30 videos with HIVAU
onsets, test 8 with official onsets).

**Within-video AUROC (alarm), dev / test:** `motion_sup` 0.698 / 0.625 ±
0.021 (previous entry); `motionnocam_sup` 0.586 / 0.496 ± 0.052;
`motionfull_sup` 0.593 / 0.443 ± 0.022 (esc score 0.508 dev).
**Warnings:** both new arms ~0 at 1–2 FA/h; at 5% calm time `motionnocam_sup`
− `motion_sup` −0.04 [−0.09, −0.01] at >= 5 s; `motionfull_sup` −
`motion_sup` 0.00 [−0.04, +0.04].

**Step 5c, single features, dev / test (dev videos rising):** camera speed
0.605 / 0.648 (19/30) — the most consistent riser; moving share 0.625 /
0.629 (21/30); p90 speed 0.565 / 0.638; mean speed 0.574 / 0.621; direction
entropy 0.587 / 0.601; speed variability 0.592 / 0.599; burst speed 0.583 /
0.625; camera zoom 0.554 / 0.615; radial 0.497 / 0.559; swirl 0.573 / 0.486;
coherence 0.517 / 0.405; spatial unevenness 0.486 / 0.355.

What this shows:
1. The rise in `motion_sup` depends substantially on the camera features:
   remove them and it drops to 0.59 dev and 0.50 test (no rise).
2. Individually, several crowd measures (moving share, speeds, direction
   spread) rise mildly on both splits (0.57–0.64), about as much as camera
   speed. But in handheld footage these are not clean of the camera: a
   walking or running camera operator leaves parallax and blur that the
   pan/zoom fit does not remove. On XD-Violence (mostly handheld, edited
   YouTube footage) we cannot separate "the crowd starts moving" from "the
   person filming starts moving".
3. Our escalation design on movement (`motionfull_sup`) adds nothing.
4. Practical consequence: a fixed surveillance camera has no operator
   motion, so the clearest pre-riot movement signal found here would most
   likely not be available on CCTV. Whether crowd movement itself rises
   before riots needs fixed-camera footage with onset times.

Limits: 30 + 8 videos; one model per fold; HIVAU train onsets unverified
(test uses official onsets); single-feature AUROCs not corrected for 12
comparisons.

**Status:** real. Downgrades the previous entry's "first positive signal":
the rise is not shown to be crowd movement.

---

## Known open issue carried across entries (not yet resolved)

**Fighting-prompt calibration bias**, first observed 2026-09-11, confirmed
in two independent real-data runs (RLVS-only and Capitol+RLVS). The
`fighting` prompt set in `src/config.py` scores systematically higher in
raw CLIP cosine similarity than other classes regardless of actual clip
content. Root cause not yet diagnosed (candidates: prompt phrasing/
specificity, known CLIP class-prior imbalance). No fix has been attempted
or verified yet — do not report a fix here until one has actually been run.
