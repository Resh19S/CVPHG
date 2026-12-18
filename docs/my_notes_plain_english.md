# My Notes — Plain English

*A running translation of `findings.md` for talking out loud in a meeting.
No jargon, no hedge-words that would trip someone up. Update this every
time `findings.md` gets a new entry.*

---

## Where things stand (as of 2026-09-12)

We're testing whether an off-the-shelf AI model (CLIP) can recognize a riot
or protest turning violent, just by describing what a riot looks like in
plain sentences — no training involved, we're not teaching it anything, just
asking it "does this look more like a riot, a normal scene, or a fight?"
and seeing what it picks.

### Test 1 — "does the code even work?" (not a real result)

First we ran it on fake, computer-drawn test clips (colored dots moving
around) just to make sure the whole pipeline — read video, ask the model,
score the answer — runs without crashing. It got about 1 in 3 right, but
that number means nothing, because the clips aren't real footage of
anything. This was purely a plumbing check.

### Test 2 — real fight videos standing in for riots (a stand-in, not the real test)

We didn't have real riot footage yet, so we borrowed a public dataset of
real street-fight videos and used the "fight" clips as a rough stand-in for
"riot," and calm street-scene clips as the "normal" comparison. This got
almost nothing right (2%) — but not for the reason you'd think. Two things
went wrong:
1. A fistfight between two people isn't really the same thing as a crowd
   riot, so it's not surprising the model called them "fighting" instead of
   "riot" — that's actually a fair answer on the model's part, we just asked
   the wrong question.
2. More concerning: even the *calm, nothing-happening* clips got called
   "fighting" most of the time. That's a real problem with how we worded
   the "fighting" description we gave the model — it seems to just have a
   thumb on the scale for that one option no matter what's actually in the
   video. We haven't fixed this yet.

### Test 3 — real riot footage vs. real calm footage (our first real test)

We then got real footage of the January 6th Capitol riot and paired it with
real calm street-scene videos (from the same dataset as test 2). This time,
recognizing the actual riot footage as a riot worked well — it got about
9 out of 10 real riot clips right. That's the first genuinely encouraging
result: the model really can tell riot footage apart from other things when
we give it real riot footage.

But the same "fighting" bias from test 2 is still there — the model called
almost all the calm clips "fighting" instead of "normal," which is why the
overall score still looks low (about 1 in 3 overall) even though the riot
part is working well. So the honest summary is: **riot detection is working;
we have one specific, already-identified wording problem dragging the
overall number down, and we know exactly what to fix next.**

### Test 4 — same test, 5x more real riot clips (does it still hold up?)

Test 3 only used 30 real riot clips, which is a small sample — good enough
to be encouraging, not enough to be confident. So we reran the exact same
comparison with 150 real riot clips instead of 30 (same 50 calm clips as
before, unchanged). If test 3 had been a lucky small sample, this would
have shown it.

It didn't — the riot-recognition result held up, and if anything got
slightly better: it correctly recognized real riot footage as a riot about
93 times out of 100 essentially every time it was confident, and next to
never mistook riot footage for a calm scene. That's a meaningfully
stronger, more trustworthy result than test 3 alone, because it's no
longer just 30 clips. The "calls calm scenes 'fighting' too often" problem
is still there too, exactly as before — we changed nothing about it yet, so
that part not changing is expected, not new information.

**Bottom line to say out loud: riot recognition on real footage isn't just
working, it's holding up as we throw more real data at it. The remaining
known issue is entirely on the "calm scene" side, and we know what to fix.**

### Test 5 — a different, trainable approach: combine motion + visual signals

Everything above asked a pretrained model "does this look like a riot?"
with no training at all (zero-shot). We also started a second, separate
approach: actually train something, using richer features than just "does
this image look riot-like." For each clip we now compute: how much motion
is happening and in what direction (a classic computer-vision technique
called optical flow), how many people/vehicles a detector counts in the
frame, plus two general-purpose "understand the image/video" AI models'
own internal representations. All four of those get combined into one
big feature list per clip, and a small trainable classifier learns to tell
riot from normal from that.

First real run: 970 real XD-Violence clips (485 riot, 485 calm/normal —
both from the actual target dataset now, not a stand-in). Result: **92%
accuracy**, and — importantly — it's not lopsided: it's about equally good
at catching riots (90% of real riots caught) and equally good at not crying
wolf on calm footage (95% of calm clips correctly left alone). That's a
meaningfully different and stronger signal than the zero-shot number above.

**One honest caveat before getting excited:** we don't yet know *which*
ingredient is doing the work. It could be that the motion-tracking piece is
pulling real weight, or it could be that the two general AI models alone
would get basically the same 92% on their own and the motion/detection
pieces aren't adding anything. We have a cheap follow-up test queued
(re-run with pieces removed one at a time) to find out before claiming
"combining these signals is what makes this work."

### Test 6 — we answered Test 5's caveat, and it's a bit deflating

We re-ran everything on the full real dataset (485 riot clips + all 2346
real calm clips, not just a small matched sample) and, separately, tried
each ingredient alone to see which one actually deserves credit for the
good numbers.

**The honest answer: one ingredient (DINOv2, one of the two general "look
at this and understand it" AI models) is doing basically all the work.**
Meanwhile, the motion-tracking piece and the people/vehicle-counting
piece — alone or combined — barely did better than just guessing "calm"
every single time. That's not "a small contribution," that's
"contributing nothing" as currently built.

**Update, same day:** the first pass looked like DINOv2 alone (97.9%) was
even slightly *better* than all four combined (97.5%) — but we double
checked that before trusting it (re-ran it 6 different ways, since one
single comparison can just be lucky or unlucky), and that specific gap
didn't hold up. Re-checked properly, the two are basically tied (~97.2%
either way). So the accurate way to say this is: **DINOv2 is clearly
doing almost all the work, but adding the other three ingredients on top
doesn't measurably help *or* hurt** — not "worse," not "better," just
not making a real difference yet.

**What this means in plain terms:** the story isn't "combining four
signals makes this work." It's closer to "one strong ingredient does
almost everything, and we're carrying two extra ingredients that aren't
currently pulling their weight." That's a very normal, useful thing to
find out early — it means effort should go into either improving how the
motion/counting signals are represented, or being honest that the
simpler, cheaper single-ingredient version is what's actually working
right now.

One thing that did genuinely improve: with all that extra real calm
footage, the model got *better* at fairly telling calm from riot (95.2%
vs. 92.3% before), not just look better on paper from having way more
calm examples to trivially guess.

### Test 7 — tried a second strong AI model, and this time combining really did help

We added a second general-purpose "look and understand" AI model
(OpenCLIP, a different, bigger model than DINOv2) to see if it could
match or beat DINOv2 on its own — pure curiosity, not because anything
was wrong with DINOv2.

**It's about equally good on its own** (98.1% vs. DINOv2's 97.9% — too
close to call from one test alone). **But combining DINOv2 + the video
model + OpenCLIP together, and properly double-checking it across 6
different random splits, gave a real, repeatable improvement: 98.35%,
consistently about 1 percentage point better than DINOv2 alone, every
single time we tested it.**

This is the opposite lesson from Test 6. Last time, combining ingredients
didn't help because two of the four ingredients (motion-tracking,
people-counting) were contributing nothing — adding dead weight to a
strong ingredient doesn't help. This time, we swapped the dead weight
out for a second genuinely strong ingredient, and the combination
clearly beat any single ingredient alone. So the real lesson isn't
"combining never helps" — it's "combining only helps when every
ingredient you add is actually pulling its weight."

**Honest context-check on how good 98% actually is:** we looked up what
other researchers have published on this same dataset. Their best
published results are around 87%, which sounds like we're doing much
better — but we checked carefully and that's not a fair comparison. They're
solving a harder version of the problem: watching a long, unedited video
and figuring out *where* within it something bad happens, lumping all six
violence types together, using much weaker training labels. We're
classifying short clips that are already cut down to the event, just one
violence type (riot) against calm footage, with much stronger/clearer
training labels. So our 98% is a strong result on an easier, narrower
question — not proof we've beaten what's been published. Worth being
upfront about that distinction any time these numbers come up.

**What's not finished yet:** we also tried to fix the two underperforming
ingredients from Test 6 (see "Next things to actually do" below) but that
run got paused partway through (about 1 in 12 clips done) to prioritize
testing OpenCLIP first — so we still don't know if that fix actually
worked. That's the next thing to pick back up.

### Test 8 — finished the motion/counting fix, and ran a real "how do we compare" check

**First, closing the loop on the fix from Test 7:** we finished
re-running the motion-tracking and people-counting ingredients with the
bug fixes applied. Honest result: it barely moved the needle. Those two
ingredients still catch almost no riot clips (went from catching
literally zero to catching about 4 out of 97) — nowhere near the "get
them to 90%" goal. Worth saying plainly: combining them together
actually got *worse* at the real job (catching riots) even though the
overall accuracy number went up slightly, because the model became more
cautious about guessing "riot" at all. We're not going to keep
tweaking this specific approach — the next real fix would be a more
fundamentally different technique, not another small patch.

**Second, and bigger: we got a real "how do we compare to published
research" number, not just a guess.** We looked up what other researchers
have published on this exact dataset (85-87% using their metric), then
built an evaluation that uses the dataset's actual official test files
and computes that same metric ourselves. Result: **85.45%** — landing
right in the middle of what's been published elsewhere. That's a
genuinely comparable number now, on the metric and test files that
matter, though it's still a narrower slice of the full problem (we only
detect riots specifically; published work detects six different violence
types at once). Good, honest news: we can now say "this is in the same
range as published results" and mean it, with one sentence of context
attached every time.

### Where things changed direction (November 2026)

Geetanjali ma'am reviewed the work above and said two things: the design
is good but it isn't new (other groups have already published "combine
big pretrained AI models and classify"), and she wants a live
green / amber / red risk light while a video plays. Those are really one
request: stop giving one verdict per clip, start tracking how risk
*changes* through a video.

### Test 9 — the new design is built, checked on fake data, not yet run on real footage

**What it does, in one breath:** the video is looked at once per second.
At every second the system says green (normal), amber (building up) or
red (riot happening), using only what it has seen so far.

**The two parts that are ours, not borrowed:**

1. **A stage tracker with rules.** It keeps a running belief over the
   three stages and is built so it *cannot* jump from green straight to
   red — it has to pass through amber. And amber is given a precise job:
   "I expect red within the next 10 seconds." It learns that by itself,
   from videos that are only labelled "contains a riot" or "doesn't" —
   nobody marked the build-up moments.
2. **An amber light that ignores what the video looks like.** A known
   trap on this dataset: a system can look like it predicts riots early
   when it is really just recognising a news channel's logo or
   watermark. So the amber signal is only allowed to look at how the
   current second *differs from the earlier part of the same video*. A
   logo that is there the whole time cancels out. It can react to
   change, not to appearance.

The two big pretrained models (DINOv2, OpenCLIP) are still the "eyes".
That part is reused and is not what we are claiming is new.

**Two things we found out about the data while building it — both
matter for what we can claim:**

- **Most riot clips start mid-riot.** Of the 101 test riot clips that
  have frame-by-frame markings, 59 are a riot from the very first frame.
  Only 25 have more than five seconds of calm before it starts. So
  "how early do we warn?" can only be measured on those 25 clips. That
  is a small number — one clip moves the score by four points.
- **Riot clips are almost all YouTube; calm clips are half movies.** So
  "this looks like a film" is nearly a free hint that it isn't a riot.
  We now measure how much the system leans on that.

**What has actually been tested:** the code, on made-up clips where we
planted a build-up signal and a fake watermark ourselves. It did what it
should — raised amber before the planted riots, ignored the planted
watermark. **That only proves the code works. It says nothing yet about
real footage.**

**What we still do not know:** whether real riots in this dataset have
any visible build-up at all. If the footage before a riot is just a
studio presenter and then a hard cut to the street, no design can warn
early. The plain "no clever parts" version runs side by side in the same
test, so we will see directly whether each new part earns its place.

**How to say it out loud:** "The new architecture is built and its code
is verified. The real-data run is next. We have a fair test set up, and
we already know the early-warning part can only be judged on about 25
clips."

### Test 10 — the green/amber/red model on real footage (Nov 17 – Dec 3, 2026)

*(Details and exact numbers: `findings.md`, entries 2026-11-17 to
2026-11-30.)*

**What we ran:** four versions side by side, each trained three times
(three "seeds") so one lucky run can't fool us:
- **baseline** — plain version, no clever parts.
- **ordinal_abs** — adds the green → amber → red ordering.
- **full** — our design: the ordering, plus the amber signal only looks
  at how the video *changes* compared with its own earlier footage.
- **distill** — Hith's teacher–student idea: a "teacher" that is allowed
  to watch the whole video (past and future) trains a "student" that only
  sees the past, like a live system.

**What we found, in plain words:**
- All four spot riots very well once they are happening (about 96%
  frame-level score). That part was never in doubt.
- Early warning is the hard part. With only 25 riots that have calm
  footage before them, one riot = 4 percentage points.
- **The fair test:** we set every model so it raises the same number of
  false alarms on calm videos, then counted early warnings. At equal
  false alarms, **full** warned early on about 9–10 of 25 riots versus
  about 7 for the baseline, at every false-alarm level we tried, and it
  fired "way too early" less often than the baseline.
- **But** that comparison used only one of full's three trained copies
  (the other two weren't saved by an older notebook), and the gap
  (+2 to +3 riots) is only clearly beyond luck at one of five levels.
  So: **encouraging, not proven.**
- **Teacher–student (distill) did not help** — it was worse than full,
  and at one false-alarm level clearly worse than even the baseline.
  Its amber signal stopped carrying information. Tested properly on
  three seeds, so this is a real negative result.
- **ordinal_abs** looks great near the riot but mostly by recognising
  "this is a riot-type video" long before anything happens — a shortcut,
  not genuine early warning.
- A caution that applies to everything: even a simple model can tell
  riot videos from calm ones long before the riot starts (they are
  filmed differently). So early-warning numbers on this dataset are never
  purely "seeing the build-up". full is the model least affected by this.

**How to say it out loud:** "Our model gives earlier warnings than the
plain version at the same false-alarm rate — about two or three more
riots out of 25 — and fires too early less often. That's consistent but
not yet proven; we're confirming it on two more trained copies. The
teacher–student idea was tested and didn't help."

### Update 2026-12-04 — retraining full's two missing copies

- Both copies retrained and saved overnight. The fair comparison didn't
  run yet (Colab disconnected), but nothing needs retraining again.
- Surprise: the retrained copies did **not** match the old numbers. One
  warned early on 7 riots instead of 11, the other on 10 instead of 8.
  Most likely cause: a small change to the first few training rounds made
  when the teacher-student version was added. Lesson: one trained copy's
  early-warning number can swing by 3-4 riots out of 25 from tiny details,
  so only the 3-copy comparison counts.
- Added a new chart to the notebook: "what share of riots get at least
  5 / 10 / 20 / 30 / 60 seconds of warning, at 1, 2 or 5 false alarms per
  hour", plus a test of whether the score actually rises just before the
  riot inside the same video. Tested on fake data; works.

**How to say it out loud:** "We retrained the missing copies; they came
out noticeably different from the originals, which tells us single runs
are noisy. Next run gives the fair 3-copy comparison and, for the first
time, how many seconds of warning we actually get."

### Update 2026-12-04 (later) — how many seconds of warning do we actually get?

- Set every model to the same number of false alarms per hour (1, 2 or
  5) and counted how many of the 25 riots got warned at least 5, 10, 20,
  30, 60 seconds ahead.
- **Our "full" model does not warn earlier than the plain baseline** when
  false alarms are counted per hour. It's slightly behind (about 2 riots
  out of 25). The earlier "full warns earlier" impression came from one
  trained copy and a different false-alarm measure; we're checking which
  of the two caused it.
- About 1 in 4 riots get 5-10 seconds of warning, from any model.
  20+ seconds: rare. 30-60 seconds: we only have 8 and 2 test riots with
  that much calm before them, so it can't be measured on this dataset.
- The models that look best at long warnings (distill, ordinal_abs) mostly
  do it by being "on" from the very first second: they recognise a
  riot-type video, they don't see it coming. Full does this least.
- Good sign: inside the same riot video, every model's score does go up
  in the 10 seconds before the riot (on 8 videos). But the plain baseline
  does this too, and the rise could be unrest that annotators didn't
  mark as "riot" yet.

**How to say it out loud:** "At equal false alarms, our design doesn't
give more warning than the plain model: about a quarter of riots get
5-10 seconds of notice. Longer warnings can't be tested on this dataset:
only 8 riots have 30 seconds of calm before them. That's the main
blocker, so the next step is more data, not a cleverer model."

### Update 2026-12-04 (final) — the two results fit together

- The fair comparison with all 3 copies: full still catches about 1-3
  more riots out of 25 "early" than the baseline. So the retraining
  didn't change that picture.
- But the warning-time chart shows full is NOT ahead once we ask for at
  least 5 seconds of warning. Put together: full's extra warnings are
  most likely only a few seconds before the riot, i.e. it reacts a
  little sooner, it doesn't see further ahead.
- For a security team, 1-4 seconds is not a useful warning. So for the
  live-camera goal, full has no real advantage today.

**How to say it out loud:** "Full reacts a couple of seconds sooner than
the plain model, but it doesn't give more useful warning. Every model
warns 5-10 seconds ahead on about a quarter of riots, and we can't test
30-60 seconds on this dataset. The next step is data with longer calm
periods before riots."

### Update 2026-12-06 — HIVAU-70k checked: good news on data

- A published dataset (HIVAU-70k, CVPR 2025, free to use) has riot start
  times for **all 384 XD-Violence training riot clips**, which previously
  had none.
- Riots with at least 30 seconds of calm beforehand: 8 before, **38 now**.
  At least 60 seconds: 2 before, **16 now**. At least 10 seconds: 16 -> 87.
- Their test labels are an exact copy of the official ones. Their training
  labels they made themselves, and nobody has checked those yet, so we'll
  spot-check a sample by eye before trusting them.

**How to say it out loud:** "We found riot start times for the training
videos too, which multiplies the riots with long calm before them by about
five. 60-second warning is still thin (16 riots), but 10-30 seconds is now
testable properly. We're spot-checking their labels first."

### Update 2026-12-10 — retrained with the HIVAU riot start times

- Tested on ~114 riots the models had never seen (instead of 25).
- **Big jump for the plain model once it's told when riots start:** at 2
  false alarms per hour it warns 30+ seconds ahead on 43% of riots (was
  13%), and 60+ seconds ahead on 5 of 14. On the official test set: 30+
  seconds ahead on about 2 of 8.
- **But it mostly does this by recognising "this is riot footage"** from
  the very first second, not by seeing things build up: its score doesn't
  actually rise as the riot approaches. At a real concert, a model like that
  might fire on any big crowd. We can't measure that yet: our "normal"
  videos are mostly films, with few crowds.
- **Our design (full_sup) does the opposite:** its score genuinely rises
  before the riot in 21 of 30 videos and it's almost never "on from the
  start", but it gives fewer warnings and did poorly on the official test.

**How to say it out loud:** "With proper start-time labels, the plain model
warns 30+ seconds ahead on about 40% of riots, but mostly because it
recognises protest-type footage, not because it sees the riot coming. Our
model is the one that actually reacts to the build-up, but it catches fewer
riots. Next we look at the videos to see what it's reacting to, and we need
peaceful-crowd footage to measure false alarms honestly."

### Update 2026-12-15 — the three cheap ideas (scene-only, "score must rise", combination)

- **Scene-only reference:** a very simple model that looks only at the
  first 5 seconds of a video, decides "this looks like riot footage", and
  never changes its mind, **warns earlier than all our trained models**
  (e.g. 30+ seconds ahead on 67% of riots vs 43% for the best trained one).
  That means the long warnings we got so far can be fully explained by
  "recognising the type of video", not by seeing trouble build up.
- **But our false-alarm counting flatters it:** we count false alarms as
  "times the alarm switched on". A model that stays on for a whole calm
  video counts as one false alarm, however long that video is. We added a
  quick re-check (no retraining, about a minute) that counts how much of
  the calm time the alarm is on instead.
- **"Score must rise" rule:** did nothing for our model; for the plain
  model it halved the "on from the very start" behaviour but cost some
  short warnings.
- **Combination (risky scene AND rising):** behaves just like the plain
  model. The scene part dominates; the build-up part adds nothing we can
  detect.
- **One of our build-up measures was flawed:** it mixed different videos,
  so even the never-changing model scored 0.67 on it. Earlier "build-up
  scores of 0.65–0.70" therefore don't show build-up. The "how many videos'
  score rose" count is still fine, and the re-check adds a fixed version.

**How to say it out loud:** "We tested the obvious shortcut directly: a
model that only recognises the type of video from its first 5 seconds. It
beats all our trained models on warning time, so honestly our long warnings
so far are footage recognition, not prediction. We also found our
false-alarm count favours that kind of model, so we're re-scoring with
'how much of the calm time is the alarm on'. The 'must rise' rule and the
combination didn't help. That's why the next step is new information the
video features don't carry: sound, then crowd movement."

### Update 2026-12-15 (later) — the fair re-check

- **The footage recogniser was partly cheating on our scoring:** it kept
  its alarm on about 10 times longer on calm videos. Scored fairly (by how
  much of the calm time the alarm is on), our trained models **tie** it for
  5–10 second warnings, but it is **still ahead for 30 seconds**.
- **But even scored fairly, all the good models are mostly "on from the
  first second"** (60–80% of riots). So the long warnings are still mostly
  "this looks like riot footage".
- **With the fixed build-up measure, no model's score reliably rises before
  the riot.** That includes ours (full_sup). So we should stop saying "our
  model reads the build-up"; the evidence for it was a flawed measure.
- The "must rise" rule and the combination still give no clear gain.

**How to say it out loud:** "We re-scored fairly. Our trained models are as
good as a 'what kind of video is this' recogniser for short warnings, but
not better, and none of them truly sees the riot coming in the video
itself. That's an honest, useful result: the picture alone, on this
dataset, gives recognition, not prediction. So the next step adds new
information: sound, then crowd movement, plus calm crowd footage to test
false alarms."

### Update 2026-12-16 — sound is off the table

Geetanjali ma'am decided against audio: real surveillance cameras usually
don't record sound, so a system that needs it wouldn't work in practice.
We won't build the audio part. What's left from our list: crowd movement
(how people move over time), and getting calm-crowd footage to test false
alarms. Next step not picked yet.

### Update 2026-12-16 — crowd movement (C8) built, not yet run

- Our picture features look at one still frame per second, so they can't
  see how people move. The new notebook measures movement in every 2-second
  piece of video: how fast people move, whether they move together (a
  march) or every which way, whether they scatter or bunch together,
  whether they swirl, and how much of the picture is moving. It removes the
  camera's own movement first, and skips editing cuts.
- One honest limit: if a packed crowd fills the whole picture and everyone
  moves the same way, that looks the same as the camera panning.
- Then the same fair test as before: does a movement model warn earlier
  than a "first 5 seconds" check, and does its score actually rise inside
  the video before the riot?
- Tested on fake videos only so far (moving dots).

**How to say it out loud:** "The picture alone only recognised the type of
footage, so we're now measuring how the crowd moves (speed, scattering,
swirling, people moving together or not) and testing whether that rises
before a riot. It's built and checked on synthetic videos; the real run is
next."

### Update 2026-12-16 — movement measured for all 1385 videos

- Done for every video, almost no gaps.
- Riot videos have faster, more widespread, less orderly movement than
  normal ones, but their **cameras also shake about twice as much**
  (handheld phone footage vs steady film cameras). So this alone could
  again just be "recognising the type of footage". The model test checks
  that properly.

### Update 2026-12-16 — first crowd-movement result

- **Movement on its own can't raise a usable alarm.** Some calm videos (a
  busy street) simply move more than a protest before a riot, so a fixed
  "too much movement" line catches almost nothing without lots of false
  alarms.
- **But movement is the first thing whose score actually rises inside the
  video before the riot, and that holds on both our held-out riots and the
  official test riots** (0.70 and 0.63, where 0.5 means no rise). It is
  never "on from the first second", so it is not recognising the footage
  type. Every picture-based model sat around 0.5.
- Mixing movement into the picture model drowns this out; the picture part
  takes over.
- Not yet ruled out: the rise could be the person filming starting to move,
  or the riot start times being a few seconds late. Small numbers too (30 +
  8 videos).
- Next run checks which movement measures rise (people or camera), a model
  without the camera measures, and our "compare with its own past" design
  on movement, which suits a signal that rises within a video.

**How to say it out loud:** "Crowd movement is the first signal that
actually rises before a riot inside the same video, on both our held-out
and the official test riots. On its own it can't yet raise alarms, because
how much a scene moves varies a lot between places. Next we check it's
the crowd and not the camera, and use it as 'more movement than this scene
had a minute ago' instead of 'a lot of movement'."

### Update 2026-12-17 — is the rise the crowd or the camera?

- Mostly can't tell, and it leans on the camera. The single measure that
  rises most reliably before a riot is **how much the camera moves**: the
  person filming starts moving or running.
- When we take the camera measures out, the movement model's rise
  disappears on the official test riots (0.50 = no rise).
- Some crowd measures (how much of the picture moves, how fast) do rise a
  little, but in handheld phone footage they get mixed up with the filmer
  walking or running, so we can't separate them.
- Our "compare with its own past" design on movement didn't help either.
- Why it matters: a fixed CCTV camera never moves, so this signal most
  likely wouldn't exist there. The question "does the crowd's movement
  change before a riot" needs fixed-camera footage, which XD-Violence
  doesn't have.

**How to say it out loud:** "The movement signal we found is mostly the
person filming starting to move before the riot. That wouldn't exist on a
fixed CCTV camera. Crowd movement itself might still rise, but this dataset
(handheld YouTube footage) can't tell us, so we need fixed-camera footage."

### Update 2026-12-18 — new goal: get a paper published

Hith's view: we're not trying to discover something groundbreaking, we're
trying to publish a paper so our names are in the literature. So from now
on we pick work by "can this become an honest paper". Geetanjali ma'am's
rule about not copying a published architecture still applies unless she
says otherwise.

### What's still missing

- XD-Violence request status update: the riot class (485 clips) and a
  matched normal class (485 clips) are now both actually in hand — no
  longer just pending. What's still missing from XD-Violence itself: a
  peaceful-protest class doesn't exist in this dataset at all (it's riot
  vs. everything-else, not riot vs. protest vs. calm) — we checked another
  dataset that sounded promising for this and confirmed directly it's
  100% more riot footage, not peaceful protest footage. So that third
  category still has no source.
- We haven't touched fire / burning-vehicle detection at all yet — that's
  intentionally phase two, once riot detection itself is solid.
- Audio: dropped 2026-12-16 (PI: surveillance cameras usually have no audio). Video only.

### Next things to actually do

*(Updated 2026-12-03.)*

1. Retrain full's two missing copies on Colab (CPU, about 1–2 hours
   each), then re-run the fair same-false-alarm comparison with all
   three copies. This decides whether "full warns earlier" is real.
2. If it holds: write it up with the "25 clips" caveat attached.
   If not: the early-warning claim is dropped and we say so.
3. Ideas waiting (none built): long footage to test minutes-ahead
   warning (Hith's 10–30 min point; this dataset's clips are too short),
   a "train in simulation, test on real" approach, Hith's GAN idea once
   he has a concrete design, and a free check of whether crowds show
   "critical slowing down" before riots.
4. Still open from long ago, not urgent: the zero-shot model's
   "fighting" wording problem was never fixed.
