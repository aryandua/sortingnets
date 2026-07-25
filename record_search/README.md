# Exact GPU search for sorting-network records

This directory is intentionally isolated from the thesis training scripts.  It
uses the 138 independently recovered 51-comparator networks as seeds, but it
does not require the missing DQN checkpoint or PyTorch.

Both compiled targets would improve published size bounds:

| Binary | Target | Published size bound | Seed |
| --- | --- | --- | --- |
| `gpu_search` | 14 inputs, 50 comparators | 48...51 | 138 thesis networks of size 51 |
| `gpu_search_n13` | 13 inputs, 44 comparators | 44...45 | published size-45 network |
| `gpu_search_n15` | 15 inputs, 55 comparators | 53...56 | published size-56 network |
| `gpu_search_n16` | 16 inputs, 59 comparators | 57...60 | published size-60 network |
| `gpu_search_n17` | 17 inputs, 70 comparators | 63...71 | published size-71 network |

A valid n=13 result would meet the lower bound; a valid n=14 result would lower
its upper bound. The n=15 target provides another independent opportunity to
lower an upper bound, as does the n=16 target.

## Q-policy search

`q_policy_search.py` carries the thesis's learned set-state representation and
MLP Q head to n=15. It replaces padded embedding tensors with a fused
`EmbeddingBag` mean and sparse embedding updates, preserving the model while
removing the dominant memory-bandwidth and optimizer costs identified in the
thesis. The policy is warm-started from every prefix of all 462 verified
size-56 parents and their wire mirrors rather than relearning valid
trajectories from a uniformly random policy. Its mixed rollouts combine the
thesis's arbitrary fixed-prefix robustness test with perturbed parent prefixes;
every claimed success crosses the independent scalar verifier.
At each training milestone, a deterministic deep-prefix grid also preserves
48 through 54 comparators of every parent and performs batched Q-guided beam
completion.  This directly asks whether the demonstrated six-to-eight
comparator suffixes can be replaced within the 55-comparator record target,
while still allowing the learned policy to splice onto a different suffix.
Each cut is independently resumable, and the top record-length beam states
are scored exactly and archived by failing-input mask so they can seed the
fixed-length GPU and SAT repair stages instead of being discarded when the
policy subsequently reaches a valid length-56 completion.
`extract_novel_frontier.py` canonicalizes wire mirrors, removes genotypes
already present in any supplied exact-search corpus, and scalar-verifies the
survivors before they are assigned new GPU coverage.
The record-frontier mode stops the beam at comparator 55.  At cut 54 it
exhausts all 105 possible final actions; cuts 53 and 52 widen to 128 states
with 32 and 16 actions per state, respectively, before the usual 64-by-8 beam
takes over for longer completions.
The cut-54 pass is model-independent and therefore runs once at epoch 12;
later checkpoints start at cut 53.
Starting at epoch 15, four additional passes replace one comparator inside
each retained parent prefix at cuts 52, 50, and 48 before beam completion.
These controlled off-demonstration states test whether the policy can rejoin
a good basin through a genuinely different genotype.
Subsequent deep-prefix grids retain and exact-score as many as 64 terminal
beam states per parent (up to 16,384 failure-mask representatives per cut);
the earlier epoch-12 corpus used eight and remains an immutable baseline.
Sampling accepts additional ensemble checkpoints and averages their Q-values
on the same batched set-state tensors.  This exposes actions supported by
both an earlier basin-faithful policy and a later, more exploratory policy
without merging or retraining either checkpoint.
The `sortingnets_n15_q_ensemble` service combines the archived epoch-12 and
epoch-15 policies at cuts 53, 50, and 48, retaining broad exact-scored
frontiers while the primary service continues training.
That ensemble contributes 21 canonical score-seven genotypes absent from the
two individual-policy corpora; they are assigned a separate exact
genotype-centered radius-two queue.

`q_suffix_dqn.py` adds the thesis's online reinforcement-learning loop back
after this demonstration warm start. It seeds variable-length replay with
verified parent suffixes, then explores perturbed parent states with sparse
step rewards, a separately synchronized Double-DQN target network, epsilon
decay, conservative action regularization, and Monte-Carlo anchors on the
demonstrated transitions. Comparator actions that leave a reachable-state set
unchanged are masked in both behavior and Bellman targets. Every valid
completion is scalar-verified and retained as a new parent; every invalid
record-length state is exact-scored and archived by failure mask. The first
n=15 checkpoint produced 282 valid size-56 parents, 201 outside the
demonstration corpus, and those parents feed a separate GPU parent walk.
`run_q_suffix_dqn_n15_explore_a100.sh` is a diversity-oriented companion
lineage. It starts from the epoch-20 policy, includes replay-generated
parents, samples earlier cuts, applies two prefix mutations, and uses a wider
epsilon schedule. Its terminal reward also includes the logarithm of the
exact failed-input count, so failures close to a sorter train a better value
than distant failures while successful record-length completions retain the
sparse objective. It archives those truncated near-sorters separately and
tests every one-comparator deletion when they fail at most 16 inputs. Its
separate output directory keeps the exploratory replay distribution and
checkpoints independently auditable.

`run_q_suffix_dqn_n15_record_horizon_a100.sh` removes the extra comparator
entirely and trains directly against the 55-comparator horizon. It also
brings back the thesis inversion statistic as potential-based reward shaping:
the dense terms telescope to a constant on successful trajectories, so they
improve credit assignment without preferring a longer sorter. Random
commutations preserve parent semantics, while explicit prefix deletions and
replacements force the policy to redesign internal structure rather than
only imitate a known tail. `--reset-training-progress` warm-starts the learned
weights while giving this distinct curriculum a fresh exploration schedule.
Once each rollout reaches its exact horizon, Monte-Carlo anchors propagate
its verified terminal quality to every action in that trajectory immediately;
the Double-DQN target remains responsible for generalizing across states.

The same two-stage pipeline runs independently at n=16. The imitation
curriculum starts from 74 verified size-60 parents and targets size 59; its
epoch-10 checkpoint warm-starts a separate replay learner. This keeps the
higher-n experiment genuinely learned rather than treating n=16 only as a
blind mutation island.

`build_frontier_suffix_templates.py` freezes any learned record-length prefix
and makes the remaining suffix fully symbolic. `run_n15_suffix_sat_remote.sh`
and `run_n16_suffix_sat_remote.sh` then give each template to the incremental
CNF/CEGIS verifier. The shared queue takes its input width and record length
from explicit environment variables, so record detection is correct at both
sizes. This tests arbitrary suffix replacement, not only local comparator
mutations.
`analyze_mutation_positions.py` complements it by ranking every position by
deletion damage, best single replacement, and activity on the exact failing
inputs. `run_exact_radius3_window_a100.sh` exhausts selected triple-replacement
windows on the A100. Full report sets are validated and hashed by
`consolidate_sat_reports.py`.

The epoch-12 deterministic grid already adds 43 mirror-canonical
seven-failure genotypes across 40 known masks, primarily at cut 48.  A
genotype-centered service gives every one its own exact radius-two scan,
rather than collapsing them back to the previously searched mask
representatives.
After multi-action training reaches epoch 15, cut 53 contributes another 15
novel canonical score-seven genotypes.  They are archived separately and
receive the same exact genotype-centered radius-two treatment.
Demonstration construction groups identical set-valued states and records
every next action observed across the parent corpus.  The policy loss trains
against that full action set rather than treating another demonstrated action
as a negative label; logs report both exact trajectory-action accuracy and
the more meaningful acceptable-action accuracy.
Large model and dataset binaries stay outside Git, but
`q_policy_artifacts/` records their hashes, architecture, curriculum, metrics,
and durable local/remote paths.  The epoch-15 checkpoint is backed up off the
rented instance before subsequent training continues.
`extract_valid_parent_checkpoint.py` closes the loop in the other direction:
it independently verifies valid parents retained by the GPU walks and emits
them in the common JSON corpus format.  In particular, the compact
`promising_parent_checkpoint.txt` files expose parents whose deletions reached
the low-failure archive, giving later Q suffix sweeps a targeted, continually
refreshed curriculum.  The current augmented n=15 curriculum contains 462
distinct valid parents: the original 379 plus 83 newly verified parents tied
to the live low-failure archives.

`build_q_extension_templates.py` also turns the 138 Q-generated n=14/51
networks into n=15/55 symbolic templates by inserting four unconstrained
comparators at reproducible boundary patterns. The SAT queue checks these
templates directly, so the earlier policy contributes to a record-length
search even though its original episode-70k checkpoint is unavailable.
The first complete n=15/55 extension batch contains 56 templates spanning
eight distinct Q-generated parents and seven insertion-boundary patterns per
parent. All 56 exact four-comparator CEGIS neighborhoods are UNSAT; the
candidate hashes, positions, and accumulated counterexamples are archived
under `sat_results/`.

A companion n=15/56 parent-generation batch inserts five symbolic
comparators into the same 56 Q-derived templates.  All 56 of those exact
neighborhoods are also UNSAT after 173 total CEGIS iterations (at most 320
accumulated input constraints per template).  These exclusions are archived
as `n15_q_extension56_template*.json`; they rule out those structured parent
extensions before spending GPU time on their deletion neighborhoods.
The template builder and SAT queue also accept source offsets, arbitrary
corpus tags, and configurable worker counts.  This lets the same exact search
resume across the remaining Q-generated source networks without re-solving
the initial archived batch.  The two `q_extension*_remaining` Supervisor
services assign eight low-priority workers to the direct 910-template
n=15/55 record search and four to the 910 n=15/56 parent-generation batch
while the A100 continues the learned and evolutionary searches.  The queue
uses a rolling worker pool, immediately replacing each
completed solver instead of leaving cores idle behind a slow batch member.
`build_parent_suffix_templates.py` applies the same solver to the learned
search's continually refreshed parent corpus.  It preserves a chosen parent
prefix and makes every remaining record-length comparator symbolic; the queue
derives the change budget per template, allowing different suffix depths in
one resumable batch.
The first complete batch covers all 83 targeted live parents at each cut from
53 through 48.  All 498 suffix-completion instances are UNSAT after one CEGIS
iteration and 64 constrained inputs apiece.  The consolidated, per-template
reports and corpus hash are archived as
`exact_results/n15_parent_suffix55_exact_results.json`.

## Correctness boundary

Every GPU fitness evaluation checks all `2**n` Boolean inputs (8,192 for n=13
through 65,536 for n=16). The search uses the same comparator orientation as
`sorting_network_env.py`: for `(i,j)` with `i < j`, wire `i` receives OR and
wire `j` receives AND.

`verifier.py` is independent of the CUDA implementation. It has both a scalar
zero-one simulation and a Python-integer bit-parallel implementation:

```bash
python3 verifier.py \
  ../eval_results/n14_ep70000_fixed2/unique_networks_len51.json \
  --n 14 --expect-length 51

python3 verifier.py run/best_candidate.json \
  --n 14 --expect-length 50 --scalar

python3 verifier.py seeds/n13_45.json \
  --n 13 --expect-length 45 --scalar
```

The scalar verifier is required before treating a GPU hit as a record
candidate.

## Search

Build for the rented A100 (compute capability 8.0):

```bash
make
./gpu_search \
  --seeds ../eval_results/n14_ep70000_fixed2/unique_networks_len51.json \
  --output run

./gpu_search_n13 \
  --seeds seeds/n13_45.json \
  --output run_n13

./gpu_search_n15 \
  --seeds seeds/n15_56.json \
  --output run_n15

./gpu_search_n16 \
  --seeds seeds/n16_60.json \
  --output run_n16
```

The search first adds the mirror-dual of every thesis seed, deletes every
possible comparator, then exhaustively evaluates every one-comparator
replacement around those size-50 candidates. It retains a diverse elite
population and continues with fixed-length evolutionary mutations. Selection
caps exact output behavior at two structurally distinct genotypes, rather than
deduplicating only comparator text, and reserves population slots for the best
representatives of distinct failing-input sets.
Mutation combines SorterHunter-style operators, all-inverted-pair repair, and
a learned position-specific comparator distribution. Near-working candidates receive
exhaustive two-comparator replacement passes. Unlike SorterHunter's valid-only
walk, this search can traverse invalid fixed-length networks using exact
failure count and inversion count as its objective.

`status.json`, `checkpoint.txt`, and `best_candidate.json` are updated
periodically. Runs can be resumed by passing `--resume run/checkpoint.txt`.

Useful options:

```text
--population N          retained candidates (default 8192)
--batch N               candidates per GPU launch (default 131072)
--generations N         evolutionary generations; 0 means unlimited
--skip-radius1          skip exhaustive single-replacement initialization
--seed N                reproducible PRNG seed
--checkpoint-every N    generation interval (default 25)
--intensify-centers N   exact radius-two centers per start/resume (default 4)
--radius3-centers N     exact bounded radius-three centers (default 0)
--radius3-start N       first mutable position for radius three
--radius3-stop N        exclusive mutable-position bound
--radius3-positions LIST explicit comma-separated mutable positions
--genotype-centers      deduplicate exact centers by network/mirror pair
--parent-walk           evolve valid L parents and test every L-1 deletion
--parent-contract-samples N stochastic two-delete/one-insert probes per parent
--parent-guided-samples N defect-guided repairs per frontier child
--parent-broad-every N schedule a 4-to-24-mutation parent escape
--parent-archive-failures N retain and guide from defects up to this score
--contract-block N      exact contiguous N-to-(N-1) contraction scan
--objective MODE        failures (default) or inversions
```

The optional radius-three pass exhausts exactly three comparator replacements
inside either a bounded window or an explicit position set. A ten-position
n=14 set contains 87,480,000 such candidates per center, making a
neighborhood that is too awkward for a general SAT solver practical on the
A100. Explicit positions can be ranked by their best one-change score to
concentrate the enumeration on the candidate's sensitive comparators.

The parent-walk binaries are compiled one comparator above their corresponding
record targets and use an internal identity symbol to score a one-comparator
deletion with the same kernel. Their
`--parent-walk` mode keeps only exhaustively valid parent mutations, tests
every deletion from each newly accepted mirror-canonical parent, and retains
a diverse one-comparator-shorter frontier. This moves the search globally across
the valid parent manifold instead of repeatedly editing only one invalid
child. `run_parent_walk_a100.sh` reconstructs its 6,674 verified starting
parents from the tracked unified score-three corpus when necessary, so the
island does not depend on an untracked machine snapshot.
The five masks first exposed by the merged checkpoint have 68 verified
one-insertion completions across three masks; the remaining two have none.
`run_parent_walk_merge2_a100.sh` evolves those completions as a separate
parent component so they are not diluted by the larger historical corpus.
The first archived parent-walk snapshots add 43 scalar-verified comparator
sequences for known three-input masks. Their deletion itself was already
tested by construction; `run_parent_delta_centers_a100.sh` additionally
exhausts the distinct mirror-canonical radius-two neighborhood of every
sequence.
Focusing half of the parent mutations on record-adjacent anchors adds another
99 scalar-verified sequences for known masks. A separate genotype-center
service gives each of those a complete radius-two scan without delaying the
earlier 43-sequence queue.
The fourth SAT component and four-mask merged component subsequently add 70
more scalar-verified parent-deletion genotypes; their exact radius-two queue
is kept separate so the earlier exclusions remain immutable.
An exact G1-equivalence expansion of the fourth SAT component exposes 50 more
mirror-canonical score-three genotypes, all in previously seen masks. Their
1,535 independently verified valid insertions seed a separate parent island,
while a 50-center service exhausts each radius-two neighborhood.
Each persistent parent island also samples 64 two-delete/one-insert
contractions from every newly accepted valid parent. This covers a controlled
stochastic slice of the 5,801,250-member contraction neighborhood per parent
in addition to all 51 deterministic single deletions.
Every resulting three-failure child also gets 16 repair samples drawn from
its exact inverted output-pair mask, concentrating another search stage on
comparators that can directly resolve an observed defect.
Scheduled broad generations periodically apply 4–24 mutations to the valid
parents, accepting only globally verified sorting networks, so a steady flow
of local valid moves cannot indefinitely suppress component-level escapes.
A later consolidated parent snapshot contributes 194 more scalar-verified
genotypes in the same already-known 132 masks and 5,582 valid insertions.
These corpora are archived for reproducibility, while new compute moves to
the less saturated n=15 target.
`gpu_parent_walk_n15` applies the same exact valid-parent strategy at size 56.
It starts from all 379 verified multilevel n=15 parents and tests size-55
deletions plus guided and stochastic contractions while the Q-policy pipeline
learns completions from those trajectories.
The first consolidated n=15 target checkpoint contains 84 scalar-verified
seven-failure masks. All receive exact radius-two coverage, and exhaustive
one-comparator insertion recovers 360 valid size-56 parents. A second
eight-failure-aware parent island keeps those record-adjacent lineages from
being diluted by the broad multilevel walk.
That first 84-center radius-two sweep is complete: it exact-scored
1,376,373,800 candidates in 4,333.801 seconds and did not improve `(7,12)`.
The immutable status and full service log are archived under
`exact_results/`; the source corpus SHA-256 is
`01a322d7fbdf2a68311990769ea197f38b869d3d8ec20687fcc2753fcefcca19`.
Its later archive adds 13 unseen seven-failure masks and changes the retained
genotype for 41 shared masks.  Those 54 scalar-verified novel centers run as
a separate exact radius-two service so mask-level deduplication cannot hide
their distinct comparator neighborhoods.
That 54-center service is also complete: 884,858,540 exact candidates did not
improve `(7,12)`.  Its status and log are archived under `exact_results/`;
the input corpus SHA-256 is
`5db19cf762860d16e08248ff94e99071d91702ef30eb835438e22ef5eb6dfd1d`.

The contraction mode takes valid source networks one comparator longer than
the target and exhaustively replaces every contiguous block of `N`
comparators with every possible block of `N-1` comparators. For example,
`--contract-block 3` checks all 3-to-2 contextual rewrites; unlike local
function equivalence, the replacement only needs to sort after the fixed
prefix and suffix, so it covers a strictly larger exact neighborhood.
`--contract-start A --contract-stop B` restricts this enumeration to the
half-open interval of block-start positions `[A,B)`, which supports deeper
exact scans when shallower contractions identify a specific productive
region.
`run_contraction_queue.sh` first checks every 3-to-2 contraction in the
verified multilevel n=14 corpus, applies the same inexpensive exact scan to
the n=13, n=15, and n=16 open-size targets, then checks the much larger n=14
4-to-3 neighborhood around one valid parent for each archived best defect
basin. The expanded-corpus queue also covers thirteen additional exact parent
genotypes whose masks overlap older basins but whose contextual neighborhoods
are different.
`run_radius3_queue.sh` applies that strategy reproducibly to twelve distinct
n=14 defect basins, using independently verified valid parents and a separate
checkpoint/artifact directory for each basin.
It then continues directly from selected members of the 96-mask evolved
candidate corpus.

The `run_*a100.sh` scripts and corresponding Supervisor configs keep sustained
runs alive across SSH disconnects. The Vast workspace is not volume-backed, so
checkpoints must also be copied off the instance periodically.

`derive_n13_projection_seeds.py` supplies a second n=13 search family. It removes
an outer wire from valid n=14 networks, then retains the best size-45
candidates obtained by exhaustive deletion. Running it on the thesis corpus
and on the independent SorterHunter size-51 corpus supplies two structurally
different n=13 projection families.

`collect_sorterhunter_seeds.py` closes the hybrid loop by extracting,
deduplicating, and independently verifying valid size-51 networks from the CPU
walk logs so they can seed new fixed-size GPU islands. Its `--n` and
`--length` options also provide the independent acceptance path for any
13/44, 14/50, or 15/55 CPU hit.
`make_sorterhunter_config.py --network-index` can in turn launch independent
valid-network walks directly from different members of that corpus. Its
escape rate, restart rate, mutation count, and removal-versus-balanced
mutation profile are configurable so parallel workers can explore genuinely
different walk dynamics.

`sorterhunter_snapshots.patch` adds bounded periodic reporting of accepted
valid networks to upstream SorterHunter. `make_sorterhunter_config.py` enables
those snapshots by default and limits them to the seed size, allowing
`collect_sorterhunter_seeds.py` to feed structurally new networks back into the
GPU search even when their size/depth pair is not a new Pareto improvement.

The alternate n=15 corpus contains the two valid size-56 networks obtained by
removing an outer wire from the published n=16 size-60 network.
Projecting the published and derived size-56 n=15 networks once more supplies
three independently verified size-51 n=14 seeds in
`seeds/n14_from_n15_51.json`.

Periodic valid-walk snapshots are retained in
`seeds/n15_snapshot_56.json`. Their n=14 outer-wire projections are
deduplicated with the direct n=14 snapshots in
`seeds/n14_multilevel_51.json`, giving GPU islands a multilevel structural
lineage rather than a single published parent.
`project_valid_seeds.py` makes this cascade reproducible for arbitrary
adjacent input counts and independently verifies both the source and projected
networks:

```bash
python3 project_valid_seeds.py n14-from-n15.json n15-snapshots.json \
  --source-n 15 --target-length 51
```

`merge_seed_corpora.py` then provides a verified, deterministic union for a
GPU island:

```bash
python3 merge_seed_corpora.py n14-multilevel.json \
  n14-snapshots.json n14-from-n15.json --n 14 --length 51
```

`subtract_seed_corpora.py` creates independently verified incremental corpora
when the CPU walks grow. Exact GPU scans can then cover only newly discovered
valid parents instead of repeating the older corpus.
`select_seed_networks.py` extracts scalar-verified indexed representatives,
which makes a newly discovered defect basin reproducibly usable by a focused
contraction queue.

`collect_deletion_basins.py` exhausts every one-comparator deletion from such
a valid corpus and archives one scalar-verified representative of each
distinct globally best failure mask.

`expand_equivalent_seeds.py` enumerates the truth tables of short comparator
blocks on up to four wires and substitutes every same-length sequence with the
identical function. These rewrites preserve the complete network function
while changing which deletion and repair neighborhoods are exposed to the
search.
`compress_equivalent_blocks.py` performs the complementary deterministic
test: a breadth-first truth-table search finds a shortest representative for
each local block function and replaces any corpus block having a shorter exact
representative. Every emitted network is independently verified both
bit-parallel and scalar, so a size-50 output is already a record candidate
rather than a heuristic lead.
The archived sixth-generation exclusion covers 917,432 equivalent networks
and 70,931,503 local blocks on at most five wires without finding a
compressible block.
The equivalence island screens all resulting deletions, skips the prohibitively
redundant radius-one pass, and then applies the usual exact radius-two and
evolutionary search to its best distinct defect masks.
`--max-new-per-source` allows bounded repeated expansion of the equivalence
class without materializing every reachable sequence at once.
Every fresh GPU run persists its selected deletion-baseline population before
any repair pass, preserving new failure masks and genotypes for offline
analysis even after the island evolves away from them.
`analyze_gpu_checkpoint.py` independently re-scores that V3 checkpoint and
emits one scalar-verified representative per minimum-failure mask.
`merge_gpu_checkpoints.py` round-robins unique candidates from compatible V3
checkpoints and restores global fitness ordering. A cross-island run can
therefore recombine old valid-parent neighborhoods with SAT-hybrid genotypes
instead of evolving the two populations in isolation.
`merge_candidate_corpora.py` performs the analogous operation on JSON
artifacts and independently scalar-verifies every retained network. The
current all-lineage corpus contains 321 distinct score-3 genotypes;
`run_all_lineages_a100.sh` evolves them together so crossovers are no longer
confined to their discovery lineage.
`rank_repair_positions.py` exhaustively scores all one-comparator
replacements at every position of those representatives. Its top-position
sets drive both bounded radius-three scans and noncontiguous SAT repairs,
replacing manual guesses with reproducible exact sensitivity data.
The radius-three queue includes distinct size-50 genotypes recovered from the
fourth exact-equivalence expansion even when their three-input failure masks
were seen before; repair neighborhoods depend on genotype, not only on the
failure mask.
The expanded 731-parent multilevel corpus contributes two additional
mirror-dual three-input defect masks; one representative is queued because a
radius-three repair and its mirror cover both exactly.
The SAT-to-GPU island contributes four further failure masks not present in
either the original 96-mask evolved archive or that expanded parent corpus;
their sensitivity-ranked radius-three neighborhoods are queued separately.
Exact CNF checks have also excluded the ranked ten-position neighborhoods of
two of those masks and the island's current best genotype; the reproducible
reports are archived under `sat_results/`.
The later cross-equivalence and G4 lineages add ten more completed UNSAT
reports: all three cross-new masks, all four expanded cross-equivalence masks,
two G4 masks, and one expanded G4 mask. Each report records the exact ten
mutable positions, candidate hash, CEGIS iteration count, and final
counterexample-set size.
Its first broad reheat contributes ten more minimum-score masks; those exact
radius-three neighborhoods are preserved in a separate corpus so earlier
candidate indices remain stable.
A later reheat contributes one further minimum-score mask,
`[2, 4096, 4098]`; its sensitivity-ranked ten-position radius-three
neighborhood is queued independently.
`run_checkpoint_centers_a100.sh` also exhausts the full radius-two
neighborhood around all 39 representatives from a later reheat, covering 25
new genotypes that evolution produced after the island's initial exact pass.
The merged equivalence/SAT checkpoint has since reached 109 masks and adds
three masks plus 54 genotypes beyond its starting population.
`run_cross_checkpoint_centers_a100.sh` exhausts one radius-two neighborhood
per mirror pair, while the three new masks enter the ranked radius-three
queue.
`complete_candidate_insertions.py` then exhausts every insertion position and
comparator around those representatives, accepting outputs only when the
bit-parallel and scalar verifiers agree. The cross-island snapshot has 1,467
distinct valid size-51 completions; these form a new exact-equivalence
lineage whose deletion neighborhoods can differ from the original thesis
seeds.
Its first bounded identity expansion contains 29,786 verified parents.
`run_cross_equivalent_a100.sh` screens all of their deletions and exhausts
radius two around all 88 best-score masks before continuing evolution.
That first screen contributes four more previously unseen masks; each also
enters the sensitivity-ranked radius-three queue.
A second bounded expansion contains 327,999 verified parents.
`run_cross_equivalent_g2_screen_a100.sh` deliberately performs only its
complete deletion screen first, so exact follow-up can be allocated to masks
and genotypes absent from generation one.
Completing the generation-one deletion defects recovers another 526 valid
parents outside both large corpora; their 10,809-network identity expansion
is screened as a separate contextual-completion delta. It adds four genotypes
for known masks; their distinct radius-two and ranked radius-three
neighborhoods are retained rather than discarded by mask alone.
Closing one-insertion completions over the unified 321-genotype corpus adds
531 parents outside every previously screened expansion; their 10,628
identity variants form the next queued deletion screen.
That screen contributes 21 comparator sequences absent from all earlier
score-three archives, even though their failure masks were already known.
A later merge of five evolving checkpoints contains 128 failure masks,
including five new masks and another 54 previously unseen comparator
sequences after the completion-delta overlap is removed. The new masks enter
their independently ranked radius-three and SAT queues, while every new
sequence is covered by a mirror-canonical radius-two scan.
A subsequent consolidation of eight live target-length islands reaches 132
masks. It adds four masks and 65 genotypes beyond every tracked corpus; all
65 get exact radius-two coverage and the four masks enter the ranked
radius-three and SAT queues. Only one of those masks has a valid
one-insertion completion, yielding 23 parents for a separate contraction
walk. The merged checkpoint then replaces the subsumed evolution workers.
Its continuing evolution produces 68 additional mirror-canonical genotypes
in the same 132 masks in the first archived follow-up snapshot.
`subtract_candidate_corpora.py` independently verifies and subtracts these
against every tracked corpus under the same mirror equivalence used by the
GPU. Their 1,163 valid insertions seed another parent island, and all 68
radius-two neighborhoods are exhausted separately.

Exact center selection defaults to failure-mask diversity for broad evolved
archives. Corpora whose novelty is specifically their comparator sequence
must pass `--genotype-centers`; this canonicalizes a sequence with its
wire-reflected mirror and prevents distinct networks sharing a failure mask
from being silently skipped. `run_unified_delta_centers_a100.sh` applies that
mode to the two current incremental corpora. The earlier contextual-
completion center scripts use it as well when rerun.
The current evolved n=14 archive in
`candidates/n14_evolved_best3_basins.json` contains 96 distinct masks at the
best observed score of three failing inputs and four inversion events.
`--candidates FILE --candidate-index N` starts directly from a selected
target-length member of such a corpus, bypassing the valid-parent deletion
step.

The hybrid Supervisor configuration also runs independent valid-network walks
from the published n=13 size-45, n=15 size-56, and n=16 size-60 seeds. These
complement the GPU search by attempting comparator removal while remaining
inside the space of exact sorting networks.

## Exact local repair

`cegis_repair.py` uses Z3 to replace at most a requested number of comparators
in a near-sorting fixed-length candidate. It starts with the candidate's known
failing inputs, solves symbolically, verifies each model over all `2**n`
inputs with the independent scalar verifier, and adds any new counterexamples
back to the solver:

```bash
python3 -m pip install z3-solver
python3 cegis_repair.py run/best_candidate.json repaired.json \
  --n 14 --max-changes 3 --counterexamples 32
```

An output file is written only after exhaustive scalar verification succeeds.

For harder neighborhoods, `sat_repair.py` encodes comparator choices and
conditional comparator gates directly in CNF and uses an incremental PySAT
backend (CaDiCaL by default):

```bash
python3 -m pip install -r requirements-sat.txt
python3 sat_repair.py run/best_candidate.json repaired.json \
  --n 14 --max-changes 5 --mutable-start 30 \
  --report repair-report.json
```

It uses the same counterexample loop and independent exhaustive acceptance
check as the Z3 implementation. The optional report records the canonical
candidate hash and the exact SAT or UNSAT neighborhood parameters.
`--best-effort-output FILE` also preserves the best exhaustively scored
intermediate CEGIS model. This lets a stochastic GPU island continue from a
useful SAT-designed near miss even when the complete symbolic neighborhood
eventually proves UNSAT.
`--rebuild-each-iteration` reconstructs the accumulated CNF before each
solve, enabling nonincremental backends such as
`--solver kissat404`. Counterexamples retain insertion order, so enabling
rebuild does not silently change the default CaDiCaL CEGIS trajectory. The
incremental backend remains the production default because the n=17 control
run was faster, but the rebuild mode provides a reproducible solver-diversity
path for future neighborhoods.
The shared SAT queue requires a result or report artifact from every worker
before reporting completion, so an import failure or solver crash cannot
masquerade as UNSAT. `run_n17_sat_remote.sh` additionally validates and
consolidates every complete n=17 report set under `exact_results/`.
`run_sat_intermediate_a100.sh` loads such a model as a fixed-length GPU seed,
exhausts its one- and two-replacement neighborhoods, and then evolves it as a
separate island. `run_sat_intermediate_n13_a100.sh` applies the same hybrid
cycle to the n=13/44 target. Its first new eight-failure genotype also gets a
complete sensitivity-ranked radius-three scan through
`run_n13_radius3_a100.sh`.
`run_sat_intermediate_g4_a100.sh` starts a second n=14 hybrid lineage from an
independently generated 107-failure intermediate in an exact-equivalence
basin. It reaches the three-failure frontier through a different trajectory,
contributing four masks and 49 genotypes absent from the earlier SAT and
cross-island archives. All 49 receive exact radius-two coverage and the four
new masks enter the radius-three queue.
Those genotypes have 1,242 valid one-comparator completions, none shared with
the first recovered-parent lineage. Their first exact-identity expansion has
48,484 verified networks and is deletion-screened separately before exact
follow-up is selected. That screen adds another four masks and 60 genotypes;
all 60 receive radius-two coverage and the new masks enter the radius-three
queue. The larger second expansion of the first lineage adds no masks but 25
new genotypes, so its 88 representatives are also scanned through radius two.
Completing the second SAT lineage's expanded defects contributes 553 more
valid parents; their 21,694-network identity expansion is screened as another
contextual-completion delta. It contributes 19 further genotypes for known
masks, all retained for exact radius-two scans.
An exact SAT run in the expanded G4 lineage has also produced an
independently verified 80-failure intermediate; a third SAT-to-GPU island
continues from that structurally distinct point.
A separate G4 mask has since yielded a 59-failure, 66-inversion SAT
intermediate. `run_sat_intermediate_g4m3_a100.sh` preserves it as a fourth
hybrid island instead of waiting for the enclosing exact proof to terminate.
That island reaches the three-failure frontier in its first generation and
contributes 34 new scalar-verified genotypes. All 34 receive exact
mirror-canonical radius-two scans. Their 975 valid one-insertion completions
also seed a dedicated parent walk with deterministic deletions and sampled
two-delete/one-insert contractions.
The first exact identity expansion of those parents contains 37,791 verified
networks. Its complete deletion screen is reproducible through
`run_sat_g4m3_equivalent_screen_a100.sh`, including local regeneration when
the large generated corpus is absent.
The two archived n=13 sensitivity reports further prove that no assignment
to either genotype's ten ranked comparator positions is a sorting network.
Supplying an exclusive `--mutable-stop` keeps the suffix fixed as well, which
supports exact sliding-window rewrites:

```bash
python3 sat_repair.py run/best_candidate.json repaired.json \
  --n 14 --max-changes 8 --mutable-start 16 --mutable-stop 24 \
  --report window-16-24.json
```

`--mutable-positions 0,8,9,14,21,26,31,32,36,40` instead makes only those
noncontiguous positions symbolic, allowing the exact solver to check the same
sensitivity-ranked neighborhoods as the targeted GPU search.
`--network-index` selects a particular defect from a multi-network candidate
corpus without copying it into a temporary file.

The nine best deletion-defect behaviors found in the n=14 snapshot corpus are
archived in `candidates/n14_snapshot_best3_basins.json`. Completed contiguous
and sensitivity-ranked UNSAT searches are in `sat_results/`; each report
includes the canonical SHA-256 of its candidate and the exact mutable
interval, change bound, iteration count, and accumulated counterexample
count.
The n=17 target uses a register-resident, multiword-per-thread evaluator:
each 1024-thread block covers all 131,072 binary inputs without exceeding
CUDA's per-block shared-memory limit. `gpu_parent_walk_n17` evaluates valid
size-71 parents and their record-length deletions with the same exact kernel.
`exact_results/n17_public_size_bound_2026-07-24.json` records the current
public table, its update date, the listed `(size, depth)` pairs, and the
70-comparator acceptance target used by these campaigns.
For large two-failure frontiers, `--radius2-positions P0,P1,...` restricts
swaps, relocations, insert/delete repairs, and two-position replacements to a
sensitivity-ranked coordinate set. `run_targeted_radius2_queue.sh` reads one
such mutable-position set per candidate, making exact targeted sweeps
practical without pretending they cover the full Hamming-radius-two shell.

The n=17 learned search now uses valid size-71 parents recovered from Q-policy
frontiers and their GPU parent walks, rather than relying only on the single
published network. `complete_candidate_insertions.py` closes a two-failure
size-70 basin by testing all comparator insertions, and
`merge_seed_corpora.py` exact-verifies and deduplicates the resulting parents.
The current attention-v1 corpus contains 45,653 distinct valid parents.
Successive offline Q updates train only on the newly discovered trajectories
while warm-starting the prior checkpoint, so each frontier wave becomes a new
learned curriculum instead of restarting the thesis model.

For n greater than the thesis experiments, `SetQNetwork` supports the
single-query attention pooling proposed in the thesis's future-work section.
It remains linear in the number of reachable substates, preserves sparse
embedding gradients, and initializes close to mean pooling so existing n=17
weights transfer without disrupting the learned action head.
`run_q_policy_attention_v1_n17_a100.sh` waits for the rich mean-pooled
curriculum, trains this attention branch on the newest 20,091 parents, then
runs deletion-conditioned beam search at cuts 68, 66, and 64.

`build_radius2_pivots.py` adds a complementary exact repair shell for the
learned two-failure basins. It selects strong one-edit intermediates while
preserving distinct exact failure masks, then
`run_radius2_pivot_search.sh` exhausts every possible second replacement from
all selected intermediates. This spans interactions with any second position
without paying for the full radius-two shell around every basin. Failure masks
are represented by SHA-256 in the artifact rather than copied as 131,072-bit
integers. The first 49-basin pivot run independently checked 22,283,100
candidate networks (including mirrors) without a record; its consolidated
artifacts are under `exact_results/`.
Two subsequent pivot waves cover 186 and 137 additional scalar-verified
two-failure basins. They exact-scored 72,141,300 and 47,476,800 mirrored
second-edit candidates, respectively, without a record. Independently, the
117-basin sensitivity-ranked radius-two queue closed 275,330,250 candidates
and its Q-guided radius-three queue closed 79,217,258 candidates. The full
radius-two and Q-guided radius-four continuations remain separately
checkpointed; these bounded negative results do not imply a global lower
bound.
The next 151-basin pivot wave adds 50,916,600 more exact candidates, and an
independent seven-genotype direct-Q harvest adds 3,118,500. A further
164-basin learned-parent wave contributes 55,490,400. Cumulative pivot
coverage through those parent-walk waves is therefore 251,426,700 mirrored
candidates, all negative.

Large parent corpora contain many identical reachable-state sets even when
their comparator genotypes differ. `build-demonstrations
--deduplicate-states` stores each exact state once, preserves the union of all
demonstrated actions as its policy target, and anchors its Q return to the
shortest demonstrated completion. In the first rich n=17 corpus this reduces
996,996 transition rows to 35,032 unique states. Later mean-pooled and
attention curricula use this lossless state-coverage reduction by default.
The staged attention curricula expand through 45,653, 60,245, and 76,745
verified size-71 parents, training each checkpoint only on newly added
trajectories before sampling the full accumulated corpus.

Long n=17 beam campaigns can be split deterministically with
`--episode-offset` and `--episode-stride`.
`run_q_policy_sample_shards.sh` assigns disjoint parent-grid episodes to
multiple policy processes and merges them by exact failure-mask hash.
`--trusted-parents` skips redundant verification inside each shard only for a
corpus already produced by `merge_seed_corpora.py`; generated frontier
networks are still exact-scored, and any sorting candidate is still
scalar-verified before it can be reported. This removes repeated validation
of tens of thousands of certified parents while using the A100's otherwise
idle memory and the host's available CPU cores.

The first deep-DQN and sharded rich-policy checkpoints produced 35
scalar-verified, mirror-novel two-failure genotypes. Exact repair is complete
for the first 14: their widened pivot shells add 16,896,600 mirrored
second-edit candidates, bringing cumulative pivot coverage to 268,323,300,
and their sensitivity-ranked top-16 sweeps add another 31,110,464 candidates.
All are negative. Inserting every sorting comparator around those first 14
basins yields 1,668 distinct, independently verified size-71 parents for the
next learned-policy feedback round. The following 21 novel sharded basins
raise that feedback corpus to 4,171 verified parents.

The next mean-pooled, attention-pooled, and online-DQN feedback waves brought
the closed-loop harvest to 173 checkpoint entries. Independent scalar
rescoring and exact-genotype deduplication reduce these to 160 distinct
two-failure, two-inversion networks; mirror canonicalization removes no
additional networks. Completing every one-comparator insertion around those
160 basins yields 17,933 distinct, independently verified size-71 parents.
The compact reproducible artifacts are
`candidates/n17_rl_closed_loop_novel_best2.json` and
`seeds/n17_rl_closed_loop_verified71_parents.json`.

The first closed-loop exact repair milestone covers all 160 learned basins.
The later 100-basin wave exhausts 119,882,700 mirrored second replacements
from 6,343 failure-mask-diverse pivots and 222,217,600
sensitivity-ranked top-16
candidates. The remaining 46 basins add 55,433,700 mirrored second
replacements from 2,933 pivots and 102,220,096 targeted candidates. All four
passes are negative, with every per-template GPU best independently
scalar-rescored. Including the first 14 learned basins, cumulative pivot
coverage is 443,639,700 candidates and cumulative learned-basin top-16
coverage is 355,548,160 candidates; these bounded neighborhoods do not imply
a global size-70 lower bound.

The completed attention-v1 feedback frontier contributes eight further
mirror-novel `(2,2)` basins and 959 new verified parents, raising the exact
learned corpus to 168 genotypes and its parent pool to 18,892. Their 512-pivot
shell checks another 9,676,800 mirrored second replacements, and their
targeted queue checks 17,777,408 candidates. Both are negative. Cumulative
learned-basin pivot and top-16 coverage are therefore 453,316,500 and
373,325,568 candidates, respectively.

Using the attention-v2 Q checkpoint, `build_q_guided_radius3.py` then fuses
the exact replacement rankings for those eight basins with learned
comparator values. Its 12-position, 16-action pools exactly cover 5,125,536
triple-action combinations without a record; all eight GPU bests remain
`(2,2)` under independent scalar verification.
The same attention-v2 policy covers another 90,792,093 exact triple-action
combinations over the preceding 160 learned basins. Those batches are also
negative, bringing learned Q-guided radius-three coverage to 95,917,629
combinations across all 168 basins. `run_q_guided_radius3_queue.sh` partitions
templates deterministically by shard index, allowing four GPU processes to
overlap per-template setup while preserving disjoint exact neighborhoods.

The completed rich-v3 cut-68 frontier adds 43 mirror-novel `(2,2)` basins,
and the 12,000-episode deep Double-DQN curriculum adds another five after
subtracting both the previous 168 and the rich-v3 result. The resulting exact
learned corpus contains 216 distinct genotypes. Exhaustive one-comparator
completion contributes 4,705 and 562 verified size-71 parents respectively,
raising the consolidated parent pool to 24,159 networks.

The corresponding pivot shells cover 51,124,500 and 6,048,000 mirrored
second replacements, while their sensitivity-ranked top-16 queues cover
95,553,568 and 11,110,880 candidates. All four searches are negative, and
all 48 per-template GPU bests independently scalar-rescore to `(2,2)`.
Cumulative learned-basin pivot and top-16 coverage are therefore 510,489,000
and 479,990,016 candidates. Attention-v2 Q values also guide exact
radius-three pools over these 48 basins: 20,141,347 rich-v3 combinations and
4,178,560 DQN combinations remain negative, bringing cumulative learned
Q-guided radius-three coverage to 120,237,536 combinations across 216
basins. These are bounded local neighborhoods, not a global size-70 lower
bound.

Moving the learned deletion boundary from cut 68 to cut 66 adds another 57
mirror-novel exact basins: 36 from rich-v2, nine from attention-v1, and 12
from the mean-pooled RL-feedback policy after sequential set subtraction.
The consolidated learned corpus now contains 273 distinct `(2,2)` genotypes.
Their exhaustive insertions contribute 6,605 verified size-71 networks,
raising the scalar-verified parent manifold to 30,764.

The cut-66 pivot shell evaluates 68,947,200 mirrored second replacements and
the complementary top-16 queue evaluates 126,664,032 candidates. Both are
negative, with all 57 per-template GPU bests independently scalar-rescored as
`(2,2)`. Cumulative learned-basin pivot and top-16 coverage consequently
reaches 579,436,200 and 606,654,048 candidates. Attention-v2 Q pools add
29,805,080 exact radius-three combinations over the same basins, also
negative, bringing cumulative learned Q-guided radius-three coverage to
150,042,616 combinations across all 273 basins.

The completed cut-64 attention-v1 and mean-pooled RL-feedback frontiers add
13 and 14 further mirror-novel `(2,2)` genotypes. The learned corpus therefore
reaches 300 distinct basins, whose latest 3,137 exhaustive insertions raise
the verified size-71 parent manifold to 33,901 networks. Their pivot and
top-16 queues evaluate 32,659,200 and 59,998,752 candidates without a record;
all 27 GPU bests again scalar-rescore to `(2,2)`. Cumulative learned-basin
pivot and top-16 coverage is now 612,095,400 and 666,652,800 candidates.
Attention-v2 Q pools close another 16,652,249 exact radius-three combinations,
bringing cumulative Q-guided radius-three coverage to 166,694,865
combinations over 300 basins.

The final rich-v2 cut-64 frontier contributes 38 more novel basins, and
replaying attention-v2 over the 6,226-parent incremental feedback set adds
another 40 after subtracting those 38. The closed-loop learned corpus reaches
378 exact `(2,2)` genotypes. Exhaustive completion of this 78-basin delta
produces 8,727 verified size-71 parents, for 42,628 total.

The delta's pivot shell covers 93,762,900 mirrored second replacements and
its top-16 queue covers 173,329,728 candidates. Both remain negative, with
all 78 best candidates independently scalar-rescored as `(2,2)`. Cumulative
learned-basin pivot and top-16 coverage reaches 705,858,300 and 839,982,528
candidates. The attention-v2 Q radius-three pass closes another 40,829,573
combinations, bringing cumulative Q-guided radius-three coverage to
207,524,438 combinations across all 378 basins.

The original 17,933-parent closed-loop attention-v2 sweep finishes with 39
additional mirror-novel basins after subtraction against the 378-basin
corpus. Their 4,328 verified insertions raise the learned corpus and parent
manifold to 417 and 46,956 respectively. Exact pivot and top-16 passes cover
47,174,400 and 86,664,864 candidates without a record, bringing their
cumulative learned-basin totals to 753,032,700 and 926,647,392. The matching
attention-v2 Q radius-three pass adds 23,576,336 negative combinations, for
231,100,774 cumulative Q-guided combinations across 417 basins.

Rich-v3 cut 66 and the 6,226-parent incremental attention-v3 replay complete
together and contribute 60 and 41 mutually novel basins. The learned corpus
therefore reaches 518 exact `(2,2)` genotypes; the 101-basin delta adds 11,375
verified insertions and raises the size-71 parent manifold to 58,331.
Its pivot and top-16 passes cover 120,714,300 and 224,439,776 negative
candidates, bringing cumulative learned-basin coverage to 873,747,000 and
1,151,087,168.

Both attention checkpoints rank exact radius-three pools for this delta.
Attention-v2 covers 54,620,092 combinations and attention-v3 covers
54,389,345. Their exact intersection contains 38,151,603 combinations, so the
two policies jointly cover 70,857,834 distinct replacements rather than the
sum of their raw counts. Neither finds a sorter and all 202 reported bests
scalar-rescore to `(2,2)`. Including that exact union, cumulative
Q-guided radius-three coverage reaches 301,958,608 source-indexed combinations
across 518 basins. `compare_q_guided_radius3.py` derives the intersection
directly from the per-position action sets. GPU status totals are intentionally
not used as neighborhood sizes: each standard queue template also scores its
source baseline and a final 131,072-candidate evolutionary batch. The
cumulative number removes v2/v3 overlap within each source; it does not claim
that equal resulting genotypes from different source basins have been
globally deduplicated.

Replaying attention-v2 over the 6,605 parents contributed at cut 66 finds 35
more mirror-novel, scalar-verified `(2,2)` basins. Their 4,015 independently
verified insertions are all new relative to the previous parent corpus, so
the closed-loop corpus reaches 553 basins and 62,346 valid size-71 parents.
The new pivot shell closes 42,336,000 mirrored second edits and the top-16
queue closes 77,776,160 candidates, both negative; their cumulative
learned-basin totals are 916,083,000 and 1,228,863,328.

Attention-v2 and attention-v3 cover 15,011,751 and 15,978,273 exact
radius-three combinations around those 35 basins. Their intersection is
7,362,404, leaving a 23,627,620-combination policy union; all 70 GPU bests
independently scalar-rescore to `(2,2)`. Cumulative source-indexed Q-guided
coverage is therefore 325,586,228 combinations across 553 basins, subject to
the same cross-source genotype-overlap caveat above.

The matching attention-v3 feedback frontier adds 33 more scalar-verified
`(2,2)` genotypes after subtraction against all 553 preceding basins. Its
3,794 independently verified insertions are also all new, raising the
closed-loop corpus to 586 basins and 66,140 valid size-71 parents. The pivot
and top-16 closures contribute 39,916,800 and 73,331,808 negative candidates;
cumulative learned-basin coverage reaches 955,999,800 and 1,302,195,136.

For these 33 basins, attention-v2 covers 14,823,341 exact radius-three
combinations and attention-v3 covers 15,318,566. Their 6,676,735-combination
intersection leaves a 23,465,172-combination union, including 8,641,831
v3-only combinations. All 66 reported GPU bests scalar-rescore to `(2,2)`,
bringing cumulative source-indexed Q-guided coverage to 349,051,400
combinations across 586 basins.

The original 17,933-parent closed-loop attention-v3 replay contributes 42
further mirror-novel `(2,2)` basins, and the cut-64 attention-v2 replay adds
14 after sequential subtraction against those 42 and the preceding 586.
Exhaustive insertion completion over the combined 56-basin delta produces
6,316 independently verified, previously unseen size-71 parents. The
closed-loop corpus therefore reaches 642 basins and 72,456 valid parents.

The delta's 3,584-pivot shell checks 67,737,600 mirrored second replacements,
while its sensitivity-ranked top-16 queue checks 124,441,856 candidates.
Both are negative and all 56 reported bests independently scalar-rescore to
`(2,2)`. Cumulative learned-basin pivot and top-16 coverage consequently
reaches 1,023,737,400 and 1,426,636,992 candidates.

Attention-v2 covers 27,284,595 exact radius-three combinations around the 56
new basins and attention-v3 covers 28,148,756. Their intersection contains
12,337,080 combinations, leaving a 43,096,271-combination policy union.
Neither policy finds a sorter, and all 112 GPU bests pass independent scalar
verification. Cumulative source-indexed Q-guided coverage is therefore
392,147,671 combinations across 642 basins, subject to the same cross-source
genotype-overlap caveat above.

The completed rich-v3 cut-64 frontier contains 61 further mirror-novel,
independently verified `(2,2)` genotypes after subtraction against all 642
preceding basins. Their 6,889 one-comparator completions are also disjoint
from the previous parent pool, raising the closed-loop corpus to 703 basins
and 79,345 exact-verified size-71 parents.

Global pivot deduplication retains 3,859 failure-mask-diverse first edits for
this wave. Their mirrored second-edit shell exhausts 72,935,100 candidates,
and the 61 top-16 neighborhoods exhaust another 135,552,736 intended edits.
Both searches are negative: the pivot best and all 61 targeted bests
independently rescore to `(2,2)`. Cumulative learned-basin pivot and top-16
coverage reaches 1,096,672,500 and 1,562,189,728 candidates.

Attention-v2 and attention-v3 respectively select 30,179,337 and 29,823,468
exact radius-three combinations around these 61 basins. Their intersection
contains 22,121,675 combinations, leaving a 37,881,130-combination union.
Neither finds a sorter, and all 122 GPU bests independently rescore to
`(2,2)`. Cumulative source-indexed Q-guided coverage is therefore 430,028,801
combinations across 703 basins. The 6,889-parent delta is queued for another
attention-v2/v3 feedback replay after the preceding incremental curricula.

The completed attention-v2 and attention-v3 replays over the earlier
8,727-parent feedback delta add 53 and 47 mutually novel `(2,2)` basins after
sequential subtraction against the 703-basin corpus. Their 11,251
independently verified insertions have no overlap with the preceding parent
pool, so the closed-loop corpus reaches 803 basins and 90,596 exact-verified
size-71 parents.

The combined 100-basin exact repair wave retains 6,359 globally distinct
failure-mask-diverse pivots. Its mirrored shell exhausts 120,185,100 second
edits and its top-16 neighborhoods exhaust 222,217,600 intended candidates.
Both passes are negative; the pivot best and all 100 targeted bests
independently rescore to `(2,2)`. Cumulative learned-basin pivot and top-16
coverage reaches 1,216,857,600 and 1,784,407,328 candidates.

Attention-v2 covers 55,271,709 exact radius-three combinations over the same
100 basins and attention-v3 covers 54,670,437. Their intersection contains
38,129,905 combinations, leaving a 71,812,241-combination union. Neither
finds a sorter and all 200 GPU bests independently rescore to `(2,2)`.
Cumulative source-indexed Q-guided coverage reaches 501,841,042 combinations
across 803 basins. The 11,251-parent delta is queued as another downstream
attention feedback curriculum.

The same attention-v2 and attention-v3 checkpoints also define exact
radius-four neighborhoods around the newest 100 basins. Twelve mutable
positions per source retain up to eight learned/exact-seeded alternatives.
The v2 pools contain 162,828,576 four-position replacements and the v3 pools
contain 160,287,072. `compare_q_guided_radius4.py` derives an exact
94,380,292-combination intersection directly from the source-indexed action
sets, leaving a 228,735,356-combination policy union. Both four-shard GPU
queues are negative, and all 200 saved winners independently agree under the
bit-parallel and scalar verifiers at `(2,2)`. The compact queue summaries
retain 175,935,876 and 173,394,372 raw evaluations; each is its exact pool
count plus 100 source baselines and 100 final 131,072-candidate evolutionary
batches. Those runner extras are excluded from the radius-four union.

Going one level deeper, a generic guided-radius enumerator now supports exact
radius-five search with the same GPU/scalar record checks. The two policies
re-rank ten mutable positions and retain up to six learned/exact-seeded
alternatives per position. Attention-v2 covers 172,670,400 five-position
replacements and attention-v3 covers 169,991,136. Their exact intersection is
86,950,598, so `compare_q_guided_radius5.py` reports a 255,710,938-combination
union. Both four-shard queues are negative and all 200 saved winners
independently rescore to `(2,2)`. Their compact summaries retain 185,777,700
and 183,098,436 raw evaluations respectively; as above, the additional
source baselines and evolutionary batches are excluded from exact coverage.

Attention-v4 warm-starts v3 on the newest 11,251 verified parents. Exact
suffix replay produces 877,578 transitions and deduplicates them to 19,640
reachable-state sets. A deterministic 5% state-level holdout raises
acceptable-action accuracy from the v3 baseline of 43.58% to 59.78%; epoch
36 wins the equal-accuracy tie with epoch 35 on lower validation loss.
`summarize_q_policy_training.py` preserves the split, all validation metrics,
and SHA-256 identities for the source/selected checkpoints and training
dataset without committing the 813 MB model.

The selected v4 checkpoint defines 174,236,832 radius-five replacements.
Exact three-policy inclusion-exclusion in
`compare_q_guided_policies.py` shows that 84,963,184 are new relative to the
entire v2/v3 union, raising the three-policy radius-five coverage to
340,674,122 source-indexed combinations. Its four-shard queue is negative;
all 100 winners independently rescore to `(2,2)`. The compact summary retains
187,344,132 raw evaluations, including the same baseline/evolution overhead
excluded from exact coverage above.

Replaying attention-v4 directly over the newest 11,251 verified parents does
not produce an online size-70 success, but its four local frontier shards
collect 402,713 distinct `(2,2)` masks before the merged archive retains the
best 32,768. Exact rescoring, mirror canonicalization, and subtraction against
the preceding 803-basin corpus leave 54 genuinely new `(2,2)` genotypes.
Exhaustive one-comparator completion produces 6,130 distinct size-71 parents;
every basin and parent passes the independent vector/scalar verifier. The
closed-loop corpus therefore reaches 857 basins and 96,726 verified parents.

Sensitivity ranking retains 3,437 failure-mask-diverse first-edit pivots for
the 54-basin delta. Their exact second-edit shell closes 32,479,650 mutations,
and the top-16 queues close another 119,997,504 intended candidates. Both
passes are negative: the pivot best and all 54 targeted winners independently
rescore to `(2,2)`. Cumulative learned-basin pivot and top-16 coverage reaches
1,249,337,250 and 1,904,404,832 intended candidates. The compact targeted
summary retains 127,075,500 raw GPU evaluations after including per-template
runner overhead; the pivot status analogously retains 65,097,246 raw
evaluations. Neither raw total is used as exact-neighborhood coverage.

Attention-v4 also defines a source-disjoint radius-five campaign over the 703
older members of the 803-basin corpus. The builder records the full source and
checkpoint hashes and explicitly excludes the newest 100-source corpus already
closed by the v2/v3/v4 union above. Ten Q-ranked positions with up to six
actions each produce 1,149,549,408 exact five-position mutations. All 703
four-shard queues are negative, and every saved winner independently agrees
under the bit-parallel and scalar verifiers at `(2,2)`. Adding this disjoint
source campaign to the newest-100 three-policy union raises source-indexed
radius-five coverage to 1,490,223,530 combinations across all 803 sources.
The compact older-source summary retains 1,241,693,727 raw evaluations,
including 703 baselines and 703 final 131,072-candidate evolutionary batches;
those extras are excluded from exact coverage.

The serialized feedback loop next replays both attention-v2 and attention-v3
over the 4,015 verified parents contributed by the earlier attention-v2
cut-66 wave. The v2 frontier adds 28 mirror-canonical `(2,2)` basins after
subtraction against all 857 preceding basins. Sequential subtraction makes
the 28 v3 survivors exclusive of both that corpus and the v2 additions. Their
3,295 and 3,286 independently verified one-comparator completions are likewise
disjoint, raising the consolidated corpus to 913 basins and 103,307 exact-
verified size-71 parents.

The 56-basin repair wave retains 3,584 failure-mask-diverse first edits. Their
exact second-edit shell closes 33,868,800 intended mutations, and the top-16
queues close another 124,441,856 intended candidates. Neither pass finds a
sorter. The pivot winner and all 56 targeted winners independently rescore to
`(2,2)`, raising cumulative learned-basin pivot and top-16 coverage to
1,283,206,050 and 2,028,846,688 intended candidates. The corresponding raw
GPU counters are 67,737,600 and 131,782,000 after mirrored inputs and
per-template runner overhead.

The following feedback job replays the same two policies over the disjoint
3,794-parent attention-v3 cut-66 contribution. Attention-v2 adds 29 new
canonical `(2,2)` basins and attention-v3 adds 21 more after sequential
subtraction against the now 942-member corpus. Exact one-comparator completion
contributes 3,329 and 2,585 disjoint valid parents. The resulting aggregate
contains 963 basins and 109,221 independently verified size-71 parents.

Its exact repair pass retains 3,200 diverse pivots and closes 30,240,000
intended second edits; 50 top-16 queues close a further 111,108,800 intended
candidates. Both are negative, the pivot winner and all 50 targeted winners
independently rescore to `(2,2)`, and cumulative pivot and top-16 coverage
rises to 1,313,446,050 and 2,139,955,488 intended candidates. The raw GPU
counters are 60,480,000 and 117,662,500 respectively.

Replaying both policies over the 6,889 rich-v3 cut-64 parents produces the
largest serialized feedback delta so far. Attention-v2 and attention-v3 each
add 48 mutually exclusive, mirror-canonical `(2,2)` basins under sequential
subtraction. Their 5,589 and 5,598 independently verified completions are all
new, raising the closed-loop corpus to 1,059 basins and 120,408 valid size-71
parents.

The 96-basin exact repair retains 6,064 diverse pivots and closes 57,304,800
intended second edits. Its top-16 queues close another 213,328,896 intended
candidates. Neither pass finds a sorter, and the pivot winner plus all 96
targeted winners independently rescore to `(2,2)`. Cumulative learned-basin
pivot and top-16 coverage therefore reaches 1,370,750,850 and 2,353,284,384
intended candidates. The corresponding raw GPU counters are 114,609,600 and
225,912,000.

The next serialized job replays attention-v2 and attention-v3 over the 11,251
parents contributed by the earlier post-703 feedback delta. Sequential exact
subtraction yields 53 v2-only and 52 v3-exclusive canonical `(2,2)` basins.
Their 5,934 and 5,942 verified one-comparator completions are all new, growing
the aggregate to 1,164 basins and 132,284 independently verified size-71
parents.

The 105-basin repair pass retains 6,691 diverse pivots and exhausts 63,229,950
intended second edits, followed by 233,328,480 intended top-16 candidates.
Both passes are negative; the pivot winner and all 105 targeted winners
independently rescore to `(2,2)`. Cumulative learned-basin pivot and top-16
coverage rises to 1,433,980,800 and 2,586,612,864 intended candidates. The
raw GPU counters are 126,459,900 and 247,091,250.

Replaying v2 and v3 over the 6,130 parents contributed by attention-v4 adds
44 and 49 sequentially exclusive canonical `(2,2)` basins. Their 5,145 and
5,539 independently verified completions raise the closed-loop aggregate to
1,257 basins and 142,968 unique size-71 parents.

The corresponding 93-basin repair retains 5,930 diverse pivots and exhausts
56,038,500 intended second edits plus 206,662,368 intended top-16 candidates.
Both passes are negative, and the pivot winner plus all 93 targeted winners
independently rescore to `(2,2)`. Cumulative learned-basin pivot and top-16
coverage therefore reaches 1,490,019,300 and 2,793,275,232 intended
candidates. The raw GPU counters are 112,077,000 and 218,852,250.

Validated attention-v4's replay over the same 6,130 parents contributes 45
further basins after subtraction against the complete 1,257-member v2/v3
aggregate. Exact completion adds 5,184 new valid parents, so the three-policy
closed loop reaches 1,302 canonical `(2,2)` basins and 148,152 independently
verified size-71 parents.

The v4-only repair retains 2,871 diverse pivots and closes 27,130,950 intended
second edits plus 99,997,920 intended top-16 candidates. Both passes are
negative, with the pivot winner and all 45 targeted winners independently
rescoring to `(2,2)`. Cumulative pivot and top-16 coverage reaches
1,517,150,250 and 2,893,273,152 intended candidates. The raw GPU counters are
54,261,900 and 105,896,250.

Top-16 coverage uses the GPU's `local_evaluated` neighborhood count, not the
larger queue-status total. For each basin it comprises 360 swaps and
relocations, 34,816 delete/insert repairs, and 2,187,000 two-position
replacements: 2,222,176 targeted candidates. A standard one-generation
status additionally includes the source and a 131,072-candidate evolutionary
batch. The compact summaries retain that raw status counter for run auditing,
but those extra evaluations are excluded from the exact-neighborhood totals
above.

`summarize_exact_queue.py` turns any completed per-template GPU queue into a
compact run summary and a deduplicated best-candidate corpus. It checks every
reported GPU score with both the bit-parallel and structurally independent
scalar verifiers before writing either artifact. For already scalar-verified
corpora, `merge_candidate_corpora.py --trusted-scalar-inputs` avoids repeating
the expensive scalar pass while retaining exact bit-parallel rescoring.
Likewise, `merge_seed_corpora.py --trusted-verified-inputs` skips a redundant
full-corpus pass only when all sorting-parent inputs already came from an
independently verified producer; its default continues to verify everything.
`--compact-output` keeps large machine-consumed parent pools on one line
instead of expanding every comparator into pretty-printed JSON. Together,
these options reduce subsequent 24,159-parent consolidations from a second
full scalar sweep to a few seconds without weakening the original
verification evidence.

`verify_vectorized_inputs` executes the structurally independent per-input
verifier over a NumPy array instead of running comparator loops in the Python
interpreter. `complete_candidate_insertions.py` uses it to cross-check every
generated parent against the exact bit-parallel scorer. On an n=17 size-71
network this reduces the independent verification time from about 1.20
seconds to 0.013 seconds on the local host while producing the same result.
The 4,015-parent cut-66 feedback wave consequently completes in 39 seconds
instead of spending many minutes in pure-Python scalar loops.
`extract_novel_frontier.py` uses the same independent verifier after exact
frontier filtering; the 32,768-entry rich-v3 cut-64 archive was scored,
deduplicated, and its 61 novel survivors independently checked in 42 seconds.

`rank_repair_positions.py` similarly caches the exact bit-parallel wire state
before every comparator. Each hypothetical replacement now replays only the
remaining suffix instead of rescoring the unchanged prefix. A 56-basin n=17
ranking completed in 466 seconds under concurrent learner load, versus 394
seconds for a 33-basin run with the previous full-network scorer: about 30%
less wall time per basin. Randomized equivalence checks and the verifier test
suite compare the cached-prefix path against full exact rescoring.
Multiprocess ranking reports each completed candidate immediately while
retaining deterministic candidate-index ordering in the final atomic output,
so long feedback waves expose trustworthy progress without publishing a
partial repair corpus.

The 6,226 verified parents newly contributed by attention-v1, rich-v3, and
deep DQN are also kept as a compact incremental feedback corpus.
`run_q_policy_attention_feedback_n17_a100.sh` accepts an arbitrary verified
parent filename, run label, shard count, and comma-separated prefix cuts. It
replays both attention-v2 and attention-v3 checkpoints over that delta, so
new basins can feed the Q policies without redundantly revisiting every older
parent. A nonempty policy-success corpus is immediately scalar-verified and
reported with a `Q-POLICY RECORD CANDIDATE FOUND` marker before the runner
exits with status 10.

The post-518, post-553, and post-642 replay contributions similarly merge to
a duplicate-free, independently verified 23,682-parent curriculum.
`run_q_policy_attention_v5_n17_a100.sh` warm-starts validated attention-v4 on
its deduplicated suffix-32 state sets for epochs 37 through 44, with a fresh
deterministic 5% holdout and automatic best-validation checkpoint selection.
`run_q_policy_attention_v5_feedback_n17_a100.sh` then replays that selected
checkpoint over an arbitrary verified parent corpus while retaining a larger
32,768-state frontier. Its A100 default is 16 deterministic shards: on the
23,682-parent v5 replay this raises measured throughput from about 15 to 26
episodes per second compared with four shards. Both stages are restart-safe.
The sampling mechanics live in
`run_q_policy_checkpoint_feedback_n17_a100.sh`, so a validated checkpoint or
ensemble can reuse the same verifier boundary and artifact layout.
`run_q_policy_attention_v5_v4_ensemble_feedback_n17_a100.sh` averages the
selected v5 and v4 action values for a separate consensus/diversity replay.

The v5 curriculum contains 1,847,196 replay transitions and 25,710 distinct
reachable-state sets. On its fixed 1,286-state holdout, acceptable-action
accuracy rises from the v4 baseline of 63.14% to 69.75%; epoch 43 is selected
ahead of epoch 44 because it has the higher primary validation metric.
`exact_results/n17_q_policy_attention_v5_training_summary.json` records the
dataset and checkpoint hashes, complete validation series, and source-model
identity without committing the 813 MB checkpoint.

Directly replaying that selected v5 checkpoint over all 23,682 feedback
parents does not produce a size-70 sorter, but the 16 shards populate the
full 32,768-state frontier and add 58 mirror-canonical `(2,2)` basins after
exact subtraction. Exhaustive one-comparator completion contributes 6,667
new, independently verified size-71 parents. The learned closed-loop
aggregates therefore reach 1,360 basins and 154,819 verified parents.

The 58-basin exact handoff retains 3,669 failure-mask-diverse first-edit
pivots and closes 34,672,050 intended second edits. Its top-16 queues close
another 128,886,208 intended candidates. Neither pass finds a sorter: the
pivot winner and all 58 targeted winners independently agree under the
bit-parallel and scalar verifiers at `(2,2)`. Cumulative learned-basin pivot
and top-16 coverage reaches 1,551,822,300 and 3,022,159,360 intended
candidates. The corresponding raw GPU counters are 69,344,100 and
136,488,500 after mirrored pivot evaluations and per-template runner
overhead.

Attention-v5 also ranks ten mutable positions and up to six replacement
actions per position for a radius-five pass over the same 58 new basins.
The source-disjoint queues exhaust 96,796,728 policy-restricted five-edit
combinations without finding a sorter; all 58 saved winners independently
rescore to `(2,2)`. This raises cumulative source-indexed Q-guided radius-five
coverage to 1,587,020,258 combinations across 861 learned basins. The compact
summary records 104,398,962 raw evaluations after including the source and
final evolutionary batch for each queue.

`gpu_search` also accepts `--radius6-centers` and
`--radius6-action-pools`. The generic learned-pool enumerator then changes
exactly six of the Q-ranked positions while retaining batched GPU scoring,
early record termination, and the existing independent-verifier boundary.
`run_q_guided_radius6_n17_a100.sh` builds the corresponding attention-policy
templates and `run_q_guided_radius6_queue.sh` provides a restart-safe,
shardable exact queue. The deep-campaign runner scalar-verifies every saved
winner and preserves the compact summary and GPU log before advancing to
online DQN.

The first attention-v5 radius-six campaign closes 468,505,296 exact
six-position mutations across the 58 post-1,302 basins without finding a
sorter. All 58 winners agree under the bit-parallel and scalar verifiers at
`(2,2)`. Its compact summary records 476,107,530 raw GPU evaluations after
including each source and final evolutionary batch.

The v5/v4 ensemble replay contributes a disjoint set of 58 mirror-canonical
`(2,2)` basins and 6,786 verified size-71 parents. The resulting closed-loop
aggregate contains 1,418 basins and 161,605 parents. Its exact handoff closes
34,747,650 intended pivot second edits and 128,886,208 intended top-16
two-edit candidates without a sorter. The GPU counters are 69,495,300 and
136,488,500 after mirrored pivots and queue overhead; all 58 targeted winners
and the pivot winner independently rescore to `(2,2)`. Cumulative pivot and
top-16 coverage is therefore 1,586,569,950 and 3,151,045,568 intended
candidates, respectively.

An online-DQN checkpoint at episode 2,000 contributes two further verified
`(2,2)` basins and 247 size-71 parents, raising the live aggregate to 1,420
basins and 161,852 parents. Its immediate feedback wave closes 1,209,600
intended pivot second edits and 4,444,352 intended top-16 pairs without a
record; all saved winners independently rescore to `(2,2)`. Cumulative pivot
and top-16 coverage reaches 1,587,779,550 and 3,155,489,920 intended
candidates.

The episode-6,000 checkpoint contributes six additional mirror-canonical
`(2,2)` basins and 791 independently verified size-71 parents. The persistent
closed-loop corpus therefore contains 1,426 basins and 162,643 parents. Its
381 Q-ranked pivots close 3,600,450 intended second edits, while the six
top-16 neighborhoods close 13,333,056 intended two-edit candidates; neither
search finds a sorter, and the pivot winner plus all six targeted winners
independently rescore to `(2,2)`. The GPU counters are 7,332,734 and
14,119,500 after mirrored pivots and queue overhead. Cumulative pivot and
top-16 coverage is now 1,591,380,000 and 3,168,822,976 intended candidates.

The completed 12,000-episode DQN run retains 8,535 distinct failure-mask
frontier entries and no direct completion. Seventeen entries reach `(2,2)`;
after canonicalization against the interim aggregate, ten are new. Their
1,168 independently verified size-71 completions raise the DQN aggregate to
1,436 basins and 163,811 parents. The final feedback wave closes 6,048,000
intended pivot second edits and 22,221,760 intended top-16 pairs without a
record. The corresponding GPU counters are 12,228,352 and 23,532,500, and
the pivot winner plus all ten targeted winners independently rescore to
`(2,2)`. Cumulative pivot and top-16 coverage is therefore 1,597,428,000 and
3,191,044,736 intended candidates.

Late-horizon validation selects DQN episode 9,600 rather than the terminal
checkpoint: both score 96.875% acceptable-action accuracy on the 128 cached
position-64-through-70 states, but episode 9,600 has loss 0.849603 versus
0.887217 at episode 12,000. The selected model's final exact queues close
19,595,520 radius-five and 97,977,600 radius-six combinations across the ten
new basins. Their raw counters are 20,906,250 and 99,288,330; every saved
winner independently agrees at `(2,2)`.

The 58 attention-v5 radius-six basins also receive a complete symbolic
follow-up over their ten Q-selected positions. CaDiCaL CEGIS performs 213
counterexample iterations in total, reaches at most 322 constrained inputs,
and proves all 58 arbitrary-comparator neighborhoods UNSAT. The consolidated
manifest binds the source corpus by SHA-256 and records `all_unsat`; no
candidate output is accepted or inferred from a missing worker artifact.

`run_n17_dqn_feedback_checkpoint.sh` makes those online checkpoints
repeatable. It waits for a saved episode milestone, filters the frontier to
its claimed two-failure entries before independent rescoring, and reuses the
normal harvest, parent-completion, aggregate, and exact-repair boundary.
Queued checkpoints stop automatically if any earlier campaign emits a record
marker.

`run_n17_dqn_interim_deep_q_campaign.sh` closes the deeper learned
neighborhoods for those interim basins after the online run ends. It merges
the episode-2,000 and episode-6,000 deltas, uses the final DQN checkpoint to
build radius-five and radius-six action pools, independently summarizes both
exact GPU queues, and then applies SAT/CEGIS with arbitrary comparators at the
ten Q-selected positions.

`run_q_policy_attention_feedback_queue_n17_a100.sh` serializes any number of
`PARENT_CORPUS:RUN_LABEL` jobs. Each underlying runner is restart-safe and
skips completed policy/cut artifacts, so long feedback curricula can resume
without detached PID wait chains or repeated parent traversals.

`run_n17_exact_repair_wave.sh` serializes the two complementary exact repair
passes for one learned corpus. It temporarily pauses active Q-policy samplers
and online DQN learners, runs the pivot shell and then the sensitivity-ranked
top-16 queue at full GPU throughput, and resumes exactly the processes it
paused through an exit trap. The wrapper acquires the shared GPU lock before
enumerating learners, so a queued exact job cannot pause the sampler that
owns the lock and deadlock both campaigns. The targeted queue is partitioned
deterministically by `template_index % TARGETED_SHARDS` (four shards by
default), so process startup and host-side scoring overlap without duplicating
candidate neighborhoods:

```bash
./run_n17_exact_repair_wave.sh \
  PIVOTS.json RANKED_TEMPLATES.json RUN_TAG \
  PIVOT_SEED TARGETED_SEED [TARGETED_SHARDS]
```

`run_n17_feedback_harvest_repair.sh` is the restart-safe closed-loop handoff
for a completed Q-policy frontier. It independently extracts novel
two-failure basins, completes all valid one-comparator insertions, merges both
verified aggregate corpora, builds the diverse pivot and top-16 templates,
and runs both exact GPU repair passes. A negative wave is finalized
automatically: the pivot winner is scalar-checked, every targeted winner is
cross-checked by both independent verifiers, compact summaries and
deduplicated best corpora are written under `exact_results/`, and both GPU
logs are preserved there. Empty novel frontiers terminate cleanly without
creating meaningless repair jobs.

Other short exact GPU commands can be isolated from the live policy and DQN
processes with `run_with_paused_learners.sh COMMAND [ARG ...]`. The wrapper
records only learners that were active, stops them for the child command, and
resumes that exact set through an exit trap. It and
`run_n17_exact_repair_wave.sh` share an exclusive A100 lock, allowing CPU
harvest/ranking and a queued deep GPU neighborhood to overlap safely while
serializing the exact GPU phases themselves.

`run_q_suffix_dqn_deep_n17_a100.sh` complements those offline policies with
an online Double-DQN curriculum restricted to prefix cuts 64 through 69. It
warm-starts the broader record-horizon learner but resets exploration and
replay, so credit assignment focuses on redesigning the final one-to-seven
comparators around the observed two-failure basins instead of repeatedly
sampling much longer suffixes from cut 48.

`run_q_suffix_dqn_attention_v5_feedback_n17_a100.sh` starts a new online
lineage directly from the selected attention-v5 policy. Its replay is seeded
at cut 64 from the deduplicated attention-v5 demonstration dataset, avoiding
a fresh traversal of every binary input through every parent prefix. The
128 distinct late states occupy 320,000 logical replay slots through shared
transition references, retaining the demonstration weight without duplicating
their state arrays. The
caller-supplied verified feedback-parent delta still defines the online
curriculum. The learner then combines
parent commutations, deletions, replacements, inversion-potential shaping,
exact terminal failure scores, Double-DQN targets, and rollout-return anchors
at the strict size-70 horizon. Epsilon exploration is restricted to the
current policy's top 16 effective actions, retaining stochastic coverage
without spending one fifth of the online trajectory steps on uniformly random
comparators. `q_suffix_dqn.py --trusted-parents` avoids rechecking only
explicitly certified inputs; the default verifier boundary is unchanged.
After the DQN frontier handoff, the deep-campaign runner feeds any novel
two-failure basins back through the final online checkpoint's exact
radius-five and radius-six action pools, then independently verifies and
archives both queues before terminating.
The interim episode-2,000/6,000 handoff contains eight distinct `(2,2)`
basins. Its final-checkpoint radius-five queue evaluates 16,235,112
candidates and its radius-six queue evaluates 76,491,336; all sixteen saved
winners independently scalar-verify at `(2,2)`, with no sorter.

`run_n17_attention_ensemble_multicut_campaign.sh` is an offline
Q-policy handoff. It replays the v5/v4
ensemble at cuts 67 through 64 over the 6,786 newly verified ensemble
parents, merges the four failure-mask frontiers, and performs one novel-basin
harvest and exact radius-two wave. Each GPU phase uses the shared learner
pause and A100 lock, and an existing record marker prevents queued work from
continuing after a success.

The completed multicut replay contributes 55 new mirror-canonical `(2,2)`
basins and 6,445 independently verified size-71 insertion parents, bringing
the accumulated learned corpora to 1,491 basins and 170,256 parents. Its
exact pivot pass evaluates 66,099,052 candidates and its 55 targeted
top-16 passes evaluate another 129,428,750. The saved pivot winner and all
55 targeted winners independently scalar-verify at `(2,2)`; no size-70
sorter is present.

`build_q_guided_radius3.py` can rank positions and replacement pools with the
same normalized heterogeneous checkpoint ensemble used by policy sampling.
`run_n17_multicut_ensemble_deep_repair.sh` applies attention-v5,
attention-v4, and the late-horizon Double-DQN jointly to the 55 multicut
basins, then runs exact radius-five, radius-six, and SAT/CEGIS repair. This
tests larger learned neighborhoods that the radius-two handoff does not
cover.
The completed radius-five ensemble pass evaluates 101,545,719 candidates.
All 55 saved winners independently bit-parallel- and scalar-verify at
`(2,2)`; no size-70 sorter is present. The radius-six pass evaluates another
466,361,079 candidates; all 55 of its winners also independently
bit-parallel- and scalar-verify at `(2,2)`. Its SAT/CEGIS stage remains an
independent continuation of the same checkpoint ensemble and basin corpus.

`q_policy_search.py sample` also supports scale-robust heterogeneous
ensembles. `--ensemble-normalization zscore` normalizes each checkpoint over
the available actions for the current state before averaging, so a
Bellman-trained DQN cannot dominate an imitation checkpoint merely because
its numerical Q scale is wider. A nonnegative
`--ensemble-disagreement-weight` adds an optimistic cross-policy standard
deviation bonus. The queued
`run_n17_attention_dqn_ensemble_multicut_campaign.sh` combines attention-v5,
attention-v4, and the final online DQN, widens the beam to 128 by 12 actions,
uses eight memory-safe A100 shards, and varies that exploration bonus across
cuts 67 through 64. Its verified parent corpus joins the ensemble replay
delta with the episode-2,000,
episode-6,000, and final DQN feedback deltas before the usual deduplicated
frontier harvest and exact repair boundary.
The completed four-cut sampler retains 32,768 terminal genotypes over 21,804
failure masks. Independent rescoring and mirror canonicalization identify 223
new `(2,2)` basins; separate local bit-parallel and scalar enumeration
reproduce every score. Exhaustive one-comparator insertion produces 26,106
verified size-71 parents. The accumulated learned corpora therefore contain
1,714 basins and 196,362 verified parents before this wave's exact repair.
The 223-basin sensitivity ranking yields 14,138 diverse first-edit pivots.
Including mirror orientations, their exact second-edit scan evaluates
267,208,200 networks; its saved winner independently bit-parallel- and
scalar-verifies at `(2,2)`, with no size-70 sorter. The complementary
top-16 two-position queues evaluate 524,774,750 candidates across all 223
basins. Every saved winner scalar-verifies at `(2,2)` remotely and
independently bit-parallel- and scalar-verifies locally; no sorter is present.

Both the beam sampler and online Double-DQN support
`--frontier-per-mask`. A value of four retains up to four distinct network
genotypes for the same exact failure mask instead of allowing one arbitrary
representative to erase the others. Merging still enforces the global
32,768-candidate limit, so the extra structural diversity reaches exact
repair without unbounded frontier growth.
`--beam-genotypes-per-state` extends the same idea inside one rollout. The
default remains one Bellman-best path per exact reachable-state set; setting
it to two preserves an alternate comparator genotype for that state before
the global beam-width truncation. This deliberately trades a small amount of
state coverage for local structural diversity in later feedback rounds.
`--beam-actions-per-policy` also adds a bounded union of the actions preferred
by each individual checkpoint to the actions preferred by their ensemble
score. Every resulting path is still ranked by the combined normalized
Q-value. This prevents a high-confidence proposal from one attention or
Double-DQN member from disappearing solely because the other policies average
it away. The attention-v6 feedback campaign uses two such actions per member
across the new v6, stable v5/v4, and late-horizon Double-DQN checkpoints.
The Q-guided exact-repair template builder applies the same principle at a
smaller action budget: it reserves one effective replacement and one mutable
late-network position preferred by each checkpoint before filling the
remaining pool from the normalized ensemble ranking.

`merge_q_policy_datasets.py` supports the next closed-loop training round
without rebuilding every historical trajectory. It deduplicates inputs by
the exact reachable-state bytes, unions every demonstrated acceptable action,
retains the action and return from the shortest known continuation, and
preserves transition-count provenance. This lets a new attention checkpoint
combine the stable attention-v5 dataset with demonstrations generated only
from newly verified feedback-parent deltas.

`run_n17_attention_v6_closed_loop_campaign.sh` applies that incremental
update after the heterogeneous ensemble campaign. It builds demonstrations
only for the accumulated attention/DQN feedback parents, merges them with
the attention-v5 state corpus, fine-tunes through epoch 64 with a held-out
acceptable-action checkpoint, and replays a 128-by-12 beam at cuts 67, 65,
and 64. Demonstration construction batches lexicographically adjacent
networks and exactly reuses their common-prefix states, which is especially
effective for related one-comparator insertion parents. Because the merged
parent corpus is already emitted by the independent exact-verification
pipeline, replay trusts that handoff instead of scoring all 41,543 sorters
yet again. Sampling treats v6, v5, v4, and the late-horizon Double-DQN as
heterogeneous experts, preserving two individually preferred actions from
each model and varying the disagreement bonus by cut. The three cuts also
use zero, low, and medium weights for the thesis inversion potential as an
exact dense shaping term on the learned Q-beam ranking. Ensemble and
per-expert top-k choices are masked to comparators that exactly change the
current reachable-state set, preventing high-scoring no-ops from exhausting
an expansion. Inference stages checkpoint archives on CPU and moves only
model weights to CUDA, so saved optimizer states no longer consume sampler
GPU memory. Large n=17 shards checkpoint their observational frontier every
256 episodes rather than repeatedly serializing it every 64; final outputs
remain atomic. Novel basins pass
through the standard pivot/top-16 repair, new attention-v6 radius-five and
radius-six exact queues, and a final arbitrary-comparator SAT/CEGIS boundary.

The attention-v6 replay expands 41,543 verified parents into 3,240,354
suffix transitions and 24,002 unique states. Merging those with the
attention-v5 corpus yields 31,848 unique states representing 5,087,550
original transitions. The held-out acceptable-action accuracy rises from
`0.6972` at the transferred epoch-43 baseline to `0.7399` at the selected
epoch-63 checkpoint. `n17_q_policy_attention_v6_training_summary.json`
records the full validation trace plus SHA-256 hashes for the dataset,
selected checkpoint, source checkpoint, and training log.

`run_n17_dqn_v6_closed_loop_campaign.sh` keeps that feedback loop open. It
waits for the attention-v6 checkpoint, merged replay dataset, and verified
aggregate parents rather than waiting for the independent SAT queue to
finish. It then launches a new late-horizon Double-DQN curriculum with
four copies of genuine online transitions to rebalance the demonstration
anchors, outcome-prioritized replay for trajectories reaching at most four
failures, four-genotype failure-mask portfolios, and sends its novel two-failure
frontier through the same verified-parent harvest and exact radius-two
repair boundary.

`evaluate_q_policy_checkpoint.py` adds a reproducible validation and atomic
promotion boundary for online checkpoints. The accompanying
`run_n17_dqn_late_validation_watcher.sh` evaluates every 500 episodes on the
128 cached demonstration states at positions 64 through 70 and retains the
checkpoint that lexicographically maximizes acceptable-action accuracy and
then minimizes loss. This distinguishes intentional late-horizon
specialization from global imitation drift. The final DQN exact queues,
interim deep-Q repair, and heterogeneous attention/DQN ensemble prefer that
promoted checkpoint while retaining `latest.pt` as a restart-safe fallback.

The fixed-horizon guard also corrects an inherited archival bug: unsuccessful
one-deletion probes from a length-70 rollout are length 69 and no longer enter
the size-70 frontier. Auditing the older deep-DQN artifact found and removed
769 such entries while preserving the original mixed-length file remotely;
all 10,012 retained entries were exactly rescored as invalid size-70 networks,
with best objective `(2,2)`. The before/after hashes and counts are in
`exact_results/n17_q_suffix_dqn_deep_frontier_fixed_horizon_manifest.json`.
