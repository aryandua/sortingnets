# Sorting network thesis replication results

The independent CPU verifier accepted all seven networks printed in the thesis appendix. Fresh training reached the thesis comparator targets at every width from 4 through 14. The first 51-comparator width-14 sorter had depth 11, one layer below the thesis appendix network. In the matched width-14 CUDA benchmark, compact simulation plus matrix pooling and fused Adam reached 343 updates per second and used 194 MiB of peak allocated GPU memory. The archived encoder reached 159 updates per second and used 2,391 MiB with the same DQN update. [Thesis PDF](https://apps.cs.utexas.edu/apps/sites/default/files/tech_reports/Using_Deep_RL_to_Discover_Sorting_Networks___Aryan_Dua%20Honors_Thesis.pdf)

## Appendix and published network verification

The standalone verifier encodes a distinct binary input at every bit position, applies each comparator with AND and OR, and scans every adjacent wire pair for an inversion. Depth is the earliest legal parallel schedule that preserves comparator order along each wire.

| Width | Appendix figure | Comparators | Depth | Binary inputs checked | Failures |
|---:|---:|---:|---:|---:|---:|
| 7 | 11 | 16 | 8 | 128 | 0 |
| 8 | 12 | 19 | 7 | 256 | 0 |
| 9 | 13 | 25 | 8 | 512 | 0 |
| 10 | 14 | 29 | 9 | 1,024 | 0 |
| 11 | 15 | 35 | 12 | 2,048 | 0 |
| 12 | 16 | 39 | 10 | 4,096 | 0 |
| 14 | 17 | 51 | 12 | 16,384 | 0 |

The appendix omits the 13-input comparator list even though Section 4.4 reports 45 comparators. The independently transcribed width-14 published network from Knuth's Green construction verified on all 16,384 inputs at 51 comparators and depth 10. Its first seven scheduled layers contain 40 comparators. The thesis does not print the exact layered comparator list used for its completion experiment, so this reconstruction is the completion reference. [Knuth, Volume 3, Section 5.3.4, p. 227](https://www.pearson.de/media/muster/ext/9780133488838.pdf#page=5)

## Training protocol

The reference encodes all binary inputs, applies comparators via a transition lookup, and de-duplicates the output states. It uses 512-dimensional mean-pooled token embeddings and two 512-unit ReLU layers. The loss is mean squared error against the target network's maximum next-state Q-value, with bootstrapping omitted at terminal transitions. Section 4 supplies the replay sizes, episode caps, Adam learning rate, discount, target synchronization interval, batch size, warm-up, and epsilon schedule.

The thesis omits numerical sparse-reward values and seeds. The archived environment uses a step penalty of 1 and a terminal bonus of 2, adopted here. The replication seed is 1729. The implementation uses uniform random actions through 10,000 warm-up transitions and samples replay uniformly without replacement. It treats the episode cap as terminal and measures the epsilon schedule in environment steps from the start. The archived trainer uses Double DQN, smooth L1 loss and gradient clipping, and its checked-in entry point has a different buffer and schedule. Historical end-to-end training timing would therefore conflate changes to the algorithm and workload. The measured historical comparison isolates the archived forward method under the fresh reference update, with identical initialization, transitions, minibatches and optimizer settings. With those weights and inputs, the archived forward adapter matches the reference logits, loss, gradients, and one Adam update in the compatibility check.

## Profiling and measured performance

The width-12 CPU profile captured 200 DQN updates after the 10,000-step warm-up. The reference spent 3.74 seconds in padded embedding and summation. Embedding-bag pooling used 0.52 seconds for the corresponding work in the optimized profile. Adam became a larger part of the optimized CPU update. With matched width-14 batches, the CPU reference achieved 14.3 updates per second, embedding-bag pooling achieved 66.7, and embedding-bag pooling with fused Adam achieved 98.5.

The Vast benchmark used an NVIDIA RTX 6000 Ada Generation, driver 615.71.09, PyTorch 2.9.1+cu128, CUDA 12.8 and Python 3.12.16. Each width-14 trial used the same 5,125-transition corpus, seed 7789, 32 transitions per batch, 15 untimed updates and 100 timed updates per repeat. The table gives medians across three repeats and the maximum CUDA memory reported by PyTorch during the measured updates. The reference simulator uses CUDA, while the optimized simulation runs on the Vast host CPU and keeps the model on CUDA. Its throughput includes each terminal check. The historical row measures the archival encoder within the fresh reference simulator and update.

| Width-14 backend | Simulator transitions/s | DQN updates/s | Peak allocated MiB | Peak reserved MiB |
|---|---:|---:|---:|---:|
| Archived encoder under reference update | 10,771 | 159.0 | 2,390.8 | 8,904.0 |
| Fresh padded reference | 11,172 | 202.2 | 1,397.6 | 4,700.0 |
| Compact simulator and embedding-bag pooling | 49,092 | 310.6 | 227.9 | 318.0 |
| Embedding-bag pooling and fused Adam | 55,429 | 319.6 | 227.9 | 352.0 |
| Matrix pooling and fused Adam | 54,232 | 343.1 | 194.4 | 296.0 |

Relative to the fresh reference, the matrix variant ran 1.70× as many DQN updates per second and used 86% less peak allocated memory on this corpus. Relative to the archived encoder, it ran 2.16× as many and used 92% less. These rates measure fixed work, so time to a discovery is measured separately. The replay recipe, per-repeat memory, commands, software versions, and `nvidia-smi` checks are saved under `results/`. The fresh reference run retained a second, unused transition table during timing, adding about 11.5 MiB to its raw peak allocation. The reference run’s measured 1,397.6 MiB is shown in the table.

### End-to-end CUDA trial at width 5

Both runs used seed 1729 and first verified the same nine-comparator, depth-six network at episode 783 and transition 21,704. The optimized path used compact CPU states and embedding-bag pooling with the same Adam settings as the reference. It reached verification 9.5 seconds sooner in this pair of trials.

| Backend | Environment transitions/s | Updates/s | Peak allocated MiB | Active seconds to verified target |
|---|---:|---:|---:|---:|
| Fresh reference | 686.9 | 370.4 | 34.7 | 31.60 |
| Optimized | 982.9 | 530.1 | 29.8 | 22.08 |

### GPU coordination

All matched benchmarks began on an idle GPU. The width-14 training job yielded to the main chat in its earlier slices and resumed from the same checkpoints. After the user authorized more liberal CUDA use, training for widths 12 and 13 ran alongside width 14. Elapsed times for those runs include shared GPU conditions. The experimental width-14 CPU continuation switched to embedding-bag pooling after a full-size reference check. Its two-thread CPU benchmark measured 81.2 updates/s with embedding-bag pooling and 57.0 with matrix pooling.

## Evaluation protocols and initial smoke results

Greedy inference is used for fixed-prefix and published-network completion, where the thesis does not specify an exploration rate. The zero-shot rollout cap follows the training cap of the destination width. The evaluator records each comparator list, validity, depth, and a counterexample upon failure. Commuting disjoint prefixes reduce the width-14 sweep to 5,278 greedy suffix rollouts. All 8,281 ordered comparator lists still undergo the independent check, and the early checkpoint’s full records match the unshared rollout procedure byte for byte. The controlled published-prefix test reproduces the verified 51-comparator construction when supplied its known suffix through a test policy.

As a diagnostic, the 53-episode width-14 CPU policy solved zero fixed prefixes, failed to complete the published prefix, and solved 117 of 1,000 zero-shot rollouts. It produced a valid sorter at widths 4–12. The three thesis comparisons use the separately scheduled 70,000-episode policy, and the published-prefix test repeats at 100,000, 125,000, and 150,000 episodes.

## Saved training checkpoints

All replication rows use seed 1729. Counts and depths come from the standalone verifier. Section 4.4 reports approximate first-target episodes and wall times. Replication seconds measure active training and exclude gaps between slices. The matched CUDA trials above control the workload and GPU access.

| Width | Device | Thesis target | Thesis episode and wall time | Total episodes | Environment transitions | Best verified count | Depth | First target, active seconds |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | CPU | 5 | — | 340 | 4,751 | 5 | 3 | 0.10 |
| 5 | CPU | 9 | — | 784 | 21,704 | 9 | 6 | 17.23 |
| 6 | CPU | 12 | — | 26,217 | 767,728 | 12 | 6 | 1373.91 |
| 7 | CPU | 16 | 5,330 · <4 min | 23,348 | 907,635 | 16 | 8 | 1587.98 |
| 8 | CPU | 19 | 26,360 · 29 min | 21,973 | 1,060,921 | 19 | 6 | 3511.10 |
| 9 | CPU | 25 | 31,650 · 39 min | 32,556 | 1,638,183 | 25 | 9 | 6770.52 |
| 10 | CPU | 29 | 29,580 · 43 min | 30,382 | 1,793,050 | 29 | 8 | 8654.40 |
| 11 | CPU | 35 | 27,540 · 1 h 12 min | 31,064 | 2,052,350 | 35 | 11 | 10645.38 |
| 12 | CPU | 39 | 25,680 · 2 h 18 min | 28,935 | 2,149,064 | 39 | 10 | 13859.44 |
| 12 | CUDA | 39 | 25,680 · 2 h 18 min | 27,896 | 2,101,742 | 39 | 10 | 8667.66 |
| 13 | CPU | 45 | 48,420 · 8 h 48 min | 3,153 | 623,255 | 111 | 42 | — |
| 13 | CUDA | 45 | 48,420 · 8 h 48 min | 55,967 | 4,682,244 | 45 | 10 | 18490.96 |
| 14 | CPU | 51 | 68,360 · 26 h 01 min | 53 | 21,521 | 249 | 91 | — |
| 14 | CUDA | 51 | 68,360 · 26 h 01 min | 150,000 | 11,016,194 | 51 | 11 | 26671.77 |
| 14 | CPU, from CUDA checkpoint | 51 | 68,360 · 26 h 01 min | 1,722 | 489,410 | 156 | 53 | — |

The convergence plot uses saved CPU checkpoints for widths 7–11 and CUDA checkpoints for widths 12–14. It normalizes the comparator count by the thesis target. [Training convergence plot](results/training-progress.png)

The Figure 9 comparison groups sampled episode return, episode length, and mean selected-action Q-value into 500-episode bins. The best verified comparator count is plotted at each improvement event. Returns generally improved as episodes shortened, while selected-action Q-values became more negative. [Training signals for widths 10–14](results/training-signals.png)

The width-4 target was found during the random warm-up. A dash in the last column means the run had yet to verify its thesis target.

The CUDA width-12 run peaked at 69.7 MiB allocated and 96.0 MiB reserved across the saved sessions. At episode 27,896 and transition 2,101,742, it verified its first 39-comparator sorter at depth 10 on all 4,096 binary inputs. [First verified CUDA width-12 target](results/gpu/train-n12/first-target.json)

The CUDA width-13 run peaked at 112.3 MiB allocated and 126.0 MiB reserved across the saved sessions. At episode 55,967 and transition 4,682,244, it verified its first 45-comparator sorter at depth 10 on all 8,192 binary inputs. [First verified CUDA width-13 target](results/gpu/train-n13/first-target.json)

The CUDA width-14 run peaked at 194.7 MiB allocated and 226.0 MiB reserved across the saved sessions. At episode 68,465 and transition 6,765,724, it verified its first 51-comparator sorter at depth 11 on all 16,384 binary inputs. [First verified CUDA width-14 target](results/gpu/train-n14/first-target.json)

The width-14 run finished at its 150,000-episode endpoint after 11,016,194 transitions and 44,040.05 active seconds. [Final training summary](results/gpu/train-n14/completed-summary.json)

## Results from the thesis evaluation checkpoints

The evaluator used seed 177 and independently checked each comparator list. Result files include the commands, policy configuration, and software versions.

CPU embedding-bag and CUDA matrix inference gave identical comparator records for 9,280 of 9,282 rollouts. Both differences were in the fixed-prefix test, which had 6,843 valid CPU completions and 6,841 valid CUDA completions. [Backend comparison](results/transfer-cuda/comparison.json)

### Fixed prefixes at 70,000 episodes

The thesis reports 138 distinct networks with 51 comparators. It leaves the convention for equivalent lists unspecified.

| Metric | Thesis | Replication |
|---|---:|---:|
| Valid completions | 8,271 of 8,281 (99.88%) | 6,843 of 8,281 (82.63%) |
| Distinct ordered lists with 51 comparators | — | 166 |
| Distinct layer schedules with 51 comparators | — | 17 |

[Full fixed-prefix summary](results/transfer/70000-fixed-prefix/summary.json) · [Size distribution of verified completions](results/fixed-prefix-completions.png)

### Published-network completion

The supplied seven-layer prefix contains 40 comparators. The thesis reports an exact 51-comparator completion at 70,000 episodes and no 51-comparator completion at later checkpoints. The independent check tests network validity and equivalence under exchanges of commuting comparators.

| Policy episode | Verified completion | Total comparators | Depth | Same as source |
|---:|---|---:|---:|---|
| [70,000](results/transfer/70000-published/summary.json) | Yes | 52 | 13 | No |
| [100,000](results/transfer/100000-published/summary.json) | Yes | 52 | 13 | No |
| [125,000](results/transfer/125000-published/summary.json) | Yes | 54 | 13 | No |
| [150,000](results/transfer/150000-published/summary.json) | Yes | 52 | 12 | No |

### Zero-shot transfer at 70,000 episodes

Section 4.5.3 does not name an evaluation checkpoint. The main comparison uses the 70,000-episode policy from the other Section 4.5 tests. The frozen policy solved 117 of 1,000 (11.70%) of the rollouts. [Full zero-shot summary](results/transfer/70000-zero-shot/summary.json)

| Width | Valid rollouts | Thesis best count | Replicated best count | Depth | Exploration rate |
|---:|---:|---:|---:|---:|---:|
| 4 | 73 / 100 | — | 9 | 9 | 0.25 |
| 5 | 34 / 100 | 9 | 42 | 41 | 0.15 |
| 6 | 8 / 100 | 13 | 76 | 66 | 0.2 |
| 7 | 2 / 100 | 16 | 96 | 74 | 0.25 |
| 8 | 0 / 100 | 22 | — | — | — |
| 9 | 0 / 100 | 27 | — | — | — |
| 10 | 0 / 100 | 34 | — | — | — |
| 11 | 0 / 100 | 40 | — | — | — |
| 12 | 0 / 100 | 44 | — | — | — |
| 13 | 0 / 100 | 47 | — | — | — |

### Zero-shot transfer at 150,000 episodes

The same zero-shot protocol was repeated at the thesis’s 150,000-episode training endpoint to check the unspecified checkpoint choice. The frozen policy solved 124 of 1,000 (12.40%) of the rollouts. [Full zero-shot summary](results/transfer/150000-zero-shot/summary.json)

| Width | Valid rollouts | Thesis best count | Replicated best count | Depth | Exploration rate |
|---:|---:|---:|---:|---:|---:|
| 4 | 76 / 100 | — | 6 | 4 | 0.2 |
| 5 | 35 / 100 | 9 | 39 | 38 | 0.15 |
| 6 | 9 / 100 | 13 | 56 | 48 | 0.2 |
| 7 | 4 / 100 | 16 | 102 | 79 | 0.25 |
| 8 | 0 / 100 | 22 | — | — | — |
| 9 | 0 / 100 | 27 | — | — | — |
| 10 | 0 / 100 | 34 | — | — | — |
| 11 | 0 / 100 | 40 | — | — | — |
| 12 | 0 / 100 | 44 | — | — | — |
| 13 | 0 / 100 | 47 | — | — | — |
