# Sorting network thesis replication

The project implements the experiments from Aryan Dua's *Using Deep RL to Discover Sorting Networks* at widths 4–14. The archived comparator lists and each new candidate are checked by an independent exhaustive zero-one verifier. Training uses the Bellman target and squared loss specified in the thesis. [University record](https://apps.cs.utexas.edu/apps/tech-reports/208015) · [Thesis PDF](https://apps.cs.utexas.edu/apps/sites/default/files/tech_reports/Using_Deep_RL_to_Discover_Sorting_Networks___Aryan_Dua%20Honors_Thesis.pdf)

## Setup and correctness

Run the commands from this directory with Python 3.12. The measured CPU environment used PyTorch 2.15.0 and NumPy 2.5.5 on macOS ARM64. Vast used PyTorch 2.9.1+cu128 and NumPy 2.5.4 on Linux x86-64. Install PyTorch and NumPy for the intended device. Install Matplotlib if you want to regenerate the figures. The verifier uses Python's standard library.

```sh
export PYTHONDONTWRITEBYTECODE=1
python verify.py data/appendix.json data/knuth-green-14.json
python verify.py results/reproduced-comparators.json
python tools/audit_evaluations.py results/transfer/*/ results/transfer-cuda/*/
python check.py --optimized
python check.py --optimized --fused-adam --matrix-pool --full-size
python check.py --historical-module historical/deepq_n.py
```

`check.py` compares the reference transition and verifier against explicit enumeration, checks a hand-computed target, and compares transition states, terminal flags, Q-values, greedy actions, losses, gradients and four optimizer steps. The optimized simulator stores 32-bit CPU tokens and reuses the state when a comparator has no effect. Embedding-bag pooling avoids the three-dimensional padded embedding tensor. Matrix pooling uses a per-example token membership matrix and a matrix multiply. Both encoders share the reference model's parameters.

## Training and checkpoints

```sh
python train.py --width 7 --seed 1729 --device cpu --backend optimized \
  --fused-adam --seconds 240 --output runs/n7-example
python train.py --width 7 --seed 1729 --device cpu --backend optimized \
  --fused-adam --seconds 240 --output runs/n7-example --resume
```

Omit `--seconds` and `--max-steps` to stop at the first verified thesis target for widths 4–13 or at episode 150,000 for width 14. `latest.pt` stores the optimizer, replay buffer, random streams, network parameters, and current episode. The runner saves a checkpoint at the end of each time slice, on SIGINT or SIGTERM after the current update, and at the configured episode interval. Supply the same seed, configuration, backend and output directory to resume. `--switch-pooling` permits changing only the optimized mean-pooling implementation when resuming a checkpoint across devices. The default width-14 policy snapshots are episodes 70,000, 100,000, 125,000 and 150,000.

Training logs record the resolved config and versions, sessions, progress, improvements, and the first independently verified target. `elapsed_seconds` reports cumulative active run time. `wall_seconds_to_verified` includes time between sessions for runs created with the timestamped format. CUDA peak allocation and reservation come from PyTorch; the run's device and the idle checks are recorded separately.

## Section 4.5 evaluations

```sh
policy=results/gpu/train-n14/policy-70000.pt
python evaluate.py fixed-prefix --checkpoint "$policy" \
  --pooling embedding-bag --seed 177 --output runs/fixed-prefix
python evaluate.py published --checkpoint "$policy" \
  --published data/knuth-green-14.json --pooling embedding-bag --seed 177 --output runs/published
python evaluate.py zero-shot --checkpoint "$policy" \
  --pooling embedding-bag --seed 177 --output runs/zero-shot
```

The fixed-prefix experiment evaluates all 8,281 ordered pairs, including repetitions, with up to 100 added comparators per pair. It reuses greedy suffixes for commuting disjoint prefixes and exhaustively verifies each ordered comparator list. On CPU, select `--pooling embedding-bag` when evaluating a policy trained with CUDA matrix pooling. Published-network completion supplies the first seven layers and checks whether the resulting comparator sequence equals the published network up to commuting disjoint comparators. The source network removes the last two wires from Green's width-16 diagram, following the instruction in Knuth's text, and uses the earliest legal schedule. Zero-shot evaluation uses the five published exploration rates and 20 episodes per width-and-rate combination. The small environments bind their comparator pairs to the width-14 output indices and mask the others. See the report for snapshot availability and protocol details. [Knuth, Volume 3, Section 5.3.4, p. 227](https://www.pearson.de/media/muster/ext/9780133488838.pdf#page=5)

To evaluate all bundled training snapshots, run `bash run-transfer-evaluations.sh results/gpu/train-n14 runs/transfer 86400`. It runs the three tests on CPU at 70,000 episodes and repeats published-network completion at 100,000, 125,000, and 150,000 episodes. Set `PYTHON_BIN` to use a Python environment other than `.venv/bin/python`. Each result gets a `complete` marker after all its records have been written. For the additional final-policy zero-shot check, use `policy-150000.pt` in the zero-shot command.

## Matched benchmarks

```sh
mkdir -p runs
python benchmark.py --width 14 --device cpu --backend reference \
  --updates 60 --repeats 3 --output runs/n14-reference-example.json
python benchmark.py --width 14 --device cpu --backend optimized \
  --updates 60 --repeats 3 --output runs/n14-optimized-example.json
python benchmark.py --width 14 --device cpu --backend historical \
  --historical-module historical/deepq_n.py --updates 60 --repeats 3 \
  --output runs/n14-historical-example.json
```

For timed benchmarks, start the command through `gpu-when-idle.sh` using the environment's Python and `--device cuda`. The script checks NVIDIA compute processes and device occupancy immediately before launch.

On Vast, `./run-cuda-training.sh 28800 --share-training 14` runs width 14 for up to eight hours in 15-minute slices and resumes `results/train-n14/latest.pt`. Shared training requires at least 2 GiB of free device memory. Use `--yield-on-use` to start on an idle GPU and request a checkpoint when a second compute process appears.

Benchmarks use the same generated transition sequence, replay minibatch indices, initial weights, optimizer settings, and Bellman rule. The historical arm calls the archived forward method with the fresh reference simulator and trainer. `--fused-adam` and `--matrix-pool` identify additional measured variants. Raw records store per-repeat throughput and peak CUDA memory. The [replication report](REPORT.md) describes the scope of the historical comparison and the available training runs.

## Saved replication artifacts

- `results/cpu-runs/nWIDTH` and `results/gpu/train-nWIDTH` hold the training manifests, progress logs, timing, and comparator records.
- `results/transfer` and `results/transfer-cuda` hold the checkpoint-specific evaluation results, including every comparator list and its exhaustive proof fields.
- The five bundled evaluation policies can be loaded directly by `evaluate.py`. The [checkpoint index](results/checkpoint-index.json) records the byte size and SHA-256 of all 31 saved checkpoints, including the local training-resume files. To retrain a policy, use the configuration in its run manifest.
- `results/reproduced-comparators.json` collects the best saved lists with their training episode or evaluation checkpoint. `results/reproduced-verification.json` records the standalone verifier's results.
- `results/gpu` also holds the CUDA benchmark records and GPU checks. The files ending in `-gate.log` preserve device occupancy at launch. Hardware UUIDs were removed and CPU profile paths were shortened for publication.
- Run `python tools/plot_progress.py` to regenerate the training and fixed-prefix figures from the published records.
