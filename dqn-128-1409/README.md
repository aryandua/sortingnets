# Double DQN replay for the 128-input sorter

Starting with the [1,411-comparator mesh](data/mesh128-1974-1411.json), Double DQN found two local rewrites that each replace 13 comparators with 12. Applying both gives the [1,409-comparator sorter](sorting_network_128_1409_dqn.json) at depth 30.

[![128-wire sorting network with row sorters in blue, column sorters in orange, and cleanup in green](sorting_network_128_1409_exact.png)](sorting_network_128_1409_exact.png)

## Replay and verify on a CPU

From the repository root, with Python 3.9 or newer and a C++17 compiler installed, run:

```sh
python3 dqn-128-1409/replay.py
```

The command checks the bundled inputs, reads the move sequences from the saved checkpoint, and reconstructs the network in the original wire order. It compares the result with the repository's comparator list and runs the standalone verifier. The replay runs offline with the Python standard library and the C++ compiler.

```text
VERIFIED 128 inputs, 1409 comparators, depth 30, 735471 exhaustive mesh rank cases
SHA-256 fab966ff07129f5fe311377b6876f4bf7a71c0625bfef50187d77e20a7335f17
```

Pass `--output 128-1409.txt` to keep the reconstructed comparator file. The digest covers the ASCII text starting with `n: 128`, with one zero-based `a,b` pair per line and a final newline. The [correctness proof](PROOF.md) explains why the exhaustive CPU check covers every input.

## Retrain from scratch on a GPU

The archived run used an NVIDIA RTX 6000 Ada on Linux x86-64, with Python 3.12.16, PyTorch 2.6.0+cu126, Triton 3.2.0, NumPy 2.5.5, and NVIDIA driver 615.71.09. This reproduces the original training command with repository-relative paths. Use a Python 3.12.16 environment and a driver compatible with the CUDA 12.6 wheels. [PyTorch CUDA 12.6 installation reference](https://pytorch.org/get-started/previous-versions/#v260)

From the repository root, run:

```sh
cd dqn-128-1409

python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r training/requirements-cuda.txt

python training/rl_dqn.py --device cuda --seed 70241 --fast train \
  data/mesh128-handoff-reference-gpu retrained.pt \
  --updates 2600 --batch-env 128 --batch-train 256 --replay 12288 --log-every 650

python replay.py --checkpoint retrained.pt --output retrained-128.txt
```

The run starts from randomly initialized weights and takes 332,800 environment transitions. The original trainer defaults to AdamW with learning rate 0.00035. The shipped `.json` and `.npz` contain the exact 24 training tasks and their action tables. Task IDs 2 and 17 supplied the two rewrites in the archived checkpoint. Their contracts record which original comparator sites were replaced and which local wire labels the actions refer to. [Training data and archived checkpoint](data/)

A fresh GPU run can yield different discoveries. The last command tries compatible pairs from that run and exports a network only if it passes the independent CPU verifier with at most 1,409 comparators. The default CPU command reproduces the exact archived result and hash.
