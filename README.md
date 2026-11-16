# NQESSL: Neural Quantum Embedded Self-supervised Learning

Code for the paper *Neural Quantum Embedded Self-supervised Learning* (Lee, Park and Park).

NQESSL maps an encoder output y = π·sigmoid(g(x)) to a quantum state and trains the encoder with an NT-Xent loss in which the state fidelity replaces cosine similarity. For evaluation, the frozen states are read out through local Pauli expectations and a linear probe is trained on them. All quantum quantities are computed exactly in PyTorch (closed forms, state vectors, ring transfer matrices); PennyLane is used only for start-up consistency checks and the original QSSL circuit.

## Setup

```bash
pip install -r requirements.txt
```

- Tested with Python 3.11 on CUDA 12 GPUs (A6000, RTX PRO 5000). Every run fits on one GPU; ZZ order-three readouts at d = 64 need about 40 GB of host RAM.
- Datasets go in `./data`. CIFAR-10, CIFAR-100 and STL-10 are downloaded the first time a training script in `common/` runs; the `t2*.py` pipelines and the analysis scripts never download.

## Layout

```
common/                     shared code: embeddings, encoders, pretraining, linear evaluation, _common.sh
sec4.2_embedding_readout/   Table 1, Table 10
sec4.3_qssl/                Table 2
sec4.4_output_dimension/    Table 3
sec4.5_lightweight_cnn/     Tables 4, 5, 11
sec4.6_classical_kernels/   Tables 6, 7, 13-21
sec5.1_encoder_output/      Table 8
sec5.2_readouts/            Table 9
sec5.3_similarity/          Figures 4, 6
appB_long_pretraining/      Figure 5
appI_noise/                 Tables 22, 23
```

Each folder holds the code and the driver script (`*.sh`) of its tables. Modules import each other across folders, so to run a Python file by hand, first set:

```bash
export PYTHONPATH=$(printf '%s:' $PWD/common $PWD/sec* $PWD/app*)
```

## Running

Run a driver from anywhere. It trains, evaluates, skips finished runs and resumes interrupted ones.

```bash
SEEDS=0 DATASETS=0-9 DIMS=16 bash sec4.4_output_dimension/table3_resnet_dim.sh
grep -h MULTIRESULT logs/table3/eval/0-9/*.log
```

| Option | Meaning |
|---|---|
| `SEEDS` | Seeds (default `0 1 2 3 4`) |
| `DATASETS`, `DIMS` | Subset of a table's datasets (`0-4`, `0-9`, `0-99`, `stl10`) and dimensions |
| `PY`, `NUM_WORKERS` | Python interpreter, data-loader workers |
| `SMOKE=1` | Quick test of the `t2*.py` cells (1 epoch on 256 images), written to `runs_smoke/` |

**Two implementations.** Most cells use the modules in `common/` and write to `ckpt/`, `logs/` and `results/`. Some cells were produced by single-file pipelines (`t2s.py`, `t2z.py`, `t2z16.py`, `t2stl.py`, `t2k.py`, `t2n.py`) that pretrain, evaluate and write to `runs/<group>/`. The two differ in convolution initialisation (PyTorch default vs Kaiming-normal) and so give slightly different numbers; each driver reruns every cell with the code that produced it.

## Protocol

- **Pretraining:** ResNet-18 or the lightweight CNN (`common/simple_encoder.py`) → Linear(·, d). NT-Xent, Adam (lr 1e-3, weight decay 1e-6), batch 32, 100 epochs, augmentation as in Appendix A, labels unused. STL-10 pretrains on its 100,000-image unlabelled split.
- **Linear evaluation:** the labelled training set is split 90/10 (stratified, seed 0). A linear probe is trained on the 90% for 100 epochs: Adam (lr 1e-3, weight decay 1e-6), batch 256, lr × 0.1 after epochs 60 and 80.
- **Selection:** τ is chosen per cell by validation accuracy; test accuracy is never used for selection. The drivers hard-code the selected τ.
- **Reported number:** best test accuracy over the probe epochs, mean ± population std (ddof = 0) over seeds 0–4.

| Model | Readout | Features |
|---|---|---|
| HZ | ⟨X⟩, ⟨Y⟩ per qubit and all XX, XY, YX, YY pairs (d ≥ 128: equivalent bilinear probe, `--bilinear_k2`) | 2d² |
| ZZ | All one- and two-qubit Pauli strings | 3d + 9·C(d,2) |
| SimCLR | Raw encoder output | d |

Where the reported number is printed:

| Source | Line | Field |
|---|---|---|
| `multi_eval.py` | `MULTIRESULT` | `best_test` |
| `eval_valsplit.py` | `SPLITRESULT` | `best_test` |
| `kernel_eval_pauli_nz.py` | `VALRESULT` | `best_test_split` |
| `t2*.py` | `runs/<group>/results/<name>.res` | column 9 |

## Paper → scripts

| Paper | Driver | Notes |
|---|---|---|
| Tables 1, 10 | `sec4.2_embedding_readout/table1_resnet_embeddings.sh` | ResNet-18, d = 8, CIFAR-10 classes 0–4 |
| Table 2 | `sec4.3_qssl/table2_qssl_ablation.sh` | NQESSL-HZ is the order-two HZ entry of Table 1 |
| Table 3 | `sec4.4_output_dimension/table3_resnet_dim.sh` | d = 8–512 |
| Table 4 | `sec4.5_lightweight_cnn/table4_simple_cnn_depth.sh` | Lightweight CNN, d = 8, CIFAR-10 classes 0–4 |
| Table 5 | `sec4.5_lightweight_cnn/table5_simple_cnn_dim.sh` | d = 8–64 |
| Tables 6, 7 | Tables 3 and 5 at d = 8, 16; `sec4.6_classical_kernels/tables6_7_kernels.sh` for the kernel rows | ResNet-18 ZZ ℓ = 3: `kernel_ssl.py --kernel full3 --encoder resnet18` |
| Table 8 | `sec5.1_encoder_output/table8_k90.sh` | Uses the Table 3 and 5 encoders |
| Table 9 | `sec5.2_readouts/table9_centering.sh` | Uses the Table 3 encoders at d = 256, 512 |
| Table 11 | `sec4.5_lightweight_cnn/table11_order3.sh` | Uses the Table 5 encoders; probe lr at d ≥ 32 chosen on validation |
| Tables 13–21 | `sec4.6_classical_kernels/tables13_21_metrics.sh` | Uses the Table 3, 5 and 6–7 encoders |
| Tables 22, 23 | `appI_noise/appendixI_noisy.sh` | Noisy ZZ, ℓ = 3, d = 8 |
| Figures 4, 6 | `sec5.3_similarity/figures4_6_similarity.sh` | Figure 4 also needs ResNet-18 SimCLR / HZ / ZZ encoders; see the script header |
| Figure 5 | `appB_long_pretraining/fig5_long_pretraining.sh` | 1,000 epochs, older full-training-set probe; plotting code not included |

Each driver's header gives its τ values, readouts and outputs.

## Classical kernels (Section 4.6)

`t2k.py --encoder resnet18|simplecnn`. All kernels satisfy k(y, y) = 1:

- **RBF:** exp(−γ‖y − y′‖²); probe on 2d² random Fourier features.
- **RFF:** cosine of 2d² fixed random Fourier features (w ~ N(0, 2γI), b ~ U[0, 2π], drawn with the run seed); probe on the same features.
- **Poly-p:** normalised inhomogeneous polynomial kernel of u = (y − π/2)/√d; probe on its exact C(d + p, p) feature map.

The configuration (γ ∈ {0.05, 0.25, 1}, with or without π·sigmoid, τ) is chosen on validation accuracy. `sec4.6_classical_kernels/kernel_cells.txt` lists the selected configuration of each cell; the driver reruns only those, not the grid search.
