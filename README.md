# GAN-TDL: When Do GANs Leak Their Training Data?

**CSCI 581 // Machine Learning | Noah Humphrey & Camden Bagwill**

This repository investigates how a Deep Convolutional GAN's (DCGAN) vulnerability to **membership inference attacks (MIA)** changes as training set size shrinks and training progresses, and whether privacy leakage tracks sample quality (FID).

## Key Findings (Seed 42 Preliminary Results)

| Subset Size ($n$) | Total Epochs | Optimizer Steps | Best FID ($\downarrow$) | Final White-Box AUROC | Peak White-Box AUROC | Final Black-Box AUROC | Final $D$-Logit Gap |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 1,000 | 3,000 | 70.72 | 1.0000 | 1.0000 | 0.5577 | +6.5892 |
| 2,000 | 400 | 6,000 | 52.78 | 0.9286 | 0.9286 | 0.5019 | +2.3761 |
| 10,000 | 150 | 11,700 | 37.84 | 0.5801 | 0.6160 | 0.5028 | +0.4349 |
| 60,000 | 100 | 46,800 | 29.15 | 0.5251 | 0.5251 | 0.5067 | +0.1569 |

*Update tab w averages when we run on seeds `123` and `456`.*

---

## Repository Structure

```text
GAN-TDL/
├── configs/
│   └── base.yaml           # Shared hyperparameters, subset sizes, and seeds
├── scripts/
│   └── run_sweep.sh        # End-to-end training + evaluation sweep for one seed
├── src/
│   ├── data.py             # Fashion-MNIST loader & deterministic split generator
│   ├── models.py           # 32x32 DCGAN Generator and Discriminator (raw logits)
│   ├── train.py            # Training loop, checkpointing, and sample grid export
│   ├── attacks.py          # White-box (D-logit) and black-box (NN L2) MIA + AUROC
│   ├── metrics.py          # InceptionV3 FID pipeline (torchmetrics)
│   ├── evaluate.py         # Evaluates all saved checkpoints for a (size, seed) run
│   └── plot.py             # Multi-seed aggregation table and report figure generator
├── results/
│   ├── splits/             # Tracked deterministic member/non-member index JSONs
│   ├── logs/               # Per-epoch training loss and D(x)/D(G(z)) CSVs
│   ├── metrics/            # Per-checkpoint FID, AUROC, and D-gap evaluation CSVs
│   ├── samples/            # Fixed-noise 8x8 generated sample grids per checkpoint
│   └── figures/            # Publication-ready PNG figures for report & slides
├── data/                   # Local Fashion-MNIST download (gitignored)
├── checkpoints/            # Local .pt model checkpoints (gitignored)
└── requirements.txt
```

## Environment Setup
\[Tested on Ubuntu \[WSL2\] with Python 3.10+ and an NVIDIA RTX 5070 \[CUDA 12.8\].\]
```code
git clone [https://github.com/thatnoahlh/GAN-TDL.git](https://github.com/thatnoahlh/GAN-TDL.git)
cd GAN-TDL

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Install PyTorch (adjust CUDA index URL for your GPU/cluster if needed)
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu128](https://download.pytorch.org/whl/cu128)
pip install -r requirements.txt
```

## Dataset
All experiments use Fashion-MNIST (60,000 training images, 10,000 test images), automatically downloaded via torchvision.datasets.FashionMNIST into data/ and resized to 32×32 normalized to [-1, 1]. Deterministic member/non-member splits for all (subset_size, seed) pairs are committed in results/splits/.

# Reproducing Experiments

### 1. [Optional] Regenerate Deterministic Splits
Splits are already committed in `results/splits/`, but can be regenerated with:
```code
python -m src.data
```

### 2. Run a Full Sweep for one Seed
Trains DCGAN across all four subset sizes (`500`, `2000`, `10000`, `60000`) and evaluates every saved checkpoint for FID, white-box AUROC, black-boc AUROC, anf discriminator logit gap:
```code
bash scripts/run_sweep.sh 42
bash scripts/run_sweep.sh 123
bash scripts/run_sweep.sh 456
```

### 3. Run a Single Subset Manually
```code
python -m src.train --subset-size 2000 --seed 42 --epochs 400 --checkpoint-every 40
python -m src.evaluate --subset-size 2000 --seed 42 --n-gen 5000
```

### 4. Aggregate Multi-Seed Results & Generate Figures
```code
python -m src.plot
```

^ Outputs a console summary table and saves four figures to `results/figures/`.


### Code Quality

## References

- Chen et al. (2020), GAN-Leaks: A Taxonomy of Membership Inference Attacks against Generative Models, ACM CCS.

- Goodfellow et al. (2014), Generative Adversarial Nets, NeurIPS.

- Hayes et al. (2019), LOGAN: Membership Inference Attacks Against Generative Models, PoPETs.

- Heusel et al. (2017), GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium, NeurIPS.

- Radford et al. (2015), Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks, arXiv.

- Shokri et al. (2017), Membership Inference Attacks Against Machine Learning Models, IEEE S&P.

Xiao et al. (2017), Fashion-MNIST: A Novel Image Dataset for Benchmarking Machine Learning Algorithms, arXiv.
