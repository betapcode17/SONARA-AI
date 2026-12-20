# QBH-ML: Query-by-Humming Deep Metric Learning Project

Modular PyTorch ML codebase for **Query-by-Humming (QbH)** song retrieval, implementing the **V7 SOTA** architecture:
- **Backbone**: 6-block Conformer Encoder + Attentive Statistics Pooling (`128-D` backbone + `Linear(128 → 256)` projections).
- **Heads & Losses**: Sub-Center ArcFace ($K=3$), Local Alignment Classifier (LAC), Gradient Reversal Domain Classifier (GRL), Cross-Batch Memory Bank (`capacity=4096`) with Triplet + Multi-Positive SupCon ($\tau=0.07$), and Local Alignment Triplet (LAT).
- **Training Strategy**: Warm-Start transfer learning, Head-Warmup (`local_projection`, `global_projection`, `sub_arcface`, `lac`, `domain_classifier`), Gradual Unfreezing, and Model EMA.
- **Retrieval**: Multi-Tempo Diagonal Shingle Conv2D ($0.8\times, 1.0\times, 1.25\times$), Local Quantile $Q_{85}$, and **CSLS Hubness Reduction**.

## Structure

```text
qbh_ml/
├── configs/v7_256d.yaml       # Hyperparameters & training schedule
├── src/qbh_ml/
│   ├── audio/                 # 16kHz chunking, CQT (96x83), unified augmentations
│   ├── data/                  # Manifest dataset & SongBalancedBatchSampler
│   ├── models/                # Conformer encoder, ASP pooling, QBHModel, EMA
│   ├── losses/                # CrossBatchMemoryBank (4096), Triplet, SupCon, LAT
│   ├── retrieval/             # Q85, Diagonal Shingle, CSLS, VectorIndex
│   └── engine/                # Trainer with AMP, Warm-Start, Head-Warmup
├── scripts/
│   ├── train.py               # Train CLI
│   ├── evaluate.py            # Benchmark MRR & Recall@K
│   └── search.py              # Query-by-Humming search CLI
└── tests/                     # Unit tests
```

## Quick Start

```bash
pip install -r requirements.txt
pytest tests/
python scripts/train.py --config configs/v7_256d.yaml --manifest path/to/manifest.json --dry-run
```
