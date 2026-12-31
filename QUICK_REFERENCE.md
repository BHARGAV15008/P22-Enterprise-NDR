# 🚀 P22 IDS - Quick Reference Card

## Essential Commands

### Setup

```bash
python main.py init                    # Initialize system
python main.py status                  # Check system status
python main.py version                 # Show version info
```

### Data Operations

```bash
# Load & explore
python main.py data load <file>                    # Auto-detect format
python main.py data info <file>                    # Show dataset info

# Preprocess
python main.py data preprocess <input> -o <output>  # Full preprocessing
python main.py data validate <file>                # Validate data quality
```

### Feature Engineering

```bash
# Extract features
python main.py features extract <file> --methods all

# Select features (choose one method)
python main.py features select <file> --method mutual_info --k 100
python main.py features select <file> --method rf --k 100
python main.py features select <file> --method ensemble --k 100

# Analyze
python main.py features analyze <file> --top 20
```

### Training

```bash
# Train model
python main.py train run <data> --model <model_type> --epochs 100

# Common models:
#   - hybrid_cnn_bilstm_attention (RECOMMENDED)
#   - rf
#   - xgboost
#   - lstm

# With tuning
python main.py train run <data> --tune --trials 50 --cv --folds 5

# Evaluate
python main.py train evaluate <model.pth> <test_data>

# Predict
python main.py train predict <model.pth> <data> -o predictions.json
```

### Complete Pipeline

```bash
# From config file
python main.py pipeline configs/pipeline_sample.yaml

# Specific stage
python main.py pipeline <config> --stage train
```

## Common Workflows

### Workflow 1: Quick Training

```bash
python main.py init
python main.py train run data/raw/csv/traffic.csv --epochs 50
```

### Workflow 2: Full Pipeline

```bash
python main.py data preprocess raw.csv -o clean.csv
python main.py features extract clean.csv --methods all -o features.csv
python main.py features select features.csv --method ensemble --k 100 -o selected.csv
python main.py train run selected.csv --model hybrid_cnn_bilstm_attention --epochs 100 --cv
```

### Workflow 3: Config-based

```bash
python main.py init --config
# Edit configs/pipeline_sample.yaml
python main.py pipeline configs/pipeline_sample.yaml
```

## Available Models

**Deep Learning:**

- hybrid_cnn_bilstm_attention ⭐ (RECOMMENDED)
- cnn, lstm, bilstm, gru, transformer

**Traditional ML:**

- rf, xgboost, lightgbm, catboost, svm

**Ensemble:**

- voting, stacking, bagging

## Feature Methods

**Extraction:**

- statistical, network, temporal, tls, all

**Selection:**

- mutual_info, chi2, rf, lasso, rfe, boruta, ensemble

## Help Commands

```bash
python main.py --help              # Main help
python main.py data --help         # Data commands
python main.py features --help     # Feature commands
python main.py train --help        # Training commands

# Specific command help
python main.py data load --help
python main.py features extract --help
python main.py train run --help
```

## Configuration Example

Create `config.yaml`:

```yaml
data:
  path: "data/raw/csv/traffic.csv"
  type: "csv"

model:
  type: "hybrid_cnn_bilstm_attention"

training:
  epochs: 100
  batch_size: 64
  learning_rate: 0.001
```

Run: `python main.py pipeline config.yaml`

## KPI Targets

- Accuracy: ≥ 95%
- Detection Rate: ≥ 95%
- False Alarm Rate: ≤ 2%
- F1 Score: ≥ 0.90
- Robustness: ≥ 90%

## Files Location

```
data/raw/          # Input data (csv, arff, pcap)
data/processed/    # Processed data
outputs/models/    # Trained models
outputs/reports/   # Training reports
configs/           # Configuration files
```

## Troubleshooting

**GPU not working:**

```bash
python main.py status              # Check GPU availability
python main.py train run <data> --device cpu  # Force CPU
```

**Out of memory:**

```bash
python main.py train run <data> --batch-size 32  # Reduce batch size
```

**Need help:**

```bash
python main.py <command> --help    # Command-specific help
cat CLI_USAGE.md                   # Full documentation
```

---

**For detailed information:** See [CLI_USAGE.md](CLI_USAGE.md)

**For technical details:** See [REFACTORING_SUMMARY.md](REFACTORING_SUMMARY.md)
