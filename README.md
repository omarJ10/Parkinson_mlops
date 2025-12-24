# Parkinson's Disease Classification Pipeline

Modular machine learning pipeline for Parkinson's disease classification using Reinforcement Learning Trees (RLT).

## Project Structure

```
.
├── parkinsons.data          # Dataset file
├── model_pipeline.py        # Core pipeline functions
├── main.py                  # Main execution script
├── Makefile                 # Automation commands
├── requirements.txt         # Python dependencies
├── README.md                # This file
└── results/                 # Output directory (created automatically)
    ├── metrics.txt
    ├── confusion_matrix.png
    └── correlation_heatmap.png
```

## Quick Start

### 1. Install Dependencies

```bash
make install
```

Or manually:
```bash
pip install -r requirements.txt
```

### 2. Setup R Environment

```bash
make setup
```

### 3. Run Pipeline

```bash
make run
```

## Makefile Commands

| Command | Description |
|---------|-------------|
| `make help` | Show all available commands |
| `make install` | Install Python dependencies |
| `make setup` | Setup R environment and install RLT package |
| `make run` | Run complete pipeline with visualizations |
| `make run-fast` | Run pipeline without exploration (faster) |
| `make explore` | Run only data exploration |
| `make train` | Train model without exploration |
| `make evaluate` | Display model evaluation metrics |
| `make clean` | Remove results and temporary files |
| `make all` | Run everything from scratch |

## Manual Execution

Run the pipeline with custom parameters:

```bash
# Basic usage
python main.py

# Custom data path and output directory
python main.py --data path/to/data.csv --output my_results/

# Skip exploratory analysis
python main.py --no-explore

# Skip visualizations
python main.py --no-visualize

# Fast mode (no exploration or visualization)
python main.py --no-explore --no-visualize
```

## Pipeline Steps

1. **Setup R Environment** - Install and configure RLT package
2. **Load Data** - Read parkinsons.data file
3. **Exploratory Analysis** - Analyze data distribution and correlations
4. **Preprocess Data** - Clean columns, handle missing values
5. **Split Features/Target** - Separate features from target variable
6. **Feature Engineering** - Apply scaling, polynomial features, and PCA
7. **Train RLT Classifier** - Train Reinforcement Learning Trees model
8. **Make Predictions** - Generate predictions on training data
9. **Evaluate Model** - Calculate accuracy, precision, recall, F1, etc.
10. **Save Results** - Export metrics and visualizations

## Model Parameters

The RLT classifier uses the following hyperparameters:
- `ntrees=150` - Number of trees in the ensemble
- `nmin=30` - Minimum node size
- `alpha=0.2` - Learning rate
- `muting_percent=0.2` - Percentage of features to mute
- `protect=3` - Protection parameter
- `combsplit=3` - Combination split parameter
- `embed_ntrees=10` - Number of embedded trees

## Feature Engineering

The pipeline applies three key transformations:
1. **Standardization** - Scale features to zero mean and unit variance
2. **Polynomial Features** - Create degree-2 interaction features
3. **PCA** - Reduce dimensionality to 15 principal components

## Output

Results are saved in the `results/` directory:
- **metrics.txt** - Classification metrics (accuracy, precision, recall, F1)
- **confusion_matrix.png** - Visual confusion matrix
- **correlation_heatmap.png** - Feature correlation heatmap

## Example Output

```
=== Classification Metrics ===
Accuracy: 0.9487
Balanced Accuracy: 0.9231
Precision: 0.9697
Recall: 0.9697
F1 Score: 0.9697
```

## Requirements

- Python 3.8+
- R 4.0+
- RLT R package
- See requirements.txt for Python packages

## Troubleshooting

**RLT Installation Issues:**
```bash
# Install R package manually
R -e "install.packages('RLT', repos='https://cloud.r-project.org')"
```

**rpy2 Issues:**
```bash
pip install --upgrade rpy2
```

## License

This project is for educational purposes.
