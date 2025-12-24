# Makefile for Parkinson's Disease Classification Pipeline
# Automates the entire ML pipeline workflow

VENV = venv
PYTHON = $(VENV)/bin/python
PIP = $(VENV)/bin/pip

.PHONY: help install setup run explore train evaluate clean all venv install-system-deps

# Default target
help:
	@echo "Parkinson's Disease Classification Pipeline"
	@echo "==========================================="
	@echo ""
	@echo "Available targets:"
	@echo "  make venv          - Create virtual environment"
	@echo "  make install       - Create venv and install Python dependencies"
	@echo "  make install-deps  - Install system dependencies (R, Python dev tools)"
	@echo "  make setup         - Setup R environment and install RLT"
	@echo "  make run           - Run complete pipeline with visualizations"
	@echo "  make run-fast      - Run pipeline without exploration/visualization"
	@echo "  make explore       - Run only data exploration"
	@echo "  make train         - Train model without exploration"
	@echo "  make app           - Start Flask Web Interface"
	@echo "  make evaluate      - Evaluate existing model"
	@echo "  make clean         - Remove results and temporary files"
	@echo "  make clean-all     - Remove everything including venv"
	@echo "  make all           - Run everything (install + setup + run)"
	@echo ""

# Install system dependencies (Ubuntu/Debian)
install-deps:
	@echo "Installing system dependencies (requires sudo)..."
	sudo apt-get update
	sudo apt-get install -y r-base r-base-dev python3-dev build-essential libtirpc-dev
	@echo "System dependencies installed!"

# Create virtual environment
venv:
	@echo "Creating virtual environment..."
	@if [ ! -d "$(VENV)" ]; then \
		python3 -m venv $(VENV); \
		echo "Virtual environment created!"; \
	else \
		echo "Virtual environment already exists."; \
	fi

# Install Python dependencies
install: venv
	@echo "Installing Python dependencies..."
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "Dependencies installed!"

# Setup R environment
setup: venv
	@echo "Setting up R environment..."
	$(PYTHON) -c "from model_pipeline import setup_r_environment; setup_r_environment()"
	@echo "R environment setup complete!"

# Run complete pipeline with all features
run: venv
	@echo "Running complete pipeline..."
	$(PYTHON) main.py --data parkinsons.data --output results
	@echo "Pipeline complete! Check results/ directory"

# Run pipeline without exploration and visualization (faster)
run-fast: venv
	@echo "Running pipeline (fast mode)..."
	$(PYTHON) main.py --data parkinsons.data --output results --no-explore --no-visualize
	@echo "Pipeline complete! Check results/ directory"

# Run only data exploration
explore: venv
	@echo "Running data exploration..."
	@mkdir -p results
	$(PYTHON) -c "from model_pipeline import load_data, explore_data, plot_correlation_heatmap; \
	           df = load_data('parkinsons.data'); \
	           explore_data(df); \
	           plot_correlation_heatmap(df, 'results/correlation_heatmap.png')"
	@echo "Exploration complete!"

# Train model (no exploration)
train: venv
	@echo "Training model..."
	$(PYTHON) main.py --data parkinsons.data --output results --no-explore
	@echo "Training complete!"

# Run Flask Web App
app: venv
	@echo "Starting Flask application..."
	$(PYTHON) app.py

# Evaluate model performance
evaluate: venv
	@echo "Evaluating model..."
	@if [ -f results/metrics.txt ]; then \
		cat results/metrics.txt; \
	else \
		echo "No metrics found. Run 'make run' first."; \
	fi

# Clean up results and temporary files
clean:
	@echo "Cleaning up..."
	rm -rf results/
	rm -rf __pycache__/
	rm -rf .ipynb_checkpoints/
	find . -name "*.pyc" -delete
	find . -name "*.pyo" -delete
	@echo "Cleanup complete!"

# Clean everything including virtual environment
clean-all: clean
	@echo "Removing virtual environment..."
	rm -rf $(VENV)/
	@echo "Complete cleanup done!"

# Run everything from scratch
all: clean install setup run
	@echo "Complete pipeline finished!"

# Development targets
.PHONY: dev-setup lint format

# Setup development environment
dev-setup: install
	@echo "Setting up development environment..."
	$(PIP) install pylint black flake8
	@echo "Development environment ready!"

# Lint code
lint: venv
	@echo "Running linters..."
	$(VENV)/bin/pylint model_pipeline.py main.py || true
	$(VENV)/bin/flake8 model_pipeline.py main.py --max-line-length=100 || true

# Format code
format: venv
	@echo "Formatting code..."
	$(VENV)/bin/black model_pipeline.py main.py
	@echo "Code formatted!"
