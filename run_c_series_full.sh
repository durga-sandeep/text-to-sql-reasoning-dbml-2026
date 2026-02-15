#!/bin/bash

# Script to run runner.py with O-series and GPT-5 series models (full pipeline)
# Uses config.ini as base template

# Array of models to test
models=(
    "claude-sonnet-4-20250514"
    "claude-opus-4-20250514"
)

# Base config file
BASE_CONFIG="config.ini"
BACKUP_CONFIG="config.ini.backup"

# Check if base config exists
if [ ! -f "$BASE_CONFIG" ]; then
    echo "Error: $BASE_CONFIG not found!"
    exit 1
fi

# Create backup of original config
echo "Creating backup of $BASE_CONFIG..."
cp "$BASE_CONFIG" "$BACKUP_CONFIG"

echo "Starting C-series experiment (full pipeline)..."
echo "Models to run: ${models[@]}"
echo "========================================"

# Run each model
for model in "${models[@]}"; do
    echo ""
    echo "🚀 Starting experiment with model: $model"
    echo "Time: $(date)"
    echo "----------------------------------------"
    
    # Update all model fields in config file
    sed -i.tmp "s/generation_model = .*/generation_model = $model/" "$BASE_CONFIG"
    sed -i.tmp "s/backup_generation_model = .*/backup_generation_model = $model/" "$BASE_CONFIG"
    sed -i.tmp "s/correction_model = .*/correction_model = $model/" "$BASE_CONFIG"
    sed -i.tmp "s/estimation_model = .*/estimation_model = $model/" "$BASE_CONFIG"
    
    # Run the experiment
    echo "Running: python runner.py --config $BASE_CONFIG"
    python runner.py --config "$BASE_CONFIG"
    
    # Check if the run was successful
    if [ $? -eq 0 ]; then
        echo "✅ $model completed successfully"
    else
        echo "❌ $model failed with error code $?"
    fi
    
    echo "----------------------------------------"
    echo "Finished $model at: $(date)"
    echo ""
done

# Restore original config
echo "Restoring original config..."
mv "$BACKUP_CONFIG" "$BASE_CONFIG"

echo ""
echo "🎉 All C-series experiments completed!"
echo "Check the logs/ directory for results from each run"
echo "========================================"

# Show summary of log directories created
echo "Log directories created:"
ls -la logs/ | grep "run_"