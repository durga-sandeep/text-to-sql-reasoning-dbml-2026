#!/bin/bash

# Script to run runner_single.py with multiple models
# Uses config_simple.ini as base template

# Array of models to test
models=(
    "gpt-4o"
)

# Base config file
BASE_CONFIG="config_simple.ini"
BACKUP_CONFIG="config_simple.ini.backup"

# Check if base config exists
if [ ! -f "$BASE_CONFIG" ]; then
    echo "Error: $BASE_CONFIG not found!"
    exit 1
fi

# Create backup of original config
echo "Creating backup of $BASE_CONFIG..."
cp "$BASE_CONFIG" "$BACKUP_CONFIG"

echo "Starting multi-model experiment..."
echo "Models to run: ${models[@]}"
echo "========================================"

# Run each model
for model in "${models[@]}"; do
    echo ""
    echo "🚀 Starting experiment with model: $model"
    echo "Time: $(date)"
    echo "----------------------------------------"
    
    # Update the generation_model in config file
    sed -i.tmp "s/generation_model = .*/generation_model = $model/" "$BASE_CONFIG"
    
    # Run the experiment
    echo "Running: python runner_single.py --config $BASE_CONFIG"
    python runner_single.py --config "$BASE_CONFIG"
    
    # Check if the run was successful
    if [ $? -eq 0 ]; then
        echo "✅ $model completed successfully"
    else
        echo "❌ $model failed with error code $?"
    fi
    
    echo "----------------------------------------"
    echo "Finished $model at: $(date)"
    echo ""

    # Wait 5 minutes before next model (skip on last iteration)
    if [ "$model" != "${models[-1]}" ]; then
        echo "⏳ Waiting 5 minutes before next model..."
        sleep 300
    fi
done

# Restore original config
echo "Restoring original config..."
mv "$BACKUP_CONFIG" "$BASE_CONFIG"

echo ""
echo "🎉 All model experiments completed!"
echo "Check the logs/ directory for results from each run"
echo "========================================"

# Show summary of log directories created
echo "Log directories created:"
ls -la logs/ | grep "run_"