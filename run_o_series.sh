#!/bin/bash

# Script to run runner_single.py with O-series models and different effort levels
# Uses config_simple.ini as base template

# Array of experiments: [model, effort]
experiments=(
    "o3-mini low"
    "o3-mini high"
    "o4-mini low"
    "o4-mini high"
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

echo "Starting O-series multi-model experiment..."
echo "Experiments to run:"
for exp in "${experiments[@]}"; do
    echo "  - $exp"
done
echo "Total experiments: ${#experiments[@]}"
echo "========================================"

# Track experiment count
experiment_count=0
total_experiments=${#experiments[@]}

# Run each experiment
for experiment in "${experiments[@]}"; do
    ((experiment_count++))
    
    # Split experiment into model and effort
    read -r model effort <<< "$experiment"
    
    echo ""
    echo "🚀 Experiment $experiment_count/$total_experiments"
    echo "Model: $model | Effort: $effort"
    echo "Time: $(date)"
    echo "----------------------------------------"
    
    # Update both generation_model and effort in config file
    sed -i.tmp "s/generation_model = .*/generation_model = $model/" "$BASE_CONFIG"
    sed -i.tmp "s/effort = .*/effort = $effort/" "$BASE_CONFIG"
    
    # Run the experiment
    echo "Running: python runner_single.py --config $BASE_CONFIG"
    python runner_single.py --config "$BASE_CONFIG"
    
    # Check if the run was successful
    if [ $? -eq 0 ]; then
        echo "✅ $model (effort: $effort) completed successfully"
    else
        echo "❌ $model (effort: $effort) failed with error code $?"
    fi
    
    echo "----------------------------------------"
    echo "Finished $model (effort: $effort) at: $(date)"
    echo ""

    # Wait 5 minutes before next experiment (skip on last iteration)
    if [ $experiment_count -lt $total_experiments ]; then
        echo "⏳ Waiting 5 minutes before next experiment..."
        sleep 300
    fi
done

# Restore original config
echo "Restoring original config..."
mv "$BACKUP_CONFIG" "$BASE_CONFIG"

echo ""
echo "🎉 All O-series model experiments completed!"
echo "Total experiments run: $experiment_count"
echo "Check the logs/ directory for results from each run"
echo "========================================"

# Show summary of log directories created
echo "Log directories created:"
ls -la logs/ | grep "run_" | tail -$experiment_count

echo ""
echo "📊 Each log directory contains:"
echo "  - individual query logs (query_XXX.json)"
echo "  - generated.json (SQL results)"  
echo "  - summary_analysis.csv (accuracy breakdown)"
echo "  - config_snapshot.json (experiment settings)"