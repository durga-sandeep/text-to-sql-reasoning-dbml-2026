#!/bin/bash

# Script to run runner.py with O-series and GPT-5 series models (full pipeline)
# Uses config.ini as base template
# Runs each model with both low and high effort levels

# Array of models to test
models=(
    "gpt-5-nano"
    "gpt-5-mini"
    "o3-mini"
    "o4-mini"
)

# Array of effort levels to test
effort_levels=("low" "high")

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

echo "Starting O-series and GPT-5 series experiment (full pipeline)..."
echo "Models to run: ${models[@]}"
echo "Effort levels to test: ${effort_levels[@]}"
echo "Total combinations: $((${#models[@]} * ${#effort_levels[@]}))"
echo "========================================"

# Run each model with each effort level
for model in "${models[@]}"; do
    for effort in "${effort_levels[@]}"; do
        echo ""
        echo "🚀 Starting experiment with model: $model (effort: $effort)"
        echo "Time: $(date)"
        echo "----------------------------------------"

        # # Update all model fields in config file
        sed -i.tmp "s/generation_model = .*/generation_model = $model/" "$BASE_CONFIG"
        sed -i.tmp "s/backup_generation_model = .*/backup_generation_model = $model/" "$BASE_CONFIG"
        sed -i.tmp "s/correction_model = .*/correction_model = $model/" "$BASE_CONFIG"
        # sed -i.tmp "s/estimation_model = .*/estimation_model = $model/" "$BASE_CONFIG"

        # Update effort level in config file
        sed -i.tmp "s/effort = .*/effort = $effort/" "$BASE_CONFIG"

        # Run the experiment
        echo "Running: python runner.py --config $BASE_CONFIG"
        python runner.py --config "$BASE_CONFIG"

        # Check if the run was successful
        if [ $? -eq 0 ]; then
            echo "✅ $model (effort: $effort) completed successfully"
        else
            echo "❌ $model (effort: $effort) failed with error code $?"
        fi

        echo "----------------------------------------"
        echo "Finished $model (effort: $effort) at: $(date)"
        echo ""

        # Wait 5 minutes before next model (skip on last iteration)
        if [ "$model" != "${models[-1]}" ] || [ "$effort" != "${effort_levels[-1]}" ]; then
            echo "⏳ Waiting 5 minutes before next model..."
            sleep 300
        fi
    done
done

# Restore original config
echo "Restoring original config..."
mv "$BACKUP_CONFIG" "$BASE_CONFIG"

echo ""
echo "🎉 All O-series and GPT-5 series experiments completed!"
echo "Total combinations run: $((${#models[@]} * ${#effort_levels[@]}))"
echo "Check the logs/ directory for results from each run"
echo "========================================"

# Show summary of log directories created
echo "Log directories created:"
ls -la logs/ | grep "run_"