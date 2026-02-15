#!/bin/bash

# Script to run runner.py sequentially with different golden schema files
# Each run will use a different schema file for schema linking experiments
# New structure: BASE_DIR/run_X/model_folder/final_schema.json

BASE_DIR="/Users/dsaluru/Desktop/BIRD/VLDB/schema_linking/augment_modified/runs"

# Array of run folders
RUNS=(
    "run_1"
    "run_2"
    "run_3"
)

# Array of schema folder names to test (each contains final_schema.json)
# All 9 models (excluding gpt-4o baseline)
SCHEMA_FOLDERS=(
    "gpt-4o"
    "gpt-5-nano-low"
    "gpt-5-nano-high"
    "gpt-5-mini-low"
    "gpt-5-mini-high"
    "o3-mini-low"
    "o3-mini-high"
    "o4-mini-low"
    "o4-mini-high"
)

echo "Starting sequential schema experiments..."
echo "Total runs: ${#RUNS[@]}"
echo "Total schemas per run: ${#SCHEMA_FOLDERS[@]}"
echo "Total experiments: $((${#RUNS[@]} * ${#SCHEMA_FOLDERS[@]}))"
echo ""

experiment_count=0
total_experiments=$((${#RUNS[@]} * ${#SCHEMA_FOLDERS[@]}))

# Loop through each run
for run in "${RUNS[@]}"; do
    echo ""
    echo "######################################################"
    echo "# Processing $run"
    echo "######################################################"
    echo ""

    # Loop through each schema folder
    for schema_folder in "${SCHEMA_FOLDERS[@]}"; do
        experiment_count=$((experiment_count + 1))

        echo "========================================="
        echo "Experiment $experiment_count/$total_experiments"
        echo "Run: $run | Schema: $schema_folder"
        echo "Started at: $(date)"
        echo "========================================="

        # Set environment variable for this run (path to final_schema.json inside the folder)
        export GOLDEN_SCHEMA_PATH="${BASE_DIR}/${run}/${schema_folder}/final_schema_augmented.json"

        # Check if schema file exists
        if [ ! -f "$GOLDEN_SCHEMA_PATH" ]; then
            echo "ERROR: Schema file not found: $GOLDEN_SCHEMA_PATH"
            echo "Skipping this schema..."
            echo ""
            continue
        fi

        echo "Using schema file: $GOLDEN_SCHEMA_PATH"

        # Run the experiment
        python runner.py --config config.ini

        EXIT_CODE=$?
        if [ $EXIT_CODE -eq 0 ]; then
            echo "✓ Successfully completed experiment $experiment_count/$total_experiments"
            echo "  Run: $run | Schema: $schema_folder"
        else
            echo "✗ Experiment $experiment_count/$total_experiments failed with exit code $EXIT_CODE"
            echo "  Run: $run | Schema: $schema_folder"
        fi

        echo "Finished at: $(date)"
        echo ""

        # Pause for 5 minutes between schema files (except after the last one)
        if [ $experiment_count -lt $total_experiments ]; then
            echo "Pausing for 5 minutes before next experiment..."
            sleep 300
            echo "Resuming experiments..."
            echo ""
        fi
    done
done

echo "========================================="
echo "All runs completed!"
echo "Finished at: $(date)"
echo "========================================="
