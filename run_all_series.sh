#!/bin/bash

# Master script to run all model series experiments sequentially
# Runs with 10-minute pauses between different series

echo "=========================================="
echo "🚀 Starting All Series Experiments"
echo "Time: $(date)"
echo "=========================================="
echo ""
echo "Series to run:"
echo "  1. G-Series (run_g_series.sh)"
echo "  2. GPT-5 Series (run_5_series.sh)"
echo "  3. O-Series (run_o_series.sh)"
echo "  4. G-Series Full Pipeline (run_g_series_full.sh)"
echo "  5. O5-Series Full Pipeline (run_o_5_series_full.sh)"
echo ""
echo "Note: 5 min pause between models within each series"
echo "      10 min pause between different series"
echo "=========================================="
echo ""

# # Run G-Series
# echo "📋 [1/3] Running G-Series..."
# echo "Started at: $(date)"
# bash run_g_series.sh
# if [ $? -eq 0 ]; then
#     echo "✅ G-Series completed successfully"
# else
#     echo "❌ G-Series failed with error code $?"
# fi
# echo ""

# # Wait 10 minutes before next series
# echo "⏳ Waiting 10 minutes before GPT-5 Series..."
# sleep 600
# echo ""

# # Run GPT-5 Series
# echo "📋 [2/3] Running GPT-5 Series..."
# echo "Started at: $(date)"
# bash run_5_series.sh
# if [ $? -eq 0 ]; then
#     echo "✅ GPT-5 Series completed successfully"
# else
#     echo "❌ GPT-5 Series failed with error code $?"
# fi
# echo ""

# # Wait 10 minutes before next series
# echo "⏳ Waiting 10 minutes before O-Series..."
# sleep 600
# echo ""

# # Run O-Series
# echo "📋 [3/3] Running O-Series..."
# echo "Started at: $(date)"
# bash run_o_series.sh
# if [ $? -eq 0 ]; then
#     echo "✅ O-Series completed successfully"
# else
#     echo "❌ O-Series failed with error code $?"
# fi
# echo ""

# # Wait 10 minutes before next series
# echo "⏳ Waiting 10 minutes before G-Series Full Pipeline..."
# sleep 600
# echo ""

# Run G-Series Full Pipeline
echo "📋 [4/5] Running G-Series Full Pipeline..."
echo "Started at: $(date)"
bash run_g_series_full.sh
if [ $? -eq 0 ]; then
    echo "✅ G-Series Full Pipeline completed successfully"
else
    echo "❌ G-Series Full Pipeline failed with error code $?"
fi
echo ""

# Wait 10 minutes before next series
echo "⏳ Waiting 10 minutes before O5-Series Full Pipeline..."
sleep 600
echo ""

# Run O5-Series Full Pipeline
echo "📋 [5/5] Running O5-Series Full Pipeline..."
echo "Started at: $(date)"
bash run_o_5_series_full.sh
if [ $? -eq 0 ]; then
    echo "✅ O5-Series Full Pipeline completed successfully"
else
    echo "❌ O5-Series Full Pipeline failed with error code $?"
fi
echo ""

# Final summary
echo "=========================================="
echo "🎉 All Series Experiments Completed!"
echo "Finished at: $(date)"
echo "=========================================="
echo ""
echo "📊 Check the logs/ directory for all results"
echo "Log directories created:"
ls -la logs/ | grep "run_" | tail -20
