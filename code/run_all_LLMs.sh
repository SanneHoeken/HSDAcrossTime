#!/bin/bash

# List of models
models=(
    "Qwen/Qwen3-4B-Instruct-2507"
    "google/gemma-3-4b-it"
    "meta-llama/Meta-Llama-3.1-8B-Instruct"
    "mistralai/Ministral-8B-Instruct-2410"
    "allenai/OLMo-2-1124-7B-Instruct"
    "Qwen/Qwen2-7B-Instruct"
    "meta-llama/Llama-3.2-3B-Instruct"
    "google/gemma-3-1b-it"
    "allenai/OLMo-2-0425-1B-Instruct"
    "google/gemma-3-270m-it"
)

# Run the Python script for each model
for model in "${models[@]}"; do
    echo "Running model: $model"
    python run_single_LLM.py "$model"
done
