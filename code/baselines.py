import pandas as pd
import os, random

def get_majority_preds(gold_labels):
    majority_label = gold_labels.mode()[0]
    preds = [majority_label] * len(gold_labels)
    return preds

def get_random_preds(gold_labels):
    unique_labels = gold_labels.unique()
    preds = [random.choice(unique_labels) for _ in gold_labels]
    return preds


def main(baselines, input_file, gold_col, output_dir):
    for baseline_type in baselines:
        df = pd.read_csv(input_file, encoding='unicode_escape', sep=';')
        gold_labels = df[gold_col]
        experiment_str = f'{baseline_type}_baseline'

        if baseline_type == 'random':
            df[f'pred_{experiment_str}'] = get_random_preds(gold_labels)
        elif baseline_type == 'majority':
            df[f'pred_{experiment_str}'] = get_majority_preds(gold_labels)

        output_file = os.path.join(output_dir, f"{experiment_str}_preds.csv")
        df.to_csv(output_file, index=False)