import pandas as pd
from sklearn.metrics import classification_report, accuracy_score

BASELINE2NAME = {'BERT-base':'BERT-base', 'MacBERTh':'MacBERTh', 'XLM-roberta-large':'XLM-R', 
                'majority':'majority', 'random':'random'}

LLM2NAME = {'Qwen2-7B-Instruct': 'Qwen2 (7B)', 'Qwen3-4B-Instruct-2507': 'Qwen3 (4B)', 
        'Ministral-8B-Instruct-2410': 'Ministral (8B)', 
        'gemma-3-1b-it': 'gemma-3 (1B)', 'gemma-3-4b-it': 'gemma-3 (4B)', 
        'OLMo-2-0425-1B-Instruct': 'OLMo-2 (1B)', 'OLMo-2-1124-7B-Instruct': 'OLMo-2 (7B)',
        'Llama-3.1-8B-Instruct': 'Llama-3.1 (8B)', 'Llama-3.2-3B-Instruct': 'Llama-3.2 (3B)'}

PROMPT_ORDER = ['D', 'Dext', 'DC', 'DextC', 'DR', 'DextR', 'DE', 'DextE', 'DCR', 'DextCR', 
                'DCE', 'DextCE', 'DRE', 'DextRE', 'DCRE', 'DextCRE']


def parse_key(key):
    comps = {"D"}
    remaining = key.replace("D", "", 1)
    while remaining:
        if remaining.startswith("ext"):
            comps.add("ext")
            remaining = remaining[3:]
        else:
            comps.add(remaining[0])
            remaining = remaining[1:]
    return comps


def model_performance(df, exp_names, y_true, labels, model_str):
    # Performance metrics
    metrics = {}
    for col, prompt_name in exp_names.items():
        y_pred = df[col]
        report = classification_report(y_true, y_pred, labels=labels, 
                                       output_dict=True, zero_division=0)
        metrics[prompt_name] ={"macro f1": report['macro avg']['f1-score'],
                               "accuracy": accuracy_score(y_true, y_pred)} # MANUALLY SET FOR NOW

    metrics_df = pd.DataFrame(metrics).T
    metrics_df['Model'] = model_str
    return metrics_df


def model_amc(metrics_df, model_str):
    
    components = ["ext", "C", "R", "E"]
    bcomp = "D"
    float_cols = metrics_df.select_dtypes(include=['float']).columns
    c_values = {c: [] for c in components}

    for key in metrics_df.index:
        subset = parse_key(key)
        for comp in components:
            if comp not in subset:
                superset = subset | {comp}
                superset_key = "".join([c for c in ([bcomp] + components) if c in superset])
                if superset_key in metrics_df.index:
                    contrib = metrics_df.loc[superset_key, float_cols] - metrics_df.loc[key, float_cols]
                    c_values[comp].append(contrib)

    amc = {c: pd.DataFrame(vals).mean() if vals else None for c, vals in c_values.items()}
    amc_df = pd.DataFrame(amc).T
    amc_df['Model'] = model_str
    
    return amc_df


def get_eval_results(df, pred_cols, gold_col, labels):

    llm_results = []
    amc_results = []
    baseline_results = []

    models = set([col.split("_")[1] for col in pred_cols])

    for model_str in models:
        y_true = df[gold_col]

        # BASELINE PERFORMANCE
        if model_str in BASELINE2NAME:
            exp_names = {col: "-" for col in pred_cols if model_str in col}
            metrics_df = model_performance(df, exp_names, y_true, labels, model_str)
            baseline_results.append(metrics_df)
        # LLM PERFORMANCE + AMC
        else:
            exp_names = {col: col.split("_")[2] for col in pred_cols if model_str in col}
            metrics_df = model_performance(df, exp_names, y_true, labels, model_str)
            metrics_df = metrics_df.loc[PROMPT_ORDER]
            amc_df = model_amc(metrics_df, model_str)
            llm_results.append(metrics_df.reset_index().rename(columns={'index': 'Prompt'}))
            amc_results.append(amc_df.reset_index().rename(columns={'index': 'Prompt component'}))

    llm_df = pd.concat(llm_results, ignore_index=True)
    llm_df['Model'] = llm_df['Model'].map(LLM2NAME)
    baseline_df = pd.concat(baseline_results, ignore_index=True)
    baseline_df['Model'] = baseline_df['Model'].map(BASELINE2NAME)
    amc_df = pd.concat(amc_results, ignore_index=True)
    amc_df['Model'] = amc_df['Model'].map(LLM2NAME)

    return baseline_df, llm_df, amc_df