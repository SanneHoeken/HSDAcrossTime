import os
import sys
import pandas as pd
import torch, json
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from tqdm import tqdm
from huggingface_hub import scan_cache_dir

torch._dynamo.config.cache_size_limit = 32  # for gemma-3 compile issues?
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def classify_sentence(sentence, prompt_template, tokenizer, generator, chat=False):
    prompt = prompt_template.replace("[SENTENCE]", sentence).strip()

    if chat:
        messages = [{"role": "user", "content": prompt}]
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    
    output = generator(prompt, max_new_tokens=20, pad_token_id=tokenizer.pad_token_id)
    generated_text = output[0]["generated_text"]

    if not chat:
        return generated_text.replace(prompt, "")
     
    return generated_text

def main(model_name, prompt_file, prompt_combinations, input_file, output_dir, text_col):
    # Load prompt components
    with open(prompt_file, 'r', encoding='utf-8') as f:
        components = json.load(f)

    prompts = {}
    for combo in prompt_combinations:
        key_name = "".join(combo)
        combo = ["T"] + combo + ["S"]
        prompt_text = "\n\n".join([components[k] for k in combo])
        prompts[key_name] = prompt_text

    torch.cuda.empty_cache()

    model_str = model_name.split('/')[-1]
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
    generator = pipeline("text-generation", model=model, tokenizer=tokenizer, device_map="auto")
    use_chat_template = True

    for prompt_name, prompt_template in prompts.items():
        experiment_str = f'{model_str}_{prompt_name}'
        output_file = os.path.join(output_dir, f"{experiment_str}_preds.csv")
        if os.path.exists(output_file):
            print(f"Skipping (already exists): {prompt_name}")
            continue
        
        if 'invite' in input_file.lower():
            df = pd.read_csv(input_file, encoding='unicode_escape', sep=';')
        else:
            df = pd.read_csv(input_file, sep=';')
        tqdm.pandas(desc=experiment_str)
        df[f'pred_{experiment_str}'] = df[text_col].progress_apply(
            lambda s: classify_sentence(s, prompt_template, tokenizer, generator, chat=use_chat_template))
        df.to_csv(output_file, index=False)

    # Optional: delete cached model revisions
    cache_info = scan_cache_dir()
    for repo in cache_info.repos:
        if repo.repo_id == model_name:
            revs = [rev.commit_hash for rev in repo.revisions]
            cache_info.delete_revisions(*revs).execute()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_single_model.py <model_name>")
        sys.exit(1)

    model_name = sys.argv[1]


    text_col = "sentence"
    prompt_combinations = [
        ["D"], ["D", "ext"], ["D", "C"], ["D", "R"], ["D", "E"],
        ["D", "ext", "C"], ["D", "ext", "R"], ["D", "ext", "E"],
        ["D", "C", "R"], ["D", "C", "E"], ["D", "R", "E"],
        ["D", "ext", "C", "R"], ["D", "ext", "C", "E"], ["D", "ext", "R", "E"],
        ["D", "C", "R", "E"], ["D", "ext", "C", "R", "E"]
    ]

    # User-specific paths
    prompt_file = "prompt_elements.json"
    input_file = "" 
    output_dir = ""
    
    os.makedirs(output_dir, exist_ok=True)

    main(model_name, prompt_file, prompt_combinations, input_file, output_dir, text_col)
