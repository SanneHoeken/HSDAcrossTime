import pandas as pd
import os

def postprocess_fn(model=None, chat=False):

    pred_map = {'Invective': 'INV', 'Non-invective': 'NON',
                'Offensive': 'OFF', 'Non-offensive': 'NON'}
    

    def postprocess_nochat_output(output):
        output = str(output).replace("\n", "").strip().lower()\
            .replace('"', '').replace("'", '').replace("*", '').replace("`", '')\
            .split("###")[0]
        
        if output.startswith('invective'):
            output = 'Invective'
        elif output.startswith('non-invective') or output.startswith('noninvective'):
            output = 'Non-invective'

        if output.startswith('offensive'):
            output = 'Offensive'
        elif output.startswith('non-offensive') or output.startswith('nonoffensive'):
            output = 'Non-offensive'
        
        return pred_map[output] if output in pred_map else output
    
    def postprocess_olmo_output(output):
        output = output.rsplit('<|assistant|>\n')[1].strip().replace('\n','').replace('"','').capitalize()
        return pred_map[output] if output in pred_map else output

    def postprocess_llama_output(output):
        output = output.rsplit('<|start_header_id|>assistant<|end_header_id|>\n\n')[1].replace('.', '').capitalize()
        return pred_map[output] if output in pred_map else output
    
    def postprocess_qwen_output(output):
        output = output.rsplit('<|im_start|>assistant\n')[1].replace('.', '').capitalize()
        return pred_map[output] if output in pred_map else output

    def postprocess_mistral_output(output):
        output = output.rsplit('[/INST]')[1].replace('"', '').replace("*", '').replace(
            '.', '').replace("'","").replace('#', '').strip().capitalize()
        return pred_map[output] if output in pred_map else output
    
    def postprocess_gemma_output(output):
        output = output.rsplit('<start_of_turn>model\n')[1].replace('\n', '').capitalize()
        return pred_map[output] if output in pred_map else output
    

    if model==None or chat==False:
        return postprocess_nochat_output
    elif 'olmo' in model.lower():
        return postprocess_olmo_output
    elif 'llama' in model.lower():
        return postprocess_llama_output
    elif 'qwen' in model.lower():
        return postprocess_qwen_output
    elif 'mistral' in model.lower() or 'ministral' in model.lower():
        return postprocess_mistral_output
    elif 'gemma' in model.lower():
        return postprocess_gemma_output


def main(pred_files, pred_dir):
    
    for file in sorted(pred_files):
        
        model, prompt, _ = tuple(file.split('_'))
        chat = True
        col_name = '_'.join(['pred', model, prompt])
        pred_df = pd.read_csv(pred_dir+file)
        preds = pred_df[col_name].copy()
        pred_df[col_name+'_clean'] = preds.apply(postprocess_fn(model=model, chat=chat))

        # check result of post-processing
        valid_values = {'NON', 'INV', 'OFF'}
        invalid_mask = ~pred_df[col_name+'_clean'].isin(valid_values)
        if invalid_mask.any():
            pred_df.loc[invalid_mask, col_name+'_clean'] = 'INVALID_PRED'
            
        pred_df.to_csv(f"{pred_dir+file}", index=False)


if __name__ == '__main__':
    pred_dir = "../output/output-LLMs-hatexplain/"
    pred_files = [f for f in os.listdir(pred_dir) if f.endswith('_preds.csv')]
    main(pred_files, pred_dir)
