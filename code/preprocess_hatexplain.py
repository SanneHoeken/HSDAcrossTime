import json
import csv
from collections import Counter
import pandas as pd


anno_maps = {
    "offensive":{"non-offensive": "NON", "offensive": "OFF"},
    "time_bin":{"twitter": "2019-2020", "gab": "2016-2018"},
    "target":{"African": "RAC", "Arab": "RAC", "Asian": "RAC", 
              "Caucasian": "RAC", "Hispanic": "RAC", "Indian": "RAC", #Race
              "Buddhism": "REL", "Christian": "REL", 
              "Hindu": "REL", "Islam": "REL", "Jewish": "REL", #Religion
              "Men": "SEX", "Women": "SEX", 
              "Heterosexual": "SEX", "Homosexual": "SEX", #Sexual Orientation & Gender
              "Indigenous": "OTH", "Refugee": "OTH", "Economic": "OTH", "Disability": "OTH",
              "Immigrant": "OTH", "Minority": "OTH", "Other": "OTH", #Other
              },
}

def convert_data(data):

    rows = []
    for post_id, content in data.items():

        sentence = " ".join(content["post_tokens"])

        # Relabel annotator labels and collect targets
        labels = []
        targets = []
        for ann in content["annotators"]:
            label = ann["label"]
            if label == "hatespeech":
                label = "offensive"
            elif label == "normal":
                label = "non-offensive"
            labels.append(label)

            for t in ann.get("target", []):
                if t != "None":
                    targets.append(t)

        # Majority label
        label_counts = Counter(labels)
        if not label_counts:
            majority_label = "undecided"
        else:
            most_common_labels = label_counts.most_common()
            if len(most_common_labels) > 1 and most_common_labels[0][1] == most_common_labels[1][1]:
                majority_label = "undecided"
            else:
                majority_label = most_common_labels[0][0]

        # Majority target
        target_counts = Counter(targets)
        if not target_counts:
            majority_target = "undecided"
        else:
            most_common_targets = target_counts.most_common()
            if len(most_common_targets) > 1 and most_common_targets[0][1] == most_common_targets[1][1]:
                majority_target = "undecided"
            else:
                majority_target = most_common_targets[0][0]

        rows.append([post_id, sentence, majority_label, majority_target])

    df = pd.DataFrame(rows, columns=["id", "sentence", "majority_label", "majority_target"])
    
    return df


def sample_balanced_data(df, total_samples=2000, offensive_ratio=0.25, seed=42):
    
    # Exclude undecided rows
    df = df[(df["majority_label"] != "undecided") & (df["majority_target"] != "undecided")].copy()
    
    # Define per-source sample sizes
    df["source"] = df["id"].apply(lambda x: "twitter" if "twitter" in x else "gab")
    per_source = total_samples // 2
    offensive_per_source = int(per_source * offensive_ratio)
    non_offensive_per_source = per_source - offensive_per_source

    sampled_frames = []

    for source in ["twitter", "gab"]:
        source_df = df[df["source"] == source]

        # Sample offensive
        offensive_df = source_df[source_df["majority_label"] == "offensive"]
        offensive_sample = offensive_df.sample(n=offensive_per_source, random_state=seed)
        sampled_frames.append(offensive_sample)

        # Sample non-offensive
        non_offensive_df = source_df[source_df["majority_label"] == "non-offensive"]
        non_offensive_sample = non_offensive_df.sample(n=non_offensive_per_source, random_state=seed)
        sampled_frames.append(non_offensive_sample)

    final_sample = pd.concat(sampled_frames).sample(frac=1, random_state=seed).reset_index(drop=True)
    return final_sample
    

def print_stats_table(df):

    dists = {}
    columns = ["offensive", "target", "time_bin"]
    for col in columns:
        dists[col] = df[col].value_counts().rename("count")
    dist_table = pd.concat(dists, axis=0)

    latex_table = dist_table.to_frame().to_latex(
        index=True, header=True,bold_rows=False,longtable=False,
        escape=True,multicolumn=True,multicolumn_format="c",
        caption="Distribution of categories across annotation data",
        label="tab:hatexplain-data-stats"
    )
    print(latex_table)


def main(hatexplain_json, output_file):

    with open(hatexplain_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    df = convert_data(data)
    data_sample = sample_balanced_data(df)

    data_sample["offensive"] = data_sample["majority_label"].map(anno_maps["offensive"])
    data_sample["target"] = data_sample["majority_target"].map(anno_maps["target"])
    data_sample["time_bin"] = data_sample["source"].map(anno_maps["time_bin"])

    print_stats_table(data_sample)

    data_sample.to_csv(output_file, index=False, sep=';')
