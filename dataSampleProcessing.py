import json
import os
import random
from collections import defaultdict

# Folder with the dataset files
DATASET_DIR = 'dataset'
OUTPUT_DIR = 'output'
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'merged_output.json')

# Step 1: Group files by dataset group
file_groups = defaultdict(dict)

# Lambda to normalize group names
extract_group = lambda filename, suffix: filename.replace(suffix, '').replace('_detection_packet', '')

for filename in os.listdir(DATASET_DIR):
    if not filename.endswith('.json'):
        continue

    if filename.endswith('_train.json'):
        group = extract_group(filename, '_train.json')
        file_groups[group]['train'] = filename
    elif filename.endswith('_test.json'):
        group = extract_group(filename, '_test.json')
        file_groups[group]['test'] = filename
    elif filename.endswith('_label.json'):
        group = extract_group(filename, '_label.json')
        file_groups[group]['label'] = filename
        print(filename)


output_data = []

# Step 2: Process each group
for group, files in file_groups.items():
    # Load label once per group
    label = []
    label_file = files.get('label')
    if label_file:
        label_path = os.path.join(DATASET_DIR, label_file)
        with open(label_path, 'r', encoding='utf-8') as lf:
            try:
                label = json.load(lf)
                if isinstance(label, dict):
                    # Convert dict to list of {"name": ..., "id": ...}
                    label = [{"name": k, "id": v} for k, v in label.items()]
            except json.JSONDecodeError:
                lf.seek(0)
                label = [json.loads(line) for line in lf]

    for split in ['train', 'test']:
        if split not in files:
            continue

        filepath = os.path.join(DATASET_DIR, files[split])

        with open(filepath, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]

        # Try to parse the first record
        try:
            parsed_data = json.loads("".join(lines))  # JSON array
            first_record = parsed_data[0] if isinstance(parsed_data, list) else parsed_data
        except json.JSONDecodeError:
            first_record = json.loads(lines[0])  # NDJSON format

        # Add metadata
        first_record['group'] = group
        first_record['split'] = split
        first_record['source_file'] = files[split]

        # Add 5 random raw lines
        first_record['raw_random_lines'] = random.sample(lines, min(5, len(lines)))

        # Attach group label
        first_record['label'] = label

        output_data.append(first_record)

# Step 3: Save output
with open(OUTPUT_FILE, 'w', encoding='utf-8') as out:
    json.dump(output_data, out, indent=2, ensure_ascii=False)

print(f"Merged records saved to {OUTPUT_FILE}")
