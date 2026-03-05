import json
import pandas as pd
import numpy as np
import argparse
import os

def generate_labels(metrics_file, output_file, image_root=None):
    with open(metrics_file, 'r') as f:
        data = json.load(f)
    
    df = pd.DataFrame(data)
    
    attributes = ['sharpness', 'texture', 'brightness', 'contrast']
    
    # Calculate quintiles for each attribute
    quintiles = {}
    for attr in attributes:
        quintiles[attr] = np.percentile(df[attr], [20, 40, 60, 80])
    
    def get_level(val, thresholds):
        if val <= thresholds[0]: return 1
        elif val <= thresholds[1]: return 2
        elif val <= thresholds[2]: return 3
        elif val <= thresholds[3]: return 4
        else: return 5

    training_data = []
    
    for idx, row in df.iterrows():
        img_path = row['image_path']
        if image_root:
            # If absolute path is needed relative to a root different from calculation time
            pass 

        # Create one conversation entry per attribute or combined?
        # Let's create one entry with multiple turns or one entry per attribute.
        # User request implies specific sentences: "A photo with {level} {attribute}"
        
        # Let's make a combined description or individual questions.
        # For strong alignment, individual questions are better.
        
        # 1. Sharpness
        level = get_level(row['sharpness'], quintiles['sharpness'])
        item = {
            "id": f"{os.path.basename(img_path)}_{idx}_sharpness",
            "image": img_path,
            "conversations": [
                {
                    "from": "human",
                    "value": "<image>\nAnalyze the frequency domain characteristics regarding sharpness."
                },
                {
                    "from": "gpt",
                    "value": f"A photo with level-{level} sharpness."
                }
            ]
        }
        training_data.append(item)
        
        # 2. Texture
        level = get_level(row['texture'], quintiles['texture'])
        item = {
            "id": f"{os.path.basename(img_path)}_{idx}_texture",
            "image": img_path,
            "conversations": [
                {
                    "from": "human",
                    "value": "<image>\nEvaluate the texture richness of this image."
                },
                {
                    "from": "gpt",
                    "value": f"A photo with level-{level} texture richness."
                }
            ]
        }
        training_data.append(item)
        
        # Add others if needed
        
    with open(output_file, 'w') as f:
        json.dump(training_data, f, indent=2)
    
    print(f"Generated {len(training_data)} training samples in {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, default="freq_training_data.json")
    args = parser.parse_args()
    
    generate_labels(args.metrics_file, args.output_file)
