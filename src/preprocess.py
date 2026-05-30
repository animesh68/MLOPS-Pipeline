import re
import string
import pandas as pd
import sys
import os

def clean_text(text):
    text = str(text).lower()
    # remove urls
    text = re.sub(r"http\S+", "", text)
    # remove mentions
    text = re.sub(r"@\w+", "", text)
    # remove hashtags
    text = re.sub(r"#\w+", "", text)
    # remove numbers
    text = re.sub(r"\d+", "", text)
    # remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # remove extra spaces
    return text.strip()

def main(input_path, output_path):
    print(f"Starting preprocessing: {input_path} -> {output_path}")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input data not found at {input_path}")
    
    df = pd.read_csv(input_path)
    df.dropna(inplace=True)
    
    # Standardize column names
    if len(df.columns) >= 2:
        df.columns = ["comment", "sentiment"]
        
    df["comment"] = df["comment"].apply(clean_text)
    
    # Ensure parent directories exist
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
        
    df.to_csv(output_path, index=False)
    print("Preprocessing completed successfully!")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python src/preprocess.py <input_csv> <output_csv>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
