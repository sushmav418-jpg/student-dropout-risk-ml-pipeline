import pandas as pd
import requests
import os
import zipfile
from io import BytesIO

def download_dataset(save_path: str = "data/raw/student_data.csv"):
    """Download UCI Student Dropout dataset"""
    url = "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip"
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Download the zip file
    print(f"Downloading from {url}...")
    response = requests.get(url)
    
    # Unzip and extract the CSV
    with zipfile.ZipFile(BytesIO(response.content)) as z:
        # Find the CSV file (usually named something like 'data.csv')
        csv_files = [f for f in z.namelist() if f.endswith('.csv')]
        if csv_files:
            with z.open(csv_files[0]) as f:
                df = pd.read_csv(f, delimiter=';')
                df.to_csv(save_path, index=False)
                print(f"Dataset saved to {save_path}")
        else:
            print("No CSV file found in the zip archive")

def load_data(path: str = "data/raw/student_data.csv") -> pd.DataFrame:
    """Load the student dropout dataset"""
    df = pd.read_csv(path, delimiter=";")
    return df

if __name__ == "__main__":
    # First download the dataset
    download_dataset()
    
    # Then load and explore it
    df = load_data()
    print(f"Dataset shape: {df.shape}")
    print("\nTarget variable distribution:")
    print(df["Target"].value_counts())