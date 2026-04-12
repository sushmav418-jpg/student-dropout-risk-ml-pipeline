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
    
    # Skip if file already exists
    if os.path.exists(save_path):
        print(f"Dataset already exists at {save_path}. Skipping download.")
        return
    
    # Download the zip file
    print(f"Downloading from {url}...")
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        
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
    except zipfile.BadZipFile as e:
        print(f"Error: Downloaded file is not a valid zip. The UCI repository URL may have changed.")
        print(f"Using existing data in {os.path.dirname(save_path)}")
    except requests.RequestException as e:
        print(f"Error downloading dataset: {e}")
        print(f"Using existing data in {os.path.dirname(save_path)}")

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