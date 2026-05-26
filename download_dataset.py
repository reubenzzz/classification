import requests
import re
import os
import sys

def download_file_from_google_drive(file_id, dest_dir="."):
    url = "https://docs.google.com/uc?export=download"
    session = requests.Session()

    print(f"Connecting to Google Drive to download file ID: {file_id}...")
    try:
        response = session.get(url, params={'id': file_id}, stream=True)
    except Exception as e:
        print(f"Error establishing connection: {e}", file=sys.stderr)
        return None

    token = None
    for key, value in response.cookies.items():
        if key.startswith('download_warning'):
            token = value
            break

    if token:
        print("Large file warning detected. Confirming download...")
        params = {'id': file_id, 'confirm': token}
        try:
            response = session.get(url, params=params, stream=True)
        except Exception as e:
            print(f"Error during confirmation request: {e}", file=sys.stderr)
            return None

    # Detect filename from Content-Disposition header
    filename = "sentiment_dataset.csv"  # fallback default
    cd_header = response.headers.get('Content-Disposition')
    if cd_header:
        match = re.search(r'filename="([^"]+)"', cd_header)
        if match:
            filename = match.group(1)
        else:
            match = re.search(r'filename=([^;]+)', cd_header)
            if match:
                filename = match.group(1).strip()
    
    dest_path = os.path.join(dest_dir, filename)
    print(f"Downloading file to {dest_path}...")
    
    try:
        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(32768):
                if chunk:
                    f.write(chunk)
        print(f"Download complete! Saved as: {dest_path}")
        return dest_path
    except Exception as e:
        print(f"Error writing file: {e}", file=sys.stderr)
        return None

if __name__ == "__main__":
    file_id = "1QtBFsKe13SzgKomT3RGjwKig80hHjGqD"
    download_file_from_google_drive(file_id)
