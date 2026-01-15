import os
import sys

import requests

MODEL_DIR = "models"
MODEL_FILENAME = "music_speech_audioset_epoch_15_esc_89.98.pt"
MODEL_URL = "https://huggingface.co/lukewys/laion_clap/resolve/main/music_speech_audioset_epoch_15_esc_89.98.pt"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILENAME)


def download_file():
    if not os.path.exists(MODEL_DIR):
        print(f"📂 Creating directory: {MODEL_DIR}")
        os.makedirs(MODEL_DIR, exist_ok=True)

    if os.path.exists(MODEL_PATH):
        print(f"Model found at '{MODEL_PATH}'. Skipping download.")
        return

    print(f"⬇Downloading model to '{MODEL_DIR}'... (approx. 600 MB)")

    try:
        response = requests.get(MODEL_URL, stream=True)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        block_size = 1024

        with open(MODEL_PATH, "wb") as file:
            downloaded = 0
            for data in response.iter_content(block_size):
                file.write(data)
                downloaded += len(data)

                if total_size > 0:
                    percent = downloaded * 100 / total_size
                    sys.stdout.write(f"\rDownloading: {percent:.1f}%")
                    sys.stdout.flush()

        print(f"\nDownload complete: {MODEL_PATH}")

    except Exception as e:
        print(f"\nError downloading model: {e}")

        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
        sys.exit(1)


if __name__ == "__main__":
    download_file()
