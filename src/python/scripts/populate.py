import sys

sys.path.insert(0, "build")

from pathlib import Path

from python.embed_manager.embed_manager import EmbedManager
from python.embedder.embedder import Embedder

embedder = Embedder()
store = EmbedManager(data_dir="data")

audio_files = list(Path("sample_audio").glob("*.wav"))

if not audio_files:
    print("No audio files in sample_audio/ directory")
    print(f"Looking in: {Path('sample_audio').absolute()}")
    sys.exit(1)

for audio_file in audio_files:
    try:
        embedding = embedder.get_audio_embedding(str(audio_file))
        embedding = embedding.squeeze()
        store.add_embedding(embedding, audio_file.stem)
        print(f"Added: {audio_file.stem}")
    except Exception as e:
        print(f"Failed {audio_file.stem}: {e}")

store.save()
print(f"\nTotal embeddings: {len(store)}")
