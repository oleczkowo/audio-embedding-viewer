import sys
from typing import Annotated

import typer
from rich import print

sys.path.insert(0, "build")

print(":toolbox:  [cyan]Launching the embedding upload tool...[/cyan]\n")

from pathlib import Path

from python.embed_manager.embed_manager import EmbedManager
from python.embedder.embedder import Embedder


app = typer.Typer()


@app.callback(invoke_without_command=True)
def main(path: Annotated[str, typer.Argument()] = "sample_audio"):
    embedder = Embedder()
    store = EmbedManager(data_dir="data")

    audio_files = list(Path(path).glob("*.wav"))

    if not audio_files:
        print("[bold red]No audio files in :file_folder:  [italic]sample_audio/[/italic][/bold red] ")
        print(f"Looking in: :file_folder:  [italic]{Path('sample_audio').absolute()}[/italic]")
        sys.exit(1)

    total_added = len(audio_files)
    for audio_file in audio_files:
        try:
            embedding = embedder.get_audio_embedding(str(audio_file))
            embedding = embedding.squeeze()
            store.add_embedding(embedding, audio_file.stem)
            print(f":cd:  [cyan]Added:[/cyan] {audio_file.stem}")
        except Exception as e:
            print(f":no_entry:  [red]Failed {audio_file.stem}: {e}[/red]")
            total_added -= 1

    store.save()
    print(f"\n :fast-forward_button:  [green]Added {total_added} embeddings [/green]")
    print(f":musical_notes:  [bold green]Total embeddings:[/bold green] {len(store)}")


if __name__ == "__main__":
    main()
