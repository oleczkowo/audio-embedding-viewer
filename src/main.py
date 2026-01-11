import gradio as gr
import numpy as np
from python.embedder.embedder import Embedder
# from embedder.tsne.tsne import ClapModelTSNE

# embedder = Embedder(checkpoint_path="music_speech_audioset_epoch_15_esc_89.98.pt")
embedder = Embedder()


def process_audio(audio_file_path, text_input):
    if audio_file_path is None:
        return "Error: Please upload an audio file."

    if not text_input:
        return "Error: Please enter a text query."

    audio_embedding = embedder.get_audio_embedding(audio_file_path)
    text_embedding = embedder.get_text_embedding(text_input)

    similarity = (audio_embedding * text_embedding).sum() / (
        # audio_embedding.norm() * text_embedding.norm()
        np.linalg.norm(audio_embedding) * np.linalg.norm(text_embedding)
    )

    return (
        f"Audio embedding shape: {audio_embedding.shape}\n"
        f"Text embedding shape: {text_embedding.shape}\n"
        f"Similarity score: {similarity:.4f}\n"
        # f"Audio preview: {audio_embedding[0][:5].tolist()}\n"
        # f"Text preview: {text_embedding[0][:5].tolist()}"
        f"Audio preview: {audio_embedding[0].tolist()}\n"
        f"Text preview: {text_embedding[0].tolist()}"
    )


iface = gr.Interface(
    fn=process_audio,
    inputs=[
        gr.Audio(type="filepath", label="Audio File", format='wav'),
        gr.Textbox(label="Text Query", max_length=100)
    ],
    outputs="text",
    title="ZPRP 07: Audio Embedding Browser",
)

if __name__ == "__main__":
    print("Launching Gradio interface...")
    iface.launch()
