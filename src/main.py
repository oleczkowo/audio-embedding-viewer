import numpy as np
from python.embedder.embedder import Embedder
# from embedder.tsne.tsne import ClapModelTSNE
import sys
import streamlit as st
import plotly.express as px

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

# --- Application Entry Point ---
if __name__ == "__main__":
    st.set_page_config(layout="wide")
    st.header("ZPRP 07: Audio Embedding Browser (Prototype)")
    ss = st.session_state
    input_c, output_c = st.columns(2)

    form = input_c.form("input")
    form.audio_input("Record audio", key="recorder")
    form.file_uploader("...or upload a file", type="wav", key="uploader")
    form.text_input("Text query", max_chars=100, key="query")
    form.form_submit_button("Submit")

    input_c.container(border=True).write(ss.query if ss.query else "Output")

    fig = px.scatter_3d(x=np.random.default_rng(1).standard_normal(10),
                        y=np.random.default_rng(2).standard_normal(10),
                        z=np.random.default_rng(3).standard_normal(10))
    fig.update_layout(margin=dict(t=0, b=0))
    output_c.container(border=True).plotly_chart(fig)
