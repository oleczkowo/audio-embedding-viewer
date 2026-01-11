import numpy as np
from python.embedder.embedder import Embedder
# from embedder.tsne.tsne import ClapModelTSNE
from sklearn.manifold import TSNE
import streamlit as st
import plotly.express as px

ss = st.session_state

def process_audio(audio_file_path, text_input):
    if audio_file_path is None:
        return "Error: Please upload an audio file."

    if not text_input:
        return "Error: Please enter a text query."

    # embedder = Embedder(checkpoint_path="music_speech_audioset_epoch_15_esc_89.98.pt")
    embedder = Embedder()

    audio_embedding = embedder.get_audio_embedding(audio_file_path)
    text_embedding = embedder.get_text_embedding(text_input)

    similarity = (audio_embedding * text_embedding).sum() / (
        # audio_embedding.norm() * text_embedding.norm()
        np.linalg.norm(audio_embedding) * np.linalg.norm(text_embedding)
    )

    ss.audio_embed = audio_embedding
    ss.txt_embed = text_embedding
    ss.similarity = similarity
    ss.out = (
        f"Audio embedding shape: {audio_embedding.shape}\n"
        f"Text embedding shape: {text_embedding.shape}\n"
        f"Similarity score: {similarity:.4f}\n"
        # f"Audio preview: {audio_embedding[0][:5].tolist()}\n"
        # f"Text preview: {text_embedding[0][:5].tolist()}"
        f"Audio preview: {audio_embedding[0].tolist()}\n"
        f"Text preview: {text_embedding[0].tolist()}"
    )
    return ss.out

def on_submit():
    if ss.get("text_input", None):
        if ss.get("audio_file", None):
            process_audio(ss.audio_file, ss.text_input)
        elif ss.get("audio_recorded", None):
            process_audio(ss.audio_recorded, ss.text_input)
        else:
            st.warning("Please upload or record audio.")
    else:
        st.warning("Please insert a text query.")

def main():
    st.set_page_config(layout="wide")
    st.header("ZPRP 07: Audio Embedding Browser (Prototype)")
    input_c, output_c = st.columns(2)

    form = input_c.form("input")
    form.file_uploader("Upload a file", type="wav", key="audio_file")
    form.audio_input("or record audio", key="audio_recorded")
    form.text_input("Text query", max_chars=100, key="text_input")
    form.form_submit_button("Submit", on_click=on_submit)

    out_text = input_c.container(border=True)
    out_text.write("**Output:**")
    if "out" in ss.keys():
        out_text.write(ss.out)

    if "audio_embed" in ss.keys():
        fig = px.scatter_3d(x=ss.audio_embed[0:9],
                            y=ss.audio_embed[10:19],
                            z=ss.audio_embed[20:29],)
        fig.update_layout(margin=dict(l=0, r=0, b=0, t=0))
        output_c.container(border=True).plotly_chart(fig)

# --- Application Entry Point ---
if __name__ == "__main__":
    main()
