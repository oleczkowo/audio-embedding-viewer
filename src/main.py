import sys
import streamlit as st
from numpy.random import default_rng as rng
import plotly.express as px

# Attempt to import the compiled C++ module named "dummy"
try:
    import dummy
except ImportError:
    # This error indicates the C++ module has not been built or installed.
    print("ERROR: Could not import the C++ module (dummy).",
          file=sys.stderr)
    print("Have you successfully run 'pip install -e .' in your venv?",
          file=sys.stderr)
    sys.exit(1)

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

    fig = px.scatter_3d(x=rng(1).standard_normal(10),
                        y=rng(2).standard_normal(10),
                        z=rng(3).standard_normal(10))
    fig.update_layout(margin=dict(t=0, b=0))
    output_c.container(border=True).plotly_chart(fig)
