import os
import sys
import time
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

current_dir = os.getcwd()
sys.path.append(os.path.join(current_dir, "src"))
sys.path.append(os.path.join(current_dir, "build"))

try:
    from python.embed_manager.embed_manager import EmbedManager
    from python.embedder.embedder import Embedder
    from python.embedder.tsne.tsne import ClapModelTSNE
    from python.embedder.umap.umap import ClapModelUMAP
except ImportError as e:
    st.error(f"Import Error: {e}. Ensure you are running from the project root.")
    st.stop()


# --- CONSTANTS ---
CHECKPOINT_FILE = "models/music_speech_audioset_epoch_15_esc_89.98.pt"
SIMILARITY_INFO = """
**Cosine Similarity** measures the angle between the Audio vector and the Text vector.
- **1.0**: Perfect match (Same meaning).
- **0.0**: No correlation.
- **-1.0**: Opposite meaning.
"""

# --- INITIALIZATION ---
ss = st.session_state

if "init_done" not in ss:
    with st.spinner("Initializing System (AI Model & C++ Backend)..."):
        if os.path.exists(CHECKPOINT_FILE):
            ss.embedder = Embedder(checkpoint_path=CHECKPOINT_FILE)
            ss.random_weights_mode = False
        else:
            ss.embedder = Embedder()
            ss.random_weights_mode = True

        ss.manager = EmbedManager()
        ss.query_history = []
        ss.init_done = True

if ss.get("random_weights_mode", False):
    st.warning(
        f"**MISSING CHECKPOINT:** File `{CHECKPOINT_FILE}` not found.  \n"
        "The model is running on **RANDOM WEIGHTS**.  \n"
        "Similarity score will be meaningless (Demo Mode).",
    )

ai_embedder = ss.embedder
db_manager = ss.manager


# --- HELPER FUNCTIONS ---
def render_custom_progress_bar(score: float) -> None:
    """
    Renders a custom HTML progress bar with color coding based on the score.

    Args:
        score (float): Similarity score between -1.0 and 1.0.

    Returns:
        None: This function renders HTML directly to the Streamlit app.
    """

    safe_score = max(0.0, min(1.0, float(score)))

    if safe_score > 0.45:
        color = "#28a745"
        label = "HIGH MATCH"
    elif safe_score > 0.2:
        color = "#ffc107"
        label = "MODERATE"
    else:
        color = "#dc3545"
        label = "LOW MATCH"

    st.markdown(
        f"""
            <div style="
                background-color: #262730; border-radius: 5px;
                height: 60px; width: 100%;">
                <div style="
                    background-color: {color}; width: {safe_score * 100}%; height: 100%;
                    border-radius: 5px; overflow: hidden;
                    line-height: 25px; padding-right: 10px;">
                </div>
            </div>
            <p style="font-size: 12px; color: gray; margin-top: 5px;">
                Verdict: <b>{label}</b>
            </p>
        """,
        unsafe_allow_html=True,
    )


def get_embedding_safe(
    input_type: str,
    file_val: Optional[Any],
    text_val: Optional[str],
    mic_val: Optional[Any],
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """
    Generalizes embedding extraction for different input types (Text/Audio/Mic).

    Args:
        input_type (str): "Text" or "Audio".
        file_val: Uploaded file object (if any).
        text_val: Input text string (if any).
        mic_val: Recorded audio object (if any).

    Returns:
        Tuple[Optional[np.ndarray], Optional[str]]: The embedding vector and an error message (if any).
    """

    if input_type == "Text":
        if not text_val:
            return None, "Please enter text."
        return ai_embedder.get_text_embedding(text_val), None

    elif input_type == "Audio":
        source = file_val if file_val else mic_val
        if not source:
            return None, "Please upload or record audio."
        return ai_embedder.get_audio_embedding(source), None

    return None, "Unknown Input Type"


def calculate_similarity_metrics(
    type_a: str,
    file_a: Any,
    txt_a: str,
    mic_a: Any,
    type_b: str,
    file_b: Any,
    txt_b: str,
    mic_b: Any,
) -> Tuple[Optional[float], str]:
    """
    Computes Cosine Similarity between two inputs (A and B).

    Args:
        type_a (str): Type of the first input ("Text" or "Audio").
        file_a (Any): File object for input A (if uploaded).
        txt_a (str): Text string for input A.
        mic_a (Any): Recorded audio object for input A.
        type_b (str): Type of the second input ("Text" or "Audio").
        file_b (Any): File object for input B (if uploaded).
        txt_b (str): Text string for input B.
        mic_b (Any): Recorded audio object for input B.

    Returns:
        Tuple[Optional[float], str]: The similarity score and a debug string.
    """

    emb_a, err_a = get_embedding_safe(type_a, file_a, txt_a, mic_a)
    emb_b, err_b = get_embedding_safe(type_b, file_b, txt_b, mic_b)

    if err_a:
        return None, f"Input A Error: {err_a}"
    if err_b:
        return None, f"Input B Error: {err_b}"

    if emb_a is None or emb_b is None:
        return None, "Embedding generation failed."

    similarity = (emb_a * emb_b).sum() / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b))

    ss.last_similarity = similarity

    debug_str = (
        f"Input A Shape: {emb_a.shape}\n"
        f"Input B Shape: {emb_b.shape}\n"
        f"Similarity Score: {similarity:.4f}\n"
        f"Preview A (first 5): {emb_a[:5].tolist()}...\n"
        f"Preview B (first 5): {emb_b[:5].tolist()}..."
    )
    return float(similarity), debug_str


def make_input_column(column_label: str) -> Tuple[str, Any, str, Any]:
    """
    Renders UI widgets for a single input column (Text/Audio/Mic).

    Args:
        column_label (str): Label for the column (e.g., "A" or "B").

    Returns:
        Tuple: Selected input type, file object, text string, mic object.
    """

    st.info(f"**Input {column_label}**")

    input_type = st.radio(
        f"Choose input type ({column_label})",
        ["Text", "Audio"],
        key=f"type_{column_label}",
        horizontal=True,
    )
    txt_input = (
        st.text_input(
            f"Type your text ({column_label})", max_chars=100, key=f"txt_{column_label}"
        )
        if input_type == "Text"
        else None
    )
    file_input = (
        st.file_uploader(
            f"Drop your audio file ({column_label})",
            type="wav",
            key=f"file_{column_label}",
        )
        if input_type == "Audio"
        else None
    )
    mic_input = (
        st.audio_input(f"Record your audio ({column_label})", key=f"mic_{column_label}")
        if input_type == "Audio"
        else None
    )

    return input_type, file_input, txt_input, mic_input


def render_visualization_plot(algo_type: str, viz_mode: str) -> None:
    """
    Prepares data and renders a 2D or 3D scatter plot of audio embeddings.

    This function aggregates embeddings from the database and the session history (search queries),
    applies dimensionality reduction (T-SNE or UMAP), and displays an interactive Plotly chart.

    Args:
        algo_type (str): The dimensionality reduction algorithm to use.
                         Expected values: "T-SNE" or "UMAP".
        viz_mode (str): The visualization mode.
                        Expected values: "2D" or "3D".

    Returns:
        None: This function renders UI elements directly via Streamlit.
    """

    if len(db_manager.embeddings) < 2:
        st.warning(
            "Database is empty or has too few samples. Use 'Add to Database' or run populate.py"
        )
        return

    embeddings_list = [e for e in db_manager.embeddings]
    names = [
        db_manager.get_metadata(i).get("custom_name", str(i))
        for i in range(len(db_manager.embeddings))
    ]
    groups = ["Stored Audio"] * len(embeddings_list)
    sizes = [5] * len(embeddings_list)

    for history_item in ss.query_history:
        embeddings_list.append(history_item["vector"])
        names.append(f"Query: {history_item['text']}")
        groups.append("Search Query")
        sizes.append(5)

    embeddings_matrix = np.vstack(embeddings_list)

    try:
        n_components = 3 if viz_mode == "3D" else 2

        reducer = None
        if algo_type == "T-SNE":
            perplexity_val = min(30.0, len(embeddings_matrix) - 1.0)
            reducer = ClapModelTSNE(
                n_components=n_components, perplexity=perplexity_val
            )
        else:
            reducer = ClapModelUMAP(n_components=n_components)

        coords = reducer.fit_transform(embeddings_matrix)

        if viz_mode == "3D":
            df = pd.DataFrame(
                {
                    "x": coords[:, 0],
                    "y": coords[:, 1],
                    "z": coords[:, 2],
                    "Label": names,
                    "Type": groups,
                    "Size": sizes,
                }
            )
            fig = px.scatter_3d(
                df,
                x="x",
                y="y",
                z="z",
                color="Type",
                hover_name="Label",
                size="Size",
                size_max=15,
                opacity=0.8,
                height=700,
                color_discrete_map={"Stored Audio": "blue", "Search Query": "red"},
            )
        else:
            df = pd.DataFrame(
                {
                    "x": coords[:, 0],
                    "y": coords[:, 1],
                    "Label": names,
                    "Type": groups,
                    "Size": sizes,
                }
            )
            fig = px.scatter(
                df,
                x="x",
                y="y",
                color="Type",
                hover_name="Label",
                size="Size",
                size_max=15,
                opacity=0.8,
                height=700,
                title="2D Projection",
                color_discrete_map={"Stored Audio": "blue", "Search Query": "red"},
            )

        st.plotly_chart(fig, width="stretch")

    except Exception as e:
        st.error(f"Visualization Error: {e}")


# --- APPLICATION ENTRY POINT ---
def main():
    st.set_page_config(layout="wide")
    st.header("ZPRP 07: Audio Embedding Browser (Prototype v2.0)")
    st.caption(
        "Backend: C++ KD-Tree | AI Model: CLAP | Visualization: T-SNE/UMAP | Frontend: Streamlit"
    )

    tab_comparator, tab_explorer = st.tabs(["Comparator", "Database Explorer"])

    # --- TAB 1: COMPARATOR ---
    with tab_comparator:
        st.subheader("Compare two inputs (Audio or Text)")

        left_col, right_col = st.columns([4, 4])

        with left_col:
            type_a, file_a, txt_a, mic_a = make_input_column("A")
        with right_col:
            type_b, file_b, txt_b, mic_b = make_input_column("B")

        st.markdown("---")

        # Similarity Calculation
        if st.button("Calculate Similarity", width="stretch"):
            with st.spinner("Computing..."):
                sim_score, debug_info = calculate_similarity_metrics(
                    type_a, file_a, txt_a, mic_a, type_b, file_b, txt_b, mic_b
                )

                if sim_score is None:
                    st.error(debug_info)
                else:
                    with st.expander("How does this score work?"):
                        st.write(SIMILARITY_INFO)

                    metric_col, bar_col = st.columns([1, 3])

                    with metric_col:
                        st.metric("Similarity", f"{sim_score:.4f}")

                    with bar_col:
                        render_custom_progress_bar(sim_score)

                    with st.expander("Debug Details (Original Output)"):
                        st.text(debug_info)

    # --- TAB 2: DATABASE EXPLORER ---
    with tab_explorer:
        st.subheader("Database Manager & Visualization")

        controls_col, vis_col = st.columns([1, 3])

        # --- LEFT PANEL: CONTROLS ---
        with controls_col:
            # Add New File
            with st.expander("Add to Database", expanded=False):
                new_file = st.file_uploader("Add .wav", type="wav", key="new_f")
                new_name = st.text_input("Name:", key="new_n")

                if st.button("Add File"):
                    if new_file:
                        try:
                            vector = ai_embedder.get_audio_embedding(new_file)
                            name = new_name if new_name else new_file.name
                            idx = db_manager.add_embedding(vector, name)

                            if idx is not None:
                                db_manager.save()
                                st.success(f"Added: {name} (ID: {idx})")
                                time.sleep(1)
                                st.rerun()
                            else:
                                st.warning(f"Duplicate detected! '{name}' skipped.")

                        except Exception as e:
                            st.error(f"Error: {e}")

            st.markdown("---")

            # Search Controls
            st.markdown("### Searching")
            search_query = st.text_input("Query:", key="search_query")
            neighbor_count = st.slider("Neighbors:", 1, 10, 5)

            # C++ Engine Selection
            st.markdown("### Search Engine")
            algo_choice = st.radio(
                "Algorithm:", ["BallTree", "KDTree"], horizontal=True
            )
            algo_key = algo_choice.lower()

            # Visualization Controls
            st.markdown("### Visualization")
            algo_type = st.radio("Algorithm:", ["T-SNE", "UMAP"])
            viz_mode = st.radio("Mode:", ["2D", "3D"], horizontal=True)

            # Search Logic
            if st.button("Search Database"):
                if search_query:
                    query_vector = ai_embedder.get_text_embedding(search_query)
                    results = db_manager.get_neighbors_info(
                        query_vector, k=neighbor_count, algo=algo_key
                    )

                    st.write("Results (Distance):")
                    for r in results:
                        with st.container(border=True):
                            c1, c2 = st.columns([5, 3])
                            c1.markdown(f"**{r['custom_name']}**")
                            c1.caption(f"Dist: {r['distance']:.4f} | ID: {r['index']}")

                            c2.markdown(f"`{r['search_time']*1000:.2f} ms`")

                    ss.query_history.append(
                        {"text": search_query, "vector": query_vector}
                    )

            if st.button("Clear History"):
                ss.query_history = []
                st.rerun()

        # --- RIGHT PANEL: VISUALIZATION ---
        with vis_col:
            render_visualization_plot(algo_type, viz_mode)


if __name__ == "__main__":
    main()
