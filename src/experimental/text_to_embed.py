import laion_clap
import gradio as gr
import sys
import torch
import numpy as np


CLAP_MODEL_PATH = "music_speech_audioset_epoch_15_esc_89.98.pt"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


clap_model: laion_clap.CLAP_Module = None


def initialize_clap():
    global clap_model

    try:
        model = laion_clap.CLAP_Module(amodel='HTSAT-base',
                                       enable_fusion=False)
        model.load_ckpt(CLAP_MODEL_PATH)
        model.to(device)
        model.eval()

        print(f"CLAP initialization complete. Model loaded to {device}.")

        clap_model = model

    except Exception as e:
        print(f"ERROR: Failed to load CLAP model. Error: {e}", file=sys.stderr)
        sys.exit(1)


def get_text_embedding(text_input: str) -> np.ndarray:
    global clap_model
    if clap_model is None:
        raise RuntimeError("CLAP model not initialized.")

    with torch.no_grad():
        result = clap_model.get_text_embedding([text_input])

    if isinstance(result, torch.Tensor):
        return result.cpu().numpy()

    if isinstance(result, np.ndarray):
        return result

    raise TypeError("CLAP model returned an unexpected type for embedding.")


def process_text_embedding(text_input: str):

    if not text_input:
        return "Error: Please enter a text query."

    print(f"Processing text query: '{text_input}'")

    try:
        embedding_vector = get_text_embedding(text_input)
    except Exception as e:
        return f"Error calculating embedding: {e}"

    if embedding_vector.ndim == 2:
        embedding_dimension = embedding_vector.shape[1]
        vector_1d = embedding_vector.flatten()
    else:
        vector_1d = embedding_vector
        embedding_dimension = len(vector_1d)

    truncated_vector_str = ", ".join([f"{x:.4f}" for x in vector_1d[:8]])

    full_vector_display = "\n".join(
        [f"{i+1}: {x:.8f}" for i, x in enumerate(vector_1d)])

    output_message = (
        f"Input Text: '{text_input}'\n\n"
        f"Embedding Dimension: {embedding_dimension} (Vector Size)\n"
        f"Model Device: {device}\n"
        f"Truncated Embedding Vector {truncated_vector_str}\n\n"
        f"CLAP Text Embedding Vector ({embedding_dimension} dimensions)\n"
        f"Type: {vector_1d.dtype}\n\n"
        f"{full_vector_display}"
    )

    return output_message


if __name__ == "__main__":
    initialize_clap()

    output_textbox = gr.Textbox(
        label="Embedding Output",
        lines=15,
        interactive=False,
    )

    iface = gr.Interface(
        fn=process_text_embedding,
        inputs=[
            gr.Textbox(label="Text Query (e.g., 'a cat meowing')", lines=2)
        ],
        outputs=output_textbox,
        title="CLAP Model Text Embedding",
    )

    print("Launching Gradio interface...")
    iface.launch()
