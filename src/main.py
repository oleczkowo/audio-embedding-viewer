import gradio as gr
import sys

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


def process_audio(audio_file_path, text_input):
    """
    Callback function executed by Gradio when the user clicks 'Submit'.
    This function serves as the main entry point for processing user input
    and calling the C++ extension.
    """

    # --- Input Validation ---
    if audio_file_path is None:
        return "Error: Please upload an audio file."

    if not text_input:
        return "Error: Please enter a text query."

    # --- Core Logic (Prototype) ---
    print(f"Received audio file path: {audio_file_path}")
    print(f"Received text query: {text_input}")

    # Call the 'dummy' function from our compiled C++ module.
    # In the prototype, this simply returns "Hello from c++!"
    result_from_cpp = dummy.dummy()

    # Return a formatted string to the Gradio output component.
    return (
        f"File Path: {audio_file_path}\n"
        f"Text Query: {text_input}\n"
        f"Result from C++: {result_from_cpp}"
    )


# --- Gradio Interface Setup ---
# This block defines the web UI components.
iface = gr.Interface(
    fn=process_audio,
    inputs=[
        gr.Audio(type="filepath", label="Audio File", format='wav', max_length=10*60),
        gr.Textbox(label="Text Query", max_length=100)
    ],
    outputs="text",
    title="ZPRP 07: Audio Embedding Browser (Prototype)",
)

# --- Application Entry Point ---
if __name__ == "__main__":
    print("Launching Gradio interface...")
    iface.launch()
