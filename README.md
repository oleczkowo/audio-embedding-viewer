# ZPR-ZPRP-2025Z
Contrastive Language-Audio Pretraining (CLAP) based tool for creating and viewing audio and text embeddings. It is a streamlit web application utilising `T-SNE` and `Umap` dimensionality reduction algorithms for visualisation purposes. In comparison mode, the program takes two inputs (either text or audio) and generates their similarity score. The embeddings are handled by a `C++` external module that implements a `k-d tree` data structure for quick search and retrieval. Additionally, a custom script is provided for batch audio uploads. 

*Inspired by the LAION-AI / CLAP project:*
https://github.com/LAION-AI/CLAP
### How do I run this?
##### First of all: build the package
`$ pip install .` - installs the necessary dependencies, builds the `cpp` external module 
and sets up console scripts for ease of use
##### Main app:
`streamlit run src/main.py` - runs the main program in browser, available on localhost.
The app is made up of two main tabs:
1. The comparator: calculates the similarity score between two inputs based on their vectors in the
embedded space. Both of the inputs can independently be a text query or an audio file either uploaded
or recorded from the user's microphone. Similarity score varies between 1.0 and -1.0 with the latter meaning
inputs are opposite of each other and 0.0 mapping to a lack of correlation.
2. Database manager: its main function is to visualize previously uploaded files and queries on an interactive plot.
There are 2 different algorithms available for the dimensionality reduction: `T-SNE` and `UMAP`.
Another choice available is that of the desired dimensionality of the output, either 2D or 3D.
Optionally, this view allows uploading new files to the database - it may be necessary to
populate the `db` before any figure is generated. This task can also be done in a batch with the use of a script.
Analogically, a search query can be input which in addition outputs a list of the few closest embeddings

#### Console scripts:
`populate` - a tool for batch audio uploads to the `db`.
An optional positional argument can be passed to the script like so:
`$ populate [path]`
to specify the path to the directory containing the audio files (with a .wav extension).
The default path is `sample_audio/` in the working directory

### Quick fixes for possible issues:
1. `pip._vendor.tomli.TOMLDecodeError: Invalid statement (at line 1, column 1)`:
Check for a BOM character at the beginning of `pyproject.toml`: `$ head -5 pyproject.toml | cat -A`.
Delete if applicable.
2. `RuntimeError: Cannot load audio from file: 'ffprobe' not found.` 
Install `ffmpeg` in your system to use non-WAV audio file formats and make sure `ffprobe` is in your PATH.
3. Issues with CUDA:
Different versions of `pytorch` support different versions of `CUDA` Compute Capabilities (CC)
https://developer.nvidia.com/cuda/gpus and also (...)/legacy is a list of GPUs and their CC,
unfortunately there isn't a corresponding table for `pytorch` support so it is a matter of trial and error to find
one that is working
4. `ERROR: Exception:
...
assert len(weights) == expected_node_count
AssertionError`
Can occur while building the package, `pip install --upgrade pip` should fix it