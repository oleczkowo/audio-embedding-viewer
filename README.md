# ZPR-ZPRP-2025Z

### WIP:
To run the C++ extension package, some additional libraries are necessary. 
In `Python3.{i}-dev` distributions, these should be present along with the `Python.h` file.
Regular distros ~~don't~~ shouldn't have said libraries so they aren't recommended for the development of extension modules.

All dependencies should be added to `pyproject.toml` in their respective areas.
This ~~has~~ should have the benefit of automatically installing requirements when building.

The current version uses a placeholder package `embedalgo` with `dummy.cpp`.
These are demos made only to test the functionality and as a basic example for future development.
The package along with its contents and references in `pyproject.toml` should be replaced.


### How do I run this?
`streamlit run src/main.py`

Ensure `ffmpeg` is installed in your system to use non-.wav files.
Run `$ pip install .`, the package should build and install defined requirements.

`populate` - tool for batch uploads

#### Quick fixes:
1. `pip._vendor.tomli.TOMLDecodeError: Invalid statement (at line 1, column 1)`:
Check for a BOM character at the beginning of `pyproject.toml`: `$ head -5 pyproject.toml | cat -A`.
Delete it if applicable.
2. `Fatal error: Python.h` - switch to `python3.xx-dev` version
3. `RuntimeError: Cannot load audio from file: 'ffprobe' not found.` 
Install `ffmpeg` in your system to use non-WAV audio file formats and make sure `ffprobe` is in your PATH.

### Useful links:
C API types:
https://docs.python.org/3/c-api/concrete.html#sequence-objects