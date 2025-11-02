# ZPR-ZPRP-2025Z

### WIP:
To run the C++ extension package, some additional libraries are necessary. 
In `Python3.{i}-dev` distributions, these should be present along with the `Python.h` file.
Regular distros ~~don't~~ shouldn't have said libraries so they aren't recommended for the development of extension modules.

All dependencies should be added to `pyproject.toml` in their respective areas.
This ~~has~~ should have the benefit of installing packages automatically when building.

The current version uses a placeholder package `embedalgo` with `dummy.cpp`.
These are demos made only to test the functionality and as a basic example for future development.
The package along with its contents and references in `pyproject.toml` should be replaced.


### How do I even run this?
It's all very easy, you just run `$ pip install .` and the package should build.
It didn't? Oh, well, no surprise there...

#### How do I fix this?
1. `pip._vendor.tomli.TOMLDecodeError: Invalid statement (at line 1, column 1)`:
you have one of these? The fix is very simple. You see there's an invisible character at the beginning of the file called a BOM.
How did it get there? Long story. How do I make it visible?
Well you have to cast the right spell `$ head -5 pyproject.toml | cat -A`.
Why does every text editor I use hide it? For laughs and giggles.
2. Other common problems include: regular errors, compiler/interpreter issues and more!
Unfortunately I forgot most already so you might have to try and fix them on your own.

### Useful links:
C API types:
https://docs.python.org/3/c-api/concrete.html#sequence-objects