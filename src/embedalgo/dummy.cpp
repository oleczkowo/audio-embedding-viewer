// This should always be the first import.
// Linter might suggest that the package isn't installed, but you can probably ignore that.
// The compilation is done on the "python side" so a -dev version of the interpreter should find the file
#include <Python.h>

// Function to be called* from python
// *an alias is used anyways so this is an internal name
static PyObject *dummy_func(PyObject *self, PyObject *args) {
    const char* s = "Hello from c++!";
    // Check documentation for specific type converters
    return PyUnicode_FromString(s);
}

// Declaration of the exported functions and their aliases
static PyMethodDef dummyMethods[] = {
    {"dummy", dummy_func, METH_VARARGS, "dummy function"},
    {NULL, NULL, 0, NULL}
};

// Module definition
static struct PyModuleDef dummymodule = {
    PyModuleDef_HEAD_INIT,
    "dummy",
    "dummy package",
    -1,
    dummyMethods
};

PyMODINIT_FUNC PyInit_dummy(void) {
    return PyModule_Create(&dummymodule);
}
