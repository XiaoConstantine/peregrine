// Optional, in-process bridge to a local CPython installation. All module
// code comes from the executable. No request or checkpoint strings are
// evaluated. Only the image probe can run concurrently with the encoder.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

static PyObject *module;
static PyThreadState *main_thread;

static PyObject *call(const char *name, const char *format, ...) {
    PyObject *func = PyDict_GetItemString(module, name); // borrowed
    if (!func) return NULL;
    va_list args;
    va_start(args, format);
    PyObject *tuple = Py_VaBuildValue(format, args);
    va_end(args);
    if (!tuple) return NULL;
    PyObject *result = PyObject_CallObject(func, tuple);
    Py_DECREF(tuple);
    return result;
}

// Never let exception text (which can contain input data) reach logs.
static int done(PyGILState_STATE state, PyObject *result) {
    int ok = result != NULL;
    Py_XDECREF(result);
    PyErr_Clear();
    PyGILState_Release(state);
    return ok;
}

int prg_vision_init(const char *home, const char *packages, const char *code) {
    if (Py_IsInitialized()) return 0;
    PyConfig config;
    PyConfig_InitIsolatedConfig(&config);
    config.install_signal_handlers = 0;
    config.write_bytecode = 0;
    config.site_import = 0; // do not run .pth files or sitecustomize
    config.parse_argv = 0;
    PyStatus status = PyConfig_SetBytesString(&config, &config.home, home);
    if (!PyStatus_Exception(status)) status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) return 0;

    PyObject *path = PyUnicode_DecodeFSDefault(packages);
    int ok = path && PyList_Append(PySys_GetObject("path"), path) == 0;
    Py_XDECREF(path);
    PyObject *m = PyImport_AddModule("peregrine_vision");
    module = m ? PyModule_GetDict(m) : NULL;
    PyObject *loaded = ok && module ? PyRun_String(code, Py_file_input, module, module) : NULL;
    if (!loaded) {
        PyErr_Clear();
        Py_FinalizeEx();
        module = NULL;
        return 0;
    }
    Py_DECREF(loaded);
    main_thread = PyEval_SaveThread();
    return 1;
}

void prg_vision_deinit(void) {
    if (!main_thread) return;
    PyEval_RestoreThread(main_thread);
    Py_XDECREF(call("close", "()"));
    PyErr_Clear();
    module = NULL;
    main_thread = NULL;
    Py_FinalizeEx();
}

int prg_vision_probe(const uint8_t *bytes, size_t len, int jpeg, uint32_t budget, uint32_t *grid) {
    PyGILState_STATE state = PyGILState_Ensure();
    PyObject *out = call("probe", "(y#iI)", bytes, (Py_ssize_t)len, jpeg, budget);
    int ok = out && PyArg_ParseTuple(out, "IIII", &grid[0], &grid[1], &grid[2], &grid[3]);
    int large = !ok && PyErr_ExceptionMatches(PyExc_OverflowError);
    done(state, out);
    return large ? -1 : ok;
}

int prg_vision_config(const uint8_t *cfg, size_t n, const uint8_t *proc, size_t m) {
    PyGILState_STATE state = PyGILState_Ensure();
    return done(state, call("check_config", "(y#y#)", cfg, (Py_ssize_t)n, proc, (Py_ssize_t)m));
}

int prg_vision_mlx(size_t budget) {
    PyGILState_STATE state = PyGILState_Ensure();
    return done(state, call("init_mlx", "(K)", (unsigned long long)budget));
}

int prg_vision_weight(const char *name, size_t n, uint32_t rows, uint32_t cols,
                      const uint8_t *bytes, size_t len) {
    PyGILState_STATE state = PyGILState_Ensure();
    return done(state, call("add_weight", "(s#IIy#)", name, (Py_ssize_t)n,
                            rows, cols, bytes, (Py_ssize_t)len));
}

int prg_vision_prepare(const uint8_t *bytes, size_t len, int jpeg, uint32_t cols, uint32_t rows, uint32_t budget) {
    PyGILState_STATE state = PyGILState_Ensure();
    return done(state, call("prepare", "(y#iIII)", bytes, (Py_ssize_t)len, jpeg, cols, rows, budget));
}

int prg_vision_call(const char *stage) {
    PyGILState_STATE state = PyGILState_Ensure();
    return done(state, call(stage, "()"));
}

int prg_vision_layers(uint32_t start, uint32_t end) {
    PyGILState_STATE state = PyGILState_Ensure();
    return done(state, call("layers", "(II)", start, end));
}

int prg_vision_finish(uint8_t *out, size_t len) {
    PyGILState_STATE state = PyGILState_Ensure();
    PyObject *data = call("finish", "()");
    int ok = data && PyBytes_Check(data) && PyBytes_GET_SIZE(data) == (Py_ssize_t)len;
    if (ok) memcpy(out, PyBytes_AS_STRING(data), len);
    done(state, data);
    return ok;
}
