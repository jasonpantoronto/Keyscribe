/*
 * Keyscribe.exe — native launcher.
 * Hosts the bundled Python runtime in-process so Windows shows Keyscribe's own
 * name and icon in the taskbar, then runs `python -m keyscribe <args>`.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <stdlib.h>
#include <wchar.h>

typedef int (*PyMainFn)(int, wchar_t **);

#define MAXP 32768

static void fail(const wchar_t *msg) {
    MessageBoxW(NULL, msg, L"Keyscribe", MB_OK | MB_ICONERROR | MB_SETFOREGROUND);
}

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE hPrev, LPWSTR cmdLine, int nShow) {
    (void)hInst; (void)hPrev; (void)cmdLine; (void)nShow;
    static wchar_t exe[MAXP], dir[MAXP], runtime[MAXP], appdir[MAXP], dll[MAXP];
    DWORD n = GetModuleFileNameW(NULL, exe, MAXP);
    if (n == 0 || n >= MAXP) { fail(L"Keyscribe could not determine its install location."); return 1; }
    wcscpy(dir, exe);
    wchar_t *slash = wcsrchr(dir, L'\\');
    if (slash) *slash = 0;

    _snwprintf(runtime, MAXP, L"%ls\\runtime", dir);
    _snwprintf(appdir, MAXP, L"%ls\\app", dir);
    _snwprintf(dll, MAXP, L"%ls\\python312.dll", runtime);

    if (GetFileAttributesW(dll) == INVALID_FILE_ATTRIBUTES ||
        GetFileAttributesW(appdir) == INVALID_FILE_ATTRIBUTES) {
        fail(L"Some of Keyscribe's files are missing.\n\nPlease reinstall Keyscribe.");
        return 1;
    }

    /* A clean, private Python environment: ignore any Python installed on this PC. */
    SetEnvironmentVariableW(L"PYTHONHOME", runtime);
    SetEnvironmentVariableW(L"PYTHONPATH", appdir);
    SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1");
    SetEnvironmentVariableW(L"PYTHONUTF8", L"1");
    SetEnvironmentVariableW(L"PYTHONIOENCODING", L"utf-8");
    SetEnvironmentVariableW(L"PYTHONSTARTUP", NULL);
    SetEnvironmentVariableW(L"PYTHONEXECUTABLE", NULL);
    SetEnvironmentVariableW(L"KEYSCRIBE_HOME", dir);

    SetDllDirectoryW(runtime);
    HMODULE py = LoadLibraryExW(dll, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!py) {
        fail(L"Keyscribe's runtime could not be loaded.\n\nPlease reinstall Keyscribe.");
        return 1;
    }
    PyMainFn pymain = (PyMainFn)(void *)GetProcAddress(py, "Py_Main");
    if (!pymain) {
        fail(L"Keyscribe's runtime is damaged.\n\nPlease reinstall Keyscribe.");
        return 1;
    }

    int argc0 = 0;
    LPWSTR *argv0 = CommandLineToArgvW(GetCommandLineW(), &argc0);
    if (!argv0) argc0 = 1;
    int extra = argc0 > 1 ? argc0 - 1 : 0;
    int argc = 4 + extra;
    wchar_t **argv = (wchar_t **)calloc((size_t)argc + 1, sizeof(wchar_t *));
    if (!argv) return 1;
    argv[0] = exe;
    argv[1] = L"-X";
    argv[2] = L"utf8";
    argv[3] = L"-m";
    /* argv[4] = module */
    argc = 5 + extra;
    argv = (wchar_t **)realloc(argv, ((size_t)argc + 1) * sizeof(wchar_t *));
    argv[4] = L"keyscribe";
    for (int i = 0; i < extra; i++) argv[5 + i] = argv0[1 + i];
    argv[argc] = NULL;
    return pymain(argc, argv);
}
