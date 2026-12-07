"""Static check: every native module in the Windows bundle can resolve its DLL imports."""
import re
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
SYSTEM = re.compile(
    r"^(kernel32|user32|gdi32|advapi32|shell32|ole32|oleaut32|ws2_32|winmm|comdlg32|comctl32|version|shlwapi|"
    r"bcrypt|crypt32|secur32|ntdll|rpcrt4|setupapi|imm32|dwmapi|uxtheme|winspool\.drv|psapi|iphlpapi|dbghelp|"
    r"userenv|mswsock|ncrypt|normaliz|wldap32|dnsapi|cfgmgr32|powrprof|shcore|d3d9|d3d11|dxgi|opengl32|mfplat|mf|"
    r"mfreadwrite|evr|avrt|propsys|msvcrt|ucrtbase|api-ms-win-.*|ext-ms-.*|wintrust|netapi32|odbc32|hid|"
    r"wtsapi32|winhttp|wininet|urlmon|mpr|credui|msimg32|usp10|d2d1|dwrite|windowscodecs|mscoree|oleacc|sspicli|"
    r"authz|clbcatq|xinput1_4|dsound|ksuser|bluetoothapis|glu32|mfuuid|strmiids|vfw32|avicap32|msacm32|"
    r"ntoskrnl\.exe)\.dll$", re.I)
VC = {"vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
      "vcomp140.dll", "concrt140.dll", "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll"}
runtime = root / "runtime"
present_rt = {p.name.lower() for p in runtime.iterdir() if p.suffix.lower() == ".dll"}
all_dlls = {}
for p in root.rglob("*.dll"):
    all_dlls.setdefault(p.name.lower(), []).append(p)
missing, vc_users = [], []
count = 0
for f in root.rglob("*"):
    if f.suffix.lower() not in (".pyd", ".dll") or not f.is_file():
        continue
    out = subprocess.run(["x86_64-w64-mingw32-objdump", "-p", str(f)], capture_output=True, text=True).stdout
    if "pei-x86-64" not in out:
        continue
    count += 1
    sp = next((d for d in f.parents if d.name == "site-packages"), None)
    libs_dirs = [d for d in sp.iterdir() if d.is_dir() and d.name.endswith(".libs")] if sp else []
    for d in re.findall(r"DLL Name: (\S+)", out):
        dl = d.lower()
        if dl in ("python312.dll", "python3.dll"):
            continue
        if dl in VC:
            vc_users.append((f.relative_to(root).as_posix(), d))
            if dl in present_rt:
                continue
        elif SYSTEM.match(dl):
            continue
        local = (f.parent / d).exists() or any(x.name.lower() == dl for x in f.parent.iterdir())
        if local or dl in present_rt or any((ld / d).exists() for ld in libs_dirs):
            continue
        missing.append((f.relative_to(root).as_posix(), d, [str(p.relative_to(root)) for p in all_dlls.get(dl, [])][:2]))
print("checked", count, "PE files")
print("unresolved (not system, not next to the module, not in runtime or *.libs):")
for m in sorted(set((a, b, tuple(c)) for a, b, c in missing)):
    print("  ", m)
vc_needed = sorted({b.lower() for _, b in vc_users} - present_rt)
print("VC++ runtime DLLs needed but not in runtime/:", vc_needed)
for a, b in sorted(set(vc_users)):
    if b.lower() in vc_needed:
        print("   ", a, "->", b)
