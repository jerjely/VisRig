# PyInstaller spec for VisRig (Windows folder build / macOS .app / Linux test build).
# Build from the repository root:   pyinstaller install/visrig.spec --noconfirm
import os
import re
import sys

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
sys.path.insert(0, ROOT)
with open(os.path.join(ROOT, "visrig", "version.py")) as f:
    VERSION = re.search(r'__version__\s*=\s*"([^"]+)"', f.read()).group(1)
PLIST_VERSION = ".".join((re.findall(r"\d+", VERSION) + ["0", "0", "0"])[:3])

datas = [
    (os.path.join(ROOT, "assets", "icon", "visrig_256.png"), os.path.join("assets", "icon")),
    (os.path.join(ROOT, "assets", "icon", "visrig_512.png"), os.path.join("assets", "icon")),
    (os.path.join(ROOT, "assets", "icon", "visrig.ico"), os.path.join("assets", "icon")),
    (os.path.join(ROOT, "arduino", "visrig_ttl", "visrig_ttl.ino"), os.path.join("arduino", "visrig_ttl")),
    (os.path.join(ROOT, "arduino", "visrig_tester", "visrig_tester.ino"), os.path.join("arduino", "visrig_tester")),
    (os.path.join(ROOT, "examples", "stim_sequence.xlsx"), "examples"),
    (os.path.join(ROOT, "examples", "stim_sequence_example.csv"), "examples"),
    (os.path.join(ROOT, "README.md"), "."),
    (os.path.join(ROOT, "LICENSE"), "."),
]

hidden = collect_submodules("visrig") + collect_submodules("glcontext") + collect_submodules("serial") + [
    "moderngl", "glfw", "serial", "serial.tools.list_ports", "openpyxl", "PySide6.QtOpenGL",
] + collect_submodules("pyqtgraph", filter=lambda n: "Template" in n or n.endswith("exporters"))

binaries = collect_dynamic_libs("glfw")

if sys.platform == "win32":
    icon = os.path.join(ROOT, "assets", "icon", "visrig.ico")
elif sys.platform == "darwin":
    icon = os.path.join(ROOT, "assets", "icon", "visrig.icns")
else:
    icon = None

a = Analysis(
    [os.path.join(ROOT, "vis_rig.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    excludes=["tkinter", "PyQt5", "PyQt6", "IPython", "jupyter", "notebook", "matplotlib", "scipy", "pandas",
              "tensorflow", "torch", "psychopy", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets",
              "PySide6.Qt3DCore", "PySide6.QtQuick3D", "PySide6.QtMultimedia"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="VisRig", console=False, icon=icon, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="VisRig", upx=False)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="VisRig.app",
        icon=icon,
        bundle_identifier="io.github.jerjely.visrig",
        info_plist={
            "CFBundleName": "VisRig",
            "CFBundleDisplayName": "VisRig",
            "CFBundleShortVersionString": PLIST_VERSION,
            "CFBundleVersion": PLIST_VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
            "NSCameraUsageDescription": "VisRig records the eye camera for pupil tracking.",
            "NSHumanReadableCopyright": "MIT licence, Gergely Szarka",
        },
    )
