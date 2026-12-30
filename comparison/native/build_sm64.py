"""Builds a libsm64 that can tick Mario without building his mesh, which takes most of the time.

  python -m pip install --target comparison/native/tools/zig ziglang
  python comparison/native/build_sm64.py

It works on a copy of the libsm64 submodule in build/ and changes only the mesh code. Like
libsm64's own build, it downloads Mario's model from n64decomp. Set CC to use another C compiler.
"""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent.parent / "godot" / "extension" / "libsm64"
BUILD = HERE / "build"
FLAGS = ("-O2 -ffp-contract=off -fno-strict-aliasing -fno-sanitize=undefined -w -fPIC -fvisibility=hidden "
         "-DSM64_LIB_EXPORT -DGBI_FLOATS -DVERSION_US -DNO_SEGMENTED_MEMORY").split()
DIRECTORIES = ("", "decomp", "decomp/engine", "decomp/include/PR", "decomp/game", "decomp/pc",
               "decomp/pc/audio", "decomp/mario", "decomp/tools", "decomp/audio")
CALL = "    process_display_list( (void*)dl );\n}"
SKIP = ("    // Without a buffer for the mesh, only the animation and the physics run.\n"
        "    if( s_outBuffers->position != NULL )\n        process_display_list( (void*)dl );\n}\n\n"
        "// Tells the caller that the mesh buffers may be null.\n"
        "SM64_LIB_FN int32_t sm64_mesh_is_optional( void ) { return 1; }")


def compiler():
    if os.environ.get("CC"):
        return shlex.split(os.environ["CC"])
    zig = HERE / "tools" / "zig" / "ziglang" / ("zig.exe" if sys.platform == "win32" else "zig")
    if not zig.is_file():
        sys.exit("Install ziglang (see the top of this file) or set CC")
    # The baseline processor, so that the arithmetic is that of the usual builds.
    return [str(zig), "cc", "-mcpu=baseline"]


def main():
    if not (SOURCE / "src").is_dir():
        sys.exit("Missing the libsm64 submodule. Run git submodule update --init")
    command = compiler()
    work = BUILD / "libsm64"
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(SOURCE, work, ignore=shutil.ignore_patterns(".git", "build", "dist", "test"))
    adapter = work / "src" / "gfx_adapter.c"
    code = adapter.read_text(encoding="utf-8")
    if code.count(CALL) != 1:
        sys.exit("gfx_adapter.c is not the expected version")
    adapter.write_text(code.replace(CALL, SKIP), encoding="utf-8")
    if not (work / "src/decomp/mario/geo.inc.c").is_file():
        subprocess.run([sys.executable, "import-mario-geo.py"], cwd=work, check=True)

    files = [str(path.relative_to(work)) for name in DIRECTORIES for path in sorted((work / "src" / name).glob("*.c"))]
    library = BUILD / ("sm64.dll" if sys.platform == "win32" else "libsm64.so")
    env = dict(os.environ, ZIG_LOCAL_CACHE_DIR=str(BUILD / "zig"), ZIG_GLOBAL_CACHE_DIR=str(BUILD / "zig"))
    subprocess.run([*command, *FLAGS, "-shared", "-I", "src/decomp/include", "-o", str(library), *files, "-lm"],
                   cwd=work, env=env, check=True)
    print(library)


if __name__ == "__main__":
    main()
