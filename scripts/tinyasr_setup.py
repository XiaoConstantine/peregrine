"""Install the pinned, CPU-only TinyASR worker independently of any chat model."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

from peregrine_setup import CACHE, ROOT, SetupError, exclusive_setup, note, run, select_xcode

SOURCE = ROOT / "src/server/tinyasr"
LOCK = (SOURCE / "lock.json").read_bytes()
PIN = json.loads(LOCK)
RUNTIME = CACHE / "tinyasr"
BUNDLE = RUNTIME / hashlib.sha256(LOCK).hexdigest()
# Keep in sync with server/tinyasr.zig. Changing an adapter must not
# overwrite another checkout's worker or invalidate shared model assets.
ADAPTER = {name: (SOURCE / name).read_bytes() for name in (
    "worker.rs", "live.rs", "live.patch", "tiles.rs", "tiles.c", "tiles.patch", "front.rs", "voice.rs",
)}
BINARY = BUNDLE / ("dictate-" + hashlib.sha256(b"\0".join(ADAPTER.values())).hexdigest())
SOURCE_URL = "https://raw.githubusercontent.com/dkaraush/tinyasr/" + PIN["revision"]
# Apple Silicon entries in Rust's 2026-12-24 stable release manifest. No rustup,
# shell changes, Cargo registry or package build scripts.
RUST = "1.101.0"
HOST = "aarch64-apple-darwin"
COMPILER = RUNTIME / ("rust-" + RUST)
COMPONENTS = {
    "rustc": "363255fc6383e76914f449499d3262fffa7cedbd1f3141f43a042656372ed1f4",
    "rust-std": "7122678529507c84881fe191fa2be6d28014b9cbf73723853d161680bffe2b0d",
}


def private(folder):
    if folder.is_symlink():
        raise SetupError(f"Choose a real TinyASR directory, not a symlink: {folder}")
    folder.mkdir(mode=0o700, exist_ok=True)
    info = folder.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise SetupError(f"TinyASR requires an owner-controlled directory: {folder}")


def valid(path, size, digest):
    if path.is_symlink() or not path.is_file() or (size and path.stat().st_size != size):
        return False
    check = hashlib.sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(1 << 20), b""):
            check.update(block)
    return check.hexdigest() == digest


def fetch(path, url, size, digest, offline):
    if valid(path, size, digest):
        return
    if offline:
        raise SetupError(f"Offline: missing or corrupt {path.name}. Run './peregrine setup --tinyasr' online.")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as stage:
        part = Path(stage) / path.name
        run("/usr/bin/curl", "--disable", "--proto", "=https", "--proto-redir", "=https",
            "--max-time", "300", "--retry", "2", "--max-filesize", str(size or 128 << 20),
            "-fsSL", "-o", part, url, hint=f"Could not download {path.name}.")
        if not valid(part, size, digest):
            raise SetupError(f"SHA-256 or size mismatch for {path.name}. Nothing was installed from it.")
        part.replace(path)


def rustc(offline):
    compiler = COMPILER / "bin/rustc"
    if COMPILER.exists() or COMPILER.is_symlink():
        private(COMPILER)
        if compiler.is_file() and not compiler.is_symlink() and os.access(compiler, os.X_OK):
            return compiler
        raise SetupError(f"Incomplete private Rust installation at {COMPILER}. Move it aside and run setup again.")
    with TemporaryDirectory(dir=RUNTIME) as td:
        dest = Path(td) / "rust"
        dest.mkdir(mode=0o700)
        for name, digest in COMPONENTS.items():
            prefix = f"{name}-{RUST}-{HOST}"
            archive = Path(td) / (prefix + ".tar.xz")
            note(f"Preparing private {name} {RUST} …")
            fetch(archive, "https://static.rust-lang.org/dist/2026-12-24/" + archive.name, None, digest, offline)
            component = "rustc" if name == "rustc" else "rust-std-" + HOST
            # Extract only the verified component, never run the archive installer.
            run("/usr/bin/tar", "-xJf", archive, "-C", dest, "--strip-components", "2", prefix + "/" + component)
        dest.rename(COMPILER)
    return compiler


def assets(offline):
    for path, (size, digest, length, sha) in PIN["models"].items():
        target = BUNDLE / Path(path).stem
        if valid(target, length, sha):
            continue
        note(f"Preparing {target.name} …")
        with TemporaryDirectory(dir=BUNDLE) as td:
            archive = Path(td) / Path(path).name
            fetch(archive, SOURCE_URL + "/" + path, size, digest, offline)
            part = Path(td) / target.name
            with gzip.open(archive, "rb") as src:
                part.write_bytes(src.read(length + 1))
            if not valid(part, length, sha):
                raise SetupError(f"Invalid decompressed model: {target.name}")
            part.replace(target)


def prepare_tiles(tmp):
    # Do not enable SVE outside streaming mode. The actual CPU capability
    # check happens inside the worker, even if the cache came from another Mac.
    clang = ["/usr/bin/xcrun", "clang", "-O3", "-march=armv8-a+sme+nosve", "-fno-fast-math"]
    probe = subprocess.run([*clang, "-x", "c", "-fsyntax-only", "-"],
                           input=b"#include <arm_sme.h>\n", stderr=subprocess.DEVNULL)
    if probe.returncode:
        note("Xcode lacks SME intrinsics. Keeping TinyASR's original CPU kernels.")
        return [], []
    (tmp / "tiles.c").write_bytes(ADAPTER["tiles.c"])
    obj = tmp / "tiles.o"
    run(*clang, "-c", tmp / "tiles.c", "-o", obj, cwd=tmp)
    return ["--cfg", "peregrine_sme"], ["-C", "default-linker-libraries=yes", "-C", f"link-arg={obj}"]


def compile_worker(offline, *, test_tiles=False):
    compiler = rustc(offline)
    source = BUNDLE / "source"
    private(source)
    private(source / "src")
    private(source / "src/lid")
    note("Verifying TinyASR source at " + PIN["revision"] + " …")
    # This exact revision has no third-party crates or build.rs. Compile
    # only its Rust API. Never load the optional C ABI or a package registry.
    with TemporaryDirectory(dir=BUNDLE) as tmp:
        tmp = Path(tmp)
        for path, (size, digest) in PIN["files"].items():
            fetch(source / path, SOURCE_URL + "/" + path, size, digest, offline)
            # Patch only a private copy of the verified bytes. The pristine
            # cache may be in use by other Peregrine versions.
            data = (source / path).read_bytes()
            if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                raise SetupError(f"TinyASR source changed during setup: {path}")
            (tmp / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp / path).write_bytes(data)
        for module in ("front.rs", "voice.rs"):
            (tmp / "src" / module).write_bytes(ADAPTER[module])
        for part in ("live", "tiles"):
            patch = part + ".patch"
            (tmp / patch).write_bytes(ADAPTER[patch])
            (tmp / "src" / (part + ".rs")).write_bytes(ADAPTER[part + ".rs"])
            run("/usr/bin/patch", "-s", "-f", "-F0", "-p1", "-i", patch, cwd=tmp,
                hint="The TinyASR adapter must match its pinned source revision.")
        features, link = prepare_tiles(tmp)
        if test_tiles:
            tests = tmp / "tests"
            # Upstream's test crate resolves data paths using this macro.
            run("/usr/bin/env", f"CARGO_MANIFEST_DIR={tmp}", compiler,
                "--edition=2024", "-O", "--test", "--cfg", 'feature="std"', *features,
                tmp / "src/lib.rs", *link, "-o", tests, cwd=tmp)
            if features:
                run(tests, "kernels::tiles::", "--test-threads=1", "--nocapture", cwd=tmp)
            # Pipe the verified bytes to each test without a second open.
            for name, (_, _, length, digest) in PIN["models"].items():
                path = BUNDLE / Path(name).stem
                if path.suffix == ".tzf":
                    case = "model::front::exact_front"
                elif path.name == "silero_vad.onnx":
                    case = "vad::voice::exact_voice"
                else:
                    continue
                if path.is_symlink() or not path.is_file():
                    raise SetupError(f"Missing local model: {path}")
                with path.open("rb") as f:
                    data = f.read(length + 1)
                if len(data) != length or hashlib.sha256(data).hexdigest() != digest:
                    raise SetupError(f"Invalid local model: {path}")
                note(f"Checking exact CPU results for {path.name}")
                result = subprocess.run([tests, case, "--exact", "--nocapture"], cwd=tmp,
                                        input=data, stdout=subprocess.PIPE, timeout=90)
                if result.returncode or b"1 passed" not in result.stdout:
                    raise SetupError(f"{case} failed for {path.name}")
            return
        lib = tmp / "libtinyasr.rlib"
        args = [compiler, "--edition=2024", "-O", "-C", "panic=abort", "-C", "codegen-units=1"]
        run(*args, "--crate-type=rlib", "--cfg", 'feature="std"', *features, "--crate-name", "tinyasr",
            tmp / "src/lib.rs", "-o", lib)
        # Embed the expected *uncompressed* hashes in the executable.
        spec = tmp / "models.rs"
        spec.write_text("const MODELS: &[(&str, usize, &str)] = &[\n" + "".join(
            f'    ("{Path(path).stem}", {length}, "{sha}"),\n'
            for path, (_, _, length, sha) in PIN["models"].items()) + "];\n")
        binary = tmp / "dictate"
        (tmp / "worker.rs").write_bytes(ADAPTER["worker.rs"])
        run(*args, "--extern", f"tinyasr={lib}", tmp / "worker.rs", *link, "-o", binary,
            hint="Check full Xcode and the private Rust installation.", cwd=tmp)
        if not check(binary, staging=True):
            raise SetupError("Compiled TinyASR worker could not verify the pinned models.")
        binary.replace(BINARY)


def require_worker():
    if not BINARY.is_file() or BINARY.is_symlink() or not os.access(BINARY, os.X_OK):
        raise SetupError("TinyASR is not prepared. Run './peregrine setup --tinyasr' first.")


def check(binary, *, staging=False):
    try:
        if binary.is_symlink() or not binary.is_file() or not os.access(binary, os.X_OK):
            return False
        if staging:
            # The worker reads model files beside its own executable.
            for name in PIN["models"]:
                asset = Path(name).stem
                os.link(BUNDLE / asset, binary.parent / asset)
        subprocess.run([binary, "check", "auto"], check=True, timeout=30, env={},
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return False


def install(*, offline, dry_run):
    if dry_run:
        print(f"Would prepare TinyASR {PIN['revision']} for English and Chinese in {BUNDLE}")
        print(f"Private rustc {RUST} with rust-std. " + ("No downloads." if offline else "Verify source and five model files."))
        return
    if platform.machine() != "arm64" or platform.system() != "Darwin" or not select_xcode():
        raise SetupError("Use an Apple Silicon Mac with full Xcode.")
    with exclusive_setup():
        private(RUNTIME)
        private(BUNDLE)
        assets(offline)
        if not check(BINARY):
            compile_worker(offline)
        print("TinyASR ready for English and Chinese. Add --glimmer-speech to your Glimmer launch.")
