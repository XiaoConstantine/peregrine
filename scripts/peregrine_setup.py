"""Local discovery and explicit first-run setup. Imports only the standard library."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path.home() / ".cache/peregrine"
VENV = CACHE / "venv/bin"
ZIG = "0.16.0"
ZIG_DIR = CACHE / f"zig-aarch64-macos-{ZIG}"
# ziglang.org/download/index.json, 0.16.0, aarch64-macos
ZIG_SHA = "b23d70deaa879b5c2d486ed3316f7eaa53e84acf6fc9cc747de152450d401489"
APP = ROOT / "zig-out/bin/peregrine"

REPOS = {
    "qwen4": "mlx-community/Qwen4-35B-A3B-4bit-text",
    "glimmer": "netprojects/Muse-Glimmer-1.5-30B-MLX-8bit",
    "glimmer-4bit": "mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit",
    "glimmer-draft": "exa-quants/Muse-Glimmer-1.5-30B-assistant-MLX-8bit",
    "yev3": "choyiny/yev3-35b-a3b",
    "qwen35": "mlx-community/Qwen3.5-9B-4bit",
    "dflash": "incoai/Qwen4-35B-A3B-DFlash2",
    "mtp": "mlx-community/Qwen3.5-9B-MTP-4bit",
}
GLIMMER_TARGETS = ("glimmer", "glimmer-4bit")
# language_model.* tensors in the pinned snapshots. The vision tower is
# downloaded in the same shards but never needs to be resident for text.
GLIMMER_TEXT_BYTES = {"glimmer": 29_597_008_896, "glimmer-4bit": 15_670_313_984}
GLIMMER_DRAFT_BYTES = 3_042_747_780
REVISIONS = {
    "glimmer": "2c96156d3f82580d20215edfe95f17806a34d151",
    "glimmer-4bit": "1ede117ae1ba2dc0b9fa8bc840bf5bd809d6b607",
    "glimmer-draft": (ROOT / "src/model/glimmer/dflash-revision.txt").read_text().strip(),
    "qwen4": "a273992c21ffb7ce7fdfd67c360a6497d5bb364f",
    "yev3": "aed2538426a841a28ac5aa51e1703f0408338d78",
    # The native server looks up this same snapshot when launched directly.
    "dflash": (ROOT / "src/model/qwen4/dflash-revision.txt").read_text().strip(),
}
# Preserve discovery of complete Qwen3.5 snapshots installed by the user.
# A new download selects the exact pair tested with this launcher.
DOWNLOAD_REVISIONS = {
    **REVISIONS,
    "qwen35": "8b2b98c00a6b4d291155e4890773ca8f769aee53",
    "mtp": "222dfd2c23fc9518d7b817e4f8e0cb0571787489",
}
YEV = CACHE / ("yev3-35b-a3b-4bit-" + REVISIONS["yev3"][:7])
# The draft loader accepts exactly one SHA-256. Check its size during
# discovery without having to read the whole file on every "models".
DFLASH_BYTES = 790_326_328
# Both pinned 4-bit checkpoints have the same 2,220 tensors after excluding
# embed_tokens and ngram_embedding. Even CPU lookup uploads these. Scratch
# space, context and batch size are checked separately by the server.
QWEN4_CORE_BYTES = 19_455_204_608
OVERRIDES = {
    "qwen4": "PEREGRINE_QWEN4_REPO",
    "qwen35": "PEREGRINE_QWEN35_REPO",
    "mtp": "PEREGRINE_QWEN35_MTP_REPO",
}
FALLBACKS = {"qwen35": Path("/tmp/qwen3.5-9b-q4"), "mtp": Path("/tmp/qwen3.5-9b-mtp-q4")}


class SetupError(Exception):
    """A user-facing error with an actionable next step."""


def note(message):
    print(message, file=sys.stderr, flush=True)


def probe(*command):
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, timeout=12)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def run(*command, cwd=None, hint="Check the output above and try again."):
    if subprocess.run(command, cwd=cwd, stdout=sys.stderr).returncode:
        raise SetupError(f"{Path(command[0]).name} failed. {hint}")


def select_xcode():
    """Use Xcode only inside this process and its children."""
    if not os.environ.get("DEVELOPER_DIR"):
        selected = probe("xcode-select", "-p")
        if not selected or not (Path(selected) / "usr/bin/xcodebuild").exists():
            os.environ["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
    return probe("xcodebuild", "-version").splitlines()


def zig_path():
    for path in (shutil.which("zig"), ZIG_DIR / "zig"):
        if path and probe(path, "version") == ZIG:
            return str(path)
    return None


def device():
    """An older checkout may have no binary or no device command yet."""
    try:
        info = json.loads(probe(APP, "device"))
        if (info["qwen4_prefill"] in ("m5_ultra", "metal", "unsupported")
                and isinstance(info["architecture"], str) and type(info["metal_budget_bytes"]) is int):
            return info
    except (ValueError, TypeError, KeyError):
        pass
    return None


def check_glimmer_download(name, program):
    """Avoid a large automatic download when the weights alone cannot fit."""
    info = device()
    budget = info["metal_budget_bytes"] if info else 0
    required = GLIMMER_TEXT_BYTES[name]
    if not 0 < budget < required:
        return
    smaller = "glimmer-4bit" if budget > GLIMMER_TEXT_BYTES["glimmer-4bit"] else "qwen35"
    raise SetupError(
        f"Metal allows {budget / 2**30:.2f} GiB. {name} needs {required / 2**30:.2f} GiB "
        f"for text weights alone. Skipped the download. Try '{program} serve --model {smaller}' "
        f"or '{program} setup --model {name}' to prepare the files anyway.")


def check_qwen4_download(name, program):
    """Skip automatic downloads for known incompatible GPUs. Keep explicit
    setup and already local checkpoints available."""
    info = device()
    if not info:
        return
    budget = info["metal_budget_bytes"]
    if info["qwen4_prefill"] == "unsupported":
        override = " Unset MLX_METAL_GPU_ARCH and retry." if os.environ.get("MLX_METAL_GPU_ARCH") else ""
        reason = f"Qwen4 chat prefill is unavailable on the selected GPU (HTTP 501).{override}"
    elif 0 < budget < QWEN4_CORE_BYTES:
        reason = (f"Metal allows {budget / 2**30:.2f} GiB. Even with CPU lookup, {name} needs "
                  f"{QWEN4_CORE_BYTES / 2**30:.2f} GiB for weights alone.")
    else:
        return
    raise SetupError(f"{reason} Skipped the {name} download. Try '{program} serve --model qwen35' or "
                     f"'{program} setup --model {name}' to prepare the files anyway.")


def ensure_tools(offline):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SetupError("Peregrine needs an Apple Silicon Mac. Run a native arm64 terminal.")
    if not select_xcode():
        raise SetupError("Install full Xcode or set DEVELOPER_DIR to Xcode.app/Contents/Developer.")
    if not probe("xcrun", "-sdk", "macosx", "metal", "--version"):
        if offline:
            raise SetupError("Metal compiler missing. Run setup without --offline to install it.")
        note("Installing the Metal toolchain for this version of Xcode…")
        run("xcodebuild", "-downloadComponent", "MetalToolchain",
            hint="Install the Metal toolchain in Xcode Settings → Components.")
        if not probe("xcrun", "-sdk", "macosx", "metal", "--version"):
            raise SetupError("The Metal compiler still cannot run. Check Xcode Settings → Components.")
    zig = zig_path()
    if not zig:
        if offline:
            raise SetupError(f"Zig {ZIG} missing. Run setup without --offline to install it.")
        if ZIG_DIR.exists():
            raise SetupError(f"Cannot use {ZIG_DIR}/zig. Check the installation or put Zig {ZIG} on PATH.")
        note(f"Installing Zig {ZIG} in {CACHE}…")
        with tempfile.TemporaryDirectory(dir=CACHE) as temp:
            archive = Path(temp) / (ZIG_DIR.name + ".tar.xz")
            run("curl", "-fL", "--progress-bar", "-o", archive,
                f"https://ziglang.org/download/{ZIG}/{archive.name}")
            if hashlib.sha256(archive.read_bytes()).hexdigest() != ZIG_SHA:
                raise SetupError("Zig download checksum mismatch. Nothing was installed.")
            run("tar", "-xJf", archive, "-C", temp)
            (Path(temp) / ZIG_DIR.name).rename(ZIG_DIR)
        zig = str(ZIG_DIR / "zig")
    os.environ["PATH"] = str(Path(zig).parent) + os.pathsep + os.environ.get("PATH", "")
    return zig


@contextlib.contextmanager
def exclusive_setup():
    """Avoid racing another conversion, tool install or build. Release before exec."""
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "setup.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            note("Waiting for another Peregrine setup to finish…")
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def hub():
    """Match huggingface_hub's precedence without importing it on first use."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    home = Path(os.environ.get("HF_HOME") or cache / "huggingface")
    folder = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE") or home / "hub"
    return Path(os.path.expandvars(os.path.expanduser(folder))).absolute()


def override(name):
    return os.environ.get(OVERRIDES[name]) if name in OVERRIDES else None


def cached(name):
    """Never contact the Hub for discovery. Prefer a complete unpinned snapshot."""
    if name == "yev3":
        return YEV
    if override(name):
        return Path(override(name)).expanduser().absolute()
    folder = hub() / ("models--" + REPOS[name].replace("/", "--")) / "snapshots"
    if name in REVISIONS:
        return folder / REVISIONS[name]
    versions = sorted((p for p in folder.glob("*") if p.is_dir()),
                      key=lambda p: p.stat().st_mtime, reverse=True)
    versions.append(FALLBACKS[name])
    installed = next((p for p in versions if not problem(name, p)), None)
    if installed:
        return installed
    return versions[0] if versions[0].exists() else folder / DOWNLOAD_REVISIONS[name]


def identify(path):
    config = json.loads((path / "config.json").read_text())
    if "dflash_config" in config:
        return "glimmer-draft" if config.get("num_target_layers") == 52 and config.get("vocab_size") == 202048 else "dflash"
    if config.get("model_type") == "qwen3_5_mtp":
        return "mtp"
    model_type = config.get("text_config", {}).get("model_type")
    if model_type == "muse_glimmer_text":
        return {4: "glimmer-4bit", 8: "glimmer"}.get(config.get("quantization", {}).get("bits"))
    return {"qwen4_moe_text": "qwen4", "qwen3_5_text": "qwen35"}.get(model_type)


def problem(name, path):
    """Cheap completeness check, including dangling Hub symlinks. The engine
    still validates tensor shapes, quantization and draft fingerprints."""
    if not path.is_dir():
        return "directory not found"
    if name == "dflash":
        # A local standalone draft needs only the weights, just as in the
        # native loader. It can have no config.json or shard index.
        weights = path / "model.safetensors"
        try:
            if not weights.is_file():
                return "missing model.safetensors"
            if weights.stat().st_size != DFLASH_BYTES:
                return f"incomplete or unsupported model.safetensors (expected {DFLASH_BYTES:,} bytes)"
            return None
        except OSError:
            return "unreadable model.safetensors"
    try:
        if identify(path) != ("qwen4" if name == "yev3" else name):
            return f"config.json does not match {name}"
    except (OSError, ValueError, AttributeError, TypeError):
        return "missing or invalid config.json"
    if name == "glimmer-draft":
        try:
            weights = path / "model.safetensors"
            if weights.is_file() and weights.stat().st_size == GLIMMER_DRAFT_BYTES:
                return None
            return "missing or incomplete Glimmer draft weights"
        except OSError:
            return "unreadable model.safetensors"
    required = ["model.safetensors.index.json"]
    if name in GLIMMER_TARGETS:
        required.append("chat_template.jinja")
    if name != "mtp":
        required.append("tokenizer.json")
    if name == "yev3":
        required.append("calibration.json")
    try:
        for filename in required:
            if not (path / filename).is_file() or not (path / filename).stat().st_size:
                return f"missing {filename}"
        index = json.loads((path / "model.safetensors.index.json").read_text())
        shards = set(index["weight_map"].values())
        if not shards:
            return "empty weight index"
        size = 0
        for shard in sorted(shards):
            if Path(shard).name != shard or not shard.endswith(".safetensors"):
                return "invalid shard name in weight index"
            if not (path / shard).is_file() or (path / shard).stat().st_size < 8:
                return f"missing or truncated {shard}"
            size += (path / shard).stat().st_size
        if size < index.get("metadata", {}).get("total_size", 0):
            return "incomplete weight shards"
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return "unreadable checkpoint or invalid weight index"
    return None


def local(name, path):
    issue = problem(name, path)
    if issue:
        raise SetupError(f"{name} at '{path}': {issue}. Choose a complete checkpoint directory.")
    return path


def hf_cli(mlx=False):
    if not mlx and shutil.which("hf"):
        return shutil.which("hf")
    if not (VENV / "python").is_file():
        note(f"Creating an isolated Python environment in {VENV.parent}…")
        run(sys.executable, "-m", "venv", VENV.parent)
    if not (VENV / "hf").is_file() or (mlx and not probe(VENV / "python", "-I", "-c", "import mlx.core; print(1)")):
        packages = ["huggingface_hub"] + (["mlx"] if mlx else [])
        note("Installing " + " and ".join(packages) + "…")
        run(VENV / "python", "-m", "pip", "install", "-q", *packages)
    return VENV / "hf"


def download(name, *files, dest=None):
    args = [hf_cli(mlx=dest is not None), "download", REPOS[name], *files]
    args.extend(["--revision", DOWNLOAD_REVISIONS[name]])
    if dest:
        args.extend(["--local-dir", dest])
    else:
        args.extend(["--cache-dir", hub()])
    flag = "--dflash-dir" if name in ("dflash", "glimmer-draft") else "--model-dir"
    run(*args, hint=f"Retry the same command to resume, or use {flag} with a local checkpoint.")


def convert_yev():
    if YEV.exists():
        raise SetupError(f"Incomplete conversion in {YEV}. Supply a complete checkpoint with --model-dir.")
    note("Preparing yev3 in 4-bit (about 85 GB free disk for a new installation)…")
    stock = prepare("qwen4", False)
    # Preserve interrupted downloads, but never delete unrelated user files
    # found in the staging directory (including data from an older launcher).
    source = CACHE / ("yev3-src-" + REVISIONS["yev3"][:7])
    if source.is_symlink():
        raise SetupError(f"Expected a local staging directory at {source}, found a symlink.")
    marker = source / ".peregrine-staging"
    if not source.exists():
        source.mkdir()
        marker.touch()
    script = ROOT / "scripts/yev3_to_mlx4.py"
    index = "model.safetensors.index.json"
    note("Downloading the changed yev3 layers (about 21 GB)…")
    download("yev3", index, "calibration.json", dest=source)
    # Explicit file names avoid Hub include globs silently skipping a shard.
    shards = probe(VENV / "python", "-I", script, "--shards", source / index).splitlines()
    if not shards or any(Path(s).name != s or not s.endswith(".safetensors") for s in shards):
        raise SetupError("Could not identify the required yev3 weight shards.")
    # A retry can reuse files we downloaded last time. In a directory that
    # predates this launcher, clean up only shards created during this run.
    cleanup = [source / s for s in shards if marker.is_file() or not (source / s).exists()]
    download("yev3", *shards, dest=source)
    for shard in shards:
        if not (source / shard).is_file():
            raise SetupError(f"Missing {shard}. Retry setup to resume.")
    note("Converting yev3 to 4-bit…")
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        output = Path(temp) / "checkpoint"
        run(VENV / "python", "-I", script, stock, source, output)
        local("yev3", output).rename(YEV)
    for shard in cleanup:
        shard.unlink()


def prepare(name, offline):
    path = cached(name)
    issue = problem(name, path)
    if not issue or override(name):
        return local(name, path)
    if offline:
        raise SetupError(f"Offline: {name} at '{path}': {issue}. Run setup online or supply a local directory.")
    if name == "yev3":
        convert_yev()
    else:
        size = {"qwen4": " (about 31 GB)", "dflash": " (about 790 MB)",
                "glimmer": " (about 33.5 GB)", "glimmer-4bit": " (about 19.5 GB)",
                "glimmer-draft": " (about 3 GB)", "qwen35": " (about 6 GB)", "mtp": " (about 164 MB)"}.get(name, "")
        if path.exists():
            note(f"Checkpoint incomplete ({issue}). Checking the Hub cache…")
        note(f"Downloading {REPOS[name]}{size}…")
        download(name, *(["config.json", "model.safetensors"] if name in ("dflash", "glimmer-draft") else []))
    return local(name, cached(name))


def default_glimmer_draft(name, offline, *, dry_run=False):
    """The native memory planner checks actual context and available bytes."""
    path = cached("glimmer-draft")
    issue = problem("glimmer-draft", path)
    if issue and offline:
        note(f"Offline: Glimmer DFlash2 unavailable at '{path}' ({issue}). Using ordinary decoding.")
        return False
    if dry_run:
        action = "download" if issue else "use"
        print(f"Would {action} {REPOS['glimmer-draft']} ({path}).")
    elif issue:
        # A necessary lower bound: target text weights and assistant only.
        # The engine adds sized KV and scratch before allocating anything.
        info = device()
        target = GLIMMER_TEXT_BYTES[name]
        if info and 0 < info["metal_budget_bytes"] < target + GLIMMER_DRAFT_BYTES:
            note("Too little Metal memory for Glimmer DFlash2. Skipping the draft download.")
            return False
        try:
            prepare("glimmer-draft", False)
        except (SetupError, OSError) as error:
            note(f"Glimmer DFlash2 download failed. Continuing with ordinary decoding. {error}")
            return False
    return True


def default_dflash(target, offline, *, dry_run=False):
    """Only the implicit draft is optional. Never hide target or explicit setup errors."""
    if (target / "calibration.json").is_file():  # a local yev3 directory
        return False
    if os.environ.get("PEREGRINE_QWEN4_CPU_LOOKUP") == "1":
        note("DFlash2 needs GPU lookup. Using ordinary decoding.")
        return False
    path = cached("dflash")
    issue = problem("dflash", path)
    if issue and offline:
        note(f"Offline: DFlash2 unavailable at '{path}' ({issue}). Using ordinary decoding.")
        return False
    if dry_run:
        action = "download" if issue else "use"
        print(f"Would {action} {REPOS['dflash']} ({path}) on a compatible M5 Ultra.")
        return True
    if not issue:
        # Leave actual device, fingerprint and memory checks to the server.
        return True
    info = device()
    if not info or info["qwen4_prefill"] != "m5_ultra":
        note("DFlash2 needs native M5 Ultra kernels. Skipping the draft download.")
        return False
    # The Q4 weights and resident lookup tables alone exceed 29 GiB.
    if 0 < info["metal_budget_bytes"] < (29 << 30):
        note("Too little Metal memory for DFlash2. Skipping the draft download.")
        return False
    try:
        prepare("dflash", False)
    except (SetupError, OSError) as error:
        note(f"DFlash2 download failed. Continuing with ordinary decoding. {error}")
        return False
    return True
