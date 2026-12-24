#!/usr/bin/env python3
"""Build the runtime-only macOS archive and its Homebrew formula."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_URL = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/20260825/"
    "cpython-3.13.15%2B20260825-aarch64-apple-darwin-install_only_stripped.tar.gz"
)
PYTHON_SHA256 = "149038dd0c194c25d4616d7e42a35f67f2edee96412788f74115819b6a4c8548"
INSTALL_FILES = (
    "__init__.py",
    "launcher.py",
    "clients.py",
    "paths.py",
    "models.py",
    "components.py",
    "hub.py",
    "delta.py",
    "families.py",
    "assembly.py",
    "upstream.py",
    "local.py",
    "cached.py",
    "gguf.py",
    "requirements.txt",
    "suggested-models.tsv",
)
COMPLETION_FILES = (
    "models",
    "_splash",
    "splash.bash",
    "splash.fish",
)
SERVER_FILES = (
    "__init__.py",
    "server.py",
    "backend.py",
    "constraints.py",
    "output.py",
    "frontend.py",
    "chat_templates.py",
    "diagnostics.py",
    "chat_messages.py",
    "chat_format.py",
    "tool_schema.py",
    "tokenization.py",
    "replies.py",
    "json_codec.py",
    "lru.py",
    "latency.py",
    "metrics.py",
    "errors.py",
    "request_fields.py",
    "runtime.py",
    "protocol.py",
    "images.py",
    "documents.py",
    "document_worker.py",
    "videos.py",
    "video_worker.py",
    "http_security.py",
    "connections.py",
    "origins.py",
    "serve_options.py",
    "unix_socket.py",
    "thinking.py",
    "schema_validation.py",
    "crash_trace.py",
    "supervision.py",
    "serve_record.py",
    "chat.html",
    "favicon.svg",
)
# How each API dialect answers (server/dialects).
DIALECT_FILES = (
    "__init__.py",
    "anthropic.py",
    "openai.py",
    "responses.py",
    "scoring.py",
)
CHAT_ASSET_FILES = (
    "markdown-it-15.0.2.min.js",
    "highlight-11.12.0.min.js",
    "markdown-links.js",
    "github-11.12.0.min.css",
    "github-dark-11.12.0.min.css",
)
# The source folders the release ships, each with the files it ships of it.
SOURCE_FOLDERS = (
    ("install", INSTALL_FILES),
    ("install/completions", COMPLETION_FILES),
    ("server", SERVER_FILES),
    ("server/dialects", DIALECT_FILES),
    ("server/chat-assets", CHAT_ASSET_FILES),
)
# Splash's license and the notices of the third-party code it ships.
LICENSE_FILES = ("LICENSE", "THIRD_PARTY_NOTICES")
# The GitHub repository releases are published from.
REPOSITORY = "incoai/splash"
# A Metal compiler that refuses the host-step spin's kernel leaves no library beside
# them: the engine runs without the spin.
ENGINE_FILES = ("splash", "splash.metallib")
OPTIONAL_ENGINE_FILES = ("host-step.metallib",)
# Imports that exercise the staged runtime's native libraries and Splash's own
# entry modules, run from the runtime's directory.
SMOKE_IMPORTS = (
    "import sys; sys.path.insert(0, '.'); "
    "import tokenizers, llguidance, numpy, PIL, transformers, huggingface_hub, pypdfium2; "
    "import server.server, install.launcher"
)


def archive_name(version, macos_min):
    """The release archive's name without its suffix. It names the major macOS
    the runtime is built for (26 for 26.4), as the formula and the cask do."""
    return f"splash-{version}-arm64-macos{macos_min.split('.')[0]}"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def python_distribution():
    """The pinned standalone Python, downloaded into build/release once and
    checked against PYTHON_SHA256."""
    cached = ROOT / "build/release/python-runtime.tar.gz"
    cached.parent.mkdir(parents=True, exist_ok=True)
    if not cached.exists() or digest(cached) != PYTHON_SHA256:
        with tempfile.NamedTemporaryFile(dir=cached.parent) as download:
            with urllib.request.urlopen(PYTHON_URL, timeout=60) as response:
                shutil.copyfileobj(response, download)
            download.flush()
            if digest(Path(download.name)) != PYTHON_SHA256:
                raise ValueError("Python distribution checksum mismatch")
            # Linked into place whole, so a concurrent build never reads part of it;
            # the download itself goes away with its temporary file.
            temporary = cached.with_name(f".{Path(download.name).name}")
            os.link(download.name, temporary)
            temporary.replace(cached)
    return cached


def stage_runtime(destination, version, checkout=None):
    """Copy the allowlisted files Splash ships into destination and write its
    release.json, with checkout for the command line's archive."""
    for folder, names in (*SOURCE_FOLDERS, ("engine", ENGINE_FILES)):
        (destination / folder).mkdir()
        source = ROOT / ("build" if folder == "engine" else folder)
        for name in names:
            shutil.copy2(source / name, destination / folder / name)
    for name in OPTIONAL_ENGINE_FILES:
        if (ROOT / "build" / name).exists():
            shutil.copy2(ROOT / "build" / name, destination / "engine" / name)
    for name in LICENSE_FILES:
        shutil.copy2(ROOT / name, destination / name)
    (destination / "release.json").write_text(
        json.dumps({"version": version, **(checkout or {})}, indent=2) + "\n"
    )


def build_runtime(destination, version, checkout=None):
    """Build the complete runtime in destination, an empty directory, smoke-tested in
    place. It ships as it is: the runtime writes nothing into it."""
    distribution = python_distribution()
    stage_runtime(destination, version, checkout)
    with tarfile.open(distribution) as python:
        python.extractall(destination, filter="data")
    python = destination / "python/bin/python3"
    # Without the user's site-packages: pip would leave out a pin it found there.
    subprocess.run(
        [
            str(python),
            "-s",
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--only-binary=:all:",
            "--no-compile",
            "-r",
            str(destination / "install/requirements.txt"),
        ],
        check=True,
    )
    # From the staged runtime, not the developer's environment, writing no bytecode.
    subprocess.run(
        [str(python), "-I", "-B", "-c", SMOKE_IMPORTS], cwd=destination, check=True
    )
    # As the launcher starts it. -s and not -I, which would ignore PYTHONPATH.
    subprocess.run(
        [str(python), "-B", "-s", "-P", "-m", "server.server", "--help"],
        cwd=destination,
        env={**os.environ, "PYTHONPATH": str(destination)},
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [str(python), "-B", "-s", str(destination / "install/launcher.py"), "--help"],
        cwd=destination,
        check=True,
    )
    # The other entries are scripts Splash never runs, whose shebangs name this stage.
    for entry in (destination / "python/bin").iterdir():
        if not re.fullmatch(r"python3(\.\d+)?", entry.name):
            entry.unlink()
    # The signed runtime writes no bytecode: all but Transformers' 45 MB of models is
    # compiled here, in a fixed hash order, unchecked as an installer's copy is retimed.
    for cache in list(destination.rglob("__pycache__")):
        shutil.rmtree(cache)
    subprocess.run(
        [
            str(python),
            "-B",
            "-s",
            "-P",
            "-m",
            "compileall",
            "-q",
            "--invalidation-mode=unchecked-hash",
            "-x/transformers/models/",
            f"-s{destination}",
            str(destination),
        ],
        env={"PYTHONHASHSEED": "0"},
        check=True,
    )


def formula(version, url, checksum, macos_min):
    # Inputs are escaped as Ruby double-quoted literals, so that none becomes executable
    # Ruby.
    def quote(text):
        escaped = text.replace("\\", "\\\\").replace('"', '\\"').replace("#{", "\\#{")
        return '"' + escaped + '"'

    # -s, as the bundled Python reads the user's site-packages ahead of its own
    # (launcher.serve).
    return f"""class SplashMacOSRequirement < Requirement
  fatal true
  satisfy(build_env: false) {{ OS.mac? && MacOS.full_version >= {quote(macos_min)} }}

  def message
    {quote(f"Splash requires macOS {macos_min} or newer.")}
  end
end

class Splash < Formula
  desc "Local inference engine for Apple silicon, built around the model"
  homepage "https://github.com/{REPOSITORY}"
  url {quote(url)}
  sha256 {quote(checksum)}
  license "Apache-2.0"

  depends_on arch: :arm64
  depends_on macos: :tahoe
  depends_on SplashMacOSRequirement

  def install
    libexec.install Dir["*"]
    (bin/"splash").write <<~SH
      #!/bin/sh
      export PYTHONDONTWRITEBYTECODE=1
      exec "#{{opt_libexec}}/python/bin/python3" -s -u "#{{opt_libexec}}/install/launcher.py" "$@"
    SH
    chmod 0755, bin/"splash"
    zsh_completion.install_symlink libexec/"install/completions/_splash"
    bash_completion.install_symlink libexec/"install/completions/splash.bash" => "splash"
    fish_completion.install_symlink libexec/"install/completions/splash.fish"
  end

  def caveats
    <<~CAVEAT
      Serve a model:
        splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M
    CAVEAT
  end

  test do
    assert_match version.to_s, shell_output("#{{bin}}/splash --version")
    assert_match "serve", shell_output("#{{bin}}/splash --help")
  end
end
"""


def file_mode(mode):
    return 0o755 if mode & 0o100 else 0o644


def archive_permissions(member):
    # A shared Homebrew installation can be run by someone other than its owner.
    if member.isdir():
        member.mode = 0o755
    elif member.isfile() or member.islnk():
        member.mode = file_mode(member.mode)
    return member


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--macos-min", required=True, help="minimum macOS, e.g. 26.4")
    parser.add_argument(
        "--url", help="published tarball URL; defaults to GitHub Releases"
    )
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.version):
        parser.error("invalid release version")
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    name = archive_name(args.version, args.macos_min)
    archive = dist / f"{name}.tar.gz"
    if archive.exists():
        parser.error(f"release already exists: {archive}")

    def git(*arguments):
        return subprocess.run(
            ["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()

    # make release-app carries only an archive of a clean checkout, untracked files
    # included, which the Makefile's wildcards build.
    checkout = {
        "commit": git("rev-parse", "HEAD"),
        "clean": not git("status", "--porcelain", "--untracked-files=normal"),
    }
    with tempfile.TemporaryDirectory(prefix=".package-", dir=dist) as temporary:
        stage = Path(temporary) / name
        stage.mkdir()
        build_runtime(stage, args.version, checkout)
        temporary_archive = Path(temporary) / archive.name
        with tarfile.open(temporary_archive, "w:gz") as release:
            release.add(stage, arcname=name, filter=archive_permissions)
        # An earlier release may still have a hard link to the checksum.
        # Replace both files by name so that its copies keep their bytes.
        checksum = digest(temporary_archive)
        sidecar = Path(temporary) / f"{archive.name}.sha256"
        sidecar.write_text(checksum + "\n")
        temporary_archive.replace(archive)
        sidecar.replace(dist / sidecar.name)
    url = (
        args.url
        or f"https://github.com/{REPOSITORY}/releases/download/{args.version}/{archive.name}"
    )
    (dist / "splash.rb").write_text(
        formula(args.version, url, checksum, args.macos_min)
    )
    print(
        f"Built {archive}; run make package-bottle RELEASE_VERSION={args.version} "
        "before publishing the Homebrew formula."
    )


if __name__ == "__main__":
    main()
