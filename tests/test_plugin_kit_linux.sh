#!/usr/bin/env bash
# Run against a native Linux ReleaseFast server. Inherit the build umask, including 002.
set -euo pipefail
[[ $(uname -s) == Linux ]] || { echo "SKIP: Linux only"; exit 0; }
cd "$(dirname "$0")/.."
zig=${ZIG:-"$PWD/.zig-toolchain/zig"}
server="$PWD/zig-out/bin/mlx-serve"
bash tests/test_plugin_trust_linux.sh "$server"
mkdir -p "$HOME/claude-tmp"
scratch=$(mktemp -d "$HOME/claude-tmp/plugin-kit.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
"$zig" build kit -Doptimize=ReleaseFast --prefix "$scratch"
kits=("$scratch"/kit/mlx-serve-plugin-kit-*/)
export HOME="$scratch/home" MLX_SERVE_KIT="${kits[0]%/}"
test -s "$MLX_SERVE_KIT.tar.gz"
cmp lib/mlx/.version "$MLX_SERVE_KIT/mlx.version"
mkdir -p "$HOME/.mlx-serve"
"$server" plugin new toy --dir "$scratch"
(cd "$scratch/toy" && "$zig" build -Doptimize=ReleaseFast)
lib="$scratch/toy/zig-out/lib/libtoy.so"
"$server" plugin install "$lib"
# The probe, unlike the example, imports Shared cells from the executable.
(cd "$MLX_SERVE_KIT/checks/outside_probe" && "$zig" build -Doptimize=ReleaseFast --prefix "$scratch/probe")
"$server" plugin install "$scratch/probe/lib/lib_outside_probe.so"
(umask 002; echo '{"enabled":true}' > "$HOME/.mlx-serve/plugins.json")
chmod go-w "$HOME/.mlx-serve/plugins.json"
# Replace toy.so at the dlopen boundary, after hashing, in the test server's private working directory.
cc -shared -fPIC -o "$scratch/swap.so" -x c - -ldl <<'C'
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <sys/stat.h>
void *dlopen(const char *path, int flags) {
    void *(*next)(const char *, int) = dlsym(RTLD_NEXT, "dlopen");
    struct stat a, b;
    if (path && !stat(path, &a) && !stat("toy.so", &b) && a.st_dev == b.st_dev && a.st_ino == b.st_ino)
        rename("replacement", "toy.so");
    return next(path, flags);
}
C
python3 -I - "$server" "${1:-11392}" "$lib" "$scratch/swap.so" <<'PY'
import json, os, shutil, subprocess, sys, tempfile, unittest, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path("tests").resolve()))
from lib.server import stop, wait_health

_, server, port, lib, swap = sys.argv
base = "http://127.0.0.1:" + port

class Plugins(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path.home())
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = shutil.copytree(Path.home()/".mlx-serve", self.root/".mlx-serve")
        self.settings = self.config/"plugins.json"
        self.plugins = self.config/"plugins"
        self.toy = self.plugins/"toy.so"
        self.receipt = self.plugins/"toy.json"

    def start(self, *args, **env):
        cmd = [server, "--serve", "--host", "127.0.0.1", "--port", port, "--log-file", "off", *args]
        with tempfile.TemporaryFile() as log, subprocess.Popen(cmd, cwd=self.plugins if "LD_PRELOAD" in env else self.root, stdout=log, stderr=log,
                env={**os.environ, "HOME": str(self.root), **env}) as proc:
            try:
                wait_health(base, 15, proc, interval=.1)
                with urllib.request.urlopen(base+"/props", timeout=5) as res:
                    rows = json.load(res)["plugins"]
            finally:
                stop(proc)
            print(rows, flush=True)
            log.seek(0)
            output = log.read().decode()
            for row in rows:
                if not row["loaded"]:
                    self.assertIn(row["why"], output)
            return {row["name"]: row for row in rows}

    def command(self, cmd, src, home=None):
        return subprocess.run([server, "plugin", cmd, src], cwd=self.root, timeout=15,
            env={**os.environ, "HOME": str(self.root if home is None else home)},
            capture_output=True, text=True)

    def install(self, src=lib, home=None):
        return self.command("install", src, home)

    def test_source(self):
        build = self.root/"build.so"
        shutil.copy(lib, build)
        build.chmod(0o775)
        link = self.root/"link.so"
        link.symlink_to(build)
        sources = [build, link]
        if os.geteuid() == 0:
            vendor = self.root/"vendor.so"
            shutil.copy(lib, vendor)
            vendor.chmod(0o644)
            os.chown(vendor, 1, -1)
            sources.append(vendor)
        fifo = self.root/"pipe.so"
        os.mkfifo(fifo)
        for cmd in ["install", "check"]:
            for src in sources:
                with self.subTest(cmd=cmd, src=src):
                    result = self.command(cmd, src)
                    self.assertEqual(result.returncode, 0, result.stderr)
            with self.subTest(cmd=cmd, src=fifo):
                result = self.command(cmd, fifo)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("not a regular file", result.stderr)

    def test_swap(self):
        shutil.copy(self.plugins/"_outside_probe.so", self.plugins/"replacement")
        rows = self.start(LD_PRELOAD=swap)
        self.assertTrue(self.toy.read_bytes() == (self.plugins/"_outside_probe.so").read_bytes())
        self.assertEqual({name for name, row in rows.items() if row["loaded"]}, {"toy", "_outside_probe"})

    def test_files(self):
        cases = [("link", 0, "symlink"), ("group", 0o664, "writable"), ("public", 0o602, "writable"), ("pipe", 0, "regular")]
        if os.geteuid() == 0:
            cases.append(("owner", 0o644, "not owned"))
        for name, mode, _ in cases:
            for ext in ["so", "json"]:
                stem = name + "_" + ext
                so, receipt = self.plugins/(stem+".so"), self.plugins/(stem+".json")
                shutil.copy(self.toy, so)
                shutil.copy(self.receipt, receipt)
                path = so if ext == "so" else receipt
                if mode:
                    path.chmod(mode)
                    if name == "owner":
                        os.chown(path, 1, -1)
                else:
                    path.unlink()
                    if name == "link":
                        path.symlink_to("toy."+ext)
                    else:
                        os.mkfifo(path)
        rows = self.start()
        self.assertTrue(rows["toy"]["loaded"])
        for name, _, why in cases:
            for ext in ["so", "json"]:
                self.assertIn(why, rows[name+"_"+ext]["why"])

    def test_directory(self):
        self.plugins.chmod(0o770)
        self.assertIn("writable", self.start()["plugins"]["why"])
        result = self.install()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("chmod go-w ~/.mlx-serve/plugins", result.stderr)
        self.plugins.chmod(0o700)
        self.plugins.rename(self.root/"actual")
        self.plugins.symlink_to(self.root/"actual")
        self.assertIn("symlink", self.start()["plugins"]["why"])
        self.assertNotEqual(self.install().returncode, 0)

    def test_settings(self):
        self.settings.chmod(0o664)
        self.assertIn("chmod go-w ~/.mlx-serve/plugins.json", self.start()["plugins.json"]["why"])
        self.settings.rename(self.root/"settings")
        self.settings.symlink_to(self.root/"settings")
        self.assertIn("symlink", self.start()["plugins.json"]["why"])

    def test_settings_fifo(self):
        self.settings.unlink()
        os.mkfifo(self.settings)
        self.assertEqual(self.start("--no-plugins"), {})
        self.assertIn("regular", self.start()["plugins.json"]["why"])

    def test_home(self):
        for home in ["", "."]:
            with self.subTest(home=home):
                self.assertIn("absolute", self.start(HOME=home)["HOME"]["why"])
                result = self.install(home=home)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("HOME", result.stderr)

    def test_receipt(self):
        target = self.root/"untouched"
        target.write_text("before")
        self.receipt.unlink()
        self.receipt.symlink_to(target)
        self.assertEqual(self.install().returncode, 0)
        self.assertEqual(target.read_text(), "before")
        self.assertFalse(self.receipt.is_symlink())
        self.assertEqual(self.receipt.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.toy.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.plugins.stat().st_mode & 0o777, 0o700)

    def test_failed_publication(self):
        update = self.root/"update.so"
        update.write_bytes(self.toy.read_bytes() + b"update")
        self.receipt.rename(self.root/"before")
        self.receipt.mkdir()
        result = self.install(update)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("receipt", result.stderr)
        self.assertTrue(self.toy.read_bytes() == Path(lib).read_bytes())
        self.receipt.rmdir()
        (self.root/"before").rename(self.receipt)
        self.assertTrue(self.start()["toy"]["loaded"])

unittest.main(argv=[sys.argv[0]], verbosity=2)
PY
"$server" plugin check "$scratch/toy"
echo changed >> "$HOME/.mlx-serve/plugins/toy.so"
(cd "$(dirname "$lib")" && "$server" plugin check libtoy.so) > "$scratch/check" 2>&1
grep -F 'hash differs from its receipt' "$scratch/check"
