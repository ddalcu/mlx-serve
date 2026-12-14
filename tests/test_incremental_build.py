"""Check which production objects a local edit invalidates, without touching the checkout."""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def check(tree, source, owner):
    # A syntax error exposes every unit that Zig reads this file into, without running LLVM.
    path = tree / "src" / source
    original = path.read_bytes()
    path.write_bytes(original + b"\nconst invalid = ;\n")
    result = subprocess.run(
        [".zig-toolchain/zig", "build", "check", "-Doptimize=ReleaseFast", "-Dunit-groups=8", "--summary", "all"],
        cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    path.write_bytes(original)
    failed = sorted(set(re.findall(r"compile obj (\S+) .*?\d+ errors", result.stdout)))
    if result.returncode == 0 or len(failed) != 1 or not re.fullmatch(owner, failed[0]) or source not in result.stdout:
        raise AssertionError(f"{source} reached {failed}, expected {owner}\n{result.stdout}")
    print(source, "->", failed[0], flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp)
        for name in ("src", "build"):
            shutil.copytree(root / name, tree / name, symlinks=True)
        for name in ("build.zig", "build.zig.zon"):
            shutil.copy(root / name, tree)
        for name in (".zig-toolchain", "lib", "scripts", "skills", "app", "tests", "patches", "data", "containers"):
            (tree / name).symlink_to(root / name)
        check(tree, "host/api/responses/handler.zig", "host")
        check(tree, "engines/mlx/scheduler.zig", "engine-mlx")
        check(tree, "plugins/qwen3_5/plugin.zig", r"unit-\d+")
