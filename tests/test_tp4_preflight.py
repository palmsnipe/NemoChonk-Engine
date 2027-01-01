#!/usr/bin/env python3
"""Tests for tp4 frontend Python dependency preflight checks."""
import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_SH = ROOT / "scripts" / "tp4_config.sh"
LAUNCHER = ROOT / "start-flash-tp4.sh"


def find_bash():
    candidates = []
    which = shutil.which("bash")
    if which:
        candidates.append(which)
    candidates.extend(["/opt/homebrew/bin/bash", "/usr/local/bin/bash", "/bin/bash"])
    seen = set()
    for candidate in candidates:
        if candidate in seen or not os.path.exists(candidate):
            continue
        seen.add(candidate)
        try:
            proc = subprocess.run(
                [candidate, "-c", 'printf "%s" "${BASH_VERSINFO[0]}"'],
                capture_output=True,
                text=True,
            )
        except OSError:
            continue
        major = proc.stdout.strip()
        if proc.returncode == 0 and major.isdigit() and int(major) >= 4:
            return candidate
    return None


BASH = find_bash()


def write_executable(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


PY_STUB = '''#!/usr/bin/env python3
import json
import os
import sys

args = sys.argv[1:]
with open(os.environ["PY_STUB_LOG"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")

code = args[1] if len(args) >= 2 and args[0] == "-c" else ""
fail = set(filter(None, os.environ.get("PY_STUB_FAIL", "").split(",")))
for dep in ("mistral_common", "cv2", "numpy"):
    if dep in fail and dep in code:
        sys.exit(1)
sys.exit(0)
'''

CLUSTER_STUB = '''#!/usr/bin/env bash
worker_ids() { active_worker_ids; }
whost() { local t="WORKER$1"; printf '%s' "${!t#*@}"; }
wtarget() { local v="WORKER$1"; printf '%s' "${!v}"; }
tp4_probe_workers() { :; }
tp4_detect_links() { :; }
tp4_check_memory() { :; }
tp4_ensure_nfs_export() { :; }
tp4_prepare_worker_weights() { :; }
tp4_prepare_image() { :; }
tp4_sync_engine_bin() { :; }
tp4_rank_env() { RANK_ENV=(); }
tp4_worker_mounts() { WMOUNTS=(); }
tp4_collect_logs() { :; }
tp4_nfs_server() { printf '127.0.0.1'; }
'''

BANNER_STUB = '''#!/usr/bin/env bash
print_banner() { :; }
'''


def read_stub_log(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_env(tmp, stub_bin, fail=()):
    env = os.environ.copy()
    env.update(
        {
            "HOME": str(tmp / "home"),
            "NC_NO_LOCAL": "1",
            "NO_ANIM": "1",
            "PY_BIN": str(stub_bin),
            "PY_STUB_LOG": str(tmp / "py_stub.log"),
            "PY_STUB_FAIL": ",".join(fail),
        }
    )
    (tmp / "home").mkdir(parents=True, exist_ok=True)
    return env


def make_fixture(tmp, launcher_text):
    fixture = tmp / "fixture"
    (fixture / "scripts").mkdir(parents=True, exist_ok=True)
    (fixture / "docker").mkdir(parents=True, exist_ok=True)
    (fixture / "bin").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CONFIG_SH, fixture / "scripts" / "tp4_config.sh")
    (fixture / "scripts" / "tp4_cluster.sh").write_text(CLUSTER_STUB, encoding="utf-8")
    (fixture / "scripts" / "banner.sh").write_text(BANNER_STUB, encoding="utf-8")
    (fixture / "docker" / "Dockerfile.tp4").write_text("FROM scratch\n", encoding="utf-8")
    (fixture / "scripts" / "build_pca_head.py").write_text("# test stub\n", encoding="utf-8")
    (fixture / "start-flash-tp4.sh").write_text(launcher_text, encoding="utf-8")
    write_executable(fixture / "bin" / "flock", "#!/usr/bin/env bash\nexit 0\n")
    write_executable(fixture / "bin" / "docker", "#!/usr/bin/env bash\nexit 0\n")
    if shutil.which("sha256sum") is None:
        write_executable(
            fixture / "bin" / "sha256sum",
            '#!/usr/bin/env bash\nexec shasum -a 256 "$@"\n',
        )
    return fixture


def launcher_prefix():
    lines = LAUNCHER.read_text(encoding="utf-8").splitlines(keepends=True)
    help_idx = next((i for i, line in enumerate(lines) if line.strip() == "-h|--help|help)"), None)
    if help_idx is None:
        raise AssertionError("could not locate launcher subcommand dispatch in start-flash-tp4.sh")
    for i in range(help_idx, -1, -1):
        if lines[i].rstrip("\n") == 'case "${1:-}" in':
            return "".join(lines[:i])
    raise AssertionError("could not locate launcher subcommand dispatch in start-flash-tp4.sh")


@unittest.skipIf(BASH is None, "Bash 4+ is required for these tests")
class FrontendDependencyCheckTest(unittest.TestCase):
    def _run_check(self, fail=(), stub_name="python-stub"):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            stub_bin = tmp / "bin" / stub_name
            write_executable(stub_bin, PY_STUB)
            env = make_env(tmp, stub_bin, fail=fail)
            proc = subprocess.run(
                [BASH, "-eu", "-c", 'source "${1}"; tp4_check_frontend_deps', "_", str(CONFIG_SH)],
                env=env,
                cwd=str(tmp),
                capture_output=True,
                text=True,
            )
            return proc, read_stub_log(tmp / "py_stub.log")

    def test_all_imports_succeed(self):
        proc, calls = self._run_check()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr, "")
        self.assertEqual(len(calls), 2)
        codes = [args[1] for args in calls]
        self.assertTrue(any("mistral_common" in code for code in codes))
        self.assertTrue(any("import cv2" in code for code in codes))

    def test_tokenizer_import_failure_warns(self):
        proc, _ = self._run_check(fail=("mistral_common",))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("mistral_common", proc.stderr)
        self.assertIn("tool calls", proc.stderr)
        self.assertIn("./scripts/setup_wsl.sh", proc.stderr)
        self.assertNotIn("opencv", proc.stderr)

    def test_opencv_import_failure_warns(self):
        proc, _ = self._run_check(fail=("cv2",))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("opencv (cv2)", proc.stderr)
        self.assertIn("multimodal image", proc.stderr)
        self.assertIn("./scripts/setup_wsl.sh", proc.stderr)
        self.assertNotIn("mistral_common", proc.stderr)

    def test_both_imports_fail_warns_twice(self):
        proc, _ = self._run_check(fail=("mistral_common", "cv2"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr.count("WARN:"), 2, proc.stderr)
        self.assertIn("mistral_common", proc.stderr)
        self.assertIn("opencv (cv2)", proc.stderr)
        self.assertEqual(proc.stderr.count("./scripts/setup_wsl.sh"), 2)

    def test_py_bin_path_with_spaces_preserves_arguments(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            stub_bin = tmp / "dir with spaces" / "python stub"
            write_executable(stub_bin, PY_STUB)
            env = make_env(tmp, stub_bin, fail=("mistral_common", "cv2"))
            proc = subprocess.run(
                [BASH, "-eu", "-c", 'source "${1}"; tp4_check_frontend_deps', "_", str(CONFIG_SH)],
                env=env,
                cwd=str(tmp),
                capture_output=True,
                text=True,
            )
            calls = read_stub_log(tmp / "py_stub.log")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], ["-c", "from mistral_common.tokens.tokenizers.mistral import MistralTokenizer"])
            self.assertEqual(calls[1], ["-c", "import cv2"])
            self.assertIn(str(stub_bin), proc.stderr)


@unittest.skipIf(BASH is None, "Bash 4+ is required for these tests")
class PcaSidecarPreflightTest(unittest.TestCase):
    def _run_sidecar(self, fail=(), model_files=(), extra_env=None):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        tmp = Path(td.name)
        fixture = make_fixture(tmp, launcher_prefix())
        stub_bin = tmp / "pybin" / "python-stub"
        write_executable(stub_bin, PY_STUB)
        env = make_env(tmp, stub_bin, fail=fail)
        model_dir = tmp / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        for name in model_files:
            (model_dir / name).write_bytes(b"sidecar")
        env.update(
            {
                "MODEL_DIR": str(model_dir),
                "MTP_STEPS": "3",
                "SKIP_PCA": "0",
                "PATH": f"{fixture / 'bin'}:{os.environ['PATH']}",
            }
        )
        env.pop("PCA_SIDECAR", None)
        if extra_env:
            env.update(extra_env)
        harness = tmp / "harness.sh"
        harness.write_text(
            "#!/usr/bin/env bash\n"
            f'source "{fixture / "start-flash-tp4.sh"}"\n'
            "if ensure_pca_sidecar; then\n"
            '  echo "__RC__=0"\n'
            "else\n"
            '  echo "__RC__=$?"\n'
            "fi\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [BASH, str(harness)],
            env=env,
            cwd=str(tmp),
            capture_output=True,
            text=True,
        )
        return proc, read_stub_log(tmp / "py_stub.log")

    def test_missing_numpy_skips_pca_build_and_warns(self):
        proc, calls = self._run_sidecar(fail=("numpy",))
        self.assertIn("__RC__=0", proc.stdout, proc.stderr)
        self.assertIn("numpy", proc.stderr)
        self.assertIn("./scripts/setup_wsl.sh", proc.stderr)
        self.assertIn("PCA sidecar", proc.stderr)
        self.assertIn("skipped", proc.stderr)
        self.assertTrue(any("import numpy" in args[1] for args in calls if len(args) >= 2), calls)
        self.assertFalse(any("build_pca_head.py" in " ".join(args) for args in calls), calls)

    def test_present_numpy_invokes_pca_builder(self):
        proc, calls = self._run_sidecar()
        self.assertIn("__RC__=0", proc.stdout, proc.stderr)
        self.assertNotIn("WARN:", proc.stderr)
        self.assertTrue(any("import numpy" in args[1] for args in calls if len(args) >= 2), calls)
        self.assertTrue(any("build_pca_head.py" in " ".join(args) for args in calls), calls)

    def test_existing_sidecar_does_not_probe_numpy(self):
        proc, calls = self._run_sidecar(fail=("numpy",), model_files=("nc_pca256.bin",))
        self.assertIn("__RC__=0", proc.stdout, proc.stderr)
        self.assertIn("Using PCA sidecar", proc.stdout)
        self.assertNotIn("WARN:", proc.stderr)
        self.assertEqual(calls, [])

    def test_skip_pca_does_not_probe_numpy(self):
        proc, calls = self._run_sidecar(fail=("numpy",), extra_env={"SKIP_PCA": "1"})
        self.assertIn("__RC__=0", proc.stdout, proc.stderr)
        self.assertNotIn("WARN:", proc.stderr)
        self.assertEqual(calls, [])

    def test_mtp_steps_zero_does_not_probe_numpy(self):
        proc, calls = self._run_sidecar(fail=("numpy",), extra_env={"MTP_STEPS": "0"})
        self.assertIn("__RC__=0", proc.stdout, proc.stderr)
        self.assertNotIn("WARN:", proc.stderr)
        self.assertEqual(calls, [])


@unittest.skipIf(BASH is None, "Bash 4+ is required for these tests")
class LauncherPreflightWiringTest(unittest.TestCase):
    def _run_launcher(self, args=(), fail=(), extra_env=None):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        tmp = Path(td.name)
        fixture = make_fixture(tmp, LAUNCHER.read_text(encoding="utf-8"))
        stub_bin = tmp / "pybin" / "python-stub"
        write_executable(stub_bin, PY_STUB)
        env = make_env(tmp, stub_bin, fail=fail)
        env.update(
            {
                "PATH": f"{fixture / 'bin'}:{os.environ['PATH']}",
                "RUN_DIR": str(tmp / "run"),
                "STATE_DIR": str(tmp / "state"),
                "LOG_ARCHIVE_DIR": str(tmp / "logs"),
                "MODEL_DIR": str(tmp / "model-missing"),
                "AUTO_DOWNLOAD": "0",
                "SKIP_PCA": "1",
                "SKIP_TP_FLAG_CHECK": "1",
                "NC_USE_SYSTEMD": "0",
                # Isolate the stock fixture from a developer's sharded TP2 shell.
                "NC_TP2_SHARD": "0",
                "NC_SPARK_ATTIC": "0",
            }
        )
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run(
            [BASH, str(fixture / "start-flash-tp4.sh"), *args],
            env=env,
            cwd=str(fixture),
            capture_output=True,
            text=True,
        )
        return proc, read_stub_log(tmp / "py_stub.log")

    def test_exclusive_attic_and_sharded_profile_guards(self):
        config = dict(DRY_RUN="1", FITQ="1", TP="2", NC_TP2_SHARD="1",
                      MAX_SLOTS="4", MAX_SEQ_LEN="1048576", MAX_BATCH="12288",
                      NC_KV_POOL_PAGES="16384", NC_SHARD_COMPACT="1",
                      MEM_CHECK="1", MEM_NEED_GIB="117", NC_SPARK_MEM_RESERVE_GIB="5",
                      NC_FITQ2_TP2_VISION_RANK1="1")
        for key, value, error in [
            ("NC_SPARK_ATTIC", "1", "already uses spark-attic"),
            ("NC_SHARD_COMPACT", "0", "requires NC_SHARD_COMPACT"),
            ("MEM_CHECK", "0", "memory checking"),
            ("NC_SPARK_MEM_RESERVE_GIB", "4", "5 GiB reserve"),
            ("NC_FITQ2_TP2_VISION_RANK1", "0", "rank-1 vision"),
            ("MAX_SLOTS", "8", "4 slots"),
        ]:
            with self.subTest(key=key):
                proc, calls = self._run_launcher(extra_env={**config, key: value})
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(error, proc.stderr)
                self.assertEqual(calls, [])

    def test_frontend_deps_run_before_download_in_live_start(self):
        proc, calls = self._run_launcher(fail=("mistral_common", "cv2"))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Checkpoint incomplete", proc.stderr)
        warn_idx = proc.stderr.find("Cannot import mistral_common")
        download_idx = proc.stderr.find("Checkpoint incomplete")
        self.assertGreaterEqual(warn_idx, 0, proc.stderr)
        self.assertGreater(download_idx, warn_idx, proc.stderr)
        self.assertEqual(len(calls), 2, calls)

    def test_help_does_not_run_frontend_deps(self):
        proc, calls = self._run_launcher(args=("--help",))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Usage:", proc.stdout)
        self.assertEqual(calls, [])

    def test_dry_run_does_not_run_frontend_deps(self):
        proc, calls = self._run_launcher(extra_env={"DRY_RUN": "1"})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("[dry-run] Summary:", proc.stdout)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
