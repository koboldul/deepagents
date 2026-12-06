"""Unit tests for LocalShellBackend."""

import asyncio
import ctypes
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from ctypes import wintypes
from pathlib import Path
from unittest.mock import MagicMock, patch, sentinel

import pytest

import deepagents.backends.local_shell as local_shell_module
from deepagents.backends.local_shell import LocalShellBackend
from deepagents.backends.protocol import ExecuteResponse


def _python_command(code: str) -> str:
    """Build a shell-safe command using the active Python interpreter."""
    argv = [sys.executable, "-c", code]
    if sys.platform == "win32":
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def _windows_pid_is_running(pid: int) -> bool:
    """Return whether a Windows process is still active."""
    process_query_limited_information = 0x1000
    still_active = 259
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    )
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    )
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(
        process_query_limited_information,
        wintypes.BOOL(0),
        pid,
    )
    if not handle:
        return False
    try:
        exit_code = wintypes.DWORD()
        return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))) and exit_code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


def _wait_for_windows_pid_exit(pid: int, *, timeout: float = 2.0) -> bool:
    """Wait for a Windows process to stop running."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _windows_pid_is_running(pid):
            return True
        time.sleep(0.02)
    return not _windows_pid_is_running(pid)


def _cleanup_windows_process_tree(pid: int) -> None:
    """Best-effort cleanup for a failed Windows process-tree assertion."""
    windows_dir = os.environ.get("SYSTEMROOT") or os.environ.get("WINDIR")
    executable = str(Path(windows_dir) / "System32" / "taskkill.exe") if windows_dir else "taskkill.exe"
    with suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run(  # noqa: S603
            [executable, "/PID", str(pid), "/T", "/F"],
            check=False,
            capture_output=True,
            timeout=5,
        )


def _windows_admin_unc_path(path: Path, *, require_exists: bool = True) -> Path:
    """Convert a local drive path to its localhost administrative-share path."""
    resolved = path.resolve()
    if len(resolved.drive) != 2 or resolved.drive[1] != ":":
        pytest.skip(f"No local drive is available for a UNC regression: {resolved}")
    relative = resolved.relative_to(Path(resolved.anchor))
    unc_path = Path(f"\\\\localhost\\{resolved.drive[0]}$\\{relative}")
    if require_exists and not unc_path.exists():
        pytest.skip(f"Local administrative share is unavailable: {unc_path}")
    return unc_path


def _posix_pid_is_running(pid: int) -> bool:
    """Return whether a POSIX process still exists."""
    stat_path = Path("/proc") / str(pid) / "stat"
    try:
        if stat_path.read_text(encoding="utf-8").split()[2] == "Z":
            return False
    except (IndexError, OSError):
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_for_posix_pid_exit(pid: int, *, timeout: float = 2.0) -> bool:
    """Wait for a POSIX process to stop running."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _posix_pid_is_running(pid):
            return True
        time.sleep(0.02)
    return not _posix_pid_is_running(pid)


def _posix_process_state(pid: int) -> str | None:
    """Return one Linux process state without reaping the process."""
    try:
        return (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8").split()[2]
    except (IndexError, OSError):
        return None


def _posix_file_descriptor_count() -> int:
    """Return the current process's Linux file-descriptor count."""
    return len(tuple((Path("/proc") / "self" / "fd").iterdir()))


def _pid_is_running(pid: int) -> bool:
    """Return whether a process is active on the current platform."""
    if sys.platform == "win32":
        return _windows_pid_is_running(pid)
    return _posix_pid_is_running(pid)


def _wait_for_pid_exit(pid: int, *, timeout: float = 2.0) -> bool:
    """Wait for a process to exit on the current platform."""
    if sys.platform == "win32":
        return _wait_for_windows_pid_exit(pid, timeout=timeout)
    return _wait_for_posix_pid_exit(pid, timeout=timeout)


def _cleanup_process_tree(pid: int) -> None:
    """Best-effort cleanup for a failed cross-platform ownership assertion."""
    if sys.platform == "win32":
        _cleanup_windows_process_tree(pid)
        return
    with suppress(OSError):
        os.kill(pid, signal.SIGKILL)


_POSIX_SHELL_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="test requires POSIX shell behavior")


def _execute_controlling_terminal_probe(directory: Path, result_file: Path) -> None:
    """Run the backend probe after proving this process owns `/dev/tty`."""
    descriptor = os.open("/dev/tty", os.O_RDONLY)
    os.close(descriptor)
    result = LocalShellBackend(root_dir=directory).execute(": </dev/tty")
    result_file.write_text(f"{result.exit_code}\n{result.output}", encoding="utf-8")


def _run_controlling_terminal_probe(directory: Path) -> tuple[int, str]:
    """Run the backend inside a child that owns a real controlling terminal."""
    pytest.importorskip("pty")
    result_file = directory / "tty-result"
    script = """\
import os
import pty
import sys
from pathlib import Path

directory = Path(sys.argv[1])
result_file = directory / "tty-result"
child_id, terminal = pty.fork()
if child_id == 0:
    try:
        sys.path.insert(0, sys.argv[2])
        from tests.unit_tests.backends.test_local_shell_backend import _execute_controlling_terminal_probe
        _execute_controlling_terminal_probe(directory, result_file)
    except BaseException as error:
        result_file.write_text(f"harness error: {error}", encoding="utf-8")
        os._exit(1)
    os._exit(0)
try:
    _, status = os.waitpid(child_id, 0)
finally:
    os.close(terminal)
raise SystemExit(os.waitstatus_to_exitcode(status))
"""
    probe = subprocess.run(  # noqa: S603  # The interpreter and probe are fixed test inputs.
        [sys.executable, "-c", script, str(directory), str(Path(__file__).resolve().parents[3])],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    details = result_file.read_text(encoding="utf-8") if result_file.exists() else probe.stderr
    assert probe.returncode == 0, details
    exit_code, output = details.split("\n", 1)
    return int(exit_code), output


@contextmanager
def _as_posix() -> Iterator[None]:
    """Select the POSIX cleanup branch for the duration of a test."""
    with (
        patch.object(local_shell_module, "_IS_WINDOWS", new=False),
        patch.object(
            local_shell_module,
            "_posix_process_group_api",
            side_effect=lambda: (getattr(local_shell_module.os, "killpg", None), 15, sentinel.SIGKILL),
        ),
    ):
        yield


def _heartbeat_command(directory: Path, *, wait_for_child: bool = True) -> tuple[str, Path, Path]:
    """Build a shell command whose background child updates a heartbeat."""
    heartbeat = directory / "heartbeat"
    pid_file = directory / "child.pid"
    script = (
        f'i=0; while :; do i=$((i + 1)); printf "%s" "$i" > {shlex.quote(str(heartbeat))}; sleep 0.02; done & echo $! > {shlex.quote(str(pid_file))}'
    )
    if wait_for_child:
        script += "; wait"
    return f"sh -c {shlex.quote(script)}", pid_file, heartbeat


def _wait_for_file(path: Path, timeout: float = 2) -> bool:
    """Wait for a subprocess to create a synchronization file."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.01)
    return path.exists()


def _assert_heartbeat_stopped(heartbeat: Path) -> None:
    """Assert that a descendant is no longer updating its heartbeat."""
    time.sleep(0.05)
    stopped_value = heartbeat.read_text()
    time.sleep(0.1)
    assert heartbeat.read_text() == stopped_value


def _stop_test_descendant(pid_file: Path) -> None:
    """Best-effort cleanup if a descendant-reaping assertion fails."""
    if not pid_file.exists():
        return
    with suppress(ProcessLookupError):
        os.kill(int(pid_file.read_text()), signal.SIGKILL)


def test_local_shell_backend_initialization() -> None:
    """Test that LocalShellBackend initializes correctly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir)

        assert backend.cwd == Path(tmpdir).resolve()
        assert backend.id.startswith("local-")
        assert len(backend.id) == 14  # "local-" + 8 hex chars


def test_local_shell_backend_execute_simple_command() -> None:
    """Test executing a simple shell command."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir, inherit_env=True)

        result = backend.execute(_python_command("print('Hello World')"))

        assert isinstance(result, ExecuteResponse)
        assert result.exit_code == 0
        assert "Hello World" in result.output
        assert result.truncated is False


@_POSIX_SHELL_ONLY
def test_local_shell_backend_cannot_open_parent_controlling_terminal(tmp_path: Path) -> None:
    """Test a command cannot open the controlling terminal owned by its parent."""
    exit_code, output = _run_controlling_terminal_probe(tmp_path)
    assert exit_code != 0
    assert "/dev/tty" in output


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_local_shell_backend_replaces_undefined_locale_bytes(tmp_path: Path, *, asynchronous: bool) -> None:
    """Undecodable output must not abort a command before its side effects finish."""
    script = tmp_path / "output.py"
    script.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "os.write(1, bytes([0xe9, 0x81, 0x8d, 0x8f, 0x90, 0x9d]))\n"
        "os.write(2, bytes([0x81]))\n"
        "time.sleep(0.2)\n"
        "Path('finished').touch()\n"
    )
    args = [sys.executable, str(script)]
    command = subprocess.list2cmdline(args) if sys.platform == "win32" else shlex.join(args)
    backend = LocalShellBackend(root_dir=tmp_path, inherit_env=True)
    with patch("subprocess._text_encoding", return_value="cp1252"):
        result = await backend.aexecute(command) if asynchronous else backend.execute(command)
    assert result.exit_code == 0
    assert result.output == "é�����\n[stderr] �"
    assert (tmp_path / "finished").exists()


@_POSIX_SHELL_ONLY
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_local_shell_backend_timeout_stops_descendant(tmp_path: Path, *, asynchronous: bool) -> None:
    """Test a real background descendant stops after command timeout."""
    command, pid_file, heartbeat = _heartbeat_command(tmp_path)
    try:
        backend = LocalShellBackend(root_dir=tmp_path, inherit_env=True)
        result = await backend.aexecute(command, timeout=1) if asynchronous else backend.execute(command, timeout=1)
        assert result.exit_code == 124
        assert _wait_for_file(pid_file)
        assert _wait_for_file(heartbeat)
        _assert_heartbeat_stopped(heartbeat)
    finally:
        _stop_test_descendant(pid_file)


@pytest.mark.parametrize(("drain_time", "drain_failure"), [(0.3, None), (0.3, OSError), (0.8, subprocess.TimeoutExpired)])
def test_local_shell_backend_cleanup_shares_one_deadline(drain_time: float, drain_failure: type[Exception] | None) -> None:
    process = MagicMock(pid=1234)
    now = 10.0

    def terminate(_process, _group, **_kwargs: object) -> bool:
        nonlocal now
        now += 0.2
        return True

    def drain(deadline: float) -> None:
        nonlocal now
        assert deadline == 11.0
        now += drain_time
        if drain_failure is subprocess.TimeoutExpired:
            raise subprocess.TimeoutExpired(process.args, drain_time)
        if drain_failure is not None:
            raise drain_failure

    def wait(*, timeout: float) -> None:
        nonlocal now
        assert timeout == pytest.approx(max(0, 0.8 - drain_time))
        now += timeout

    process.wait.side_effect = wait
    with (
        _as_posix(),
        patch.object(local_shell_module.time, "monotonic", side_effect=lambda: now),
        patch.object(local_shell_module, "_terminate_process", side_effect=terminate),
    ):
        assert local_shell_module._kill_and_reap(process, 1234, drain=drain)

    assert now == pytest.approx(11.0)
    process.wait.assert_called_once()
    process.stdout.close.assert_called_once_with()
    process.stderr.close.assert_called_once_with()


@_POSIX_SHELL_ONLY
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_local_shell_backend_timeout_cleans_up_after_shell_exit(tmp_path: Path, *, asynchronous: bool) -> None:
    command, pid_file, heartbeat = _heartbeat_command(tmp_path, wait_for_child=False)
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as survivor:
        try:
            backend = LocalShellBackend(root_dir=tmp_path, inherit_env=True)
            result = asyncio.run(backend.aexecute(command, timeout=1)) if asynchronous else backend.execute(command, timeout=1)
            assert result.exit_code == 124
            assert _wait_for_file(pid_file)
            assert _wait_for_file(heartbeat)
            _assert_heartbeat_stopped(heartbeat)
            assert survivor.poll() is None
        finally:
            _stop_test_descendant(pid_file)
            survivor.kill()
            survivor.wait(timeout=5)


def test_local_shell_backend_interrupt_cleans_up_posix_process_group() -> None:
    """Test an interrupt kills the command's POSIX process group."""
    process = MagicMock(pid=1234)
    process.communicate.side_effect = KeyboardInterrupt
    owner_guard = MagicMock()
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        _as_posix(),
        patch.object(local_shell_module, "WindowsProcessReader", return_value=process),
        patch.object(local_shell_module, "PosixProcessReader", return_value=process),
        patch.object(local_shell_module, "_start_shell_process", return_value=(process, None, owner_guard)),
        patch.object(local_shell_module.os, "killpg", create=True) as killpg,
        pytest.raises(KeyboardInterrupt),
    ):
        LocalShellBackend(root_dir=tmpdir).execute("sleep 10")

    killpg.assert_not_called()
    owner_guard.kill.assert_called_once_with()
    process.kill.assert_not_called()
    process.wait.assert_called_once()
    owner_guard.close.assert_called_once_with()


@_POSIX_SHELL_ONLY
def test_local_shell_backend_cleanup_errors_preserve_interrupt(caplog: pytest.LogCaptureFixture) -> None:
    """Test that cleanup failures cannot replace an active interrupt."""
    process = MagicMock(pid=1234)
    process.communicate.side_effect = KeyboardInterrupt
    process.kill.side_effect = PermissionError
    process.wait.side_effect = OSError
    process.stdout.close.side_effect = OSError
    process.stderr.close.side_effect = OSError
    owner_guard = MagicMock()
    owner_guard.kill.return_value = False
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        _as_posix(),
        patch.object(local_shell_module, "WindowsProcessReader", return_value=process),
        patch.object(local_shell_module, "PosixProcessReader", return_value=process),
        patch.object(local_shell_module, "_start_shell_process", return_value=(process, None, owner_guard)),
        patch("os.killpg", side_effect=PermissionError) as killpg,
        caplog.at_level("WARNING", logger="deepagents.backends.local_shell"),
        pytest.raises(KeyboardInterrupt),
    ):
        LocalShellBackend(root_dir=tmpdir).execute("sleep 10")

    process.kill.assert_called_once_with()
    process.wait.assert_called_once()
    process.stdout.close.assert_called_once_with()
    process.stderr.close.assert_called_once_with()
    killpg.assert_not_called()
    assert "Lost ownership of local shell process group 1234" in caplog.text
    assert "Failed to terminate local shell process 1234" in caplog.text
    assert "Failed to reap local shell process 1234" in caplog.text
    assert "Failed to close stdout for local shell process 1234" in caplog.text
    assert "Failed to close stderr for local shell process 1234" in caplog.text
    owner_guard.close.assert_called_once_with()


def test_local_shell_backend_group_cleanup_errors_preserve_interrupt(caplog: pytest.LogCaptureFixture) -> None:
    """Direct POSIX cleanup errors must not replace the original interrupt."""
    process = MagicMock(pid=1234)
    process.communicate.side_effect = KeyboardInterrupt
    process.kill.side_effect = PermissionError
    process.wait.side_effect = OSError
    process.stdout.close.side_effect = OSError
    process.stderr.close.side_effect = OSError
    with (
        _as_posix(),
        patch.object(local_shell_module, "PosixProcessReader", return_value=process),
        patch.object(local_shell_module.os, "killpg", create=True, side_effect=PermissionError) as killpg,
        caplog.at_level("WARNING", logger="deepagents.backends.local_shell"),
        pytest.raises(KeyboardInterrupt),
    ):
        local_shell_module._communicate(process, 1, process_group=process.pid)

    killpg.assert_called_once_with(1234, sentinel.SIGKILL)
    process.kill.assert_called_once_with()
    process.wait.assert_called_once()
    process.stdout.close.assert_called_once_with()
    process.stderr.close.assert_called_once_with()
    assert "Failed to terminate local shell process group 1234" in caplog.text
    assert "Failed to terminate local shell process 1234" in caplog.text
    assert "Failed to reap local shell process 1234" in caplog.text
    assert "Failed to close stdout for local shell process 1234" in caplog.text
    assert "Failed to close stderr for local shell process 1234" in caplog.text


@pytest.mark.parametrize("failure", ["termination", "reaping"])
def test_local_shell_backend_timeout_reports_incomplete_cleanup(failure: str, caplog: pytest.LogCaptureFixture) -> None:
    """Test failed cleanup releases pipes and warns the caller about a live command."""
    process = MagicMock(pid=1234)
    process.communicate.side_effect = subprocess.TimeoutExpired("sleep 10", 1)
    process.snapshot.return_value = ("", "")
    owner_guard = MagicMock()
    owner_guard.kill.return_value = failure != "termination"
    if failure == "termination":
        process.kill.side_effect = PermissionError
    else:
        process.wait.side_effect = subprocess.TimeoutExpired("sleep 10", 5)
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        _as_posix(),
        patch.object(local_shell_module, "WindowsProcessReader", return_value=process),
        patch.object(local_shell_module, "PosixProcessReader", return_value=process),
        patch.object(local_shell_module, "_start_shell_process", return_value=(process, None, owner_guard)),
        patch.object(local_shell_module.os, "killpg", create=True, side_effect=PermissionError if failure == "termination" else None),
        caplog.at_level("WARNING", logger="deepagents.backends.local_shell"),
    ):
        result = LocalShellBackend(root_dir=tmpdir, timeout=1).execute("sleep 10")

    assert result.exit_code == 124
    process.wait.assert_called_once()
    if failure == "termination":
        assert "Failed to terminate local shell process 1234" in caplog.text
    else:
        assert "did not exit within" in caplog.text
    # Pipes must close even when the process could not be reaped, or a stuck
    # command leaks two descriptors.
    process.stdout.close.assert_called_once_with()
    process.stderr.close.assert_called_once_with()
    # The caller cannot see the log, so the response has to carry the warning.
    assert "could not be stopped and may still be running" in result.output


@pytest.mark.parametrize("is_windows", [True, False])
def test_local_shell_backend_timeout_after_complete_cleanup(*, is_windows: bool) -> None:
    """A successfully contained tree must not report leftover processes."""
    process = MagicMock(pid=1234)
    process.poll.return_value = 0
    process.communicate.side_effect = subprocess.TimeoutExpired("sleep 10", 1)
    process.snapshot.return_value = ("", "")
    job = MagicMock() if is_windows else None
    owner_guard = None if is_windows else MagicMock()
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        _as_posix(),
        patch.object(local_shell_module, "_IS_WINDOWS", new=is_windows),
        patch.object(local_shell_module, "WindowsProcessReader", return_value=process),
        patch.object(local_shell_module, "PosixProcessReader", return_value=process),
        patch.object(local_shell_module, "_start_shell_process", return_value=(process, job, owner_guard)),
        patch.object(local_shell_module.os, "killpg", create=True),
    ):
        result = LocalShellBackend(root_dir=tmpdir, timeout=1).execute("sleep 10")

    assert result.exit_code == 124
    assert "could not be stopped" not in result.output
    assert "processes it started may still be running" not in result.output
    if job is not None:
        job.terminate.assert_called_once_with()


def test_local_shell_backend_windows_failed_job_cleanup_warns_caller() -> None:
    """A failed Windows Job cleanup must not claim the command stopped."""
    process = MagicMock(pid=1234)
    process.poll.return_value = 0
    process.communicate.side_effect = subprocess.TimeoutExpired("command", 1)
    process.snapshot.return_value = ("", "")
    job = MagicMock()
    job.terminate.return_value = False

    with (
        tempfile.TemporaryDirectory() as tmpdir,
        patch.object(local_shell_module, "_IS_WINDOWS", new=True),
        patch.object(local_shell_module, "WindowsProcessReader", return_value=process),
        patch.object(local_shell_module, "_start_shell_process", return_value=(process, job, None)),
        patch.object(local_shell_module, "_taskkill_windows_process_tree") as taskkill,
    ):
        result = LocalShellBackend(root_dir=tmpdir, timeout=1).execute("command")

    assert result.exit_code == 124
    assert "could not be stopped and may still be running" in result.output
    job.terminate.assert_called_once_with()
    taskkill.assert_called_once_with(process.pid)


def test_local_shell_backend_execute_with_error() -> None:
    """Test executing a command that fails."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir, inherit_env=True)

        result = backend.execute(_python_command("import sys; sys.stderr.write('missing file\\n'); raise SystemExit(2)"))

        assert result.exit_code != 0
        assert "[stderr]" in result.output
        assert "Exit code:" in result.output


def test_local_shell_backend_execute_in_working_directory() -> None:
    """Test that commands execute in the specified working directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a test file
        test_file = Path(tmpdir) / "test.txt"
        test_file.write_text("test content")

        backend = LocalShellBackend(root_dir=tmpdir, inherit_env=True)

        # Execute command that relies on working directory
        result = backend.execute(_python_command("from pathlib import Path; print(Path('test.txt').read_text())"))

        assert result.exit_code == 0
        assert "test content" in result.output


def test_local_shell_backend_execute_empty_command() -> None:
    """Test executing an empty command returns an error."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir)

        result = backend.execute("")

        assert result.exit_code == 1
        assert "must be a non-empty string" in result.output


def test_local_shell_backend_execute_timeout() -> None:
    """Test that long-running commands timeout correctly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir, timeout=1, inherit_env=True)

        # Sleep for longer than timeout
        result = backend.execute(_python_command("import time; time.sleep(5)"))

        assert result.exit_code == 124  # Standard timeout exit code
        assert "timed out" in result.output


def test_local_shell_backend_close_kills_successful_command_descendant(
    tmp_path: Path,
) -> None:
    """A successful root's background child remains owned until backend close."""
    pid_file = tmp_path / "successful-descendant.pid"
    parent_code = (
        "import subprocess, sys; from pathlib import Path; "
        "child = subprocess.Popen("
        "[sys.executable, '-c', 'import time; time.sleep(60)'], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
        "stderr=subprocess.DEVNULL); "
        f"Path({str(pid_file)!r}).write_text(str(child.pid), encoding='utf-8')"
    )
    backend = LocalShellBackend(root_dir=tmp_path, inherit_env=True)
    descendant_pid: int | None = None

    try:
        result = backend.execute(_python_command(parent_code))
        assert result.exit_code == 0, result.output
        descendant_pid = int(pid_file.read_text(encoding="utf-8"))
        assert _pid_is_running(descendant_pid)

        backend.close()

        exited = _wait_for_pid_exit(descendant_pid)
    finally:
        backend.close()
        if descendant_pid is not None and _pid_is_running(descendant_pid):
            _cleanup_process_tree(descendant_pid)

    assert exited


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows Job lifecycle regression",
)
def test_local_shell_backend_releases_empty_successful_job(tmp_path: Path) -> None:
    """A foreground-only successful command does not retain an empty Job."""
    backend = LocalShellBackend(root_dir=tmp_path, inherit_env=True)

    try:
        result = backend.execute(_python_command("print('done')"))

        assert result.exit_code == 0, result.output
        assert backend._process_registry._processes == []
    finally:
        backend.close()


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows process-tree regression",
)
def test_local_shell_backend_windows_timeout_kills_descendant_promptly() -> None:
    """A suspended root cannot spawn before delayed Job assignment."""
    with tempfile.TemporaryDirectory() as tmpdir:
        pid_file = Path(tmpdir) / "descendant.pid"
        parent_code = (
            "import subprocess, sys, time; from pathlib import Path; "
            "child = subprocess.Popen("
            "[sys.executable, '-c', 'import time; time.sleep(30)']); "
            f"Path({str(pid_file)!r}).write_text("
            "str(child.pid), encoding='utf-8'); "
            "time.sleep(30)"
        )
        backend = LocalShellBackend(
            root_dir=tmpdir,
            timeout=1,
            inherit_env=True,
        )
        original_create = local_shell_module._WindowsJobObject.create_for_process_handle
        spawned_before_assignment = False
        created_jobs: list[local_shell_module._WindowsJobObject] = []

        def delayed_create(
            process_handle: int,
        ) -> local_shell_module._WindowsJobObject:
            nonlocal spawned_before_assignment
            time.sleep(0.25)
            spawned_before_assignment = pid_file.exists()
            job = original_create(process_handle)
            created_jobs.append(job)
            return job

        with patch.object(
            local_shell_module._WindowsJobObject,
            "create_for_process_handle",
            side_effect=delayed_create,
        ):
            started = time.monotonic()
            result = backend.execute(_python_command(parent_code))
            elapsed = time.monotonic() - started

        assert result.exit_code == 124
        assert not spawned_before_assignment
        assert created_jobs
        assert pid_file.exists()
        descendant_pid = int(pid_file.read_text(encoding="utf-8"))
        exited = _wait_for_windows_pid_exit(descendant_pid)
        if not exited:
            _cleanup_windows_process_tree(descendant_pid)
        assert elapsed < 2.5, f"Job-first timeout cleanup took {elapsed:.3f}s"
        assert exited


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job timeout output regression")
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_local_shell_backend_windows_timeout_preserves_partial_output(tmp_path: Path, *, asynchronous: bool) -> None:
    """Keep both streams when a timed-out Windows Job is terminated."""
    backend = LocalShellBackend(root_dir=tmp_path, inherit_env=True)
    command = _python_command("import sys, time; print('progress', flush=True); print('problem', file=sys.stderr, flush=True); time.sleep(30)")
    try:
        result = await backend.aexecute(command, timeout=1) if asynchronous else backend.execute(command, timeout=1)
    finally:
        backend.close()

    assert result.exit_code == 124
    assert "progress" in result.output
    assert "[stderr] problem" in result.output
    assert "could not be stopped" not in result.output


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows suspended-launch regression",
)
def test_local_shell_backend_windows_assignment_failure_never_runs_command(
    tmp_path: Path,
) -> None:
    """Unavailable Job assignment reaps the root before user code can run."""
    pid_file = tmp_path / "descendant.pid"
    parent_code = (
        "import subprocess, sys; from pathlib import Path; "
        "child = subprocess.Popen("
        "[sys.executable, '-c', 'import time; time.sleep(30)']); "
        f"Path({str(pid_file)!r}).write_text("
        "str(child.pid), encoding='utf-8')"
    )

    def unavailable_job(_process_handle: int) -> local_shell_module._WindowsJobObject:
        time.sleep(0.25)
        assert not pid_file.exists()
        msg = "Job assignment unavailable"
        raise OSError(msg)

    started = time.monotonic()
    try:
        with (
            patch.object(
                local_shell_module._WindowsJobObject,
                "create_for_process_handle",
                side_effect=unavailable_job,
            ),
            pytest.raises(OSError, match="Job assignment unavailable"),
        ):
            local_shell_module._run_shell_command(
                _python_command(parent_code),
                cwd=tmp_path,
                env=dict(os.environ),
                timeout=10,
            )
    finally:
        if pid_file.exists():
            _cleanup_windows_process_tree(int(pid_file.read_text(encoding="utf-8")))

    assert time.monotonic() - started < 4.0
    assert not pid_file.exists()


def test_assign_windows_job_resumes_only_after_assignment() -> None:
    """The suspended root resumes only after its Job assignment succeeds."""
    process = MagicMock()
    process._handle = 5678
    job = MagicMock()
    order: list[str] = []

    def record_assignment(
        _process_handle: int,
    ) -> local_shell_module._WindowsJobObject:
        order.append("assign")
        return job

    with (
        patch.object(
            local_shell_module._WindowsJobObject,
            "create_for_process_handle",
            side_effect=record_assignment,
        ) as create,
        patch.object(
            local_shell_module,
            "_resume_windows_process",
            side_effect=lambda _handle: order.append("resume"),
        ) as resume,
    ):
        result = local_shell_module._assign_windows_job_and_resume(process)

    create.assert_called_once_with(5678)
    resume.assert_called_once_with(5678)
    assert result is job
    assert order == ["assign", "resume"]


def test_assign_windows_job_resume_failure_fails_closed() -> None:
    """A resume failure terminates and reaps the still-suspended root."""
    process = MagicMock()
    process._handle = 5678
    job = MagicMock()

    with (
        patch.object(
            local_shell_module._WindowsJobObject,
            "create_for_process_handle",
            return_value=job,
        ),
        patch.object(
            local_shell_module,
            "_resume_windows_process",
            side_effect=OSError("resume failed"),
        ),
        patch.object(
            local_shell_module,
            "_terminate_windows_process_tree",
        ) as terminate,
        pytest.raises(OSError, match="resume failed"),
    ):
        local_shell_module._assign_windows_job_and_resume(process)

    terminate.assert_called_once_with(process, job)


def test_terminate_windows_process_tree_closes_job_before_postcheck() -> None:
    """Successful Job termination avoids the slower `taskkill` fallback."""
    process = MagicMock()
    process.pid = 1234
    process.poll.return_value = None
    job = MagicMock()
    teardown_order: list[str] = []

    def terminate_job() -> bool:
        teardown_order.append("job")
        return True

    def record_wait(_process: object, *, timeout: float) -> bool:
        assert timeout == local_shell_module._WINDOWS_TERMINATE_TIMEOUT
        teardown_order.append("wait")
        return True

    def reap_root(_process: object, *, timeout: float) -> None:
        assert timeout == local_shell_module._WINDOWS_TERMINATE_TIMEOUT
        teardown_order.append("reap")

    job.terminate.side_effect = terminate_job
    with (
        patch.object(
            local_shell_module,
            "_wait_for_windows_process_root_exit",
            side_effect=record_wait,
        ) as wait_for_root,
        patch.object(
            local_shell_module,
            "_taskkill_windows_process_tree",
            side_effect=lambda _pid: teardown_order.append("taskkill"),
        ) as taskkill,
        patch.object(
            local_shell_module,
            "_reap_process_root",
            side_effect=reap_root,
        ) as reap,
    ):
        local_shell_module._terminate_windows_process_tree(process, job)

    wait_for_root.assert_called_once_with(
        process,
        timeout=local_shell_module._WINDOWS_TERMINATE_TIMEOUT,
    )
    taskkill.assert_not_called()
    process.kill.assert_not_called()
    reap.assert_called_once_with(
        process,
        timeout=local_shell_module._WINDOWS_TERMINATE_TIMEOUT,
    )
    assert teardown_order == ["job", "wait", "reap"]


def test_terminate_windows_process_tree_uses_taskkill_when_job_close_fails() -> None:
    """A failed Job close falls back to bounded PID-scoped `taskkill`."""
    process = MagicMock()
    process.pid = 1234
    process.poll.return_value = 0
    job = MagicMock()
    job.terminate.return_value = False

    with (
        patch.object(
            local_shell_module,
            "_taskkill_windows_process_tree",
        ) as taskkill,
        patch.object(
            local_shell_module,
            "_wait_for_windows_process_root_exit",
            return_value=True,
        ) as wait_for_root,
        patch.object(local_shell_module, "_reap_process_root"),
    ):
        local_shell_module._terminate_windows_process_tree(process, job)

    job.terminate.assert_called_once_with()
    taskkill.assert_called_once_with(process.pid)
    wait_for_root.assert_called_once_with(
        process,
        timeout=local_shell_module._WINDOWS_TERMINATE_TIMEOUT,
    )
    process.kill.assert_not_called()


def test_terminate_windows_process_tree_taskkills_surviving_job_root() -> None:
    """A root surviving Job close triggers the bounded post-check fallback."""
    process = MagicMock()
    process.pid = 1234
    process.poll.return_value = None
    job = MagicMock()
    job.terminate.return_value = True

    with (
        patch.object(
            local_shell_module,
            "_wait_for_windows_process_root_exit",
            side_effect=[False, True],
        ) as wait_for_root,
        patch.object(
            local_shell_module,
            "_taskkill_windows_process_tree",
        ) as taskkill,
        patch.object(local_shell_module, "_reap_process_root"),
    ):
        local_shell_module._terminate_windows_process_tree(process, job)

    assert wait_for_root.call_count == 2
    taskkill.assert_called_once_with(process.pid)
    process.kill.assert_not_called()


def test_terminate_windows_process_tree_taskkills_without_owned_job() -> None:
    """An unassigned suspended root uses the bounded PID fallback."""
    process = MagicMock()
    process.pid = 1234
    process.poll.return_value = None

    with (
        patch.object(
            local_shell_module,
            "_taskkill_windows_process_tree",
        ) as taskkill,
        patch.object(
            local_shell_module,
            "_wait_for_windows_process_root_exit",
            return_value=True,
        ) as wait_for_root,
        patch.object(local_shell_module, "_reap_process_root"),
    ):
        local_shell_module._terminate_windows_process_tree(process, None)

    taskkill.assert_called_once_with(process.pid)
    wait_for_root.assert_called_once_with(
        process,
        timeout=local_shell_module._WINDOWS_TERMINATE_TIMEOUT,
    )
    process.kill.assert_not_called()


def test_terminate_windows_process_tree_reaps_idempotently() -> None:
    """Repeated cleanup of an exited root stays bounded and skips `taskkill`."""
    process = MagicMock()
    process.pid = 1234
    process.poll.return_value = 0
    process.wait.return_value = 0

    with patch.object(
        local_shell_module,
        "_taskkill_windows_process_tree",
    ) as taskkill:
        local_shell_module._terminate_windows_process_tree(process, None)
        local_shell_module._terminate_windows_process_tree(process, None)

    taskkill.assert_not_called()
    process.kill.assert_not_called()
    assert process.wait.call_count == 2


def test_run_shell_command_windows_error_uses_tree_cleanup(
    tmp_path: Path,
) -> None:
    """A Windows stream failure tears down the still-running process tree."""
    process = MagicMock()
    process.pid = 1234
    process.communicate.side_effect = OSError("pipe read failed")
    job = MagicMock()

    with (
        patch.object(local_shell_module.os, "name", "nt"),
        patch.object(local_shell_module, "_IS_WINDOWS", new=True),
        patch.object(local_shell_module, "WindowsProcessReader", return_value=process),
        patch.object(
            local_shell_module.subprocess,
            "Popen",
            return_value=process,
        ) as popen,
        patch.object(
            local_shell_module,
            "_assign_windows_job_and_resume",
            return_value=job,
        ) as assign,
        patch.object(
            local_shell_module,
            "_terminate_windows_process_tree",
        ) as terminate,
        pytest.raises(OSError, match="pipe read failed"),
    ):
        local_shell_module._run_shell_command(
            "cmd",
            cwd=tmp_path,
            env={},
            timeout=1,
        )

    assert popen.call_args.kwargs["creationflags"] == local_shell_module._WINDOWS_CREATE_SUSPENDED
    assign.assert_called_once_with(process)
    terminate.assert_called_once_with(process, job)
    job.close.assert_not_called()


def test_run_shell_command_windows_keyboard_interrupt_uses_job_cleanup(
    tmp_path: Path,
) -> None:
    """KeyboardInterrupt terminates the Job before propagating."""
    process = MagicMock()
    process.pid = 1234
    process.returncode = 0
    process.communicate.side_effect = KeyboardInterrupt
    job = MagicMock()

    with (
        patch.object(local_shell_module.os, "name", "nt"),
        patch.object(local_shell_module, "_IS_WINDOWS", new=True),
        patch.object(local_shell_module, "WindowsProcessReader", return_value=process),
        patch.object(local_shell_module.subprocess, "Popen", return_value=process),
        patch.object(
            local_shell_module,
            "_assign_windows_job_and_resume",
            return_value=job,
        ),
        patch.object(
            local_shell_module,
            "_terminate_windows_process_tree",
        ) as terminate,
        pytest.raises(KeyboardInterrupt),
    ):
        local_shell_module._run_shell_command(
            "cmd",
            cwd=tmp_path,
            env={},
            timeout=1,
        )

    terminate.assert_called_once_with(process, job)
    job.close.assert_not_called()


@pytest.mark.skipif(
    os.name != "posix",
    reason="POSIX environment fidelity regression",
)
def test_local_shell_backend_posix_execs_with_exact_environment(
    tmp_path: Path,
) -> None:
    """Python locale coercion must not leak into the final `/bin/sh` environment."""
    backend = LocalShellBackend(
        root_dir=tmp_path,
        env={
            "LANG": "C",
            "PATH": "/usr/bin:/bin",
        },
    )

    try:
        result = backend.execute("if env | grep -q '^LC_CTYPE='; then echo mutated; else echo exact; fi")
    finally:
        backend.close()

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "exact"


@pytest.mark.skipif(
    os.name != "posix",
    reason="POSIX signal-disposition regression",
)
def test_local_shell_backend_posix_restores_sigpipe_before_exec(
    tmp_path: Path,
) -> None:
    """Pipeline writers inherit direct-shell SIGPIPE behavior, not Python's ignore."""
    backend = LocalShellBackend(root_dir=tmp_path, inherit_env=True)

    try:
        result = backend.execute("yes | head -n 1")
    finally:
        backend.close()

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "y"


@pytest.mark.skipif(
    os.name != "posix",
    reason="POSIX high-file-descriptor regression",
)
def test_local_shell_backend_posix_watchdog_supports_high_file_descriptors(
    tmp_path: Path,
) -> None:
    """Watchdog readiness and control work when inherited FDs exceed 1023."""
    open_file_descriptors: list[int] = []
    backend: LocalShellBackend | None = None
    try:
        while not open_file_descriptors or open_file_descriptors[-1] < 1050:
            try:
                read_fd, write_fd = os.pipe()
            except OSError:
                pytest.skip("Process file-descriptor limit is below the regression range")
            open_file_descriptors.extend((read_fd, write_fd))

        backend = LocalShellBackend(root_dir=tmp_path, inherit_env=True)
        result = backend.execute("printf high-fd-ready")
    finally:
        if backend is not None:
            backend.close()
        for file_descriptor in reversed(open_file_descriptors):
            with suppress(OSError):
                os.close(file_descriptor)

    assert result.exit_code == 0, result.output
    assert result.output == "high-fd-ready"


@pytest.mark.skipif(
    os.name != "posix" or not Path("/proc/self/fd").is_dir(),
    reason="Linux foreground-command resource regression",
)
def test_local_shell_backend_posix_foreground_commands_do_not_leak_watchdogs(
    tmp_path: Path,
) -> None:
    """Fifty foreground commands leave no retained guards, FDs, or zombies."""
    command_count = 50
    watchdog_pids: list[int] = []
    original_init = local_shell_module._PosixOwnerGuard.__init__

    def capture_watchdog(
        owner_guard: local_shell_module._PosixOwnerGuard,
        control_fd: int,
        watchdog: subprocess.Popen[str],
        process_group_id: int,
    ) -> None:
        watchdog_pids.append(watchdog.pid)
        original_init(
            owner_guard,
            control_fd,
            watchdog,
            process_group_id,
        )

    backend = LocalShellBackend(
        root_dir=tmp_path,
        inherit_env=True,
        virtual_mode=True,
    )
    baseline_file_descriptors = _posix_file_descriptor_count()
    maximum_registry_size = 0

    try:
        with patch.object(
            local_shell_module._PosixOwnerGuard,
            "__init__",
            new=capture_watchdog,
        ):
            for _ in range(command_count):
                result = backend.execute(":")
                assert result.exit_code == 0, result.output
                maximum_registry_size = max(
                    maximum_registry_size,
                    len(backend._process_registry._processes),
                )

        time.sleep(local_shell_module._OWNER_WATCHDOG_POLL_INTERVAL * 2)
        final_file_descriptors = _posix_file_descriptor_count()
        zombie_watchdogs = [pid for pid in watchdog_pids if _posix_process_state(pid) == "Z"]

        assert len(watchdog_pids) == command_count
        assert maximum_registry_size == 0
        assert backend._process_registry._processes == []
        assert final_file_descriptors <= baseline_file_descriptors + 2
        assert zombie_watchdogs == []
    finally:
        backend.close()


@pytest.mark.skipif(
    os.name != "posix",
    reason="POSIX process-group regression",
)
def test_local_shell_backend_posix_timeout_kills_pipe_holding_descendant() -> None:
    """A pipe-holding descendant cannot delay timeout cleanup."""
    with tempfile.TemporaryDirectory() as tmpdir:
        pid_file = Path(tmpdir) / "descendant.pid"
        parent_code = (
            "import subprocess, sys; from pathlib import Path; "
            "child = subprocess.Popen("
            "[sys.executable, '-c', 'import time; time.sleep(30)']); "
            f"Path({str(pid_file)!r}).write_text("
            "str(child.pid), encoding='utf-8')"
        )
        backend = LocalShellBackend(
            root_dir=tmpdir,
            timeout=1,
            inherit_env=True,
        )

        descendant_pid: int | None = None
        try:
            started = time.monotonic()
            result = backend.execute(_python_command(parent_code))
            elapsed = time.monotonic() - started

            assert result.exit_code == 124
            assert pid_file.exists()
            descendant_pid = int(pid_file.read_text(encoding="utf-8"))
            exited = _wait_for_posix_pid_exit(descendant_pid)
        finally:
            if descendant_pid is None and pid_file.exists():
                descendant_pid = int(pid_file.read_text(encoding="utf-8"))
            if descendant_pid is not None and _posix_pid_is_running(descendant_pid):
                sigkill = getattr(signal, "SIGKILL", None)
                if isinstance(sigkill, int):
                    with suppress(OSError):
                        os.kill(descendant_pid, sigkill)

        assert 0.8 <= elapsed < 3.0
        assert exited


@pytest.mark.skipif(
    os.name != "posix",
    reason="POSIX owner-death regression",
)
def test_local_shell_backend_posix_owner_death_kills_shell_and_descendant(
    tmp_path: Path,
) -> None:
    """Abrupt owner death triggers bounded watchdog cleanup of the whole group."""
    shell_pid_file = tmp_path / "shell.pid"
    descendant_pid_file = tmp_path / "descendant.pid"
    descendant_code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    command_code = (
        "import os, signal, subprocess, sys, time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"Path({str(shell_pid_file)!r}).write_text("
        "str(os.getpgrp()), encoding='utf-8'); "
        f"child = subprocess.Popen([sys.executable, '-c', {descendant_code!r}]); "
        f"Path({str(descendant_pid_file)!r}).write_text("
        "str(child.pid), encoding='utf-8'); "
        "time.sleep(60)"
    )
    shell_command = _python_command(command_code)
    owner_code = (
        "from deepagents.backends.local_shell import LocalShellBackend; "
        f"backend = LocalShellBackend(root_dir={str(tmp_path)!r}, "
        "timeout=30, inherit_env=True); "
        f"result = backend.execute({shell_command!r}); "
        "raise SystemExit(result.exit_code)"
    )
    owner = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", owner_code],
        cwd=tmp_path,
        env=dict(os.environ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    shell_pid: int | None = None
    descendant_pid: int | None = None
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if shell_pid_file.exists() and descendant_pid_file.exists():
                break
            if owner.poll() is not None:
                stdout, stderr = owner.communicate()
                pytest.fail(f"owner exited before launching descendants: {stdout}{stderr}")
            time.sleep(0.02)
        else:
            pytest.fail("owner did not launch the shell descendant before the deadline")

        shell_pid = int(shell_pid_file.read_text(encoding="utf-8"))
        descendant_pid = int(descendant_pid_file.read_text(encoding="utf-8"))
        assert _posix_pid_is_running(shell_pid)
        assert _posix_pid_is_running(descendant_pid)

        owner.kill()
        owner.wait(timeout=5)

        assert _wait_for_posix_pid_exit(shell_pid, timeout=8)
        assert _wait_for_posix_pid_exit(descendant_pid, timeout=8)
    finally:
        with owner:
            if owner.poll() is None:
                owner.kill()
                owner.wait(timeout=5)
            getpgrp = getattr(os, "getpgrp", None)
            killpg = getattr(os, "killpg", None)
            sigkill = getattr(signal, "SIGKILL", None)
            if shell_pid is not None and callable(getpgrp) and callable(killpg) and isinstance(sigkill, int) and shell_pid != getpgrp():
                with suppress(OSError):
                    killpg(shell_pid, sigkill)
            if descendant_pid is not None and _posix_pid_is_running(descendant_pid):
                _cleanup_process_tree(descendant_pid)


@pytest.mark.skipif(
    os.name != "posix",
    reason="POSIX owner-death regression",
)
def test_local_shell_backend_posix_owner_death_after_success_kills_descendant(
    tmp_path: Path,
) -> None:
    """A retained watchdog kills a 60s child after its successful root is gone."""
    descendant_pid_file = tmp_path / "successful-descendant.pid"
    owner_ready_file = tmp_path / "owner-ready"
    descendant_code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    command_code = (
        "import subprocess, sys; from pathlib import Path; "
        f"child = subprocess.Popen([sys.executable, '-c', {descendant_code!r}], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
        "stderr=subprocess.DEVNULL); "
        f"Path({str(descendant_pid_file)!r}).write_text("
        "str(child.pid), encoding='utf-8')"
    )
    shell_command = _python_command(command_code)
    owner_code = (
        "import time; from pathlib import Path; "
        "from deepagents.backends.local_shell import LocalShellBackend; "
        f"backend = LocalShellBackend(root_dir={str(tmp_path)!r}, "
        "timeout=30, inherit_env=True); "
        f"result = backend.execute({shell_command!r}); "
        "assert result.exit_code == 0, result.output; "
        f"Path({str(owner_ready_file)!r}).touch(); "
        "time.sleep(60)"
    )
    owner = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", owner_code],
        cwd=tmp_path,
        env=dict(os.environ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    descendant_pid: int | None = None
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if descendant_pid_file.exists() and owner_ready_file.exists():
                break
            if owner.poll() is not None:
                stdout, stderr = owner.communicate()
                pytest.fail(f"owner exited before retaining descendant: {stdout}{stderr}")
            time.sleep(0.02)
        else:
            pytest.fail("owner did not retain the successful descendant before the deadline")

        descendant_pid = int(descendant_pid_file.read_text(encoding="utf-8"))
        assert _posix_pid_is_running(descendant_pid)

        owner.kill()
        owner.wait(timeout=5)

        assert _wait_for_posix_pid_exit(descendant_pid, timeout=8)
    finally:
        with owner:
            if owner.poll() is None:
                owner.kill()
                owner.wait(timeout=5)
            if descendant_pid is not None and _posix_pid_is_running(descendant_pid):
                _cleanup_process_tree(descendant_pid)


def test_start_posix_shell_process_gates_exec_until_watchdog_ready(
    tmp_path: Path,
) -> None:
    """The shell gate opens only after an independent watchdog is active."""
    process = MagicMock()
    process.pid = 1234
    watchdog = MagicMock()
    watchdog.poll.return_value = None
    events: list[tuple[str, object]] = []

    def record_ready(ready_fd: int) -> None:
        events.append(("ready", ready_fd))

    def record_write(file_descriptor: int, value: bytes) -> int:
        events.append(("write", (file_descriptor, bytes(value))))
        return len(value)

    with (
        patch.object(
            local_shell_module.os,
            "pipe",
            side_effect=[(10, 11), (12, 13), (14, 15), (16, 17)],
        ),
        patch.object(local_shell_module.os, "close"),
        patch.object(local_shell_module.os, "write", side_effect=record_write),
        patch.object(local_shell_module.os, "getpid", return_value=4321),
        patch.object(
            local_shell_module.subprocess,
            "Popen",
            side_effect=[process, watchdog],
        ) as popen,
        patch.object(
            local_shell_module,
            "_wait_for_posix_watchdog_ready",
            side_effect=record_ready,
        ),
        patch.object(local_shell_module, "_reap_process_root") as reap,
    ):
        started_process, owner_guard = local_shell_module._start_posix_shell_process(
            "printf ready",
            cwd=tmp_path,
            env={"PATH": "/bin"},
        )
        owner_guard.close()

    assert started_process is process
    shell_call, watchdog_call = popen.call_args_list
    assert shell_call.args[0][-1] == "printf ready"
    assert shell_call.kwargs["shell"] is False
    assert shell_call.kwargs["start_new_session"] is True
    assert shell_call.kwargs["pass_fds"] == (10, 12)
    assert watchdog_call.args[0][6:8] == ["1234", "4321"]
    assert watchdog_call.kwargs["shell"] is False
    assert watchdog_call.kwargs["start_new_session"] is True
    assert watchdog_call.kwargs["pass_fds"] == (14, 17)
    assert events == [
        ("ready", 16),
        ("write", (13, b'[["PATH","/bin"]]')),
        ("write", (11, b"G")),
        ("write", (15, b"C")),
    ]
    reap.assert_called_once_with(
        watchdog,
        timeout=local_shell_module._POSIX_WATCHDOG_EXIT_TIMEOUT,
    )


def test_posix_watchdog_acknowledges_only_after_selector_registration() -> None:
    """The shell gate cannot open before the watchdog control FD is armed."""
    watchdog_source = local_shell_module._POSIX_OWNER_WATCHDOG

    assert watchdog_source.index("selector.register") < watchdog_source.index('os.write(ready_fd, b"R")')


def test_posix_owner_guard_terminates_through_live_watchdog() -> None:
    """Retained cleanup sends its action to the specific live watchdog."""
    watchdog = MagicMock()
    watchdog.poll.return_value = None
    owner_guard = local_shell_module._PosixOwnerGuard(15, watchdog, 1234)
    killpg = MagicMock()

    with (
        patch.object(local_shell_module.os, "write") as write,
        patch.object(local_shell_module.os, "close") as close,
        patch.object(local_shell_module, "_reap_process_root") as reap,
        patch.object(
            local_shell_module,
            "_posix_process_group_api",
            return_value=(killpg, signal.SIGTERM, 9),
        ),
    ):
        owner_guard.terminate()
        owner_guard.terminate()

    killpg.assert_called_once_with(1234, 0)
    write.assert_called_once_with(15, b"T")
    close.assert_called_once_with(15)
    reap.assert_called_once_with(
        watchdog,
        timeout=local_shell_module._POSIX_WATCHDOG_EXIT_TIMEOUT,
    )


def test_posix_owner_guard_kills_through_live_watchdog() -> None:
    """Forced cleanup signals only through the watchdog that owns the group."""
    watchdog = MagicMock()
    watchdog.poll.return_value = None
    watchdog.returncode = 0
    owner_guard = local_shell_module._PosixOwnerGuard(15, watchdog, 1234)
    killpg = MagicMock()

    with (
        patch.object(local_shell_module.os, "write", return_value=1) as write,
        patch.object(local_shell_module.os, "close"),
        patch.object(local_shell_module, "_reap_process_root"),
        patch.object(local_shell_module, "_posix_process_group_api", return_value=(killpg, signal.SIGTERM, 9)),
    ):
        assert owner_guard.kill()

    killpg.assert_called_once_with(1234, 0)
    write.assert_called_once_with(15, b"K")


def test_retained_posix_cleanup_never_signals_reused_pgid_after_watchdog_loss() -> None:
    """A dead watchdog prevents delayed signaling of its root's reused PGID."""
    process = MagicMock()
    process.pid = 1234
    watchdog = MagicMock()
    watchdog.poll.return_value = 0
    owner_guard = local_shell_module._PosixOwnerGuard(15, watchdog, process.pid)
    owned_process = local_shell_module._OwnedShellProcess(
        process,
        None,
        owner_guard,
    )

    with (
        patch.object(local_shell_module.os, "write") as write,
        patch.object(local_shell_module.os, "close"),
        patch.object(local_shell_module, "_reap_process_root") as reap,
        patch.object(
            local_shell_module,
            "_terminate_posix_process_group",
        ) as terminate_group,
    ):
        owned_process.terminate()
        owned_process.terminate()

    write.assert_not_called()
    terminate_group.assert_not_called()
    reap.assert_any_call(
        watchdog,
        timeout=local_shell_module._POSIX_WATCHDOG_EXIT_TIMEOUT,
    )
    reap.assert_any_call(
        process,
        timeout=local_shell_module._POSIX_TERMINATE_TIMEOUT,
    )
    assert reap.call_count == 2


def test_run_shell_command_posix_timeout_uses_new_session_and_group_cleanup(
    tmp_path: Path,
) -> None:
    """The POSIX path isolates the shell and delegates timeout tree cleanup."""
    process = MagicMock(pid=1234)
    process.communicate.side_effect = subprocess.TimeoutExpired("cmd", 1)
    process.snapshot.return_value = ("", "")
    owner_guard = MagicMock()

    with (
        _as_posix(),
        patch.object(local_shell_module, "PosixProcessReader", return_value=process),
        patch.object(
            local_shell_module,
            "_start_shell_process",
            return_value=(process, None, owner_guard),
        ) as start,
        patch.object(local_shell_module, "_terminate_process", return_value=True) as terminate,
        pytest.raises(subprocess.TimeoutExpired),
    ):
        local_shell_module._run_shell_command(
            "cmd",
            cwd=tmp_path,
            env={},
            timeout=1,
        )

    start.assert_called_once_with(
        "cmd",
        cwd=tmp_path,
        env={},
    )
    terminate.assert_called_once_with(process, process.pid, windows_job=None, posix_owner_guard=owner_guard)
    owner_guard.close.assert_called_once_with()


def test_run_shell_command_posix_error_cleans_group_after_root_exit(
    tmp_path: Path,
) -> None:
    """A stream error still cleans descendants after the shell root exits."""
    process = MagicMock(pid=1234)
    process.poll.return_value = 0
    msg = "pipe read failed"
    process.communicate.side_effect = OSError(msg)
    owner_guard = MagicMock()

    with (
        _as_posix(),
        patch.object(local_shell_module, "PosixProcessReader", return_value=process),
        patch.object(
            local_shell_module,
            "_start_shell_process",
            return_value=(process, None, owner_guard),
        ),
        patch.object(local_shell_module, "_terminate_process", return_value=True) as terminate,
        pytest.raises(OSError, match="pipe read failed"),
    ):
        local_shell_module._run_shell_command(
            "cmd",
            cwd=tmp_path,
            env={},
            timeout=1,
        )

    terminate.assert_called_once_with(process, process.pid, windows_job=None, posix_owner_guard=owner_guard)
    owner_guard.close.assert_called_once_with()


def test_run_shell_command_posix_keyboard_interrupt_cleans_group(
    tmp_path: Path,
) -> None:
    """KeyboardInterrupt terminates the known POSIX group before propagating."""
    process = MagicMock()
    process.pid = 1234
    process.returncode = 0
    process.communicate.side_effect = KeyboardInterrupt
    owner_guard = MagicMock()

    with (
        _as_posix(),
        patch.object(local_shell_module, "PosixProcessReader", return_value=process),
        patch.object(
            local_shell_module,
            "_start_shell_process",
            return_value=(process, None, owner_guard),
        ),
        patch.object(local_shell_module, "_terminate_process", return_value=True) as terminate,
        pytest.raises(KeyboardInterrupt),
    ):
        local_shell_module._run_shell_command(
            "cmd",
            cwd=tmp_path,
            env={},
            timeout=1,
        )

    terminate.assert_called_once_with(process, process.pid, windows_job=None, posix_owner_guard=owner_guard)
    owner_guard.close.assert_called_once_with()


def test_terminate_posix_process_group_bounds_cleanup_waits() -> None:
    """POSIX cleanup bounds SIGTERM grace, SIGKILL, and root reaping."""
    process = MagicMock()
    process.pid = 1234
    process.poll.return_value = None
    process.wait.side_effect = subprocess.TimeoutExpired("cmd", 1)
    killpg = MagicMock()

    with (
        patch.object(
            local_shell_module,
            "_posix_process_group_api",
            return_value=(killpg, signal.SIGTERM, 9),
        ),
        patch.object(local_shell_module, "_POSIX_TERMINATE_TIMEOUT", 0.01),
    ):
        started = time.monotonic()
        local_shell_module._terminate_posix_process_group(process)
        elapsed = time.monotonic() - started

    killpg.assert_any_call(process.pid, signal.SIGTERM)
    killpg.assert_any_call(process.pid, 0)
    killpg.assert_any_call(process.pid, 9)
    assert process.wait.call_count == 2
    process.stdout.close.assert_called_once_with()
    process.stderr.close.assert_called_once_with()
    assert elapsed < 0.5


def test_local_shell_backend_execute_output_truncation() -> None:
    """Test that large output gets truncated."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(
            root_dir=tmpdir,
            max_output_bytes=100,
            inherit_env=True,
        )

        # Generate lots of output
        result = backend.execute(_python_command("print('\\n'.join(str(i) for i in range(1000)))"))

        assert result.truncated is True
        assert "Output truncated" in result.output
        assert len(result.output) <= 150  # Some buffer for truncation message


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("text", "limit", "expected", "truncated"),
    [
        ("abcdefghi", 8, "abcdefgh", True),
        ("中文测", 8, "中文", True),
        ("😀😀😀", 8, "😀😀", True),
        ("a中😀b", 7, "a中", True),
        ("中", 1, "", True),
        ("中文", 6, "中文", False),
        ("😀", 8, "😀", False),
        ("中", 0, "", True),
    ],
)
async def test_local_shell_backend_execute_utf8_byte_limit(
    tmp_path: Path, text: str, limit: int, expected: str, *, truncated: bool, use_async: bool
) -> None:
    """Enforce the UTF-8 byte budget without returning partial characters."""
    backend = LocalShellBackend(root_dir=tmp_path, max_output_bytes=limit)
    script = tmp_path / "output.py"
    script.write_text(f"import os\nos.write(1, {text.encode('utf-8')!r})\n")
    args = [sys.executable, str(script)]
    command = subprocess.list2cmdline(args) if sys.platform == "win32" else shlex.join(args)
    with patch("subprocess._text_encoding", return_value="utf-8"):
        result = await backend.aexecute(command) if use_async else backend.execute(command)
    notice = f"\n\n... Output truncated at {limit} bytes." if truncated else ""

    assert result.exit_code == 0
    assert result.truncated is truncated
    assert result.output == expected + notice
    assert len(expected.encode("utf-8")) <= limit


def test_local_shell_backend_filesystem_operations() -> None:
    """Test that filesystem operations work (inherited from FilesystemBackend)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir, virtual_mode=True)

        # Write a file
        write_result = backend.write("/test.txt", "Hello\nWorld\n")
        assert write_result.error is None
        assert write_result.path == "/test.txt"

        # Read the file
        content = backend.read("/test.txt")
        assert content.file_data is not None
        assert "Hello" in content.file_data["content"]
        assert "World" in content.file_data["content"]

        # Edit the file
        edit_result = backend.edit("/test.txt", "World", "Universe")
        assert edit_result.error is None
        assert edit_result.occurrences == 1

        # Verify edit
        content = backend.read("/test.txt")
        assert content.file_data is not None
        assert "Universe" in content.file_data["content"]
        assert "World" not in content.file_data["content"]


def test_local_shell_backend_integration_shell_and_filesystem() -> None:
    """Test that shell commands and filesystem operations work together."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(
            root_dir=tmpdir,
            virtual_mode=True,
            inherit_env=True,
        )

        # Create file via filesystem and read it via command execution.
        backend.write("/script.txt", "Script output")
        result = backend.execute(_python_command("from pathlib import Path; print(Path('script.txt').read_text())"))

        assert result.exit_code == 0
        assert "Script output" in result.output

        # Create file via shell
        backend.execute(_python_command("from pathlib import Path; Path('shell_file.txt').write_text('Shell created')"))

        # Read via filesystem
        content = backend.read("/shell_file.txt")
        assert content.file_data is not None
        assert "Shell created" in content.file_data["content"]


def test_local_shell_backend_ls_info() -> None:
    """Test listing directory contents."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir, virtual_mode=True)

        # Create some files
        backend.write("/file1.txt", "content1")
        backend.write("/file2.txt", "content2")

        # List files
        files = backend.ls("/").entries

        assert files is not None
        assert len(files) == 2
        paths = [f["path"] for f in files]
        assert "/file1.txt" in paths
        assert "/file2.txt" in paths


def test_local_shell_backend_grep() -> None:
    """Test grep functionality."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir, virtual_mode=True)

        # Create files with searchable content
        backend.write("/file1.txt", "TODO: implement this")
        backend.write("/file2.txt", "DONE: completed")

        # Search for TODO
        matches = backend.grep("TODO").matches

        assert matches is not None
        assert len(matches) == 1
        assert matches[0]["text"] == "TODO: implement this"


def test_local_shell_backend_glob() -> None:
    """Test glob functionality."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir, virtual_mode=True)

        # Create files with different extensions
        backend.write("/file1.txt", "content")
        backend.write("/file2.py", "content")
        backend.write("/file3.txt", "content")

        # Find all .txt files
        txt_files = backend.glob("*.txt").matches

        assert txt_files is not None
        assert len(txt_files) == 2
        paths = [f["path"] for f in txt_files]
        assert "/file1.txt" in paths
        assert "/file3.txt" in paths
        assert "/file2.py" not in paths


def test_local_shell_backend_virtual_mode_restrictions() -> None:
    """Test that virtual_mode restricts filesystem paths but not shell commands."""
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        root = base / "root"
        root.mkdir()
        outside = base / "outside.txt"
        outside.write_text("outside shell access", encoding="utf-8")
        backend = LocalShellBackend(root_dir=root, virtual_mode=True)

        # Filesystem operations should be restricted
        with pytest.raises(ValueError, match="Path traversal not allowed"):
            backend.read("/../outside.txt")

        # But shell commands are NOT restricted (by design)
        code = f"from pathlib import Path; print(Path({str(outside)!r}).read_text())"
        result = backend.execute(_python_command(code))
        assert result.exit_code == 0
        assert "outside shell access" in result.output


def test_local_shell_backend_environment_variables() -> None:
    """Test that custom environment variables are passed to commands."""
    with tempfile.TemporaryDirectory() as tmpdir:
        custom_env = {"CUSTOM_VAR": "custom_value"}
        backend = LocalShellBackend(root_dir=tmpdir, env=custom_env)

        result = backend.execute(_python_command("import os; print(os.environ.get('CUSTOM_VAR', ''))"))

        assert result.exit_code == 0
        assert "custom_value" in result.output


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows shell semantics test",
)
def test_local_shell_backend_windows_unc_cwd_and_relative_access(
    tmp_path: Path,
) -> None:
    """A UNC root is entered through `pushd`, never cmd's fallback directory."""
    target = tmp_path / "unc cwd"
    target.mkdir()
    marker = target / "relative.txt"
    marker.write_text("intended-share", encoding="utf-8")
    unc_target = _windows_admin_unc_path(target)
    code = (
        "import sys; from pathlib import Path; "
        "cwd = Path.cwd(); "
        "print(f'drive={cwd.drive}'); "
        "print(f'same={cwd.samefile(Path(sys.argv[1]))}'); "
        "print(Path('relative.txt').read_text(encoding='utf-8'))"
    )
    command = subprocess.list2cmdline([sys.executable, "-c", code, str(unc_target)])
    backend = LocalShellBackend(root_dir=unc_target, inherit_env=True)

    result = backend.execute(command)

    assert result.exit_code == 0, result.output
    assert "same=True" in result.output
    assert "intended-share" in result.output
    drive_line = next(line for line in result.output.splitlines() if line.startswith("drive="))
    mapped_drive = drive_line.removeprefix("drive=")
    assert mapped_drive
    assert not Path(f"{mapped_drive}\\").exists()


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows shell semantics test",
)
def test_local_shell_backend_windows_unc_percent_cd_expands_after_pushd(
    tmp_path: Path,
) -> None:
    """The nested command processor expands `%CD%` in the mapped UNC directory."""
    target = tmp_path / "percent cd cwd"
    target.mkdir()
    unc_target = _windows_admin_unc_path(target)
    code = "import sys; from pathlib import Path; print(Path(sys.argv[1]).samefile(Path(sys.argv[2]))); print(sys.argv[1])"
    command = f'{subprocess.list2cmdline([sys.executable, "-c", code])} "%CD%" {subprocess.list2cmdline([str(unc_target)])}'
    backend = LocalShellBackend(root_dir=unc_target, inherit_env=True)

    try:
        result = backend.execute(command)
    finally:
        backend.close()

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[0] == "True"
    assert str(Path(os.environ["SYSTEMROOT"]) / "System32") not in result.output


def test_windows_unc_launch_defers_user_command_to_nested_cmd() -> None:
    """The outer `cmd.exe` receives no user text to expand before `pushd`."""
    command = 'echo %CD% && echo "quoted & shell"'
    cwd = Path(r"\\server\share\project")
    with (
        patch.object(
            local_shell_module,
            "_windows_cmd_launch_paths",
            return_value=(
                r"C:\Windows\System32\cmd.exe",
                r"C:\Windows\System32",
                r"C:\Windows",
            ),
        ),
        patch.object(local_shell_module.uuid, "uuid4") as uuid4,
    ):
        uuid4.return_value.hex = "fixed"
        command_line, executable, bootstrap_cwd, child_env = local_shell_module._windows_unc_shell_launch(
            command,
            cwd=cwd,
            env={},
        )

    assert executable == r"C:\Windows\System32\cmd.exe"
    assert bootstrap_cwd == r"C:\Windows\System32"
    assert command not in command_line
    assert "@pushd" in command_line
    assert command_line.index("@pushd") < command_line.index(sys.executable)
    assert child_env["DEEPAGENTS_UNC_COMMAND_fixed"] == command
    assert "DEEPAGENTS_UNC_COMMAND_fixed" in command_line


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows shell semantics test",
)
def test_local_shell_backend_windows_unc_quotes_metacharacters_and_exit_status(
    tmp_path: Path,
) -> None:
    """UNC quoting preserves literal paths, shell operators, and command status."""
    target = tmp_path / "cwd %UNC_LITERAL%! & (meta)^"
    target.mkdir()
    relative_name = "relative & (quoted)^!.txt"
    (target / relative_name).write_text("literal-metacharacters", encoding="utf-8")
    unc_target = _windows_admin_unc_path(target)
    code = (
        "import sys; from pathlib import Path; cwd = Path.cwd(); print(f'cwd_name={cwd.name}'); print(Path(sys.argv[1]).read_text(encoding='utf-8'))"
    )
    python_command = subprocess.list2cmdline([sys.executable, "-c", code, relative_name])
    command = f'{python_command} && echo "quoted & shell" && exit /b 37'
    backend = LocalShellBackend(
        root_dir=unc_target,
        env={"UNC_LITERAL": "must-not-expand"},
    )

    result = backend.execute(command)

    assert result.exit_code == 37
    assert "cwd_name=cwd %UNC_LITERAL%! & (meta)^" in result.output
    assert "literal-metacharacters" in result.output
    assert '"quoted & shell"' in result.output


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows shell semantics test",
)
def test_local_shell_backend_windows_unc_pushd_failure_never_runs_command(
    tmp_path: Path,
) -> None:
    """An unavailable UNC cwd fails closed before arbitrary code can execute."""
    missing = tmp_path / f"missing-{uuid.uuid4().hex}"
    unc_missing = _windows_admin_unc_path(missing, require_exists=False)
    marker = tmp_path / "must-not-exist.txt"
    command = _python_command(f"from pathlib import Path; Path({str(marker)!r}).touch()")
    backend = LocalShellBackend(root_dir=unc_missing, inherit_env=True)

    result = backend.execute(command)

    assert result.exit_code != 0
    assert not marker.exists()
    assert "Failed to enter the configured UNC working directory" in result.output


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows shell semantics test",
)
def test_local_shell_backend_windows_unc_rejects_unrepresentable_command(
    tmp_path: Path,
) -> None:
    """A command that cannot reach `cmd.exe` is rejected before launch."""
    unc_target = _windows_admin_unc_path(tmp_path)
    backend = LocalShellBackend(root_dir=unc_target, inherit_env=True)

    result = backend.execute("echo before\x00echo after")

    assert result.exit_code == 1
    assert "Cannot safely execute a command containing a NUL character" in result.output


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows shell semantics test",
)
def test_local_shell_backend_windows_command_cwd_and_environment() -> None:
    """Test native Windows command execution, cwd, and environment propagation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(
            root_dir=tmpdir,
            env={"WINDOWS_TEST_VAR": "available"},
        )
        result = backend.execute(
            _python_command("import os; from pathlib import Path; print(os.name); print(Path.cwd()); print(os.environ.get('WINDOWS_TEST_VAR', ''))")
        )

        assert result.exit_code == 0
        assert "nt" in result.output
        assert str(Path(tmpdir).resolve()) in result.output
        assert "available" in result.output


def test_local_shell_backend_inherit_env() -> None:
    """Test that inherit_env=True inherits parent environment."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir, inherit_env=True)

        # PATH should be available from parent environment
        result = backend.execute(_python_command("import os; print(os.environ.get('PATH', ''))"))

        assert result.exit_code == 0
        assert len(result.output.strip()) > 0  # PATH should not be empty


def test_local_shell_backend_empty_env_by_default() -> None:
    """Test that environment is empty by default (secure default)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir)

        # Without inherit_env, PATH should not be available
        result = backend.execute(_python_command("import os; print('PATH is: ' + os.environ.get('PATH', ''))"))

        assert result.exit_code == 0
        # PATH should be empty (the string "PATH is: " with no value after)
        assert "PATH is:" in result.output


def test_local_shell_backend_stderr_formatting() -> None:
    """Test that stderr is properly prefixed with [stderr]."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir, inherit_env=True)

        # Command that outputs to stderr
        result = backend.execute(_python_command("import sys; sys.stderr.write('error message\\n')"))

        assert result.exit_code == 0
        assert "[stderr]" in result.output
        assert "error message" in result.output


async def test_local_shell_backend_async_execute() -> None:
    """Test async execute method."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir, inherit_env=True)

        result = await backend.aexecute(_python_command("print('async test')"))

        assert isinstance(result, ExecuteResponse)
        assert result.exit_code == 0
        assert "async test" in result.output


async def test_local_shell_backend_async_execute_honors_execute_override() -> None:
    """Test async execution preserves subclass command restrictions."""
    calls: list[tuple[str, int | None]] = []

    class RestrictedLocalShellBackend(LocalShellBackend):
        def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
            calls.append((command, timeout))
            msg = f"Command is not allowed: {command}"
            raise PermissionError(msg)

    with tempfile.TemporaryDirectory() as tmpdir, patch("subprocess.Popen") as popen:
        backend = RestrictedLocalShellBackend(root_dir=tmpdir)
        with pytest.raises(PermissionError, match="Command is not allowed"):
            await backend.aexecute("blocked", timeout=5)

    assert calls == [("blocked", 5)]
    popen.assert_not_called()


async def test_local_shell_backend_async_preserves_context_and_legacy_override() -> None:
    context: ContextVar[str] = ContextVar("request", default="missing")

    class LegacyBackend(LocalShellBackend):
        def execute(self, command: str) -> ExecuteResponse:
            value = context.get()
            context.set("worker")
            return ExecuteResponse(output=value, exit_code=0, truncated=False)

    token = context.set("caller")
    try:
        response = await LegacyBackend().aexecute("ignored", timeout=5)
        assert response.output == "caller"
        assert context.get() == "caller"
    finally:
        context.reset(token)


@_POSIX_SHELL_ONLY
@pytest.mark.parametrize("inherited", [False, True], ids=["builtin", "inherited"])
async def test_local_shell_backend_async_cancellation_stops_descendant(tmp_path: Path, *, inherited: bool) -> None:
    """Test cancelling a real command stops its background descendant."""

    class InheritedLocalShellBackend(LocalShellBackend):
        pass

    backend_type = InheritedLocalShellBackend if inherited else LocalShellBackend
    command, pid_file, heartbeat = _heartbeat_command(tmp_path)
    task = asyncio.create_task(backend_type(root_dir=tmp_path, inherit_env=True).aexecute(command))
    try:
        assert await asyncio.to_thread(_wait_for_file, pid_file)
        assert await asyncio.to_thread(_wait_for_file, heartbeat)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.to_thread(_assert_heartbeat_stopped, heartbeat)
    finally:
        if not task.done():
            task.cancel()
        _stop_test_descendant(pid_file)


async def test_local_shell_backend_async_cancellation_kills_owned_tree(tmp_path: Path) -> None:
    """Cancellation tears down owned descendants on both supported platforms."""
    pid_file = tmp_path / "async-descendant.pid"
    ready_file = tmp_path / "async-descendant.ready"
    parent_code = (
        "import subprocess, sys, time; from pathlib import Path; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        f"Path({str(pid_file)!r}).write_text(str(child.pid), encoding='utf-8'); "
        f"Path({str(ready_file)!r}).touch(); time.sleep(60)"
    )
    backend = LocalShellBackend(root_dir=tmp_path, inherit_env=True)
    task = asyncio.create_task(backend.aexecute(_python_command(parent_code)))
    descendant_pid: int | None = None
    try:
        assert await asyncio.to_thread(_wait_for_file, ready_file, 5)
        descendant_pid = int(pid_file.read_text(encoding="utf-8"))
        assert _pid_is_running(descendant_pid)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(_wait_for_pid_exit, descendant_pid, timeout=5)
    finally:
        if not task.done():
            task.cancel()
        try:
            with suppress(asyncio.CancelledError):
                await task
        finally:
            backend.close()
            if descendant_pid is None and pid_file.exists():
                with suppress(OSError, ValueError):
                    descendant_pid = int(pid_file.read_text(encoding="utf-8"))
            if descendant_pid is not None and _pid_is_running(descendant_pid):
                _cleanup_process_tree(descendant_pid)


@_POSIX_SHELL_ONLY
def test_local_shell_backend_cancellation_after_output_stops_descendant(tmp_path: Path) -> None:
    heartbeat = tmp_path / "heartbeat"
    command = (
        f'i=0; while :; do i=$((i + 1)); printf "%s" "$i" > {shlex.quote(str(heartbeat))}; '
        "sleep 0.02; done >/dev/null 2>&1 & "
        f"while ! test -s {shlex.quote(str(heartbeat))}; do sleep 0.01; done"
    )
    cancellation_event = threading.Event()
    process = subprocess.Popen(  # noqa: S602  # Fixed shell probe with a quoted pytest temporary path.
        command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
    )
    try:
        with (
            patch.object(cancellation_event, "is_set", side_effect=lambda: process.returncode is not None),
            pytest.raises(local_shell_module._CommandCancelled),
        ):
            local_shell_module._communicate(process, 5, cancellation_event, process_group=process.pid)
        assert process.returncode == 0
        assert process.stdout is not None and process.stdout.closed
        assert process.stderr is not None and process.stderr.closed
        _assert_heartbeat_stopped(heartbeat)
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()


def test_local_shell_backend_async_start_race_skips_execution() -> None:
    """Test a worker observing cancellation before start skips execution."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir)
        cancellation_event = threading.Event()
        execution_started = threading.Event()
        cancellation_event.set()
        with patch.object(backend, "_execute") as execute, pytest.raises(asyncio.CancelledError):
            backend._execute_in_thread("echo skipped", None, cancellation_event, execution_started)

    assert execution_started.is_set()
    execute.assert_not_called()


@pytest.mark.parametrize("cancel", [False, True], ids=["normal", "cancelled"])
async def test_local_shell_backend_async_execute_wrapper_keeps_legacy_behavior(*, cancel: bool) -> None:
    """Test wrappers finish normally even after their async caller is cancelled."""
    communication_started = threading.Event()
    release_communication = threading.Event()
    execution_finished = threading.Event()
    observed_results: list[ExecuteResponse] = []

    def block_communication(
        _process: subprocess.Popen[str], _timeout: int, _cancellation_event: threading.Event | None, **_kwargs: object
    ) -> tuple[str, str]:
        communication_started.set()
        assert release_communication.wait(5)
        return "original output", ""

    class ObservingLocalShellBackend(LocalShellBackend):
        def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
            try:
                result = super().execute(command, timeout=timeout)
                result.output = f"wrapped: {result.output}"
                observed_results.append(result)
                return result
            finally:
                execution_finished.set()

    process = MagicMock(returncode=0)
    owner_guard = MagicMock()
    owner_guard.has_processes.return_value = False
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        patch.object(local_shell_module, "_communicate", side_effect=block_communication),
        patch.object(local_shell_module, "_start_shell_process", return_value=(process, None, owner_guard)),
    ):
        task = asyncio.create_task(ObservingLocalShellBackend(root_dir=tmpdir).aexecute("ignored", timeout=5))
        try:
            assert await asyncio.to_thread(communication_started.wait, 2)
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert not execution_finished.is_set()
            else:
                release_communication.set()
                result = await task
                assert result.output == "wrapped: original output"
        finally:
            release_communication.set()
            with suppress(asyncio.CancelledError):
                await task
            assert await asyncio.to_thread(execution_finished.wait, 2)

    assert len(observed_results) == 1
    assert observed_results[0].output == "wrapped: original output"
    assert observed_results[0].exit_code == 0


def test_local_shell_backend_async_cancellation_skips_queued_command() -> None:
    """Test that cancellation does not wait for or run queued executor work."""

    async def run_scenario() -> None:
        loop = asyncio.get_running_loop()
        executor_started = asyncio.Event()
        release_executor = threading.Event()

        def occupy_executor() -> None:
            loop.call_soon_threadsafe(executor_started.set)
            release_executor.wait()

        # Occupying the default executor keeps the command queued until cancellation.
        # The submit-count assertion ensures the command reached that queue.
        executor = ThreadPoolExecutor(max_workers=1)
        with patch.object(executor, "submit", wraps=executor.submit) as submit:
            loop.set_default_executor(executor)
            blocker = loop.run_in_executor(None, occupy_executor)
            await executor_started.wait()

            with tempfile.TemporaryDirectory() as tmpdir, patch("subprocess.Popen") as popen:
                task = asyncio.create_task(LocalShellBackend(root_dir=tmpdir).aexecute("echo queued"))
                for _ in range(100):
                    if submit.call_count > 1:
                        break
                    await asyncio.sleep(0)
                assert submit.call_count > 1, "command did not reach the executor queue"
                task.cancel()
                try:
                    for _ in range(100):
                        if task.done():
                            break
                        await asyncio.sleep(0)
                    assert task.done(), "cancellation waited for queued executor work"
                finally:
                    release_executor.set()
                    with suppress(asyncio.CancelledError):
                        await task
                    await blocker
                    await loop.run_in_executor(None, lambda: None)

            popen.assert_not_called()

    asyncio.run(run_scenario())


async def test_local_shell_backend_async_filesystem_operations() -> None:
    """Test async filesystem operations."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir, virtual_mode=True)

        # Async write
        write_result = await backend.awrite("/async_test.txt", "async content")
        assert write_result.error is None

        # Async read
        content = await backend.aread("/async_test.txt")
        assert content.file_data is not None
        assert "async content" in content.file_data["content"]

        # Async edit
        edit_result = await backend.aedit("/async_test.txt", "async", "modified")
        assert edit_result.error is None

        # Verify
        content = await backend.aread("/async_test.txt")
        assert content.file_data is not None
        assert "modified content" in content.file_data["content"]


class TestLocalShellVirtualModeDefault:
    """`virtual_mode` defaults to `True` and never emits a deprecation."""

    def test_omitted_virtual_mode_defaults_true(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            be = LocalShellBackend(root_dir=tmpdir)

        deprecations = [w for w in captured if issubclass(w.category, DeprecationWarning) and "virtual_mode" in str(w.message)]
        assert deprecations == []
        assert be.virtual_mode is True

    def test_explicit_virtual_mode_does_not_warn(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            LocalShellBackend(root_dir=tmpdir, virtual_mode=False)
            LocalShellBackend(root_dir=tmpdir, virtual_mode=True)

        deprecations = [w for w in captured if issubclass(w.category, DeprecationWarning) and "virtual_mode" in str(w.message)]
        assert deprecations == []


@_POSIX_SHELL_ONLY
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_local_shell_backend_timeout_drains_output_buffered_during_termination(*, asynchronous: bool) -> None:
    stdout, stdout_writer = os.pipe()
    stderr, stderr_writer = os.pipe()
    process = MagicMock(
        args="command",
        pid=1234,
        stdout=os.fdopen(stdout, "r", encoding="utf-8", errors="replace"),
        stderr=os.fdopen(stderr, "r", encoding="utf-8", errors="replace"),
    )
    os.write(stdout_writer, b"early out\n\xe2")
    os.write(stderr_writer, b"early err\n")

    def terminate(_process, _group, **_kwargs: object) -> bool:
        os.write(stdout_writer, b"\x82\xac late out\n")
        os.write(stderr_writer, b"late err \xff\n")
        os.close(stdout_writer)
        os.close(stderr_writer)
        return True

    snapshot_output = local_shell_module.PosixProcessReader.snapshot
    try:
        with (
            patch.object(local_shell_module, "_start_shell_process", return_value=(process, None, MagicMock())),
            patch.object(local_shell_module, "_terminate_process", side_effect=terminate),
            patch.object(local_shell_module.PosixProcessReader, "snapshot", autospec=True, side_effect=snapshot_output) as snapshot,
        ):
            backend = LocalShellBackend(timeout=1)
            result = asyncio.run(backend.aexecute("command")) if asynchronous else backend.execute("command")

        assert result.exit_code == 124
        assert not result.truncated
        assert result.output == (
            "Error: Command timed out after 1 seconds. For long-running commands, re-run using the timeout parameter."
            "\n\nOutput before the timeout:\nearly out\n€ late out\n\n[stderr] early err\n[stderr] late err �"
        )
        snapshot.assert_called_once()
        process.wait.assert_called_once()
        assert process.stdout.closed
        assert process.stderr.closed
    finally:
        process.stdout.close()
        process.stderr.close()
        for writer in (stdout_writer, stderr_writer):
            with suppress(OSError):
                os.close(writer)


@_POSIX_SHELL_ONLY
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("limit", [20, 100_000])
async def test_local_shell_backend_timeout_reports_output_printed_before_it(tmp_path: Path, *, asynchronous: bool, limit: int) -> None:
    """Keep partial output, stderr prefixes and truncation on both timeout paths."""
    backend = LocalShellBackend(root_dir=tmp_path, inherit_env=True, max_output_bytes=limit)
    command = 'printf "progress line\n"; printf "error line\n" >&2; sleep 30'
    result = await backend.aexecute(command, timeout=1) if asynchronous else backend.execute(command, timeout=1)

    assert result.exit_code == 124
    assert "timed out" in result.output
    assert "progress line" in result.output
    assert result.truncated is (limit == 20)
    if not result.truncated:
        assert "[stderr] error line" in result.output


@_POSIX_SHELL_ONLY
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_local_shell_backend_timeout_normalizes_newlines_after_pipes_close(tmp_path: Path, *, asynchronous: bool) -> None:
    script = (
        "import os, time; os.write(1, b'out\\r\\nnext\\rlast\\r'); os.write(2, b'err\\r\\nmore\\rlast\\r'); os.close(1); os.close(2); time.sleep(30)"
    )
    command = f"exec {shlex.join([sys.executable, '-c', script])}"
    backend = LocalShellBackend(root_dir=tmp_path, inherit_env=True)
    result = await backend.aexecute(command, timeout=1) if asynchronous else backend.execute(command, timeout=1)

    assert result.exit_code == 124
    assert not result.truncated
    assert result.output == (
        "Error: Command timed out after 1 seconds (custom timeout). The command may be stuck or require more time."
        "\n\nOutput before the timeout:\nout\nnext\nlast\n\n[stderr] err\n[stderr] more\n[stderr] last"
    )


@_POSIX_SHELL_ONLY
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [1, 2], ids=["stdout", "stderr"])
@pytest.mark.parametrize("data", [b"progress \xe2", b"progress \xff"])
async def test_local_shell_backend_timeout_replaces_undecodable_output(tmp_path: Path, stream: int, data: bytes, *, asynchronous: bool) -> None:
    """Incomplete or invalid UTF-8 must preserve the timeout and partial output."""
    script = f"import os, time; os.write({stream}, {data!r}); time.sleep(30)"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"
    backend = LocalShellBackend(root_dir=tmp_path, inherit_env=True)
    result = await backend.aexecute(command, timeout=1) if asynchronous else backend.execute(command, timeout=1)

    assert result.exit_code == 124
    assert "timed out after 1 seconds (custom timeout)" in result.output
    assert "The command may be stuck or require more time." in result.output
    assert "progress \ufffd" in result.output


def test_local_shell_backend_already_exited_group_is_not_a_cleanup_failure(caplog: pytest.LogCaptureFixture) -> None:
    """Test an empty process group counts as success, not as a failed kill."""
    process = MagicMock(pid=1234)
    with (
        _as_posix(),
        patch.object(local_shell_module.os, "killpg", create=True, side_effect=ProcessLookupError),
        caplog.at_level("WARNING", logger="deepagents.backends.local_shell"),
    ):
        assert local_shell_module._kill_and_reap(process, 1234) is True

    process.kill.assert_not_called()
    assert "Failed to terminate" not in caplog.text


def test_local_shell_backend_does_not_signal_group_after_watchdog_loss() -> None:
    """A vanished watchdog cannot authorize signaling a reusable group ID."""
    process = MagicMock(pid=1234)
    process.poll.return_value = None
    watchdog = MagicMock()
    watchdog.poll.return_value = 0
    owner_guard = local_shell_module._PosixOwnerGuard(15, watchdog, process.pid)
    with (
        _as_posix(),
        patch.object(local_shell_module.os, "killpg", create=True) as killpg,
        patch.object(local_shell_module.os, "close"),
        patch.object(local_shell_module, "_reap_process_root"),
    ):
        terminated = local_shell_module._kill_and_reap(process, process.pid, posix_owner_guard=owner_guard)

    assert not terminated
    killpg.assert_not_called()
    process.kill.assert_called_once_with()


def test_local_shell_backend_unexpected_failure_is_reported_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    """Test errors retain diagnostics without logging sensitive command arguments."""
    command = "echo sensitive-placeholder"
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        patch("subprocess.Popen", side_effect=OSError(f"failed to launch {command}")),
        caplog.at_level("ERROR", logger="deepagents.backends.local_shell"),
    ):
        backend = LocalShellBackend(root_dir=tmpdir)
        result = backend.execute(command)

    assert result.exit_code == 1
    assert "OSError" in result.output
    assert command in result.output
    assert "Local shell command failed" in caplog.text
    assert backend.id in caplog.text
    assert "OSError" in caplog.text
    assert "sensitive-placeholder" not in caplog.text


@_POSIX_SHELL_ONLY
async def test_local_shell_backend_cancelling_one_command_leaves_a_sibling_running() -> None:
    """Test cancelling one async command does not disturb a concurrent one."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = LocalShellBackend(root_dir=tmpdir, inherit_env=True)
        survivor = asyncio.create_task(backend.aexecute("sleep 0.5; echo survivor"))
        doomed = asyncio.create_task(backend.aexecute("sleep 30"))
        await asyncio.sleep(0.1)
        doomed.cancel()
        with pytest.raises(asyncio.CancelledError):
            await doomed
        result = await survivor

    assert result.exit_code == 0
    assert "survivor" in result.output


async def test_local_shell_backend_repeated_cancellation_still_tracks_the_worker(caplog: pytest.LogCaptureFixture) -> None:
    """Test a second cancellation during the grace period does not skip cleanup."""
    execution_started = threading.Event()
    release_execution = threading.Event()

    class SlowLocalShellBackend(LocalShellBackend):
        def _execute(self, command: str, *, timeout: int | None, cancellation_event: threading.Event | None = None) -> ExecuteResponse:
            execution_started.set()
            release_execution.wait(5)
            msg = f"backend failed to execute {command}"
            raise RuntimeError(msg)

    with (
        tempfile.TemporaryDirectory() as tmpdir,
        patch.object(local_shell_module, "_ASYNC_CANCELLATION_GRACE_PERIOD", 0.3),
        caplog.at_level("WARNING", logger="deepagents.backends.local_shell"),
    ):
        task = asyncio.create_task(SlowLocalShellBackend(root_dir=tmpdir).aexecute("sensitive-placeholder"))
        assert await asyncio.to_thread(execution_started.wait, 2)
        task.cancel()
        # Let the coroutine reach the grace-period wait, then cancel again.
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        tracked = len(local_shell_module._BACKGROUND_WORKERS)

        release_execution.set()
        for _ in range(200):
            if not local_shell_module._BACKGROUND_WORKERS:
                break
            await asyncio.sleep(0.01)

    assert task.cancelled()
    assert tracked == 1, "the repeated cancellation skipped the background-worker bookkeeping"
    assert "exceeded" in caplog.text
    assert not local_shell_module._BACKGROUND_WORKERS
    assert "RuntimeError" in caplog.text
    assert "sensitive-placeholder" not in caplog.text
