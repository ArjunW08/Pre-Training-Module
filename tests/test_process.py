"""ptm.utils.process.run_child: a stopped parent stops its child once, cleanly."""

import os
import signal
import sys
import threading

import pytest

from ptm.utils.process import run_child

CHILD = """
import signal, sys, time
received = []
signal.signal(signal.SIGINT, lambda *a: received.append(1))
print("ready", flush=True)
deadline = time.time() + 20
while not received and time.time() < deadline:
    time.sleep(0.05)
time.sleep(0.5)  # a second forwarded SIGINT would arrive now
sys.exit(10 + len(received))
"""


def test_exit_code():
    assert run_child([sys.executable, "-c", "import sys; sys.exit(3)"]) == 3


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_ctrl_c_is_forwarded_once(tmp_path, capfd):
    old = signal.signal(signal.SIGINT, signal.default_int_handler)  # even when started with SIGINT ignored
    timer = threading.Timer(1.5, os.kill, (os.getpid(), signal.SIGINT))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            run_child([sys.executable, "-c", CHILD])
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, old)
    out = capfd.readouterr().out
    assert "ready" in out and "stopping" in out


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_child_exit_code_counts_signals_received():
    """The child gets exactly one SIGINT for one Ctrl-C (11 = 10 + one signal)."""
    old = signal.signal(signal.SIGINT, signal.default_int_handler)
    codes = []
    real_wait = __import__("subprocess").Popen.wait

    def wait(self, timeout=None):
        code = real_wait(self, timeout)
        codes.append(code)
        return code

    timer = threading.Timer(1.5, os.kill, (os.getpid(), signal.SIGINT))
    timer.start()
    try:
        import subprocess

        subprocess.Popen.wait = wait
        with pytest.raises(KeyboardInterrupt):
            run_child([sys.executable, "-c", CHILD])
    finally:
        subprocess.Popen.wait = real_wait
        timer.cancel()
        signal.signal(signal.SIGINT, old)
    assert codes[-1] == 11
