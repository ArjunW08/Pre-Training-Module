"""Run a long job (training, tokenizing) as a child process that never outlives its parent."""

import signal
import subprocess
import sys


def _die_with_parent() -> None:
    """In the child: get SIGTERM when the parent dies, even by SIGKILL (Linux only)."""
    import ctypes

    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except (OSError, AttributeError):  # a safety net only; never block the job over it
        pass


def run_child(cmd: list[str]) -> int:
    """Run cmd and return its exit code; Ctrl-C (SIGINT) reaches the child exactly once.

    The child gets its own session, so a Ctrl-C in a terminal reaches only this process,
    which forwards it: scripts/train.py then saves, pushes and exits. A second Ctrl-C is
    forwarded too (the child stops at once), a third kills it. Afterwards KeyboardInterrupt
    is raised here. If this process dies, the child gets SIGTERM (Linux), which also makes
    training save and push, so a killed notebook cell or terminal never leaves a job
    holding the GPU.
    """
    linux = sys.platform == "linux"
    proc = subprocess.Popen(cmd, start_new_session=True,
                            preexec_fn=_die_with_parent if linux else None)  # noqa: PLW1509  (no threads here)
    interrupts = 0
    while True:
        try:
            code = proc.wait()
            break
        except KeyboardInterrupt:
            interrupts += 1
            if interrupts >= 3:
                proc.kill()
            else:
                proc.send_signal(signal.SIGINT)
            if interrupts == 1:
                print("\nstopping: waiting for the job to save and push (Ctrl-C again stops it at once)", flush=True)
    if interrupts:
        raise KeyboardInterrupt
    return code
