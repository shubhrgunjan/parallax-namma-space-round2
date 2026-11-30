"""A stalled trainer must fail visibly; repeated stale progress is not a heartbeat."""
from pathlib import Path
import sys
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import subprocess
from server.pipeline import _run, cancel_process, ConsoleReporter, PipelineError


class Reporter(ConsoleReporter):
    def log(self, line):
        pass


class WatchdogTest(unittest.TestCase):
    def test_cancel_escalates_when_child_ignores_term(self):
        code = "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); print('ready',flush=True); time.sleep(30)"
        proc = subprocess.Popen([sys.executable, "-u", "-c", code], stdout=subprocess.PIPE, start_new_session=True)
        try:
            self.assertEqual(proc.stdout.readline().strip(), b"ready")
            cancel_process(proc, grace=.1)
            self.assertEqual(proc.wait(timeout=3), -9)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()

    def test_repeated_same_step_cannot_keep_stalled_process_alive(self):
        started = time.monotonic()
        code = "import time\nwhile True:\n print('0',flush=True)\n time.sleep(.03)"
        with self.assertRaisesRegex(PipelineError, "no step progress"):
            _run([sys.executable, "-u", "-c", code], Reporter(), "train", parse=float, stall_timeout=.25)
        self.assertLess(time.monotonic() - started, 3)

    def test_advancing_steps_do_not_trigger_watchdog(self):
        code = "import time\nfor i in range(5):\n print(i/10,flush=True)\n time.sleep(.04)"
        _run([sys.executable, "-u", "-c", code], Reporter(), "train", parse=float, stall_timeout=.25)


if __name__ == "__main__":
    unittest.main()
