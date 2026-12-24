import _thread
import bisect
import contextlib
import errno
import fcntl
import hashlib
import io
import itertools
import json
import logging
import os
import shutil
import signal
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from install import hub
from server import serve_options

REPO = "owner/model"
COMMIT = "c" * 40
# The repository's files: config.json is in the Hub cache before each test.
FILES = {
    "config.json": b"{}",
    "model-1.safetensors": b"1" * 300,
    "model-2.safetensors": b"2" * 200,
}
WEIGHTS = {"model-1.safetensors", "model-2.safetensors"}
# The bytes huggingface_hub appends to a partial file at a time, here.
CHUNK = 100


def blob(name):
    return hashlib.sha256(FILES[name]).hexdigest()


class Stdout(io.StringIO):
    """stdout recording each write, and each flush as None."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def write(self, text):
        self.calls.append(text)
        return super().write(text)

    def flush(self):
        self.calls.append(None)
        super().flush()


class DownloadTest(unittest.TestCase):
    """Into the Hub cache as huggingface_hub fills it: each blob written to a partial
    file of its own, then renamed."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cache = Path(temporary.name) / "hub"
        repository = self.cache / hub.folder_name(REPO)
        self.blobs = repository / "blobs"
        self.blobs.mkdir(parents=True)
        (self.blobs / blob("config.json")).write_bytes(FILES["config.json"])
        self.locks = self.cache / ".locks" / repository.name
        self.snapshot = repository / "snapshots" / COMMIT
        self.stdout = Stdout()
        self.downloads = []
        # The max_workers of each snapshot_download.
        self.workers = []
        # Called with the bytes downloaded so far, over HTTPS anew, after each chunk.
        self.done = 0
        self.after_chunk = lambda done: None
        # As Xet brings files: chunks counted on the network bar, the file written once
        # all have come.
        self.xet = False
        self.overhead = 0
        # The bytes written that hf_xet counts after each chunk.
        self.written = 0
        # As report_json_progress has them, the bars draw nothing.
        from huggingface_hub.utils import disable_progress_bars, enable_progress_bars

        disable_progress_bars()
        self.addCleanup(enable_progress_bars)
        for name, replacement in (
            ("huggingface_hub.constants.HF_HUB_CACHE", str(self.cache)),
            # Downloads use Xet, and one that fails turns it off.
            ("huggingface_hub.constants.HF_HUB_DISABLE_XET", False),
            ("install.hub.left_xet", None),
            ("huggingface_hub.snapshot_download", self.snapshot_download),
            ("install.hub.PROGRESS_INTERVAL", 0.001),
        ):
            patch = mock.patch(name, replacement)
            patch.start()
            self.addCleanup(patch.stop)

    def snapshot_download(
        self,
        repo_id,
        *,
        revision,
        cache_dir,
        allow_patterns,
        max_workers,
        tqdm_class=None,
    ):
        from huggingface_hub.utils import tqdm
        from huggingface_hub.utils.tqdm import _create_progress_bar

        self.downloads.append(sorted(allow_patterns))
        self.workers.append(max_workers)
        # As huggingface_hub makes it, with the caller's class.
        network, written = (
            _create_progress_bar(
                cls=tqdm_class or tqdm, log_level=logging.WARNING, total=0, unit="B"
            )
            for _ in range(2)
        )
        self.network = network
        if max_workers == 4:
            self.done = 0
        for name in allow_patterns:
            target = self.blobs / blob(name)
            if not target.exists():
                network.total += len(FILES[name])
                partial = self.blobs / f"{blob(name)}.0123abcd.incomplete"
                with partial.open("wb") as file:
                    for start in range(0, len(FILES[name]), CHUNK):
                        if self.xet:
                            network.update(CHUNK + self.overhead)
                            written.update(self.written)
                        else:
                            file.write(FILES[name][start : start + CHUNK])
                            file.flush()
                        self.done += CHUNK
                        self.after_chunk(self.done)
                    if self.xet:
                        file.write(FILES[name])
                partial.rename(target)
            self.snapshot.mkdir(parents=True, exist_ok=True)
            if not (self.snapshot / name).is_symlink():
                (self.snapshot / name).symlink_to(target)
        return str(self.snapshot)

    @staticmethod
    def repository(listed=None):
        """REPO at COMMIT as the Hub lists it, listed giving some files'
        bytes in place of their contents'."""
        listed = listed or {}
        return hub.Repository(
            REPO,
            COMMIT,
            set(FILES),
            sizes={
                name: (listed.get(name, len(content)), blob(name))
                for name, content in FILES.items()
            },
        )

    def download(self, names=WEIGHTS, *, json_progress=True, listed=None):
        with (
            mock.patch.object(hub, "json_progress", json_progress),
            contextlib.redirect_stdout(self.stdout),
        ):
            return self.repository(listed).download(names)

    def events(self):
        return [
            json.loads(line)
            for line in self.stdout.getvalue().splitlines()
            if line.startswith("{")
        ]

    def wait_for_report(self, done):
        deadline = time.monotonic() + 10
        while done not in [event["done"] for event in self.events()]:
            self.assertLess(time.monotonic(), deadline, f"{done} was not reported")
            time.sleep(0.001)

    def test_a_download_reports_the_bytes_of_the_blobs_it_fetches(self):
        # The blob the cache has, config.json's 2 bytes, counts as done.
        self.after_chunk = lambda done: self.wait_for_report(2 + done)
        paths = self.download(WEIGHTS | {"config.json"})
        self.assertEqual(paths["config.json"], self.snapshot / "config.json")
        events = self.events()
        self.assertEqual(
            events[0], {"event": "download", "repo": REPO, "done": 2, "total": 502}
        )
        self.assertEqual({event["total"] for event in events}, {502})
        dones = [event["done"] for event in events]
        self.assertEqual(dones, sorted(dones))
        self.assertEqual(set(dones), {2, 102, 202, 302, 402, 502})
        self.assertEqual(dones[-1], 502)
        # Each event is one write of its whole line, flushed at once.
        for index, call in enumerate(self.stdout.calls):
            if call and call.startswith("{"):
                self.assertTrue(call.endswith("}\n"), call)
                self.assertIsNone(self.stdout.calls[index + 1])
        # Beside the line people read, unchanged.
        self.assertIn(
            f"Fetching 2 file(s), 0.00 GB, from {REPO}@{'c' * 12}; "
            "cached files are reused.\n",
            self.stdout.getvalue(),
        )

    def test_a_download_started_again_goes_on_from_the_files_finished(self):
        """The file it was writing is fetched from its start."""
        self.blobs.joinpath(blob("model-1.safetensors")).write_bytes(
            FILES["model-1.safetensors"]
        )
        partial = self.blobs / f"{blob('model-2.safetensors')}.dead1234.incomplete"
        partial.write_bytes(FILES["model-2.safetensors"][:CHUNK])
        self.after_chunk = lambda done: self.wait_for_report(300 + done)
        self.download()
        events = self.events()
        self.assertEqual(
            events[0], {"event": "download", "repo": REPO, "done": 300, "total": 500}
        )
        dones = [event["done"] for event in events]
        self.assertEqual(dones, sorted(dones))
        self.assertEqual(set(dones), {300, 400, 500})
        self.assertFalse(partial.exists())
        self.assertIn("Fetching 1 file(s)", self.stdout.getvalue())

    def test_a_xet_download_reports_the_bytes_the_network_brought(self):
        # The folder holds nothing of a file until all its chunks have come.
        self.xet = True
        self.after_chunk = self.wait_for_report
        self.download()
        dones = [event["done"] for event in self.events()]
        self.assertEqual(dones, sorted(dones))
        self.assertEqual(set(dones), {0, 100, 200, 300, 400, 500})

    def test_a_file_another_process_brings_is_not_counted_as_received(self):
        self.xet = True

        def bring(done):
            if done <= 300:
                name = "model-2.safetensors"
                (self.blobs / blob(name)).write_bytes(FILES[name])
                self.wait_for_report(max(done, 200))
                self.assertEqual(self.network.received, done)

        self.after_chunk = bring
        self.download()
        self.assertEqual(self.network.received, 500)

    def test_network_bytes_beyond_the_files_count_no_more_than_the_total(self):
        self.xet, self.overhead = True, 60
        self.after_chunk = lambda done: done < 500 or self.wait_for_report(500)
        self.download()
        dones = [event["done"] for event in self.events()]
        self.assertEqual(dones, sorted(dones))
        self.assertEqual(max(dones), 500)
        self.assertEqual(dones[-2:], [500, 500])

    def test_a_file_xet_compressed_counts_as_written_and_whole_once_it_came(self):
        self.xet, self.overhead = True, -60
        for written, counts in (
            (0, (40, 80, 120, 340, 380)),
            (90, (90, 180, 270, 390, 480)),
        ):
            with self.subTest(written=written):
                self.written, self.done = written, 0
                self.after_chunk = lambda done, counts=counts: self.wait_for_report(
                    counts[done // CHUNK - 1]
                )
                self.download()
                shutil.rmtree(self.blobs)
                self.blobs.mkdir()
                self.stdout.seek(0)
                self.stdout.truncate()

    def test_a_successful_download_reports_its_completion(self):
        # Measured too seldom to report, the download still reports its end.
        with mock.patch.object(hub, "PROGRESS_INTERVAL", 3600):
            self.download()
        self.assertEqual([event["done"] for event in self.events()], [0, 500])

    def test_progress_is_reported_only_when_asked(self):
        self.download(json_progress=False)
        self.assertEqual(self.events(), [])
        self.assertIn("Fetching 2 file(s)", self.stdout.getvalue())

    def test_the_console_counts_a_download_in_bytes(self):
        """The 8 GB are the listing's alone, so the room check is given a volume with
        room for them."""
        listed = {name: 4 * 10**9 for name in WEIGHTS}
        for terminal in (False, True):
            self.stdout = Stdout()
            self.stdout.isatty = lambda terminal=terminal: terminal
            with (
                self.subTest(terminal=terminal),
                mock.patch.object(hub, "_available_bytes", lambda path: 10**12),
            ):
                shutil.rmtree(self.snapshot, ignore_errors=True)
                for name in WEIGHTS:
                    self.blobs.joinpath(blob(name)).unlink(missing_ok=True)
                self.download(json_progress=False, listed=listed)
                written = self.stdout.getvalue().partition("reused.\n")[2]
                self.assertTrue(
                    written.endswith(
                        f"Downloading {REPO}: 8.00 of 8.00 GB (100%)"
                        + ("\x1b[K\n" if terminal else "\n")
                    ),
                    written,
                )
                if terminal:
                    self.assertEqual(written.count("\n"), 1)
                    self.assertTrue(written.startswith("\r"))
                else:
                    lines = written.splitlines()
                    self.assertEqual(
                        lines[0], f"Downloading {REPO}: 0.00 of 8.00 GB (0%)"
                    )
                    self.assertLessEqual(len(lines), 11)

    def test_a_failed_download_ends_the_terminals_line(self):
        self.stdout.isatty = lambda: True
        full = OSError(errno.ENOSPC, "No space left on device")
        self.after_chunk = lambda done: (_ for _ in ()).throw(full)
        with self.assertRaises(OSError):
            self.download(json_progress=False)
        written = self.stdout.getvalue().partition("reused.\n")[2]
        self.assertTrue(written.startswith("\r"), written)
        self.assertTrue(written.endswith("\n"), written)
        self.assertEqual(written.count("\n"), 1, written)

    def test_a_log_gets_a_line_when_its_next_tenth_is_long_in_coming(self):
        # 65 GB at 10 MB/s reaches a tenth every eleven minutes.
        total = 65 * 10**9
        progress = hub._ConsoleProgress()
        with (
            contextlib.redirect_stdout(self.stdout),
            mock.patch.object(hub.time, "monotonic") as clock,
        ):
            for seconds in range(0, 121, 10):
                clock.return_value = 1000 + seconds
                progress(REPO, seconds * 10**7, total)
        lines = self.stdout.getvalue().splitlines()
        self.assertEqual(
            [line.rpartition(": ")[2] for line in lines],
            [
                "0.00 of 65.00 GB (0%)",
                "0.30 of 65.00 GB (0%)",
                "0.60 of 65.00 GB (0%)",
                "0.90 of 65.00 GB (1%)",
                "1.20 of 65.00 GB (1%)",
            ],
        )

    def test_a_download_of_cached_blobs_reports_nothing(self):
        self.download({"config.json"})
        self.assertEqual(self.stdout.getvalue(), "")
        self.assertEqual(self.downloads, [["config.json"]])

    def test_a_download_the_cache_volume_has_no_room_for_is_refused(self):
        """A first download, whose folder is not there yet, measures the folder it goes
        in."""
        shutil.rmtree(self.blobs.parent)
        with (
            mock.patch.object(
                hub, "_available_bytes", wraps=hub._available_bytes
            ) as measured,
            self.assertRaises(hub.models.ModelError),
        ):
            self.download(listed={"model-1.safetensors": 1 << 60})
        volume = measured.call_args.args[0]
        self.assertIn(self.cache, [volume, *volume.parents])
        self.assertEqual(self.downloads, [])
        self.assertEqual(self.events(), [])
        self.blobs.mkdir(parents=True)
        with (
            mock.patch.object(hub, "_available_bytes", lambda path: 499),
            self.assertRaisesRegex(
                hub.models.ModelError, "needs 0.00 GB and 0.00 GB is available"
            ),
        ):
            self.download()
        self.assertEqual(self.downloads, [])
        with mock.patch.object(hub, "_available_bytes", lambda path: 500):
            self.download()
        self.assertEqual(self.downloads[-1], sorted(WEIGHTS))

    def test_a_failed_download_reports_no_completion(self):
        def fail(done):
            self.wait_for_report(done)
            raise OSError("connection reset")

        self.after_chunk = fail
        threads = set(threading.enumerate())
        with self.assertRaisesRegex(OSError, "connection reset"):
            self.download()
        self.assertEqual([event["done"] for event in self.events()], [0, 100])
        # The measuring thread is stopped.
        left = {thread for thread in threading.enumerate() if not thread.daemon}
        self.assertLessEqual(left, threads)

    def test_the_download_thread_returns_or_raises_to_the_caller(self):
        downloading = []
        error = OSError("connection reset")

        def fail(done):
            downloading.append(threading.current_thread())
            raise error

        self.after_chunk = fail
        with self.assertRaises(OSError) as raised:
            self.download()
        self.assertIs(raised.exception, error)
        self.after_chunk = lambda done: downloading.append(threading.current_thread())
        self.assertEqual(
            self.download(), {name: self.snapshot / name for name in WEIGHTS}
        )
        self.assertNotIn(threading.current_thread(), downloading)

    def test_xet_downloads_one_file_at_a_time_and_https_four(self):
        # hf_xet fetches each file over many connections of its own.
        self.download()
        from huggingface_hub import constants

        (self.blobs / blob("model-1.safetensors")).unlink()
        with mock.patch.object(constants, "HF_HUB_DISABLE_XET", True):
            self.download()
        self.assertEqual(self.workers, [1, 1, 1, 4])
        both = sorted(WEIGHTS)
        self.assertEqual(self.downloads, [both[:1], both[1:], both, both])

    def test_a_failed_xet_download_starts_again_over_https(self):
        from huggingface_hub import constants

        # hf_xet's partial file of the file it was fetching when refused.
        left = self.blobs / f"{blob('model-2.safetensors')}.cafef00d.incomplete"
        for error in (
            RuntimeError("CAS Client Error: (429 Too Many Requests)"),
            # Of the request for its token.
            ConnectionError("Network error: (429 Too Many Requests)"),
        ):
            again = []

            def refuse(done, error=error, again=again):
                if self.workers[-1] == 4:
                    again.append(left.exists())
                elif done > len(FILES["model-1.safetensors"]):
                    left.write_bytes(b"2" * CHUNK)
                    raise error

            with (
                self.subTest(error),
                mock.patch("huggingface_hub.utils._xet.abort_xet_session") as end,
            ):
                hub.left_xet, constants.HF_HUB_DISABLE_XET = None, False
                self.done, self.after_chunk = 0, refuse
                self.workers.clear()
                for name in WEIGHTS:
                    (self.blobs / blob(name)).unlink(missing_ok=True)
                self.assertEqual(
                    self.download(), {name: self.snapshot / name for name in WEIGHTS}
                )
                # Over HTTPS, four files at a time, without the partial file: only
                # model-2's two chunks, model-1 being finished under Xet.
                self.assertEqual(self.workers, [1, 1, 4])
                self.assertEqual(again, [False, False])
                self.assertTrue(constants.HF_HUB_DISABLE_XET)
                end.assert_called_once()
                self.assertIn(
                    f"Xet download from {REPO} failed ({error}); downloading over HTTPS.",
                    self.stdout.getvalue(),
                )
                last = self.events()[-1]
                self.assertEqual(last["done"], last["total"])

    def test_what_https_would_meet_too_ends_a_xet_download(self):
        def fill(done):
            raise OSError(errno.ENOSPC, "No space left on device")

        self.after_chunk = fill
        with self.assertRaisesRegex(OSError, "No space left"):
            self.download()
        self.assertEqual(self.workers, [1])

    def crawl(self):
        """Have a Xet transfer crawl in its second file until it is ended, as hf_xet ends
        one, a RuntimeError in the thread that waits for it, as HTTPS is fast."""
        early, ended = threading.Event(), threading.Event()

        def abort():
            # The first comes between two files, where there is nothing to end.
            (ended if early.is_set() else early).set()

        for name, replacement in (
            ("install.hub.XET_SLOT", 0.02),
            ("install.hub.INTERRUPT_INTERVAL", 0.002),
            ("install.hub._https_pace", lambda *file: 10**9),
            ("huggingface_hub.utils._xet.abort_xet_session", abort),
        ):
            patch = mock.patch(name, replacement)
            patch.start()
            self.addCleanup(patch.stop)
        self.xet = True

        def crawl(done):
            if self.workers[-1] == 1 and done > len(FILES["model-1.safetensors"]):
                deadline = time.monotonic() + 10
                while not ended.wait(0.001):
                    self.assertLess(time.monotonic(), deadline, "the transfer goes on")
                    self.network.update(0.01)
                self.xet = False
                # The one hf_xet raises where it was ended between two steps.
                raise KeyboardInterrupt("Keyboard interrupt (SIGINT)")

        return crawl

    def test_a_xet_download_that_https_outruns_goes_on_over_https(self):
        from huggingface_hub import constants

        crawl, counts = self.crawl(), []

        def count(done):
            if self.workers[-1] == 4:
                counts.append(self.network.received)
            crawl(done)

        self.after_chunk = count
        self.assertEqual(
            self.download(), {name: self.snapshot / name for name in WEIGHTS}
        )
        self.assertEqual(self.workers, [1, 1, 4])
        self.assertTrue(constants.HF_HUB_DISABLE_XET)
        self.assertEqual(counts, [300, 300])
        for name in WEIGHTS:
            self.assertEqual((self.snapshot / name).read_bytes(), FILES[name])
        self.assertEqual(list(self.blobs.glob("*.incomplete")), [])
        self.assertEqual(
            [line for line in self.stdout.getvalue().splitlines() if "Xet" in line],
            [f"Xet download from {REPO} is slower than HTTPS; downloading over HTTPS."],
        )
        dones = [event["done"] for event in self.events()]
        self.assertEqual(dones, sorted(dones))
        self.assertEqual(dones[-1], 500)
        # The rest of the process goes over HTTPS, also after a download of cached files.
        self.download()
        (self.blobs / blob("model-1.safetensors")).unlink()
        self.download()
        self.assertEqual(self.workers, [1, 1, 4, 4, 4])
        self.assertTrue(constants.HF_HUB_DISABLE_XET)

    def test_https_taken_for_its_pace_that_fails_gives_way_to_xet(self):
        import httpx

        for error in (httpx.ReadError("reset by peer"), RuntimeError("client closed")):
            crawl = self.crawl()

            def drop(done, crawl=crawl, error=error):
                if self.workers[-1] == 4:
                    raise error
                crawl(done)

            with (
                self.subTest(error),
                mock.patch.object(hub, "_watch_xet", wraps=hub._watch_xet) as watch,
            ):
                self.done, self.after_chunk = 0, drop
                self.workers.clear()
                for name in WEIGHTS:
                    (self.blobs / blob(name)).unlink(missing_ok=True)
                self.download()
                self.assertEqual(self.workers, [1, 1, 4, 1, 1])
                self.assertTrue(all(c.args[2].is_set() for c in watch.call_args_list))
                self.assertIsNone(hub.left_xet)
                self.assertIn(
                    f"HTTPS download from {REPO} failed ({error}); downloading over "
                    "Xet.\n",
                    self.stdout.getvalue(),
                )
                # What the first go took still counts.
                _, _, begun = self.network.file
                self.assertLess(self.network.asked["model-2.safetensors"], begun)

    def test_a_full_disk_ends_https_taken_for_speed(self):
        crawl = self.crawl()

        def fill(done):
            if self.workers[-1] == 4:
                raise OSError(errno.ENOSPC, "No space left on device")
            crawl(done)

        self.after_chunk = fill
        with self.assertRaisesRegex(OSError, "No space left"):
            self.download()
        self.assertEqual(self.workers, [1, 1, 4])

    def test_a_file_over_50_gb_is_never_asked_of_https(self):
        """huggingface_hub would raise a ValueError, a traceback to the user."""
        from huggingface_hub import constants

        def refuse(done):
            raise RuntimeError("429 Too Many Requests")

        listed = {"model-2.safetensors": constants.MAX_HTTP_DOWNLOAD_SIZE + 1}
        room = mock.patch.object(hub, "_available_bytes", lambda path: 10**12)
        with room:
            self.after_chunk = refuse
            with self.assertRaisesRegex(
                hub.models.ModelError, "failed .429 Too Many Requests.*over 50 GB"
            ):
                self.download(listed=listed)
            self.assertFalse(constants.HF_HUB_DISABLE_XET)
            with (
                mock.patch.object(constants, "HF_HUB_DISABLE_XET", True),
                self.assertRaisesRegex(hub.models.ModelError, "HF_HUB_DISABLE_XET"),
            ):
                self.download(listed=listed)
            self.assertEqual(self.workers, [1])
            # Another repository's failure leaves it Xet.
            self.after_chunk = lambda done: None
            hub.left_xet, constants.HF_HUB_DISABLE_XET = "failed", True
            self.download(listed=listed)
        # HTTPS brings the rest of it.
        self.assertEqual(self.workers, [1, 1, 4])
        self.assertEqual(self.downloads[1], ["model-2.safetensors"])
        self.assertNotIn("downloading over HTTPS", self.stdout.getvalue())

    def test_https_brings_the_rest_once_a_file_over_50_gb_came(self):
        from huggingface_hub import constants

        def refuse(done):
            if done > len(FILES["model-1.safetensors"]) and self.workers == [1, 1]:
                raise RuntimeError("429 Too Many Requests")

        self.after_chunk = refuse
        listed = {"model-1.safetensors": constants.MAX_HTTP_DOWNLOAD_SIZE + 1}
        with mock.patch.object(hub, "_available_bytes", lambda path: 10**12):
            self.download(listed=listed)
        self.assertEqual(self.workers, [1, 1, 4])

    def test_a_failed_https_download_is_not_started_again(self):
        from huggingface_hub import constants

        def refuse(done):
            raise ConnectionError("refused")

        self.after_chunk = refuse
        with (
            mock.patch.object(constants, "HF_HUB_DISABLE_XET", True),
            self.assertRaisesRegex(ConnectionError, "refused"),
        ):
            self.download()
        self.assertEqual(self.workers, [4])

    def test_ctrl_c_stops_a_xet_download_and_the_one_over_https_after_it(self):
        self.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))
        signal.signal(signal.SIGINT, signal.default_int_handler)
        crawl, release = self.crawl(), threading.Event()
        self.addCleanup(release.set)
        for workers in (1, 4):
            with self.subTest(workers=workers):
                self.done = 0

                def interrupt(done, workers=workers):
                    if self.workers[-1] == workers:
                        _thread.interrupt_main()
                        release.wait(60)
                        raise RuntimeError("released")
                    crawl(done)

                self.after_chunk = interrupt
                with self.assertRaises(KeyboardInterrupt):
                    self.download()

    def test_ctrl_c_stops_the_wait_for_a_download_at_once(self):
        # Interrupted, huggingface_hub would first wait for each thread of its
        # pool to finish its file; this download goes on until released.
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        downloading, interrupted = [], []

        def snapshot_download(repo_id, **options):
            downloading.append(threading.current_thread())
            started.set()
            release.wait(60)
            return str(self.snapshot)

        def interrupt():
            started.wait()
            interrupted.append(time.monotonic())
            _thread.interrupt_main()

        # A test run as a background job inherits SIGINT ignored, which
        # interrupt_main would not raise.
        self.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))
        signal.signal(signal.SIGINT, signal.default_int_handler)
        threads = set(threading.enumerate())
        interrupter = threading.Thread(target=interrupt)
        interrupter.start()
        with (
            mock.patch("huggingface_hub.snapshot_download", snapshot_download),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.download()
        self.assertLess(time.monotonic() - interrupted[0], 2)
        interrupter.join()
        # Only the download goes on: the measuring thread is stopped, and the
        # download reports no completion.
        left = {thread for thread in threading.enumerate() if not thread.daemon}
        self.assertEqual(left - threads, set(downloading))
        self.assertEqual([event["done"] for event in self.events()], [0])
        release.set()
        downloading[0].join()

    def test_partial_files_a_killed_download_left_are_removed(self):
        killed = self.blobs / f"{blob('model-1.safetensors')}.deadbeef.incomplete"
        killed.write_bytes(b"1" * 150)
        # Of a blob this download does not fetch, as a cancelled download of
        # another file of the repository leaves.
        other = self.blobs / f"{'e' * 64}.deadbeef.incomplete"
        other.write_bytes(b"e")
        self.after_chunk = lambda done: self.assertFalse(killed.exists())
        self.download()
        self.assertFalse(killed.exists())
        self.assertFalse(other.exists())

    def test_a_partial_file_whose_download_holds_its_lock_is_kept(self):
        # Other processes downloading a blob this download fetches and one it
        # does not, as huggingface_hub locks them.
        self.locks.mkdir(parents=True)
        live, locks = [], []
        for held in (blob("model-1.safetensors"), "e" * 64):
            live.append(self.blobs / f"{held}.feedface.incomplete")
            live[-1].write_bytes(b"1" * 150)
            locks.append(os.open(self.locks / f"{held}.lock", os.O_CREAT))
            self.addCleanup(os.close, locks[-1])
            fcntl.flock(locks[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.download()
        self.assertEqual([path.exists() for path in live], [True, True])
        # Once those downloads end, a later one removes their partial files.
        for lock in locks:
            fcntl.flock(lock, fcntl.LOCK_UN)
        for name in WEIGHTS:
            (self.blobs / blob(name)).unlink()
            (self.snapshot / name).unlink()
        self.download()
        self.assertEqual([path.exists() for path in live], [False, False])


class XetWatchTest(unittest.TestCase):
    def watch(self, gigabytes, xet, https, earlier=0, ended=False):
        """The second the watch leaves Xet at, None where it does not, and those it asks
        HTTPS at. gigabytes: the files' sizes; xet, https: the MB a second each brings at a
        second; earlier: the seconds other goes at the first file took; ended: whether the
        download ends while HTTPS is timed."""
        ends = [round(end * 10**9) for end in itertools.accumulate(gigabytes)]
        counted = mock.Mock(received=0, begun=0, fetch=ends[-1], asked={0: -earlier})
        counted.file = 0, ends[0], 0
        second, left, asked = 0, [], []

        def look(seconds):
            nonlocal second
            if left or ended and asked:
                return True
            for second in range(second + 1, second + 1 + int(seconds)):
                counted.received += xet(second - 1) * 10**6
            whole = bisect.bisect(ends, counted.received)
            if whole and whole < len(ends) and whole not in counted.asked:
                counted.begun, counted.asked[whole] = ends[whole - 1], second
                counted.file = whole, ends[whole] - counted.begun, second
            return whole == len(ends)

        def pace(*file):
            asked.append(second)
            return https(second) * 10**6

        with (
            mock.patch.object(hub, "_https_pace", pace),
            mock.patch.object(hub, "left_xet", None),
            mock.patch.object(hub.time, "monotonic", lambda: second),
            mock.patch(
                "huggingface_hub.utils._xet.abort_xet_session",
                lambda: left.append(second),
            ),
        ):
            done = mock.Mock(wait=look, is_set=lambda: ended)
            hub._watch_xet(mock.Mock(), counted, done)
            self.assertEqual(bool(left), hub.left_xet == hub.XET_SLOWER)
        return (left or [None])[0], asked

    @staticmethod
    def pace(usual, *phases):
        """usual, but for phases, each (its second, its seconds, its pace)."""
        return lambda now: next(
            (to for at, lasts, to in phases if at <= now < at + lasts), usual
        )

    def test_xet_is_left_where_https_is_sooner(self):
        pace, ever = self.pace, 10**9
        for name, gigabytes, xet, https, left in (
            ("a crawl", [1], pace(0.04), 0.05, 60),
            ("a crawl of the next file", [0.6, 5], pace(1, (600, ever, 0.04)), 5, 660),
            ("fifty times sooner", [24], pace(0.2), 15, 600),
            ("counted over all files", [0.3] * 80, pace(0.2), 15, 600),
            # Issue 1408, 5 minutes on.
            ("a crawl at 2.6 GB", [5], pace(8.7, (300, ever, 0.02)), 4.9, 900),
            # A slot that brings nothing does not count.
            ("a crawl the line leaves for 30 s", [1], pace(0.04, (20, 30, 0)), 5, 75),
            # Only Xet brings the first, to second 1509.
            ("a crawl from 51 GB on", [51, 40], pace(51, (999, ever, 0.1)), 20, 2100),
        ):
            with self.subTest(name):
                self.assertEqual(self.watch(gigabytes, xet, pace(https))[0], left)

    def test_any_other_transfer_stays_on_xet(self):
        pace, ever = self.pace, 10**9
        slow, late = pace(20, (0, 599, 0.1)), pace(10, (19, ever, 0.04))
        for name, gigabytes, xet, https, asked in (
            ("a healthy one", 60, pace(2), pace(100), []),
            ("not fifty times sooner", 7, pace(0.2), pace(50), [600, 660]),
            ("a crawl HTTPS shares", 0.005, pace(0.04), pace(0.04), [60, 120]),
            ("a crawl at 190 of 200 MB", 0.2, late, pace(0.5), [90, 150, 210]),
            ("a crawl at 24 GB", 24, pace(40, (599, ever, 0.02)), pace(5), []),
            ("one that recovers", 24, slow, slow, []),
            ("one silent for long", 5, pace(2, (500, 1200, 0)), pace(9), []),
        ):
            with self.subTest(name):
                self.assertEqual(self.watch([gigabytes], xet, https), (None, asked))

    def test_a_download_that_ends_while_https_is_timed_leaves_nothing(self):
        crawl, https = self.pace(0.04), self.pace(5)
        self.assertEqual(self.watch([1], crawl, https, ended=True), (None, [60]))

    def test_what_earlier_goes_took_counts_to_https(self):
        crawl, https = self.pace(0.04), self.pace(0.05)
        self.assertEqual(self.watch([1], crawl, https, 4900)[0], 60)
        self.assertEqual(self.watch([1], crawl, https, 5100)[0], None)

    def test_https_is_timed_with_its_request(self):
        repo = mock.Mock(revision=COMMIT)
        repo.name = REPO

        def pace(*chunks, error=None, refused=None):
            """chunks: (the second each comes at, its bytes), asked for in one second."""
            second = 0

            def serve():
                nonlocal second
                for second, size in chunks:
                    yield bytes(size)
                if error:
                    raise error

            def ask(*args, **options):
                nonlocal second
                second += 1
                answer = mock.Mock(iter_bytes=serve)
                answer.raise_for_status.side_effect = refused
                return contextlib.nullcontext(answer)

            stream = mock.Mock(side_effect=ask)
            with (
                mock.patch(
                    "huggingface_hub.utils.get_session",
                    lambda: mock.Mock(stream=stream),
                ),
                mock.patch.object(hub.time, "monotonic", lambda: second),
            ):
                came = hub._https_pace(repo, "model.safetensors")
            # As a download asks: a proxy may treat a part otherwise.
            self.assertNotIn("range", map(str.lower, stream.call_args[1]["headers"]))
            self.assertTrue(stream.call_args[1]["timeout"])
            return came

        self.assertEqual(pace((2, 4000), (4, 6000)), 2500)
        # Three seconds are enough.
        self.assertEqual(pace((3, 100), (5, 700), (6, 10**6)), 160)
        self.assertEqual(pace((2, 100), error=OSError()), 0)
        self.assertEqual(pace((2, 100), refused=OSError()), 0)

    def test_the_pinned_huggingface_hub_ends_a_transfer_so(self):
        """hf_xet waits for a server that never answers until it is ended. Ended while it
        sends its request, it calls that a ConnectionError."""
        from huggingface_hub import file_download
        from huggingface_hub.utils._xet import XetFileData, abort_xet_session

        server = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(server.close)
        address = f"http://127.0.0.1:{server.getsockname()[1]}"

        def end():
            with server.accept()[0] as connection:
                connection.recv(1)
                abort_xet_session()

        with (
            tempfile.TemporaryDirectory() as folder,
            # Its log goes to the folder, its request to the server.
            mock.patch.dict(os.environ, HF_XET_CACHE=folder, no_proxy="127.0.0.1"),
        ):
            threading.Thread(target=end, daemon=True).start()
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                file_download.xet_get(
                    incomplete_path=Path(folder) / "partial",
                    xet_file_data=XetFileData("ab" * 32, address),
                    headers={},
                    expected_size=10**9,
                )


class RangeTest(unittest.TestCase):
    def test_a_range_is_read_again_where_the_connection_drops(self):
        import httpx

        def read(drops):
            def body():
                nonlocal drops
                yield b"spl"
                if drops:
                    drops -= 1
                    raise httpx.ReadError("reset")
                yield b"ash"

            served = httpx.MockTransport(lambda _: httpx.Response(206, content=body()))
            with (
                httpx.Client(transport=served) as client,
                mock.patch("huggingface_hub.utils._http.get_session", lambda: client),
            ):
                return hub.read_range(REPO, COMMIT, "model.gguf", 0, 6)

        self.assertEqual(read(drops=2), b"splash")
        # The error delta.update takes for the network's, and downloads the file whole.
        with self.assertRaisesRegex(httpx.ReadError, "reset"):
            read(drops=3)


class PinTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "hub"
        self.installation = self.root / "models" / "model"

    def snapshot(self, cache, commit):
        return cache / hub.folder_name(REPO) / "snapshots" / commit

    def test_retiring_keeps_the_new_pin_however_its_cache_is_spelled(self):
        """The assembly a new one replaces may name the same Hub cache by
        another path, here a symbolic link to it."""
        alias = self.root / "alias"
        alias.symlink_to(self.cache)
        old = hub.pin(self.snapshot(self.cache, "b" * 40), REPO, self.installation)
        new = hub.pin(self.snapshot(self.cache, COMMIT), REPO, self.installation)
        hub.retire_other_pins(
            [new], [hub.pinned(self.snapshot(alias, "b" * 40), self.installation)]
        )
        self.assertEqual([old.exists(), new.exists()], [False, True])

    def test_retiring_removes_a_pin_name_that_links_nothing(self):
        """A symbolic link named like a pin is not the new pin, even when the
        file it named is gone."""
        new = hub.pin(self.snapshot(self.cache, COMMIT), REPO, self.installation)
        dangling = new.parent / ("b" * 40)
        dangling.symlink_to(self.root / "removed")
        hub.retire_other_pins([new])
        self.assertEqual([os.path.lexists(dangling), new.exists()], [False, True])

    def test_another_spelling_pins_as_its_link_does_while_its_folder_changes(self):
        """A file of a shared folder can go between the listing and the look at it."""
        self.installation.parent.mkdir(parents=True)
        self.installation.symlink_to(self.cache)
        other = self.installation.with_name(self.installation.name.upper())
        if not os.path.lexists(other):
            self.skipTest("the file system tells these spellings apart")
        owner = hub.pin_owner(self.installation)
        listing = os.listdir
        with mock.patch("os.listdir", lambda folder: ["gone", *listing(folder)]):
            self.assertEqual(hub.pin_owner(other), owner)


class FailureKindTest(unittest.TestCase):
    def test_hub_failures_carry_their_kind(self):
        """By the error, not its text. A gated repository exists, though huggingface_hub
        raises RepositoryNotFoundError."""
        import httpx
        from huggingface_hub.errors import (
            GatedRepoError,
            HfHubHTTPError,
            RemoteEntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )

        request = httpx.Request("GET", f"https://huggingface.co/api/models/{REPO}")

        def refused(status, kind=HfHubHTTPError):
            return kind("refused", response=httpx.Response(status, request=request))

        for error, kind in (
            (refused(401, RepositoryNotFoundError), "not_found"),
            (refused(404, RepositoryNotFoundError), "not_found"),
            (refused(401, GatedRepoError), "auth"),
            (refused(403, GatedRepoError), "auth"),
            (refused(404, RevisionNotFoundError), None),
            (refused(404, RemoteEntryNotFoundError), None),
            (refused(404), None),
            (refused(401), "auth"),
            (refused(403), "auth"),
            (httpx.ConnectError("no route", request=request), "offline"),
            (httpx.ReadTimeout("slow", request=request), "offline"),
            (httpx.ReadError("connection reset", request=request), "interrupted"),
            (httpx.RemoteProtocolError("peer closed", request=request), "interrupted"),
            (json.JSONDecodeError("Expecting value", "<html>", 0), "offline"),
            (OSError(errno.ENOSPC, "No space left on device"), "disk"),
            (OSError(errno.EDQUOT, "Disc quota exceeded"), "disk"),
            (OSError(errno.EACCES, "Permission denied"), None),
            (refused(500), None),
        ):
            with self.subTest(error=error):
                with self.assertRaises(hub.models.ModelError) as caught:
                    with hub.as_model_errors(f"cannot install {REPO}"):
                        raise error
                self.assertEqual(caught.exception.kind, kind)
                self.assertTrue(str(caught.exception).startswith("cannot install"))


class LoopAdapterTest(unittest.TestCase):
    def test_a_hub_loop_adapter_serves_from_its_files_in_the_hub_cache(self):
        names = [f"mlx/default_t2/{name}" for name in serve_options.LOOP_ADAPTER_FILES]
        cached = Path("/cache/snapshots/abc")
        with mock.patch("install.hub.Repository.resolve") as resolve:
            resolve.return_value.download.return_value = {
                name: cached / name for name in names
            }
            folder = hub.loop_adapter_folder(
                serve_options.HubLoopAdapter("owner/looped", "mlx/default_t2")
            )
        resolve.assert_called_once_with("owner/looped")
        resolve.return_value.download.assert_called_once_with(names)
        self.assertEqual(folder, cached / "mlx/default_t2")
        # A local folder serves as it is.
        local = Path("/adapters/looped")
        self.assertEqual(hub.loop_adapter_folder(local), local)
        self.assertEqual(hub.loop_adapter_folder(local, cached=True), local)
        self.assertIsNone(hub.loop_adapter_folder(None))

    def test_a_hub_loop_adapter_whose_download_fails_is_refused_by_its_kind(self):
        """As `install/models.py prepare` refuses it."""
        import httpx

        request = httpx.Request("GET", "https://huggingface.co/owner/looped")
        with mock.patch("install.hub.Repository.resolve") as resolve:
            resolve.return_value.unreachable_reason = None
            resolve.return_value.download.side_effect = httpx.RemoteProtocolError(
                "peer closed connection", request=request
            )
            with self.assertRaises(hub.models.ModelError) as caught:
                hub.loop_adapter_folder(
                    serve_options.HubLoopAdapter("owner/looped", "mlx/default_t2")
                )
        self.assertEqual(caught.exception.kind, "interrupted")
        self.assertTrue(
            str(caught.exception).startswith("cannot fetch owner/looped:mlx/default_t2")
        )


class SystemProxyTest(unittest.TestCase):
    def test_http_client_initializes_with_a_socks_fallback(self):
        import httpx

        proxies = {
            "http_proxy": "http://127.0.0.1:8080",
            "https_proxy": "http://127.0.0.1:8080",
            "all_proxy": "socks5://127.0.0.1:1080",
        }
        # HTTPX builds the fallback transport before making any request.
        with mock.patch.dict(os.environ, proxies, clear=True), httpx.Client():
            pass

    def test_a_socks_proxy_that_cannot_reach_the_hub_leaves_the_installed_commit(
        self,
    ):
        """httpx raises socksio's error for a channel closed without a SOCKS reply."""
        from socksio.exceptions import ProtocolError

        error = ProtocolError("Malformed reply")
        with self.assertRaises(hub.models.ModelError) as refused:
            with hub.as_model_errors(f"cannot install {REPO}"):
                raise error
        self.assertEqual(refused.exception.kind, "offline")
        installed = "a" * 40
        with (
            mock.patch.object(hub, "take_system_proxy"),
            mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", False),
            mock.patch("huggingface_hub.HfApi.model_info", side_effect=error),
        ):
            repository = hub.Repository.resolve(REPO, installed=installed)
        self.assertEqual(
            (repository.revision, repository.unreachable_kind), (installed, "offline")
        )
        self.assertEqual(repository.unreachable_reason, "Malformed reply")

    def test_the_hub_s_clients_take_the_system_proxy_where_the_environment_names_none(
        self,
    ):
        system = {"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}
        settings = {"exclude_simple": False, "exceptions": ["*.local", "169.254/16"]}
        with (
            mock.patch("urllib.request.getproxies_macosx_sysconf", return_value=system),
            mock.patch("_scproxy._get_proxy_settings", return_value=settings),
        ):
            environment = {"PATH": "/bin"}
            hub.take_system_proxy(environment)
            self.assertEqual(
                environment,
                {
                    "PATH": "/bin",
                    "http_proxy": "http://127.0.0.1:7890",
                    "https_proxy": "http://127.0.0.1:7890",
                    "no_proxy": "127.0.0.1,localhost,::1,*.local,169.254/16",
                },
            )
            # A NO_PROXY of the user's keeps its hosts, loopback added.
            environment = {"NO_PROXY": ".corp,localhost"}
            hub.take_system_proxy(environment)
            self.assertEqual(
                environment["no_proxy"],
                ".corp,localhost,127.0.0.1,::1,*.local,169.254/16",
            )
            # An environment that names a proxy, in either case, stays as it is.
            for name in ("https_proxy", "ALL_PROXY"):
                environment = {name: "http://proxy.corp:3128"}
                hub.take_system_proxy(environment)
                self.assertEqual(environment, {name: "http://proxy.corp:3128"})
        # A Mac without a system proxy changes nothing.
        with mock.patch("urllib.request.getproxies_macosx_sysconf", return_value={}):
            environment = {"PATH": "/bin"}
            hub.take_system_proxy(environment)
            self.assertEqual(environment, {"PATH": "/bin"})

    def test_httpx_builds_under_the_no_proxy_taken_from_the_system_and_the_user(self):
        """An IPv6 network is left out, and a bracketed IPv6 address written bare."""
        import httpx

        system = {"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}
        loopback = "127.0.0.1,localhost,::1"
        kept = "*.local,169.254/16,10.0.0.0/8,localhost:8080"
        refused = "::1/128,fc00::/7,fe80::/10,[::1]"
        for exceptions, user, expected in (
            (f"{refused},{kept}", None, f"{loopback},{kept}"),
            (
                "*.local",
                f"[::1],.corp,{refused},10.0.0.0/8,localhost:8080",
                "::1,.corp,10.0.0.0/8,localhost:8080,127.0.0.1,localhost,*.local",
            ),
            # Hosts httpx takes as they are stay as they are.
            (kept, ".corp,::1", f".corp,::1,127.0.0.1,localhost,{kept}"),
        ):
            settings = {"exclude_simple": False, "exceptions": exceptions.split(",")}
            environment = {} if user is None else {"NO_PROXY": user}
            with (
                self.subTest(exceptions=exceptions, user=user),
                mock.patch(
                    "urllib.request.getproxies_macosx_sysconf", return_value=system
                ),
                mock.patch("_scproxy._get_proxy_settings", return_value=settings),
            ):
                hub.take_system_proxy(environment)
                with mock.patch.dict(os.environ, environment, clear=True):
                    httpx.Client().close()
                self.assertEqual(environment["no_proxy"], expected)

    def test_an_exception_that_holds_several_hosts_is_read_host_by_host(self):
        """One system exception may hold a comma, which separates hosts in
        no_proxy: httpx reads each, so each is kept or left out by itself."""
        import httpx

        system = {"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}
        for exception, kept in (
            ("10.0.0.0/8,fe80::/10", "10.0.0.0/8"),
            ("*.local, fe80::/10", "*.local"),
        ):
            settings = {"exclude_simple": False, "exceptions": (exception,)}
            environment = {}
            with (
                self.subTest(exception=exception),
                mock.patch(
                    "urllib.request.getproxies_macosx_sysconf", return_value=system
                ),
                mock.patch("_scproxy._get_proxy_settings", return_value=settings),
            ):
                hub.take_system_proxy(environment)
                with mock.patch.dict(os.environ, environment, clear=True):
                    httpx.Client().close()
                self.assertEqual(
                    environment["no_proxy"], f"127.0.0.1,localhost,::1,{kept}"
                )


if __name__ == "__main__":
    unittest.main()
