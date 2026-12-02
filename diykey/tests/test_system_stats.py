# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for system_stats.py: CPU delta maths and the firmware-shaped sampler."""
import os
import sys
import time
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, os.path.join(_ROOT, "stage3_wss")):
    if p not in sys.path:
        sys.path.insert(0, p)

import system_stats  # noqa: E402


class TestCpuDelta(unittest.TestCase):
    def test_busy_share(self):
        # 10 idle jiffies out of 20 total -> 50% busy.
        self.assertEqual(system_stats._cpu_load_percent((100, 200), (110, 220)), 50.0)

    def test_no_time_passed(self):
        self.assertIsNone(system_stats._cpu_load_percent((100, 200), (100, 200)))

    def test_first_sample_has_no_previous(self):
        self.assertIsNone(system_stats._cpu_load_percent(None, (100, 200)))


class TestSampler(unittest.TestCase):
    def test_publish_averages_each_metric(self):
        sampler = system_stats._MetricsSampler()
        sampler._values = {"cpu": 10.0, "gpu": 20.0, "memory": 0.5}
        sampler.publish({"cpu": [20.0, 40.0], "gpu": [], "memory": [0.4, 0.6]})
        self.assertEqual(sampler.snapshot(), {"cpu": 30.0, "gpu": 20.0, "memory": 0.5})

    def test_thread_publishes_block_average(self):
        state = {"n": 0}

        def cpu_times():
            state["n"] += 1
            # Every read adds 1 idle and 4 total jiffies, so each delta is 75% busy.
            return state["n"], state["n"] * 4

        sampler = system_stats._MetricsSampler(
            interval=0.002, short_block=0.02, long_block=0.02, short_phase=0.0,
            cpu_times=cpu_times, gpu_load=lambda: 40.0, ram_used=lambda: 0.5)
        self.addCleanup(sampler.stop)
        sampler.start()

        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and sampler.snapshot()["cpu"] is None:
            time.sleep(0.005)
        values = sampler.snapshot()
        self.assertAlmostEqual(values["cpu"], 75.0, places=3)
        self.assertAlmostEqual(values["gpu"], 40.0, places=3)
        self.assertAlmostEqual(values["memory"], 0.5, places=3)


class TestCollect(unittest.TestCase):
    def test_uses_sampler_average_and_used_fraction(self):
        class FakeSampler:
            started = False

            def start(self):
                self.started = True

            def snapshot(self):
                return {"cpu": 25.0, "gpu": 0.0, "memory": 0.5}

        fake = FakeSampler()
        with mock.patch.object(system_stats, "_sampler", fake), \
                mock.patch.object(system_stats, "_read_ram_kb", return_value=(1000, 100)), \
                mock.patch.object(system_stats, "_read_temp_c", return_value=None), \
                mock.patch.object(system_stats, "_read_storage_bytes",
                                  return_value=(None, None)), \
                mock.patch.object(system_stats, "_read_npu_load_percent",
                                  return_value=None):
            raw = system_stats.collect_system_metrics()

        self.assertTrue(fake.started)
        self.assertEqual(raw["cpu"]["load"], 25.0)
        self.assertEqual(raw["gpu"]["load"], 0.0)
        # The averaged used fraction wins over total-available (which would be 0.9).
        self.assertEqual(raw["ram"]["usedFraction"], 0.5)


class TestDarwin(unittest.TestCase):
    """macOS readers: wasaga sent 0.0 for CPU/GPU/Memory because only /proc was read."""

    @staticmethod
    def _vm_words():
        """vm_statistics64 as 32-bit words (uint64 fields take two). Every word gets a distinct
        filler, and the four fields we read get distinct known values at their real indices,
        so an off-by-one or wrong index changes the result."""
        words = [9000 + i for i in range(38)]
        words[3] = 100     # wire_count
        words[22] = 20     # purgeable_count
        words[32] = 50     # compressor_page_count
        words[35] = 300    # internal_page_count
        return words

    def test_used_bytes_is_app_plus_wired_plus_compressed(self):
        page = 16384
        self.assertEqual(system_stats._darwin_used_bytes(self._vm_words(), page),
                         (300 - 20 + 100 + 50) * page)

    def test_ram_fraction_from_fake_vm_stats(self):
        page = 16384
        total = 1000 * page  # 1000 pages of RAM
        with mock.patch.object(system_stats, "_darwin_memsize", return_value=total), \
                mock.patch.object(system_stats, "_host_statistics",
                                  return_value=self._vm_words()), \
                mock.patch.object(system_stats.os, "sysconf", return_value=page):
            total_kb, avail_kb = system_stats._darwin_ram_kb()
        used = (total_kb - avail_kb) / total_kb
        # used pages = (internal 300 - purgeable 20) + wired 100 + compressed 50 = 430 of 1000
        self.assertEqual(total_kb, 1000 * page // 1024)
        self.assertAlmostEqual(used, 0.43)

    def test_gpu_parses_ioreg(self):
        out = b'"PerformanceStatistics" = {"Renderer Utilization %"=5,"Device Utilization %"=68}'
        with mock.patch.object(system_stats.subprocess, "run",
                               return_value=mock.Mock(stdout=out)):
            self.assertEqual(system_stats._darwin_gpu_load_percent(), 68.0)
        with mock.patch.object(system_stats.subprocess, "run", side_effect=OSError):
            self.assertIsNone(system_stats._darwin_gpu_load_percent())

    @unittest.skipUnless(sys.platform == "darwin", "macOS only")
    def test_live_readers_return_values(self):
        idle, total = system_stats._read_cpu_times()
        self.assertGreater(total, idle)
        total_kb, avail_kb = system_stats._read_ram_kb()
        self.assertGreater(total_kb, avail_kb)
        self.assertTrue(0.0 < system_stats._ram_used_fraction() < 1.0)


if __name__ == "__main__":
    unittest.main()
