#!/usr/bin/env python3
"""Record what Python's Overdrive hardware readers answer, for the Rust port's contract tests.

Covers the pure parts of ``mtplx.overdrive`` (GPU P-state parsing and tiers,
residency weighting, the CLTM clamp, SMC decoding, dual-temperature
extraction, ``ThermalForge`` status parsing, the reader order, pmset and IOKit
power-mode decoding, chassis classification from explicit hints),
``mtplx.thermal_pressure`` (scripted samplers) and the server's ``IOReport``
energy sampler and live power reader (their class source is lifted out of
``mtplx/server/openai.py`` with ``ast``, so the server is never imported).

Readers that call the operating system are recorded through fakes: the
``IOReport`` channel walk and the energy loop over fake ``CoreFoundation`` and
``IOReport`` objects, the ``IOHID`` die-temperature choice over a fake
``ctypes.CDLL``, ``ThermalForge`` over a fake ``thermal_status``. The only
live reads are unprivileged and read-only (``hw.model`` and other sysctls,
the ``pmgr`` P-state table, the SMC fan count and ``pmset -g batt``); they go
in ``live.json`` and the Rust side compares them only on the same Mac.

Safety: before ``mtplx`` is imported, ``HOME`` points at a fresh temporary
directory and ``MTPLX_THERMALFORGE_FORBID_LIVE=1`` is set; every subprocess
other than ``pmset -g`` and ``git rev-parse`` is refused. Nothing here writes
an SMC key, runs ``ThermalForge`` or changes a power setting.

Python 3.12+ is required (its ``sum`` of floats is compensated, which the
dual-temperature average depends on). Run from the repository root with the
MTPLX runtime venv's Python (stdlib only):

    "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" -I \\
        rust/tools/contract/overdrive/record.py

It writes one JSON file per area into ``fixtures/`` beside this script, plus
``index.json``. Floats are written as Python's ``repr`` strings (``"61.23"``,
``"nan"``) so the Rust side reads them exactly.
"""

from __future__ import annotations

import __future__
import argparse
import ast
import ctypes
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from functools import reduce
from operator import add
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SEED = 20261214

_REAL_POPEN = subprocess.Popen


def _allowed(argv: Any) -> bool:
    if isinstance(argv, (str, bytes)):
        return False
    argv = [str(arg) for arg in argv]
    if argv[:2] == ["/usr/bin/pmset", "-g"]:
        return True
    return argv[:1] == ["git"] and "rev-parse" in argv


def _guarded_popen(args: Any, *rest: Any, **kwargs: Any) -> Any:
    if not _allowed(args):
        raise RuntimeError(f"record.py refuses to run {args!r}")
    return _REAL_POPEN(args, *rest, **kwargs)


def dumps(value: Any) -> str:
    return json.dumps(value, indent=1, sort_keys=False, ensure_ascii=False, allow_nan=False)


def fl(value: Any) -> str | None:
    """A float as its ``repr`` (exact for the Rust side), ``None`` as null."""
    return None if value is None else repr(float(value))


def git_head() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True,
                              capture_output=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------------------------------------------------------------------------
# GPU P-states
# ---------------------------------------------------------------------------


def table_json(table: Any) -> dict[str, Any]:
    return {
        "pstates": [[p.index, p.freq_mhz, p.voltage_mv] for p in table.pstates],
        "floor_freq_mhz": table.floor_freq_mhz,
        "mid_freq_mhz": table.mid_freq_mhz,
        "max_freq_mhz": table.max_freq_mhz,
        "source_property": table.source_property,
        "min_freq_mhz": table.min_freq_mhz,
        "cltm_floor_freq_mhz": table.cltm_floor_freq_mhz,
        "available": table.available,
        "resolved_min_freq_mhz": table.resolved_min_freq_mhz,
        "resolved_cltm_floor_freq_mhz": table.resolved_cltm_floor_freq_mhz,
        "as_pairs": [list(pair) for pair in table.as_pairs()],
    }


def pack(entries: list[tuple[int, int]]) -> bytes:
    return b"".join(struct.pack("<II", freq, volt) for freq, volt in entries)


SENTINEL = 0xFFFFFFFF
M5_MAX = [(0, 0), (338_000_000, 600), (618_000_000, 650), (636_000_000, 655),
          (796_000_000, 700), (924_000_000, 735), (952_000_000, 745),
          (1_056_000_000, 780), (1_062_000_000, 790), (1_182_000_000, 830),
          (1_312_000_000, 880), (1_380_000_000, 920), (1_578_000_000, 990)]


def parse_cases(rng: random.Random) -> list[tuple[str, bytes, str]]:
    named = [
        ("m1_mhz_no_off", pack([(396, 400), (528, 450), (720, 500), (924, 600),
                                (1128, 700), (1278, 800)])),
        ("m5_max_hz_with_off", pack(M5_MAX)),
        ("khz", pack([(0, 0), (444_000, 600), (612_000, 650), (808_000, 700),
                      (968_000, 750), (1_110_000, 800), (1_243_000, 850),
                      (1_338_000, 900), (1_398_000, 950)])),
        ("sentinel_freq_and_volt", pack([(SENTINEL, SENTINEL), (500_000_000, SENTINEL),
                                         (700_000_000, 700), (SENTINEL, 0)])),
        ("malformed_voltage", pack([(500_000_000, 700), (900_000_000, 3001),
                                    (1_200_000_000, 800)])),
        ("voltage_3000", pack([(500_000_000, 3000), (900_000_000, 0)])),
        ("placeholder_rails", pack([(1, 400), (49, 500), (50, 600), (99, 650),
                                    (100, 700), (5000, 900), (5001, 950)])),
        ("out_of_range", pack([(6_000_000_000 & SENTINEL, 600), (99, 600),
                               (9_999_999, 700), (10_000, 650)])),
        ("rounding_ties", pack([(1_500_500, 600), (2_500_500, 700),
                                (1_234_500_000, 800), (1_235_500_000, 820)])),
        ("duplicates_keep_first_voltage", pack([(800_000_000, 700), (800_000, 900),
                                                (800, 950), (1_000_000_000, 800)])),
        ("unsorted", pack([(1_200_000_000, 900), (400_000_000, 500),
                           (800_000_000, 700), (0, 300), (600_000_000, 600)])),
        ("only_off", pack([(0, 500)])),
        ("one_state", pack([(1_000_000_000, 800)])),
        ("two_states", pack([(500_000_000, 600), (1_000_000_000, 800)])),
        ("three_states", pack([(500_000_000, 600), (750_000_000, 700),
                               (1_000_000_000, 800)])),
        ("four_states", pack([(500_000_000, 600), (600_000_000, 650),
                              (750_000_000, 700), (1_000_000_000, 800)])),
        ("five_states", pack([(500_000_000, 600), (600_000_000, 650), (636_000_000, 660),
                              (780_000_000, 700), (1_000_000_000, 800)])),
        ("unaligned", pack([(500_000_000, 600)]) + b"\x00\x00\x00\x00"),
        ("short", b"\x01\x02\x03\x04"),
        ("empty", b""),
        ("ascii_garbage", b"voltage-states9!"),
    ]
    cases = [(name, raw, "voltage-states9") for name, raw in named]
    cases.append(("m5_max_states31", pack(M5_MAX), "voltage-states31"))
    for i in range(300):
        if i % 10 == 9:
            raw = bytes(rng.randrange(256) for _ in range(rng.choice([8, 16, 24, 40, 64, 12])))
        else:
            entries: list[tuple[int, int]] = []
            if rng.random() < 0.6:
                entries.append((0, rng.choice([0, SENTINEL, rng.randint(0, 1000)])))
            for _ in range(rng.randint(0, 14)):
                mhz = rng.randint(20, 5200)
                scale = rng.choice([1, 1000, 1_000_000])
                freq = min(SENTINEL, mhz * scale + rng.choice([0, 0, rng.randint(0, scale)]))
                if rng.random() < 0.05:
                    freq = rng.choice([SENTINEL, 1, 0])
                volt = rng.randint(0, 3000)
                if rng.random() < 0.05:
                    volt = rng.choice([SENTINEL, 3001, rng.randint(3001, SENTINEL)])
                entries.append((freq, volt))
            if rng.random() < 0.3:
                rng.shuffle(entries)
            raw = pack(entries)
        cases.append((f"fuzz_{i}", raw, rng.choice(["voltage-states9", "voltage-states31"])))
    return cases


def record_pstates(od: Any, rng: random.Random) -> dict[str, Any]:
    parse = []
    for name, raw, prop in parse_cases(rng):
        table = od.parse_voltage_states_bytes(raw, source_property=prop)
        parse.append({"name": name, "hex": raw.hex(), "source_property": prop,
                      "table": table_json(table)})

    raws = [0, 1, 49, 50, 99, 100, 101, 4999, 5000, 5001, 9_999, 10_000, 99_999, 100_000,
            1_500_500, 2_500_500, 4_999_500, 5_000_500, 5_000_499, 9_999_999, 10_000_000,
            99_500_000, 100_500_000, 338_000_000, 1_234_500_000, 1_235_500_000,
            1_578_000_000, 5_000_000_000 & SENTINEL, SENTINEL - 1, SENTINEL]
    raws += [rng.randrange(SENTINEL + 1) for _ in range(200)]
    raws += [rng.randint(10_000, 6_000_000) for _ in range(100)]
    normalize = [[raw, od._normalize_freq_to_mhz(raw)] for raw in raws]

    freq_lists = [[], [500], [500, 900], [400, 800, 1200], [400, 600, 800, 1000],
                  [500, 600, 636, 780, 1000], [770, 790, 800, 1000],
                  [100, 200, 300, 770, 790, 1000],
                  [100, 200, 300, 400, 500], [1000, 1000, 1000, 1000],
                  [900, 100, 800, 200, 1000], [500, 500, 500, 600, 700],
                  [freq for _, freq in [(0, 0)]] + [338, 618, 636, 796, 924, 952, 1056, 1062,
                                                     1182, 1312, 1380, 1578]]
    for _ in range(200):
        n = rng.randint(1, 16)
        freqs = sorted(rng.sample(range(100, 5001), n))
        if rng.random() < 0.1:
            rng.shuffle(freqs)
        freq_lists.append(freqs)
    tiers = []
    for freqs in freq_lists:
        states = tuple(od.GPUPState(index=i + 1, freq_mhz=f, voltage_mv=0)
                       for i, f in enumerate(freqs))
        tiers.append({"freqs": freqs, "result": list(od._derive_frequency_tiers(states))})

    m5 = od.parse_voltage_states_bytes(pack(M5_MAX))
    names = ["OFF", "off", " Off ", "IDLE", "idle", "DOWN", "P0", "p0", "P1", "p1", "V3",
             "f10", "P12", "P13", "P99", "P-1", "P01", "P001", "1398 MHz", "1398MHZ",
             "1398.5 MHz", "1399.5 MHz", "1398.49mhz", "P3 · 636 MHz", "", "   ",
             " P2 ", " P2", "\x1cP2\x1f", "NO_CLTM", "garbage", "MHz",
             "2.5 mhz", "0 MHz", "4294967295 MHz", "GPU 900 MHz state", "P2 extra"]
    state_names = [{"table": table_json(m5), "names": [[n, m5.freq_for_state_name(n)]
                                                        for n in names]}]
    return {"parse": parse, "normalize_freq": normalize, "tiers": tiers,
            "state_names": state_names}


# ---------------------------------------------------------------------------
# GPU residency sampling
# ---------------------------------------------------------------------------


class Fn:
    """A fake C function: callable, and takes ``argtypes``/``restype``."""

    def __init__(self, impl: Callable[..., Any]) -> None:
        self.impl = impl

    def __call__(self, *args: Any) -> Any:
        return self.impl(*args)


class FakeLib:
    def __init__(self, **fns: Callable[..., Any]) -> None:
        for name, impl in fns.items():
            setattr(self, name, Fn(impl))


def fake_cf(dict_get: Callable[[Any, Any], Any]) -> FakeLib:
    return FakeLib(
        CFDictionaryGetValue=dict_get,
        CFArrayGetCount=len,
        CFArrayGetValueAtIndex=lambda arr, idx: arr[idx],
        CFRelease=lambda ref: None,
    )


def residency_names(rng: random.Random) -> list[str]:
    pool = ["OFF", "IDLE", "DOWN", "P0", "NO_CLTM", "garbage", "1200 MHz", "", " p3 ",
            "no_cltm"] + [f"P{i}" for i in range(1, 15)]
    return [rng.choice(pool) for _ in range(rng.randint(0, 12))]


def residency_value(rng: random.Random) -> int:
    return rng.choice([0, -1, -rng.randint(1, 10**6), rng.randint(1, 100),
                       rng.randint(1, 10**7), rng.randint(1, 10**10)])


def record_gpu_sampling(od: Any, rng: random.Random) -> dict[str, Any]:
    m5 = od.parse_voltage_states_bytes(pack(M5_MAX))
    small = od.parse_voltage_states_bytes(pack([(500_000_000, 600), (1_000_000_000, 800)]))
    empty = od.parse_voltage_states_bytes(b"")
    tables = {"m5": m5, "small": small, "empty": empty}

    named = [
        [],
        [["OFF", 100]],
        [["OFF", 0], ["P1", 0]],
        [["OFF", 50], ["P1", 25], ["P12", 25]],
        [["P3", 7], ["P4", 3]],
        [["P1", 1], ["P2", 1]],
        [["IDLE", 3], ["DOWN", 4], ["P0", 5]],
        [["NO_CLTM", 90], ["P3", 10]],
        [["NO_CLTM", 90], ["P3", 5], ["P5", 5]],
        [["NO_CLTM", 0], ["P3", 0]],
        [["NO_CLTM", 100]],
        [["OFF", 10], ["P2", 3], ["P3", 3], ["p3", 3]],
        [["P13", 50], ["garbage", 50]],
        [["1200 MHz", 10], ["OFF", 10]],
        [["P1", -5], ["P2", 5]],
        [["P1", 1], ["P2", 2], ["P3", 2]],
        [["NO_CLTM", 1], ["P1", 1], ["P2", 1], ["P3", 1]],
        [["NO_CLTM", 2], ["P12", 1]],
    ]
    lists = [(name, res) for name in ("m5", "small", "empty") for res in named]
    for _ in range(400):
        lists.append((rng.choice(["m5", "m5", "small"]),
                      [[n, residency_value(rng)] for n in residency_names(rng)]))
    weighted, cltm = [], []
    for table_name, res in lists:
        table = tables[table_name]
        pairs = [(n, r) for n, r in res]
        freq, ratio = od._compute_weighted_gpu_freq_mhz(pairs, table)
        weighted.append({"table": table_name, "residencies": res,
                         "result": [freq, fl(ratio)]})
        pct, label = od._compute_gpu_cltm_clamp(pairs, table)
        cltm.append({"table": table_name, "residencies": res, "result": [fl(pct), label]})

    sampler = od.IOReportGPUSampler(pstates=m5)
    sampler._channels_key = "IOReportChannels"
    sampler._py_str = lambda ref: ref or ""
    sampler._cf = fake_cf(lambda delta, key: delta.get(key))
    sampler._ior = FakeLib(
        IOReportChannelGetChannelName=lambda ch: ch["name"],
        IOReportStateGetCount=lambda ch: len(ch["states"]),
        IOReportStateGetNameForIndex=lambda ch, j: ch["states"][j][0],
        IOReportStateGetResidency=lambda ch, j: ch["states"][j][1],
    )
    channel_sets: list[list[dict[str, Any]]] = [
        [],
        [{"name": "GPUPH", "states": [["OFF", 5], ["P1", 3]]}],
        [{"name": "Other", "states": [["OFF", 5], ["P1", 3]]}],
        [{"name": "Other", "states": []}],
        [{"name": "GPU_CLTM", "states": [["NO_CLTM", 5]]}],
        [{"name": "GPUPH", "states": []}, {"name": "GPU_CLTM", "states": [["P3", 1]]}],
        [{"name": "GPU_CLTM", "states": [["P3", 1]]},
         {"name": "GPUPH", "states": [["P1", 2]]},
         {"name": "GPUPH", "states": [["P2", 9]]}],
        [{"name": "GPUPH", "states": [["P1", 2]]},
         {"name": "GPUPH", "states": [["P2", 9]]},
         {"name": "GPU_CLTM", "states": [["P3", 1]]}],
        [{"name": "Other", "states": [["P1", 1]]},
         {"name": "GPUPH", "states": [["P2", 2]]}],
        [{"name": "Other", "states": [["P1", 1]]}, {"name": "More", "states": [["P2", 2]]}],
    ]
    chan_names = ["GPUPH", "GPU_CLTM", "Other", "gpuph", "AFR"]
    for _ in range(150):
        channel_sets.append([
            {"name": rng.choice(chan_names),
             "states": [[n, residency_value(rng)] for n in residency_names(rng)]}
            for _ in range(rng.choice([0, 1, 1, 2, 3, 4]))
        ])
    channels = []
    for chans in channel_sets:
        delta = {"IOReportChannels": chans} if chans else {"IOReportChannels": None}
        gpuph, cltm_res = sampler._extract_channel_residencies_from_delta(delta)
        channels.append({"channels": chans,
                         "result": [[list(p) for p in gpuph], [list(p) for p in cltm_res]]})
    return {"tables": {name: table_json(table) for name, table in tables.items()},
            "weighted": weighted, "cltm": cltm, "channels": channels}


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------

TELEMETRY_FLOATS = ("die_temp_c", "gpu_temp_avg_c", "gpu_power_w", "soc_hotspot_temp_c",
                    "tcmb_c", "package_w")
TELEMETRY_FIELDS = ("die_temp_c", "fan_rpm", "fan_count", "fan_min_rpm", "fan_max_rpm",
                    "fan_mode", "temp_sensor", "source", "gpu_temp_avg_c", "gpu_power_w",
                    "soc_hotspot_temp_c", "soc_hotspot_sensor", "tcmb_c", "package_w")


def tele_json(t: Any) -> dict[str, Any] | None:
    if t is None:
        return None
    out = {}
    for field in TELEMETRY_FIELDS:
        value = getattr(t, field)
        out[field] = fl(value) if field in TELEMETRY_FLOATS else value
    return out


def tele(od: Any, **fields: Any) -> Any:
    base = {"die_temp_c": None, "fan_rpm": None, "fan_count": None, "fan_min_rpm": None,
            "fan_max_rpm": None, "fan_mode": None, "temp_sensor": None,
            "source": "unavailable"}
    base.update(fields)
    return od.ThermalTelemetry(**base)


def dual_json(result: tuple[Any, ...]) -> list[Any]:
    die, sensor, gpu_avg, soc, soc_sensor, tcmb = result
    return [fl(die), sensor, fl(gpu_avg), fl(soc), soc_sensor, fl(tcmb)]


def compensated_sum_case(rng: random.Random) -> list[float]:
    """Temperatures whose 2-place mean differs between Python 3.12+'s
    compensated ``sum`` and naive left-to-right addition."""
    for _ in range(200_000):
        n = rng.randint(3, 6)
        mean = rng.randint(2000, 12000) / 100 + 0.005
        noise = [rng.randint(-900, 900) / 1000 for _ in range(n - 1)]
        noise.append(-sum(noise))
        values = [mean + e for e in noise]
        if not all(5.0 <= v <= 130.0 for v in values):
            continue
        builtin = round(sum(values) / len(values), 2)
        naive = round(reduce(add, values) / len(values), 2)
        if builtin != naive:
            return values
    raise SystemExit("no compensated-sum case found")


def record_telemetry(od: Any, thermal: Any, rng: random.Random) -> dict[str, Any]:
    smc_cases = [
        ("flt ", struct.pack("<f", 61.25)), ("flt ", struct.pack("<f", -3.5)),
        ("flt ", struct.pack("<f", float("nan"))), ("flt ", struct.pack("<f", float("inf"))),
        ("flt ", b"\x00\x00\x80"), ("ioft", struct.pack("<q", 3 << 16)),
        ("ioft", struct.pack("<q", -(1 << 62))), ("ioft", struct.pack("<q", 123456789)),
        ("sp78", b"\x3c\x80"), ("sp78", b"\xff\x80"), ("sp78", b"\x80\x00"),
        ("fpe2", b"\x17\x70"), ("fpe2", b"\xff\xff"), ("ui8 ", b"\x02"), ("ui8 ", b"\xff"),
        ("ui16", b"\x01\x00"), ("ui16", b"\x01"), ("ui32", b"\x00\x00\x00\x01"),
        ("si8 ", b"\x01"), ("flag", b"\x01"), ("", b""),
    ]
    for _ in range(100):
        dtype = rng.choice(["flt ", "ioft", "sp78", "fpe2", "ui8 ", "ui16"])
        size = {"flt ": 4, "ioft": 8, "sp78": 2, "fpe2": 2, "ui8 ": 1, "ui16": 2}[dtype]
        if rng.random() < 0.1:
            size = rng.randint(0, 9)
        smc_cases.append((dtype, bytes(rng.randrange(256) for _ in range(size))))
    smc_decode = [{"dtype": d, "hex": raw.hex(), "result": fl(od._decode_smc_numeric(d, raw))}
                  for d, raw in smc_cases]

    keys = ["Tg0j", "Tg0C", "Tg1x", "Tg08", "TG0B", "Tf04", "TCMb", "Tp09", "Tp0T", "TC0P",
            "TCDX", "Ts0P", "TgXY", "Tg0", "Tg0jx", "Tp01", "TCXC", "TpZZ", "Th0x"]
    reading_sets: list[list[tuple[str, float]]] = [
        [],
        [("Tg0j", 60.0), ("Tg1x", 61.0), ("TG0B", 40.0), ("Tf04", 99.0), ("Tp09", 70.0),
         ("TCMb", 72.345), ("Tg0C", 200.0)],
        [("Tp01", 50.0), ("TC0P", 55.0), ("Tp05", 55.0)],
        [("TCMb", 72.125)], [("TCMb", 4.99), ("Tp09", 130.0)], [("Tg0j", 5.0)],
        [("TG0B", 40.0), ("Tf04", 60.0), ("Ts0P", 50.0)],
        [("Tg0j", 61.234375), ("Tg0C", 62.765625), ("Tg1x", 60.0)],
        [(f"Tg{i:02d}", v) for i, v in enumerate(compensated_sum_case(rng))],
    ]
    for _ in range(200):
        chosen = rng.sample(keys, rng.randint(0, 8))
        reading_sets.append([(k, rng.choice([round(rng.uniform(0, 140), rng.randint(0, 6)),
                                             rng.uniform(4, 131), 5.0, 130.0]))
                             for k in chosen])
    dual_temp = [{"readings": [[k, fl(v)] for k, v in readings],
                  "result": dual_json(od._extract_dual_temp_telemetry(dict(readings)))}
                 for readings in reading_sets]

    iohid = record_iohid(od, rng)
    thermalforge = record_thermalforge(od, thermal)
    merge, fan_count = record_reader_order(od)
    return {"smc_decode": smc_decode, "dual_temp": dual_temp, "iohid": iohid,
            "thermalforge": thermalforge, "merge": merge, "fan_count": fan_count}


IOKIT_PATH = "/System/Library/Frameworks/IOKit.framework/IOKit"
CF_PATH = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"


def run_iohid(od: Any, services: list[tuple[str | None, float | None]]) -> Any:
    def get_cstring(ref: Any, buf: Any, size: int, _enc: int) -> bool:
        buf.value = str(ref).encode("utf-8")[: size - 1]
        return True

    cf = FakeLib(
        CFStringCreateWithCString=lambda _a, text, _e: text.decode("utf-8"),
        CFStringGetCString=get_cstring,
        CFNumberCreate=lambda *_a: "number",
        CFDictionaryCreateMutable=lambda *_a: {"matching": True},
        CFDictionarySetValue=lambda *_a: None,
        CFArrayGetCount=len,
        CFArrayGetValueAtIndex=lambda arr, idx: arr[idx],
        CFRelease=lambda ref: None,
    )
    svc_list = [{"name": name, "value": value} for name, value in services]
    iokit = FakeLib(
        IOHIDEventSystemClientCreate=lambda _a: "client",
        IOHIDEventSystemClientSetMatching=lambda *_a: None,
        IOHIDEventSystemClientCopyServices=lambda _c: svc_list,
        IOHIDServiceClientCopyProperty=lambda svc, _k: svc["name"],
        IOHIDServiceClientCopyEvent=lambda svc, *_a: svc if svc["value"] is not None else None,
        IOHIDEventGetFloatValue=lambda ev, _field: ev["value"],
    )
    libs = {IOKIT_PATH: iokit, CF_PATH: cf}
    real_cdll = ctypes.CDLL
    ctypes.CDLL = lambda path, *a, **k: libs[path]  # type: ignore[assignment,misc]
    ctypes.c_void_p.in_dll = staticmethod(lambda _lib, _name: ctypes.c_void_p(0))  # type: ignore[attr-defined]
    try:
        return od._read_iohid_die_temp_c()
    finally:
        ctypes.CDLL = real_cdll  # type: ignore[misc]
        del ctypes.c_void_p.in_dll


def record_iohid(od: Any, rng: random.Random) -> list[dict[str, Any]]:
    nan, inf = float("nan"), float("inf")
    sets: list[list[tuple[str | None, float | None]]] = [
        [],
        [("PMU tdev1", 90.0), ("PMU tcal", 95.0), ("NAND CH0 temp", 80.0),
         ("PMU tdie3", 61.234), (None, 62.0), ("PMU tdie5", None), ("gas gauge", nan)],
        [("NAND CH0 temp", 80.0)],
        [(None, 40.0)], [("", 41.0)], [(None, 40.0), ("PMU TDIE1", 40.0)],
        [("PMU tdie1", 55.555), ("PMU tdie2", 55.555)],
        [("GPU die", 131.0), ("SOC MTR", 4.0), ("Die X", inf), ("x", -inf)],
        [("PMU TDEV", 60.0), ("PMU TCAL", 61.0)],
        [("PMU tdie1", 70.125), ("battery", 99.0)],
    ]
    names = ["PMU tdie1", "PMU tdie2", "PMU tdev3", "PMU tcal", "NAND CH0 temp",
             "gas gauge battery", "PMU2 TR1l", "SOC MTR Temp Sensor0", "GPU MTR", None, ""]
    for _ in range(100):
        sets.append([(rng.choice(names),
                      rng.choice([None, nan, inf, round(rng.uniform(0, 140), 3),
                                  rng.uniform(0, 140)]))
                     for _ in range(rng.randint(0, 8))])
    out = []
    for services in sets:
        temp, sensor = run_iohid(od, services)
        out.append({"services": [[name, fl(value)] for name, value in services],
                    "result": [fl(temp), sensor]})
    return out


def tf_status(stdout: Any, ok: Any = True, wrap: bool = True) -> dict[str, Any]:
    if not wrap:
        return {"ok": ok, "status": stdout}
    return {"ok": ok, "status": {"stdout": stdout}}


def record_thermalforge(od: Any, thermal: Any) -> list[dict[str, Any]]:
    def fan(actual: Any, lo: Any = 1350, hi: Any = 5349, mode: Any = "auto") -> dict:
        return {"index": 0, "actual_rpm": actual, "min_rpm": lo, "max_rpm": hi,
                "mode": mode, "target_rpm": 0}

    typical = {"fans": [fan(1203), fan(1250, 1400, 5000)],
               "temperatures": {"Tg0j": 61.2, "Tg0C": 62.8, "TCMb": 70.11, "Tp09": 71.5,
                                "TG0B": 30.0, "Tf04": 99.0}}
    statuses: list[dict[str, Any]] = [
        {"ok": False},
        {"ok": True},
        {"ok": True, "status": None},
        {"ok": 1, "status": {"stdout": "{}"}},
        {"ok": "", "status": {"stdout": "{}"}},
        tf_status(""),
        tf_status("[]"),
        tf_status("not json"),
        tf_status("{}"),
        tf_status("5"),
        tf_status(5),
        tf_status(["x"], wrap=False),
        tf_status("text", wrap=False),
        tf_status(json.dumps(typical)),
        tf_status(json.dumps({"fans": [fan(1200, mode="Manual")]})),
        tf_status(json.dumps({"fans": [fan(1200, mode=" System "), fan(1300, mode="DEFAULT")]})),
        tf_status(json.dumps({"fans": [fan(1200, mode=None), fan(1300, mode="")]})),
        tf_status(json.dumps({"fans": [fan(1200, mode=0), fan(1300, mode=1)]})),
        tf_status(json.dumps({"fans": [fan(1200, mode=True)]})),
        tf_status(json.dumps({"fans": [fan("1200.5", "1350.5", "5000.5"), fan("1201.5")]})),
        tf_status(json.dumps({"fans": [fan(True, False, [1]), fan(None, "abc", {"a": 1})]})),
        tf_status(json.dumps({"fans": [fan("nan")]})),
        tf_status(json.dumps({"fans": [fan(" 1_200 ", " 1e3 ", "infinity")]})),
        tf_status(json.dumps({"fans": [fan(1200), fan("inf")]})),
        tf_status('{"fans": [{"actual_rpm": 1e400}]}'),
        tf_status(json.dumps({"fans": {"actual_rpm": 1200}})),
        tf_status(json.dumps({"fans": "abc", "temperatures": {"Tp01": 50}})),
        tf_status(json.dumps({"fans": [1, "x", None, fan(1200)]})),
        tf_status(json.dumps({"fans": [], "temperatures": {"Ts0P": 40, "TG0B": 35}})),
        tf_status(json.dumps({"temperatures": {"TG0B": 35, "Tf04": 36, "TG1B": 36}})),
        tf_status(json.dumps({"temperatures": {"Tp01": "61.5", "Tp09": " 62.5 ", "Ts0P": "1_0",
                                               "Ts1P": "nan", "Ts2P": "inf", "Ts3P": True,
                                               "Ts4P": [1], "Ts5P": None, "Ts6P": "x"}})),
        tf_status(json.dumps({"temperatures": [["Tp01", 50]]})),
        tf_status(json.dumps({"temperatures": {"Tp01": 50, "Tp09": 55}, "fans": None})),
        tf_status('{"temperatures": {"Tp01": 50, "Tp09": 55, "Tp01": 60}}'),
        tf_status(json.dumps({"temperatures": {"Tp01": 55.0, "TC0P": 55.0, "Ts0P": 56.0}})),
        tf_status(json.dumps({"fans": [fan(1200), fan(1201)],
                              "temperatures": {"Tg0j": 4.0, "Ts0P": 131.0}})),
        tf_status(json.dumps({"fans": [fan(-5, -1, 0)],
                              "temperatures": {"Tg0j": 61.125, "Tg0C": 61.135}})),
    ]
    real_status = thermal.thermal_status
    real_forbidden = thermal.is_live_thermalforge_forbidden
    out = []
    try:
        for status in statuses:
            thermal.thermal_status = lambda status=status: status
            thermal.is_live_thermalforge_forbidden = lambda env=None: False
            od._THERMALFORGE_NEGATIVE_UNTIL = 0.0
            result = od._read_thermalforge_telemetry()
            negative = od._THERMALFORGE_NEGATIVE_UNTIL > 0.0
            out.append({"status": status, "result": tele_json(result), "negative": negative})
    finally:
        thermal.thermal_status = real_status
        thermal.is_live_thermalforge_forbidden = real_forbidden
        od._THERMALFORGE_NEGATIVE_UNTIL = 0.0
    return out


def record_reader_order(od: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    smc_options = {
        "none": None,
        "die": tele(od, die_temp_c=60.5, fan_rpm=1800, fan_count=2, fan_min_rpm=1350,
                    fan_max_rpm=5349, fan_mode="auto", temp_sensor="Tg_avg",
                    source="applesmc", gpu_temp_avg_c=60.5, soc_hotspot_temp_c=65.0,
                    soc_hotspot_sensor="TCMb", tcmb_c=65.0),
        "fans_only": tele(od, fan_rpm=1800, fan_count=2, fan_min_rpm=1350,
                          fan_max_rpm=5349, fan_mode="manual", source="applesmc"),
        "fanless": tele(od, fan_rpm=0, fan_count=0, temp_sensor="", source="applesmc",
                        soc_hotspot_sensor="", soc_hotspot_temp_c=50.0, tcmb_c=49.0),
        "no_fan_count": tele(od, source="applesmc"),
    }
    tf_options = {
        "none": None,
        "die": tele(od, die_temp_c=70.0, fan_rpm=1000, fan_count=3, fan_mode="manual",
                    temp_sensor="Tg_avg", source="thermalforge", gpu_temp_avg_c=70.0),
        "die_blank_sensor": tele(od, die_temp_c=71.0, temp_sensor="", source="thermalforge",
                                 soc_hotspot_sensor=""),
        "rpm_only": tele(od, fan_rpm=900, fan_count=1, fan_min_rpm=800, fan_max_rpm=4000,
                         source="thermalforge"),
        "neither": tele(od, fan_count=1, source="thermalforge"),
    }
    hid_options = {"none": (None, None), "die": (55.5, "PMU tdie1")}
    real = (od._read_applesmc_telemetry, od._read_thermalforge_telemetry,
            od._read_iohid_die_temp_c)
    merge, fan_count = [], []
    try:
        for allow in (True, False):
            for smc_name, smc in smc_options.items():
                for tf_name, tf in tf_options.items():
                    calls: list[str] = []

                    def smc_fn(smc: Any = smc) -> Any:
                        calls.append("applesmc")
                        return smc

                    def tf_fn(tf: Any = tf) -> Any:
                        calls.append("thermalforge")
                        return tf

                    od._read_applesmc_telemetry = smc_fn
                    od._read_thermalforge_telemetry = tf_fn
                    for hid_name, hid in hid_options.items():
                        def hid_fn(hid: Any = hid) -> Any:
                            calls.append("iohid")
                            return hid

                        od._read_iohid_die_temp_c = hid_fn
                        calls.clear()
                        result = od.read_thermal_telemetry(allow_subprocess=allow)
                        merge.append({"allow_subprocess": allow, "applesmc": tele_json(smc),
                                      "thermalforge": tele_json(tf),
                                      "iohid": [fl(hid[0]), hid[1]], "calls": list(calls),
                                      "result": tele_json(result),
                                      "names": [smc_name, tf_name, hid_name]})
                    calls.clear()
                    count = od.detect_fan_count(allow_subprocess=allow)
                    fan_count.append({"allow_subprocess": allow, "applesmc": tele_json(smc),
                                      "thermalforge": tele_json(tf), "calls": list(calls),
                                      "result": count})
    finally:
        (od._read_applesmc_telemetry, od._read_thermalforge_telemetry,
         od._read_iohid_die_temp_c) = real
    return merge, fan_count


# ---------------------------------------------------------------------------
# Machine
# ---------------------------------------------------------------------------

PMSET_CUSTOM = """Battery Power:
 Sleep On Power Button 1
 lowpowermode         1
 powermode            1
 standby              1
AC Power:
 Sleep On Power Button 1
 lowpowermode         0
 powermode            2
 standby              1
"""


def record_machine(od: Any) -> dict[str, Any]:
    texts = [
        PMSET_CUSTOM,
        PMSET_CUSTOM.replace("\n", "\r\n"),
        PMSET_CUSTOM.replace("AC Power:", "AC Power (charger):").replace("Battery", "battery"),
        "AC Power:\n powermode 0\n",
        "AC Power:\n powermode\n powermode 1\n",
        "AC Power:\n Powermode 1\n powermode 2\n",
        "AC Power:\n powermode x\nBattery Power:\n powermode 1\n",
        "Battery Power:\n powermode x\nAC Power:\n powermode 1\n",
        "AC Power:\n powermode 0x2\n",
        "AC Power:\n powermode +2\n",
        "AC Power:\n powermode -1\n",
        "AC Power:\n powermode 1_0\n",
        "AC Power:\n powermode 007 extra\n",
        "AC Power:\x0b powermode 1\x1c",
        "powermode 1\nAC Power:\n",
        "System-wide power settings:\n powermode 1\nAC Power:\n powermode 2\n",
        "AC Power:\n powermode 1\nAC Power:\n powermode 2\n",
        "AC Power:\nUPS Power:\n powermode 2\n",
        "  AC Power:   \n\tpowermode\t2\t\n",
        "ac power:\n powermode 2\n",
        "AC Powerful:\n powermode 2\n",
        "",
        "\n\n",
        "AC Power:",
        "Currently in use:\n powermode 1\n",
    ]
    pmset = [{"text": text, "ac": od.parse_pmset_ac_powermode(text),
              "battery": od.parse_pmset_battery_powermode(text)} for text in texts]
    grid = [None, -1, 0, 1, 2, 3]
    decode = [{"low": low, "high": high,
               "result": od._decode_iokit_pm_section_powermode(low, high)}
              for low in grid for high in grid]

    models = (sorted(od._MACBOOK_AIR_MODELS) + sorted(od._MACBOOK_PRO_MODELS)
              + sorted(od._DESKTOP_MODELS)
              + [f"{p}99,1" for p in (od._MACBOOK_AIR_MODEL_PREFIXES
                                      + od._MACBOOK_PRO_MODEL_PREFIXES
                                      + od._DESKTOP_MODEL_PREFIXES)]
              + [" Mac17,7 ", "\tMac14,2\n", "mac17,7", "Mac17,77", "Mac99,1", "",
                 "MacBookAi", "iMac", "Macmini9,1"])
    chassis = []
    for model in models:
        chassis.append({"platform": "darwin", "hw_model": model, "has_battery": None,
                        "fan_count": None, "allow_subprocess": False})
    for model in ("Mac99,1", "", "Mac17,7"):
        for battery in (True, False):
            for fans in (None, 0, 1, 2) if not battery else (0, 1, 2, -1):
                chassis.append({"platform": "darwin", "hw_model": model,
                                "has_battery": battery, "fan_count": fans,
                                "allow_subprocess": True})
    chassis.append({"platform": "linux", "hw_model": "Mac17,7", "has_battery": True,
                    "fan_count": 2, "allow_subprocess": True})
    chassis.append({"platform": "win32", "hw_model": None, "has_battery": None,
                    "fan_count": None, "allow_subprocess": True})
    chassis.append({"platform": None, "hw_model": "Mac99,1", "has_battery": False,
                    "fan_count": None, "allow_subprocess": True})
    for case in chassis:
        case["result"] = od.detect_chassis_class(
            platform=case["platform"], hw_model=case["hw_model"],
            has_battery=case["has_battery"], fan_count=case["fan_count"],
            allow_subprocess=case["allow_subprocess"])
    return {"pmset": pmset, "iokit_pm_decode": decode, "chassis": chassis}


# ---------------------------------------------------------------------------
# Thermal pressure
# ---------------------------------------------------------------------------


def scripted(values: list[Any]) -> Callable[[], Any]:
    it = {"i": 0}

    def next_value() -> Any:
        value = values[min(it["i"], len(values) - 1)]
        it["i"] += 1
        return value

    return next_value


def record_thermal_pressure(tp: Any) -> dict[str, Any]:
    level_names = [[n, tp.level_name(n)] for n in (-2, -1, 0, 1, 2, 3, 4, 5, 7, 2**40)]
    throttling = [[name, tp.is_throttling(name)] for name in
                  ("nominal", "moderate", "heavy", "trapping", "sleeping", "unavailable",
                   "Heavy", "level_5", "", None)]
    seconds = [[value, fl(tp._seconds(value))] for value in
               (None, 1, 1.5, "2.5", " 3 ", "1_0", "x", "", [1], {"a": 1}, True, False,
                "inf", "-1e3")]

    scenarios = [
        {"name": "changes_and_errors", "reader": True, "history": 512, "interval_s": 2.0,
         "reads": [0, 0, 2, {"error": "boom"}, 1, 1, 3, 0],
         "clock": [1.0, 2.0, 3.0, 5.0, 9.0, 11.0, 12.5, 20.0, 25.0, 30.0]},
        {"name": "history_window", "reader": True, "history": 2, "interval_s": 0.5,
         "reads": [3, 0, 1, 4],
         "clock": [1.0, 2.0, 3.0, 4.0, 4.5]},
        {"name": "history_zero", "reader": True, "history": 0, "interval_s": 2.0,
         "reads": [2, 1], "clock": [1.0, 2.0, 3.0]},
        {"name": "unknown_levels", "reader": True, "history": 512, "interval_s": 2.0,
         "reads": [5, -1, 9, 4], "clock": [1.0, 2.0, 3.0, 4.0, 3.0]},
        {"name": "errors_first", "reader": True, "history": 512, "interval_s": 2.0,
         "reads": [{"error": "notify_get_state returned 1"}, {"error": "again"}, 0],
         "clock": [10.0, 10.25]},
        {"name": "no_reader", "reader": False, "history": 512, "interval_s": 2.0,
         "reads": [], "clock": [1.0]},
    ]
    ops: list[dict[str, Any]] = []
    for since in (None, 0.0, 1.0, 1.5, 2.0, 3.0, 4.0, 9.0, 100.0, "2.5", "x"):
        for now in (None, 1.0, 2.0, 3.0, 4.5, 9.0, 12.5):
            ops.append({"op": "worst", "since": since, "now": now})
    for since in (None, 1.0, 2.5, "2.5", "x", 9.0):
        for ttft in (None, -1.0, 0.0, 0.5, 2.0, 10.0, "1.5", "x"):
            ops.append({"op": "prefill", "since": since, "ttft": ttft})
            ops.append({"op": "receipt", "since": since, "ttft": ttft})

    out = []
    for spec in scenarios:
        reads = list(spec["reads"])
        state = {"i": 0}

        def reader(reads: list[Any] = reads, state: dict[str, int] = state) -> int:
            value = reads[min(state["i"], len(reads) - 1)]
            state["i"] += 1
            if isinstance(value, dict):
                raise OSError(value["error"])
            return value

        sampler = tp.ThermalPressureSampler(
            reader if spec["reader"] else None, interval_s=spec["interval_s"],
            clock=scripted(spec["clock"]), history=spec["history"])
        steps: list[dict[str, Any]] = []
        steps.append({"op": "current", "result": sampler.current()})
        for _ in range(len(reads) or 1):
            name = sampler.sample_once()
            steps.append({"op": "sample", "result": name, "current": sampler.current(),
                          "read_errors": sampler.read_errors,
                          "last_error": sampler.last_error})
        steps.append({"op": "health", "result": json.loads(json.dumps(
            {k: (fl(v) if k in ("sampled_age_s", "interval_s") else v)
             for k, v in sampler.health_payload().items()}))})
        tp._process_sampler = sampler
        for op in ops:
            if op["op"] == "worst":
                # Python's own callers pass seconds; `_seconds` turns the
                # string cases into what a caller would have passed.
                result = sampler.worst_since(tp._seconds(op["since"]), op["now"])
                steps.append({**op, "now": fl(op["now"]), "result": result})
            elif op["op"] == "prefill":
                result = tp.prefill_level(op["since"], op["ttft"])
                steps.append({**op, "result": result})
            else:
                result = tp.receipt_fields(op["since"], op["ttft"])
                steps.append({**op, "result": result})
        tp._process_sampler = None
        none_receipt = tp.receipt_fields(1.0, 2.0)
        none_prefill = tp.prefill_level(1.0, 2.0)
        out.append({**spec, "steps": steps, "no_sampler": {"receipt": none_receipt,
                                                            "prefill": none_prefill}})
    return {"level_name": level_names, "is_throttling": throttling, "seconds": seconds,
            "samplers": out}


# ---------------------------------------------------------------------------
# Energy
# ---------------------------------------------------------------------------


def load_energy_classes() -> dict[str, Any]:
    path = REPO / "mtplx" / "server" / "openai.py"
    source = path.read_text()
    tree = ast.parse(source)
    wanted_classes = {"_IOReportEnergySampler", "_IOReportLivePowerReader"}
    wanted_names = {"_IOREPORT_ENERGY_CHANNELS", "_IOREPORT_UNIT_SCALES"}
    pieces = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in wanted_classes:
            pieces.append(ast.get_source_segment(source, node))
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in wanted_names for t in node.targets
        ):
            pieces.append(ast.get_source_segment(source, node))
    if len(pieces) != 4:
        raise SystemExit(f"expected 4 energy definitions in {path}, found {len(pieces)}")
    namespace: dict[str, Any] = {"Any": Any, "Callable": Callable, "Lock": threading.Lock,
                                 "sys": sys, "time": time}
    code = compile("\n\n".join(pieces), str(path), "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, namespace)  # noqa: S102  (MTPLX's own source, read from the repo)
    return namespace


def record_energy(ns: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    def channel(name: str, unit: str, value: int) -> dict[str, Any]:
        return {"name": name, "unit": unit, "value": value}

    sequences = [
        [[channel("CPU Energy", "mJ", 1500), channel("GPU Energy", "mJ", 2000)],
         [channel("GPU Energy", " nJ ", 3), channel("ANE0", "uJ", 7),
          channel("DRAM0", "J", 2), channel("GPU0", "mJ", 999), channel("EACC_CPU", "mJ", 9)],
         [channel("GPU Energy", "kJ", 5), channel("CPU Energy", "mJ", -5),
          channel("GPU Energy", "mJ", 0)],
         [],
         [channel("CPU Energy", "", 5), channel("cpu energy", "mJ", 5)]],
    ]
    names = ["CPU Energy", "GPU Energy", "ANE0", "DRAM0", "GPU0", "EACC_CPU", "PCPU0"]
    units = ["nJ", "uJ", "mJ", "J", " mJ", "mJ ", "kJ", "", "MJ"]
    for _ in range(30):
        sequences.append([
            [channel(rng.choice(names), rng.choice(units),
                     rng.choice([0, -rng.randint(1, 1000), rng.randint(1, 10**6),
                                 rng.randint(1, 10**12)]))
             for _ in range(rng.randint(0, 8))]
            for _ in range(rng.randint(1, 6))
        ])

    totals = []
    for deltas in sequences:
        sampler = ns["_IOReportEnergySampler"]()
        sampler._initialized = True
        sampler._available = True
        sampler._sub, sampler._sub_channels, sampler._prev_sample = "sub", "channels", "s0"
        sampler._channels_key = "IOReportChannels"
        sampler._py_str = lambda ref: ref or ""
        queue = list(deltas)
        sampler._cf = fake_cf(lambda delta, key: delta.get(key))
        sampler._ior = FakeLib(
            IOReportCreateSamples=lambda *_a: "sample",
            IOReportCreateSamplesDelta=lambda *_a, q=queue: {"IOReportChannels": q.pop(0)},
            IOReportChannelGetChannelName=lambda ch: ch["name"],
            IOReportChannelGetUnitLabel=lambda ch: ch["unit"],
            IOReportSimpleGetIntegerValue=lambda ch, _i: ch["value"],
        )
        results = []
        for _ in deltas:
            ok, gpu_j, pkg_j = sampler.sample_cumulative_breakdown()
            results.append([ok, fl(gpu_j), fl(pkg_j)])
        totals.append({"deltas": deltas, "results": results})

    reader_cases = [
        {"min_window_s": 0.05, "steps": [
            (0.0, "gpu", (True, 1.0, 2.0)), (0.02, "pkg", (True, 1.5, 2.5)),
            (0.10, "gpu", (True, 3.0, 9.0)), (0.12, "pkg", None), (0.20, "pkg", (True, 2.0, 9.5)),
            (0.30, "gpu", (False, None, None)), (0.40, "gpu", (True, None, 1.0)),
            (1.40, "pkg", (True, 4.123456, 20.0))]},
        {"min_window_s": 0.0, "steps": [
            (5.0, "gpu", (True, 0.0, 0.0)), (5.005, "gpu", (True, 1.0, 1.0)),
            (5.01, "pkg", (True, 1.0, 1.0)), (5.02, "gpu", (True, 1.004999, 1.005))]},
        {"min_window_s": 1.0, "steps": [
            (0.0, "pkg", (False, None, None)), (0.5, "pkg", (True, 10.0, 20.0)),
            (1.0, "pkg", (True, 11.0, 21.0)), (1.6, "gpu", (True, 12.0, 23.0)),
            (2.0, "gpu", (True, 12.5, 23.0)), (2.7, "pkg", (True, 12.5, 22.0))]},
    ]
    for _ in range(20):
        t, gpu, pkg = 0.0, 0.0, 0.0
        steps = []
        for _ in range(rng.randint(2, 10)):
            t += rng.choice([0.0, 0.005, 0.03, 0.05, 0.1, 0.37, 1.0])
            gpu += rng.uniform(-0.5, 30.0)
            pkg += rng.uniform(-0.5, 60.0)
            sample = rng.choice([(True, round(gpu, 6), round(pkg, 6))] * 4
                                + [(False, None, None), (True, None, round(pkg, 6))])
            steps.append((round(t, 6), rng.choice(["gpu", "pkg"]), sample))
        reader_cases.append({"min_window_s": rng.choice([0.05, 0.01, 0.2]), "steps": steps})

    reader = []
    for case in reader_cases:
        samples = [s for _, _, s in case["steps"] if s is not None]
        sampler = type("Sampler", (), {})()
        calls = {"n": 0}

        def breakdown(samples: list[Any] = samples, calls: dict[str, int] = calls) -> Any:
            value = samples[min(calls["n"], len(samples) - 1)]
            calls["n"] += 1
            return value

        sampler.sample_cumulative_breakdown = breakdown
        clock = {"t": 0.0}
        power = ns["_IOReportLivePowerReader"](sampler, clock=lambda clock=clock: clock["t"],
                                               min_window_s=case["min_window_s"])
        steps = []
        for t, op, _ in case["steps"]:
            clock["t"] = t
            value = power.read_gpu_w() if op == "gpu" else power.read_package_w()
            steps.append({"clock": fl(t), "op": op, "result": fl(value),
                          "sampler_calls": calls["n"]})
        reader.append({"min_window_s": fl(case["min_window_s"]),
                       "samples": [[ok, fl(g), fl(p)] for ok, g, p in samples],
                       "steps": steps})
    return {"totals": totals, "reader": reader}


# ---------------------------------------------------------------------------
# Live, read-only
# ---------------------------------------------------------------------------


def record_live(od: Any) -> dict[str, Any]:
    sysctls = ["hw.model", "hw.machine", "kern.ostype", "machdep.cpu.brand_string",
               "mtplx.no.such.sysctl"]
    return {
        "platform": sys.platform,
        "hw_model": od._read_hw_model(allow_subprocess=False),
        "sysctl": [[name, od._sysctlbyname_str(name)] for name in sysctls],
        "pstates": table_json(od.discover_gpu_pstates(allow_subprocess=False)),
        "fan_count": od.detect_fan_count(allow_subprocess=False),
        "chassis": od.detect_chassis_class(allow_subprocess=False),
        "has_battery": od._read_has_internal_battery(allow_subprocess=True),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE / "fixtures")
    args = parser.parse_args()
    if sys.version_info < (3, 12):
        raise SystemExit("record with Python 3.12+ (its float sum is compensated)")
    head = git_head()
    home = Path(tempfile.mkdtemp(prefix="mtplx-overdrive-record-"))
    os.environ["HOME"] = str(home)
    os.environ["MTPLX_THERMALFORGE_FORBID_LIVE"] = "1"
    subprocess.Popen = _guarded_popen  # type: ignore[misc]
    sys.path.insert(0, str(REPO))
    try:
        import mtplx.overdrive as od  # noqa: PLC0415  (HOME and the guard must be set first)
        import mtplx.thermal as thermal  # noqa: PLC0415
        import mtplx.thermal_pressure as tp  # noqa: PLC0415

        rng = random.Random(SEED)
        files = {
            "pstates": record_pstates(od, rng),
            "gpu_sampling": record_gpu_sampling(od, rng),
            "telemetry": record_telemetry(od, thermal, rng),
            "machine": record_machine(od),
            "thermal_pressure": record_thermal_pressure(tp),
            "energy": record_energy(load_energy_classes(), rng),
            "live": record_live(od),
        }
        args.out.mkdir(parents=True, exist_ok=True)
        for name, payload in files.items():
            (args.out / f"{name}.json").write_text(dumps(payload) + "\n")
            print(f"recorded {name}", file=sys.stderr)
        (args.out / "index.json").write_text(dumps({
            "python_commit": head,
            "python_version": sys.version.split()[0],
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files": list(files),
        }) + "\n")
    finally:
        subprocess.Popen = _REAL_POPEN  # type: ignore[misc]
        shutil.rmtree(home, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
