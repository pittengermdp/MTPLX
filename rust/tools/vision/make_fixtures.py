#!/usr/bin/env python3
"""Write the mtplx-vision test fixtures from this checkout's Python runtime.

Every file under ``--out`` is the output of the Python oracle named by the
ticket: this script only CALLS the functions in ``mtplx.vision`` and
``mtplx.server.openai`` (it never re-implements them) and writes their
results. Run it from the repository root::

    PYTHONPATH=$PWD "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" \
        -B rust/tools/vision/make_fixtures.py \
        --out rust/crates/mtplx-vision/tests/fixtures

Re-runnable: ``--out`` is deleted and recreated on every run, and two runs
give byte-identical files because every random byte comes from one seeded
generator (SEED) drawn in a fixed order.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from mtplx.server.openai import (
    _expand_image_pads,
    _expanded_position,
    _image_content_digest,
)
from mtplx.vision.mrope import build_mrope_positions
from mtplx.vision.processing import (
    _resolve_pixel_bounds,
    decode_image,
    image_pad_token_count,
    preprocess_images,
    smart_resize,
)
from mtplx.vision.splice import (
    VisionSplice,
    clamp_matched_outside_image_spans,
    image_key_runs,
    image_safe_restore_len,
    unkeyed_ids,
    vision_bank_key_ids,
    vision_image_spans,
)

# The pack's ids (ticket, Specification preamble).
IMAGE_PAD_TOKEN_ID = 248056
VIDEO_TOKEN_ID = 248057
VISION_START_TOKEN_ID = 248053
VISION_END_TOKEN_ID = 248054
SPATIAL_MERGE_SIZE = 2

# Anti-criterion: no fixture file may exceed this many bytes.
MAX_FIXTURE_BYTES = 400_000

# Every deterministic random byte in the fixtures comes from this seed.
SEED = 20261214

# The pack's preprocessor config, verbatim (ticket, Specification item 3).
PACK_CONFIG = {
    "size": {"longest_edge": 16777216, "shortest_edge": 65536},
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
}


def write_json(path: Path, obj: object) -> None:
    """The ticket's JSON shape: indent=1, sorted keys, trailing newline."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=1, sort_keys=True)
        handle.write("\n")


def noise_image(width: int, height: int, rng: np.random.Generator) -> Image.Image:
    """A deterministic noise picture: uint8 RGB, row-major."""
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def smooth_image(width: int, height: int) -> Image.Image:
    """The ticket's smooth gradient picture: h rows, w columns, uint8 RGB."""
    y, x = np.mgrid[0:height, 0:width]
    r = (128 + 100 * np.sin(x / 17) * np.cos(y / 23)).astype(np.uint8)
    g = (x * 255) // max(width - 1, 1)
    b = (y * 255) // max(height - 1, 1)
    arr = np.stack((r, g, b), axis=-1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


# Section 1: resample — BICUBIC resize cases (name, kind, in_w, in_h, out_w,
# out_h), each written as an input ``.rgb`` and an output ``.rgb``.
RESAMPLE_CASES = [
    ("down2x", "noise", 64, 48, 32, 24),
    ("down_frac", "noise", 64, 48, 37, 29),
    ("up_smooth", "smooth", 50, 30, 128, 96),
    ("h_only", "noise", 31, 17, 64, 17),
    ("v_only", "noise", 31, 17, 31, 40),
    ("down_wide", "smooth", 200, 150, 33, 25),
    ("up_tiny", "noise", 7, 5, 32, 32),
    ("row", "noise", 100, 1, 40, 1),
    ("column", "noise", 1, 100, 1, 33),
]


def write_resample(directory: Path, rng: np.random.Generator) -> None:
    cases = []
    for name, kind, in_w, in_h, out_w, out_h in RESAMPLE_CASES:
        if kind == "noise":
            image = noise_image(in_w, in_h, rng)
        else:
            image = smooth_image(in_w, in_h)
        data = image.tobytes()
        input_path = directory / f"{name}_in.rgb"
        output_path = directory / f"{name}_out.rgb"
        input_path.write_bytes(data)
        resized = Image.frombytes("RGB", (in_w, in_h), data).resize(
            (out_w, out_h), resample=Image.BICUBIC
        )
        output_path.write_bytes(resized.tobytes())
        cases.append(
            {
                "name": name,
                "in_w": in_w,
                "in_h": in_h,
                "out_w": out_w,
                "out_h": out_h,
                "input": input_path.name,
                "output": output_path.name,
            }
        )
    write_json(directory / "cases.json", cases)


# Section 2: preprocess/smart_resize.json — every (height, width) pair from
# the dimension list in both orders, under two bound sets, plus the four
# extreme pairs; ``result`` is null when smart_resize raises ValueError.
SMART_RESIZE_DIMS = [
    16, 31, 32, 48, 80, 112, 240, 336, 480, 481, 1000, 1080, 1500, 1920, 4000, 8000,
]
SMART_RESIZE_EXTRAS = [(1, 201), (201, 1), (1, 200), (48, 9601)]


def _smart_resize_case(
    height: int, width: int, min_pixels: int, max_pixels: int
) -> dict:
    try:
        result = smart_resize(height, width, 32, min_pixels, max_pixels)
    except ValueError:
        result = None
    return {
        "height": height,
        "width": width,
        "factor": 32,
        "min_pixels": min_pixels,
        "max_pixels": max_pixels,
        "result": None if result is None else list(result),
    }


def write_smart_resize(directory: Path) -> None:
    cases = []
    for min_pixels, max_pixels in ((65536, 16777216), (1024, 16384)):
        for height in SMART_RESIZE_DIMS:
            for width in SMART_RESIZE_DIMS:
                cases.append(_smart_resize_case(height, width, min_pixels, max_pixels))
    for height, width in SMART_RESIZE_EXTRAS:
        cases.append(_smart_resize_case(height, width, 65536, 16777216))
    write_json(directory / "smart_resize.json", cases)


# Section 3: preprocess/bounds.json — _resolve_pixel_bounds over the five
# configs, the last one the pack's config verbatim (PACK_CONFIG).
def write_bounds(directory: Path) -> None:
    configs = [
        {},
        {"size": {"shortest_edge": 1024, "longest_edge": 16384}},
        {"min_pixels": 4096, "max_pixels": 65536},
        {
            "size": {"shortest_edge": 1024, "longest_edge": 16384},
            "min_pixels": 2048,
            "max_pixels": 8192,
        },
        PACK_CONFIG,
    ]
    cases = []
    for config in configs:
        min_pixels, max_pixels = _resolve_pixel_bounds(config)
        cases.append(
            {"config": config, "min_pixels": min_pixels, "max_pixels": max_pixels}
        )
    write_json(directory / "bounds.json", cases)


# Section 4: preprocess/cases.json — preprocess_images over six pictures.
SIZE_CONFIG = {"size": {"shortest_edge": 1024, "longest_edge": 16384}}


def write_preprocess(directory: Path, rng: np.random.Generator) -> None:
    clip_mean_config = {
        "size": {"shortest_edge": 1024, "longest_edge": 16384},
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
    }
    raw_config = {
        "size": {"shortest_edge": 1024, "longest_edge": 16384},
        "do_rescale": False,
        "do_normalize": False,
    }
    specs = [
        ("tiny", "noise", 70, 45, SIZE_CONFIG),
        ("exact", "noise", 64, 96, SIZE_CONFIG),
        ("clip_mean", "smooth", 70, 45, clip_mean_config),
        ("raw", "noise", 64, 64, raw_config),
        ("pack", "smooth", 300, 200, PACK_CONFIG),
        ("pack_wide", "noise", 1000, 120, PACK_CONFIG),
    ]
    cases = []
    for name, kind, in_w, in_h, config in specs:
        if kind == "noise":
            image = noise_image(in_w, in_h, rng)
        else:
            image = smooth_image(in_w, in_h)
        input_path = directory / f"{name}.rgb"
        input_path.write_bytes(image.tobytes())

        min_pixels, max_pixels = _resolve_pixel_bounds(config)
        factor = int(config.get("patch_size", 16)) * int(config.get("merge_size", 2))
        resized_h, resized_w = smart_resize(in_h, in_w, factor, min_pixels, max_pixels)

        pixel_values, grid_thw = preprocess_images([image], config)
        grid = grid_thw[0]
        array = np.array(pixel_values)
        rows, cols = array.shape
        data = np.asarray(array, dtype="<f4").tobytes()
        patches_sha256 = hashlib.sha256(data).hexdigest()
        patches_name = None
        if len(data) <= MAX_FIXTURE_BYTES:
            patches_name = f"{name}.f32"
            (directory / patches_name).write_bytes(data)

        cases.append(
            {
                "name": name,
                "input": input_path.name,
                "in_w": in_w,
                "in_h": in_h,
                "config": config,
                "resized": [resized_w, resized_h],
                "grid": list(grid),
                "pad_count": image_pad_token_count(grid),
                "rows": int(rows),
                "cols": int(cols),
                "patches": patches_name,
                "patches_sha256": patches_sha256,
            }
        )
    write_json(directory / "cases.json", cases)


# Section 5: mrope/cases.json — build_mrope_positions over eleven prompts.

def _image_block(t: int, h: int, w: int) -> list[int]:
    """One image in prompt ids: vision start, its expanded pads, vision end.

    The LLM sees ``t * (h // merge) * (w // merge)`` pad tokens for the raw
    (t, h, w) patch grid.
    """
    pads = t * (h // SPATIAL_MERGE_SIZE) * (w // SPATIAL_MERGE_SIZE)
    return (
        [VISION_START_TOKEN_ID]
        + [IMAGE_PAD_TOKEN_ID] * pads
        + [VISION_END_TOKEN_ID]
    )


def _text_run(count: int, state: list[int]) -> list[int]:
    """``count`` small text ids from a per-case counter held in ``state``."""
    ids = list(range(state[0], state[0] + count))
    state[0] += count
    return ids


def _mrope_case(
    name: str,
    ids: list[int],
    image_grids: list[tuple[int, int, int]],
    start_pos: int,
) -> dict:
    built = build_mrope_positions(
        ids,
        image_token_id=IMAGE_PAD_TOKEN_ID,
        image_grids=image_grids,
        spatial_merge_size=SPATIAL_MERGE_SIZE,
        video_token_id=VIDEO_TOKEN_ID,
        start_pos=start_pos,
    )
    if built is None:
        table = None
        delta = None
    else:
        table_np, delta = built
        table = table_np.tolist()
    return {
        "name": name,
        "ids": ids,
        "image_token_id": IMAGE_PAD_TOKEN_ID,
        "image_grids": [list(grid) for grid in image_grids],
        "spatial_merge_size": SPATIAL_MERGE_SIZE,
        "video_token_id": VIDEO_TOKEN_ID,
        "start_pos": start_pos,
        "table": table,
        "delta": delta,
    }


def write_mrope(directory: Path) -> None:
    # `text`: ids 1..20, no grids.
    plain = list(range(1, 21))

    # `one`: 5 text, image (1, 4, 6), 4 text.
    state = [0]
    one = _text_run(5, state) + _image_block(1, 4, 6) + _text_run(4, state)

    # `two`: 3 text, image (1, 4, 4), 2 text, image (1, 8, 2), 3 text.
    state = [0]
    two = (
        _text_run(3, state)
        + _image_block(1, 4, 4)
        + _text_run(2, state)
        + _image_block(1, 8, 2)
        + _text_run(3, state)
    )

    # `first`: image (1, 6, 4) at the start, 3 text.
    state = [0]
    first = _image_block(1, 6, 4) + _text_run(3, state)

    # `last`: 4 text, image (1, 4, 4) at the end, no text after vision_end.
    state = [0]
    last = _text_run(4, state) + _image_block(1, 4, 4)

    # `big`: 2 text, image (1, 64, 48), 2 text.
    state = [0]
    big = _text_run(2, state) + _image_block(1, 64, 48) + _text_run(2, state)

    # `extra_pads`: case `one` with one more image pad appended at the end.
    extra_pads = one + [IMAGE_PAD_TOKEN_ID]

    # `short_block`: case `one` with one pad removed.
    short_block = list(one)
    short_block.pop(short_block.index(IMAGE_PAD_TOKEN_ID))

    # `no_pads`: 5 text but a grid is supplied.
    state = [0]
    no_pads = _text_run(5, state)

    # `video_pad`: case `one` with a video pad after the first text id.
    video_pad = list(one)
    video_pad.insert(1, VIDEO_TOKEN_ID)

    cases = [
        _mrope_case("text", plain, [], 0),
        _mrope_case("one", one, [(1, 4, 6)], 0),
        _mrope_case("two", two, [(1, 4, 4), (1, 8, 2)], 0),
        _mrope_case("first", first, [(1, 6, 4)], 0),
        _mrope_case("last", last, [(1, 4, 4)], 0),
        _mrope_case("start100", one, [(1, 4, 6)], 100),
        _mrope_case("big", big, [(1, 64, 48)], 0),
        _mrope_case("extra_pads", extra_pads, [(1, 4, 6)], 0),
        _mrope_case("short_block", short_block, [(1, 4, 6)], 0),
        _mrope_case("no_pads", no_pads, [(1, 4, 4)], 0),
        _mrope_case("video_pad", video_pad, [(1, 4, 6)], 0),
    ]
    write_json(directory / "cases.json", cases)


# Section 6: keys/cases.json — the token-keying view (mtplx.vision.splice)
# and the openai prompt helpers over it.

def _key_splice(
    digests: list[int],
    pad_counts: list[int],
    grids: list[tuple[int, int, int]],
    scheme: str,
) -> VisionSplice:
    """The ticket's VisionSplice construction: ``mrope_delta`` -3 selects the
    qwen4_mrope key salt, 0 the sequential one."""
    return VisionSplice(
        image_pad_token_id=IMAGE_PAD_TOKEN_ID,
        embeddings=None,
        image_digests=tuple(digests),
        pad_counts=tuple(pad_counts),
        image_grids=tuple(grids),
        mrope_table=None,
        mrope_delta=-3 if scheme == "qwen4_mrope" else 0,
    )


def _one_prompt_ids() -> list[int]:
    """The expanded ids of mrope case `one` (same construction)."""
    state = [0]
    return _text_run(5, state) + _image_block(1, 4, 6) + _text_run(4, state)


def _two_prompt_ids() -> list[int]:
    """The expanded ids of mrope case `two` (same construction)."""
    state = [0]
    return (
        _text_run(3, state)
        + _image_block(1, 4, 4)
        + _text_run(2, state)
        + _image_block(1, 8, 2)
        + _text_run(3, state)
    )


def _key_two_keyed_ids(digest0: int, digest1: int) -> list[int]:
    """The keyed ids of mrope case `two` under the qwen4_mrope scheme."""
    splice = _key_splice(
        [digest0, digest1], [4, 4], [(1, 4, 4), (1, 8, 2)], "qwen4_mrope"
    )
    keyed = vision_bank_key_ids(_two_prompt_ids(), splice)
    assert keyed is not None
    return keyed


def _key_digest_cases(rng: np.random.Generator) -> list[dict]:
    raws = [
        b"",
        b"a",
        b"image-0",
        rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes(),
    ]
    return [
        {"bytes_hex": raw.hex(), "digest": _image_content_digest(raw)} for raw in raws
    ]


def _key_expand_cases() -> list[dict]:
    prompt_cases = [
        ([1, 5, 2, 5, 3], [2, 3]),
        ([5], [4]),
        ([1, 2], []),
        ([1, 5, 2], []),  # more placeholders than images: raises
        ([1, 2], [3]),  # template dropped placeholders: raises
    ]
    cases = []
    for prompt_ids, pad_counts in prompt_cases:
        try:
            expanded = _expand_image_pads(
                prompt_ids, image_pad_id=5, pad_counts=pad_counts
            )
        except ValueError:
            expanded = None
        cases.append(
            {
                "prompt_ids": prompt_ids,
                "image_pad_id": 5,
                "pad_counts": pad_counts,
                "expanded": expanded,
            }
        )
    return cases


def _key_expanded_position_cases() -> list[dict]:
    prompt_ids = [1, 5, 2, 5, 3]
    pad_counts = [2, 3]
    expanded = _expand_image_pads(prompt_ids, image_pad_id=5, pad_counts=pad_counts)
    cases = []
    for text_position in range(7):
        result = _expanded_position(
            expanded,
            image_pad_id=5,
            pad_counts=pad_counts,
            text_position=text_position,
        )
        cases.append(
            {
                "expanded_ids": expanded,
                "image_pad_id": 5,
                "pad_counts": pad_counts,
                "text_position": text_position,
                "result": result,
            }
        )
    return cases


def _key_bank_keys_cases(digest0: int, digest1: int) -> list[dict]:
    one = _one_prompt_ids()
    two = _two_prompt_ids()
    layouts = [
        (one, [digest0], [6], [(1, 4, 6)]),
        (two, [digest0, digest1], [4, 4], [(1, 4, 4), (1, 8, 2)]),
        (one, [digest0], [7], [(1, 4, 6)]),  # pad counts off by one: None
    ]
    cases = []
    for prompt_ids, digests, pad_counts, grids in layouts:
        for scheme in ("qwen4_mrope", "sequential"):
            splice = _key_splice(digests, pad_counts, grids, scheme)
            cases.append(
                {
                    "prompt_ids": prompt_ids,
                    "image_pad_id": IMAGE_PAD_TOKEN_ID,
                    "digests": digests,
                    "pad_counts": pad_counts,
                    "grids": [list(grid) for grid in grids],
                    "scheme": scheme,
                    "keyed": vision_bank_key_ids(prompt_ids, splice),
                }
            )
    return cases


def _key_spans_cases(digest0: int, digest1: int) -> list[dict]:
    two = _two_prompt_ids()
    digests = [digest0, digest1]
    pad_counts = [4, 4]
    grids = [(1, 4, 4), (1, 8, 2)]

    raw_spans = vision_image_spans(two, _key_splice(digests, pad_counts, grids, "qwen4_mrope"))

    keyed = _key_two_keyed_ids(digest0, digest1)
    keyed_spans = vision_image_spans(
        keyed, _key_splice(digests, pad_counts, grids, "qwen4_mrope")
    )

    def entry(ids: list[int] | None, spans: list[tuple[int, int]] | None) -> dict:
        return {
            "ids": ids,
            "image_pad_id": IMAGE_PAD_TOKEN_ID,
            "pad_counts": pad_counts,
            "spans": None if spans is None else [list(span) for span in spans],
        }

    return [entry(two, raw_spans), entry(keyed, keyed_spans)]


def _key_clamp_cases() -> list[dict]:
    spans = [(4, 9), (11, 19)]
    cases = []
    for matched in range(23):  # 0..22
        result = clamp_matched_outside_image_spans(matched, spans)
        cases.append(
            {
                "matched": matched,
                "spans": [list(span) for span in spans],
                "result": result,
            }
        )
    return cases


def _key_safe_restore_cases(keyed: list[int]) -> list[dict]:
    cases = []
    for matched in range(len(keyed) + 2):  # 0..len+1
        for reforwards_last_token in (False, True):
            cases.append(
                {
                    "keyed_ids": keyed,
                    "matched": matched,
                    "reforwards_last_token": reforwards_last_token,
                    "result": image_safe_restore_len(
                        keyed, matched, reforwards_last_token=reforwards_last_token
                    ),
                }
            )
    return cases


def _key_runs_cases(keyed: list[int]) -> list[dict]:
    runs = image_key_runs(keyed)
    empty_runs = image_key_runs([])
    return [
        {"keyed_ids": keyed, "runs": [list(run) for run in runs]},
        {"keyed_ids": [], "runs": [list(run) for run in empty_runs]},
    ]


def _key_unkeyed_cases(keyed: list[int]) -> list[dict]:
    return [
        {
            "keyed_ids": keyed,
            "image_pad_id": IMAGE_PAD_TOKEN_ID,
            "ids": unkeyed_ids(keyed, IMAGE_PAD_TOKEN_ID),
        }
    ]


def write_keys(directory: Path, rng: np.random.Generator) -> None:
    digest0 = _image_content_digest(b"image-0")
    digest1 = _image_content_digest(b"image-1")
    keyed_two = _key_two_keyed_ids(digest0, digest1)
    cases = {
        "digest": _key_digest_cases(rng),
        "expand": _key_expand_cases(),
        "expanded_position": _key_expanded_position_cases(),
        "bank_keys": _key_bank_keys_cases(digest0, digest1),
        "spans": _key_spans_cases(digest0, digest1),
        "clamp": _key_clamp_cases(),
        "safe_restore": _key_safe_restore_cases(keyed_two),
        "runs": _key_runs_cases(keyed_two),
        "unkeyed": _key_unkeyed_cases(keyed_two),
    }
    write_json(directory / "cases.json", cases)


# Section 7: decode — decode_image over 27 image files (ticket item 7). The
# source picture is smooth 40x30 (w x h) unless a file names otherwise.

DECODE_SOURCE_W = 40
DECODE_SOURCE_H = 30


def _save_bytes(image: Image.Image, file_format: str, **kwargs: object) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format=file_format, **kwargs)
    return buf.getvalue()


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + chunk_type
        + data
        + struct.pack(">I", zlib.crc32(chunk_type + data) & 0xFFFFFFFF)
    )


def _write_png16(width: int, height: int, color_type: int, samples: np.ndarray) -> bytes:
    """A 16-bit PNG written by hand: signature, IHDR, one zlib IDAT of
    filter-0 rows, IEND. ``samples`` is (h, w, channels); every sample is
    written big-endian."""
    rows = []
    for row in range(height):
        rows.append(b"\x00")  # filter type 0
        rows.append(samples[row].astype(">u2").tobytes())
    ihdr = struct.pack(">IIBBBBB", width, height, 16, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + _png_chunk(b"IEND", b"")
    )


def _orientation_exif(orientation: int) -> bytes:
    exif = Image.Exif()
    exif[0x0112] = orientation  # tag 0x0112: Orientation
    return exif.tobytes()


def _decode_file_cases(directory: Path, files: list[tuple[str, bytes]]) -> list[dict]:
    cases = []
    for name, data in files:
        (directory / name).write_bytes(data)
        try:
            result = decode_image(data)
        except ValueError as exc:
            message = str(exc)
            cases.append(
                {
                    "name": name,
                    "file": name,
                    "ok": False,
                    "width": None,
                    "height": None,
                    "rgb": None,
                    "error": "dims" if "per side" in message else "decode",
                }
            )
            continue
        rgb_name = f"{Path(name).stem}_{Path(name).suffix.lstrip('.')}.rgb"
        (directory / rgb_name).write_bytes(np.asarray(result).tobytes())
        cases.append(
            {
                "name": name,
                "file": name,
                "ok": True,
                "width": result.width,
                "height": result.height,
                "rgb": rgb_name,
                "error": None,
            }
        )
    return cases


def write_decode(directory: Path, rng: np.random.Generator) -> None:
    source = smooth_image(DECODE_SOURCE_W, DECODE_SOURCE_H)
    width, height = source.size
    x = np.arange(width)

    # rgba.png: the smooth picture with alpha = x * 6 % 256 per column.
    rgba = np.asarray(source).copy()
    alpha = ((x * 6) % 256)[None, :, None]
    rgba = np.concatenate(
        [rgba, np.broadcast_to(alpha, (height, width, 1)).astype(np.uint8)], axis=-1
    )

    # 16-bit pictures: sample = 8-bit value * 257 + (x % 7). The product
    # reaches 65535 at value 255, so the column bonus wraps inside 16 bits
    # (uint16 arithmetic) and every sample stays in range.
    col_bonus = (x % 7)[None, :]
    rgb16 = (np.asarray(source, dtype=np.uint32) * 257 + col_bonus[:, :, None]).astype(
        np.uint16
    )
    gray16 = (np.asarray(source.convert("L"), dtype=np.uint32) * 257 + col_bonus).astype(
        np.uint16
    )

    files: list[tuple[str, bytes]] = [
        ("rgb.png", _save_bytes(source, "PNG")),
        ("rgba.png", _save_bytes(Image.fromarray(rgba, mode="RGBA"), "PNG")),
        ("palette.png", _save_bytes(source.convert("P"), "PNG")),
        ("palette_trns.png", _save_bytes(source.convert("P"), "PNG", transparency=0)),
        ("gray.png", _save_bytes(source.convert("L"), "PNG")),
        ("gray_alpha.png", _save_bytes(source.convert("LA"), "PNG")),
        ("rgb16.png", _write_png16(width, height, 2, rgb16)),
        ("gray16.png", _write_png16(width, height, 0, gray16[:, :, None])),
        ("baseline.jpg", _save_bytes(source, "JPEG", quality=85)),
        ("progressive.jpg", _save_bytes(source, "JPEG", quality=85, progressive=True)),
        ("gray.jpg", _save_bytes(source.convert("L"), "JPEG")),
        ("cmyk.jpg", _save_bytes(source.convert("CMYK"), "JPEG", quality=90)),
    ]
    for orientation in range(2, 9):
        files.append(
            (
                f"orient{orientation}.jpg",
                _save_bytes(
                    source,
                    "JPEG",
                    quality=90,
                    exif=_orientation_exif(orientation),
                ),
            )
        )
    files.append(
        ("orient6.png", _save_bytes(source, "PNG", exif=_orientation_exif(6)))
    )
    files.append(("still.gif", _save_bytes(source, "GIF")))
    black = Image.new("RGB", (width, height), (0, 0, 0))
    files.append(
        (
            "anim.gif",
            _save_bytes(source, "GIF", save_all=True, append_images=[black]),
        )
    )
    files.append(("lossless.webp", _save_bytes(source, "WEBP", lossless=True)))
    files.append(("lossy.webp", _save_bytes(source, "WEBP", quality=80)))
    files.append(("rgb.bmp", _save_bytes(source, "BMP")))
    files.append(
        ("garbage.bin", rng.integers(0, 256, size=64, dtype=np.uint8).tobytes())
    )
    files.append(
        ("wide.png", _save_bytes(Image.new("RGB", (8001, 1), (0, 0, 0)), "PNG"))
    )

    cases = _decode_file_cases(directory, files)
    write_json(directory / "cases.json", cases)


# Section 8: README.md — one paragraph naming the generator command.

README_TEXT = """\
Generated fixtures for the mtplx-vision Rust tests. Every file here is the
output of the Python oracle: `rust/tools/vision/make_fixtures.py` only calls
the functions in `mtplx/vision/` and `mtplx/server/openai.py` (it never
re-implements them) and writes their results. Regenerate with

    PYTHONPATH=$PWD "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" -B rust/tools/vision/make_fixtures.py --out rust/crates/mtplx-vision/tests/fixtures

run from the repository root; the script deletes and recreates the output
directory, and two runs give byte-identical files.
"""


def write_readme(out: Path) -> None:
    (out / "README.md").write_text(README_TEXT, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write the mtplx-vision fixtures from the Python oracle."
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="fixtures directory; deleted and recreated on every run",
    )
    args = parser.parse_args()
    out: Path = args.out
    if out.is_symlink():
        out.unlink()
    elif out.exists():
        shutil.rmtree(out)
    for name in ("resample", "preprocess", "mrope", "keys", "decode"):
        (out / name).mkdir(parents=True)
    rng = np.random.default_rng(SEED)
    write_resample(out / "resample", rng)
    write_smart_resize(out / "preprocess")
    write_bounds(out / "preprocess")
    write_preprocess(out / "preprocess", rng)
    write_mrope(out / "mrope")
    write_keys(out / "keys", rng)
    write_decode(out / "decode", rng)
    write_readme(out)


if __name__ == "__main__":
    main()