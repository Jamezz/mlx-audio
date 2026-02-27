#!/usr/bin/env python3
"""Benchmark round-trip latency for TTS requests against mlx_audio.server.

This helper is intended for local Qwen3 custom_voice finetune checkpoints,
but can also be used with any model source accepted by the server.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib import error, parse, request

# Allow running directly from the repo without requiring an editable install.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path and (REPO_ROOT / "mlx_audio").is_dir():
    sys.path.insert(0, str(REPO_ROOT))

from mlx_audio.model_sources import is_vcs_qwen3_checkpoint

DEFAULT_BENCHMARK_TEXT = (
    "Hello, this is a round-trip latency test for a Qwen finetuned model. "
    "We are sending a few complete sentences to approximate a realistic synthesis request. "
    "Please read this naturally so the benchmark measures end-to-end request and generation time."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send timed /v1/audio/speech requests to mlx_audio.server"
    )
    parser.add_argument(
        "--server-url",
        default="http://localhost:8000",
        help="Base server URL (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model source string. For local Qwen finetunes, use a checkpoint directory path.",
    )
    parser.add_argument(
        "--voice",
        default="af_heart",
        help="Voice/speaker passed to the TTS request.",
    )
    parser.add_argument(
        "--text",
        default=DEFAULT_BENCHMARK_TEXT,
        help="Text prompt for synthesis. Defaults to a few benchmark sentences.",
    )
    parser.add_argument(
        "--response-format",
        default="wav",
        help="Response format (wav/mp3/flac).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of measured benchmark runs (default: 3).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Warmup requests before measured runs (default: 1).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="HTTP timeout in seconds per request (default: 300).",
    )
    parser.add_argument(
        "--save-audio-dir",
        default=None,
        help="Optional directory to save returned audio from measured runs.",
    )
    parser.add_argument(
        "--preload-first",
        action="store_true",
        help="Call POST /v1/models?model_name=... once before timing requests.",
    )

    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")

    return args


def classify_model_source(model: str) -> Tuple[bool, bool, Path]:
    candidate = Path(model).expanduser()
    if not candidate.exists():
        return False, False, candidate

    resolved = candidate.resolve()
    return True, is_vcs_qwen3_checkpoint(resolved), resolved


def post_json(url: str, payload: Dict[str, Any], timeout: float) -> Tuple[int, bytes]:
    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with request.urlopen(req, timeout=timeout) as resp:
        return resp.getcode(), resp.read()


def preload_model(base_url: str, model: str, timeout: float) -> None:
    query = parse.urlencode({"model_name": model})
    url = f"{base_url.rstrip('/')}/v1/models?{query}"
    req = request.Request(url, method="POST")

    with request.urlopen(req, timeout=timeout) as resp:
        resp.read()
        if resp.getcode() >= 400:
            raise RuntimeError(f"Preload failed with HTTP {resp.getcode()}")


def percentile(values: List[float], p: float) -> float:
    if not values:
        raise ValueError("No values provided")

    sorted_vals = sorted(values)
    index = (len(sorted_vals) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(sorted_vals) - 1)

    if lower == upper:
        return sorted_vals[lower]

    frac = index - lower
    return sorted_vals[lower] * (1.0 - frac) + sorted_vals[upper] * frac


def maybe_save_audio(save_dir: Path, run_idx: int, audio: bytes, response_format: str) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / f"run_{run_idx:03d}.{response_format}"
    out_path.write_bytes(audio)
    return out_path


def main() -> int:
    args = parse_args()
    base_url = args.server_url.rstrip("/")
    speech_url = f"{base_url}/v1/audio/speech"

    is_local, is_vcs, resolved_path = classify_model_source(args.model)
    if is_local:
        print(f"Model source is a local path: {resolved_path}")
        if is_vcs:
            print("Detected Qwen3 custom_voice finetune checkpoint. Server may convert+cache on first use.")
        else:
            print("Local path is not detected as a supported Qwen3 custom_voice finetune checkpoint.")
    else:
        print("Model source is not a local path on this machine; sending as-is to server.")

    if args.preload_first:
        print("Preloading model via POST /v1/models ...")
        try:
            preload_model(base_url, args.model, args.timeout)
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            print(f"Preload HTTP error: {exc.code} {exc.reason}\n{body}", file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"Preload failed: {exc}", file=sys.stderr)
            return 1

    payload: Dict[str, Any] = {
        "model": args.model,
        "input": args.text,
        "voice": args.voice,
        "response_format": args.response_format,
    }

    save_dir = Path(args.save_audio_dir).expanduser().resolve() if args.save_audio_dir else None

    durations: List[float] = []
    sizes: List[int] = []
    total_requests = args.warmup + args.runs

    print(f"Sending {total_requests} request(s) to {speech_url}")
    if args.warmup:
        print(f"Warmup: {args.warmup} | Measured: {args.runs}")

    for i in range(total_requests):
        is_warmup = i < args.warmup
        tag = "warmup" if is_warmup else f"run {i - args.warmup + 1}/{args.runs}"

        start = time.perf_counter()
        try:
            status, audio_bytes = post_json(speech_url, payload, args.timeout)
        except error.HTTPError as exc:
            elapsed = time.perf_counter() - start
            body = exc.read().decode("utf-8", errors="replace")
            print(
                f"{tag}: HTTP error {exc.code} after {elapsed:.3f}s\n{body}",
                file=sys.stderr,
            )
            return 1
        except Exception as exc:
            elapsed = time.perf_counter() - start
            print(f"{tag}: request failed after {elapsed:.3f}s: {exc}", file=sys.stderr)
            return 1

        elapsed = time.perf_counter() - start
        size = len(audio_bytes)
        print(f"{tag}: HTTP {status}, {elapsed:.3f}s, {size} bytes")

        if not is_warmup:
            durations.append(elapsed)
            sizes.append(size)
            if save_dir is not None:
                out_path = maybe_save_audio(save_dir, len(durations), audio_bytes, args.response_format)
                print(f"  saved -> {out_path}")

    avg = statistics.mean(durations)
    p50 = percentile(durations, 0.50)
    p95 = percentile(durations, 0.95)
    minimum = min(durations)
    maximum = max(durations)
    avg_size = int(statistics.mean(sizes))

    print("\nRound-trip latency summary (seconds):")
    print(f"  min:  {minimum:.3f}")
    print(f"  p50:  {p50:.3f}")
    print(f"  mean: {avg:.3f}")
    print(f"  p95:  {p95:.3f}")
    print(f"  max:  {maximum:.3f}")
    print(f"Average response size: {avg_size} bytes")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
