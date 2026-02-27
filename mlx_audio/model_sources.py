import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

VCS_CACHE_ENV_VAR = "MLX_AUDIO_VCS_CACHE_DIR"
SOURCE_METADATA_FILENAME = "_source_metadata.json"
DEFAULT_VCS_CACHE_ROOT = Path.home() / ".cache" / "mlx_audio" / "vcs_qwen3"


def _normalize_path(path: Path) -> Path:
    return path.expanduser().resolve()


def get_vcs_cache_root(cache_root: Optional[Path] = None) -> Path:
    """Return cache root for converted Qwen3 custom_voice finetune checkpoints."""
    if cache_root is not None:
        return _normalize_path(cache_root)

    env_cache_dir = os.getenv(VCS_CACHE_ENV_VAR)
    if env_cache_dir:
        return _normalize_path(Path(env_cache_dir))

    return DEFAULT_VCS_CACHE_ROOT


def is_vcs_qwen3_checkpoint(path: Path) -> bool:
    """Return True if path looks like a Qwen3 custom_voice finetune checkpoint folder."""
    path = _normalize_path(path)

    if not path.is_dir():
        return False

    config_path = path / "config.json"
    weights_path = path / "model.safetensors"

    if not config_path.is_file() or not weights_path.is_file():
        return False

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    model_type = str(config.get("model_type", "")).lower()
    tts_model_type = str(config.get("tts_model_type", "")).lower()

    return model_type == "qwen3_tts" and tts_model_type == "custom_voice"


def fingerprint_checkpoint(path: Path) -> str:
    """Create a deterministic fingerprint for a Qwen3 finetune checkpoint folder."""
    path = _normalize_path(path)

    config_path = path / "config.json"
    weights_path = path / "model.safetensors"

    config_bytes = config_path.read_bytes()
    weights_stat = weights_path.stat()

    digest = hashlib.sha256()
    digest.update(str(path).encode("utf-8"))
    digest.update(b"\0")
    digest.update(config_bytes)
    digest.update(b"\0")
    digest.update(str(weights_stat.st_mtime_ns).encode("utf-8"))
    digest.update(b":")
    digest.update(str(weights_stat.st_size).encode("utf-8"))

    return digest.hexdigest()


def _write_source_metadata(metadata_path: Path, source_path: Path, fingerprint: str) -> None:
    payload = {
        "source_path": str(source_path),
        "fingerprint": fingerprint,
    }
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _convert_checkpoint_to_mlx(source_path: Path, output_path: Path) -> None:
    from mlx_audio.convert import convert as convert_model

    convert_model(
        hf_path=str(source_path),
        mlx_path=str(output_path),
        model_domain="tts",
    )


def ensure_cached_vcs_conversion(path: Path, cache_root: Path) -> Path:
    """Convert a Qwen3 custom_voice finetune checkpoint to MLX once and return cache path."""
    source_path = _normalize_path(path)

    if not is_vcs_qwen3_checkpoint(source_path):
        raise ValueError(
            f"Not a supported Qwen3 custom_voice finetune checkpoint: {source_path}"
        )

    cache_root = _normalize_path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    fingerprint = fingerprint_checkpoint(source_path)
    converted_path = cache_root / fingerprint
    metadata_path = converted_path / SOURCE_METADATA_FILENAME

    if converted_path.is_dir():
        if not metadata_path.exists():
            _write_source_metadata(metadata_path, source_path, fingerprint)
        return converted_path

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"{fingerprint}.tmp-", dir=str(cache_root)))

    try:
        _convert_checkpoint_to_mlx(source_path, tmp_dir)

        _write_source_metadata(tmp_dir / SOURCE_METADATA_FILENAME, source_path, fingerprint)

        if converted_path.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return converted_path

        tmp_dir.rename(converted_path)
        return converted_path
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError(
            f"Failed to convert Qwen3 finetune checkpoint at '{source_path}': {exc}"
        ) from exc


def resolve_model_source(source: str, cache_root: Optional[Path] = None) -> str:
    """Resolve model source, converting supported Qwen3 finetune checkpoints on demand."""
    candidate_path = Path(source).expanduser()

    if not candidate_path.exists():
        return source

    candidate_path = candidate_path.resolve()

    if candidate_path.is_dir() and is_vcs_qwen3_checkpoint(candidate_path):
        resolved_cache_root = get_vcs_cache_root(cache_root)
        return str(ensure_cached_vcs_conversion(candidate_path, resolved_cache_root))

    return str(candidate_path)
