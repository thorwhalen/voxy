"""
Voxy: A flexible speech synthesis and voice cloning module.

This module provides a plugin architecture for working with different speech synthesis
models, with initial support for the CSM-1B model.

torch, torchaudio and whisper are imported only where a local model needs them
(``voxy[local]``, ``voxy[transcription]``), so a cloud backend runs without them.
Annotations are postponed and torch is imported only for type checking, so
``typing.get_type_hints`` on these functions needs torch importable and in scope
(an accepted trade-off).
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import io
import sys
from typing import TYPE_CHECKING, Union, Optional, List, Dict, Any, BinaryIO, Tuple
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from i2 import optional_import as _optional_import

from voxy.wavutil import write_wav

if TYPE_CHECKING:
    import torch


# TODO: Scan for models and define DFLT accordingly
DFLT_VOXY_MODEL = os.environ.get("DFLT_VOXY_MODEL", "csm")

# Sample rate assumed for raw (already-decoded) audio inputs -- tensors and
# numpy arrays carry no sample rate of their own. Callers that know the real
# rate should pass it explicitly rather than rely on this.
DFLT_ASSUMED_SAMPLE_RATE = 16000

# The sample rate Whisper expects its input audio to be at
WHISPER_SAMPLE_RATE = 16000

# The device for model inference: $DFLT_VOXY_DEVICE, else see ``dflt_voxy_device``
DFLT_VOXY_DEVICE = os.environ.get("DFLT_VOXY_DEVICE", None)

#: The extra that installs each optional module (for the error raised without it).
OPTIONAL_MODULE_EXTRAS = {
    "torch": "local",
    "torchaudio": "local",
    "whisper": "transcription",
    "huggingface_hub": "local",
    "audiate": "singing",
}


#: ``optional_import(module)``: the module, or an ImportError naming the voxy extra.
optional_import = partial(
    _optional_import, package="voxy", extras=OPTIONAL_MODULE_EXTRAS
)


def is_tensor(obj) -> bool:
    """True if ``obj`` is a torch tensor (without importing torch to find out).

    >>> is_tensor([0.0])
    False
    """
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(obj, torch.Tensor)


def dflt_voxy_device() -> str:
    """``$DFLT_VOXY_DEVICE``, else 'cuda' if torch is installed and sees one, else 'cpu'.

    MPS is skipped even when available: CSM fails on it ("Output channels > 65536
    not supported at the MPS device").
    """
    if DFLT_VOXY_DEVICE:
        return DFLT_VOXY_DEVICE
    if importlib.util.find_spec("torch") is None:
        return "cpu"
    import torch

    from voxy.workers._worker_threads import pick_device

    return pick_device(torch, "auto", prefer=("cuda",))


VOXY_MODELS_CACHE_DIR = os.environ.get("VOXY_MODELS_CACHE_DIR")
if VOXY_MODELS_CACHE_DIR is None:
    standard_huggingface_cache = os.path.expanduser("~/.cache/huggingface/hub")
    if os.path.exists(standard_huggingface_cache):
        VOXY_MODELS_CACHE_DIR = standard_huggingface_cache
    else:
        VOXY_MODELS_CACHE_DIR = "~/.cache/voxy/models"
VOXY_MODELS_CACHE_DIR = os.path.expanduser(VOXY_MODELS_CACHE_DIR)


# -----------------------------------------------------------------------------
# Helper functions for input normalization
# -----------------------------------------------------------------------------


def _resolve_audio_input(
    audio_input: str | bytes | BinaryIO | torch.Tensor | np.ndarray,
    *,
    assumed_sample_rate: int = DFLT_ASSUMED_SAMPLE_RATE,
) -> tuple[torch.Tensor, int]:
    """
    Resolves various audio input formats to a torch.Tensor and sample rate.

    Args:
        audio_input: Audio in various formats:
            - str: Path to an audio file
            - bytes: Raw audio data
            - BinaryIO: File-like object containing audio data
            - torch.Tensor: Direct audio tensor
            - np.ndarray: Numpy array of audio samples
        assumed_sample_rate: Sample rate to report for raw tensor/array inputs,
            which carry no sample rate of their own. Ignored for inputs that
            are decoded (paths, bytes, file-like objects), since those have a
            real sample rate.

    Returns:
        Tuple of (audio_tensor, sample_rate)
    """
    torch, torchaudio = optional_import("torch"), optional_import("torchaudio")
    if isinstance(audio_input, str):
        # Check if it's a file path
        if os.path.isfile(audio_input):
            return torchaudio.load(audio_input)
        else:
            raise ValueError(f"Audio path does not exist: {audio_input}")

    elif isinstance(audio_input, bytes):
        # Convert bytes to file-like object
        byte_stream = io.BytesIO(audio_input)
        return torchaudio.load(byte_stream)

    elif isinstance(audio_input, (io.IOBase, BinaryIO)):
        # File-like object
        return torchaudio.load(audio_input)

    elif isinstance(audio_input, torch.Tensor):
        # A bare tensor carries no sample rate; use the caller's assumption.
        # The tensor shape must be [channels, samples] or [samples]
        if len(audio_input.shape) > 2:
            raise ValueError(f"Invalid audio tensor shape: {audio_input.shape}")
        return audio_input, assumed_sample_rate

    elif isinstance(audio_input, np.ndarray):
        # Convert numpy array to tensor; it carries no sample rate either
        audio_tensor = torch.from_numpy(audio_input)
        if len(audio_tensor.shape) == 1:
            # Add channel dimension if not present
            audio_tensor = audio_tensor.unsqueeze(0)
        return audio_tensor, assumed_sample_rate

    else:
        raise TypeError(f"Unsupported audio input type: {type(audio_input)}")


def _resolve_text_input(text_input: str | bytes | io.TextIOBase) -> str:
    """
    Resolves various text input formats to a string.

    Args:
        text_input: Text in various formats:
            - str: Direct text or path to a text file
            - bytes: UTF-8 encoded text
            - TextIOBase: File-like object containing text

    Returns:
        String containing the text

    >>> _resolve_text_input("Hello there.")
    'Hello there.'
    >>> _resolve_text_input(b"Hello there.")
    'Hello there.'
    >>> _resolve_text_input(io.StringIO("Hello there."))
    'Hello there.'
    >>> _resolve_text_input(42)
    Traceback (most recent call last):
      ...
    TypeError: Unsupported text input type: <class 'int'>
    """
    if isinstance(text_input, str):
        # If it starts with / and is a file, read the content
        if text_input.startswith("/") and os.path.isfile(text_input):
            with open(text_input) as f:
                return f.read()
        # Otherwise, use the string directly
        return text_input

    elif isinstance(text_input, bytes):
        # Decode bytes to string
        return text_input.decode("utf-8")

    elif isinstance(text_input, io.TextIOBase):
        # Read from file-like object
        return text_input.read()

    else:
        raise TypeError(f"Unsupported text input type: {type(text_input)}")


# -----------------------------------------------------------------------------
# Audio processing functions
# -----------------------------------------------------------------------------


def cleanup_audio(
    audio: torch.Tensor,
    sample_rate: int,
    normalize: bool = True,
    remove_silence: bool = True,
    silence_threshold: float = 0.02,
    min_silence_duration: float = 0.2,
) -> torch.Tensor:
    """
    Clean up audio by normalizing volume and removing silence.

    Args:
        audio: Audio tensor [channels, samples] or [samples]
        sample_rate: Sample rate of the audio
        normalize: Whether to normalize the audio volume
        remove_silence: Whether to remove silence
        silence_threshold: Threshold for silence detection (0.0-1.0)
        min_silence_duration: Minimum silence duration in seconds

    Returns:
        Processed audio tensor

    A 1-D input is given a channel dimension, and the loudest sample is
    normalized to 1.0:

    >>> import torch
    >>> audio = torch.tensor([0.0, 0.5, 0.0, 0.0])
    >>> processed = cleanup_audio(audio, sample_rate=8000)
    >>> tuple(processed.shape)
    (1, 4)
    >>> round(float(processed.max()), 3)
    1.0

    Stereo input is mixed down to mono:

    >>> stereo = torch.tensor([[0.0, 0.5, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0]])
    >>> tuple(cleanup_audio(stereo, sample_rate=8000).shape)
    (1, 4)
    """
    torch = optional_import("torch")
    # Ensure input is 2D with shape [channels, samples]
    if len(audio.shape) == 1:
        audio = audio.unsqueeze(0)

    # Convert to mono if not already
    if audio.shape[0] > 1:
        audio = torch.mean(audio, dim=0, keepdim=True)

    # Move to CPU for processing
    device = audio.device
    audio = audio.cpu()

    # Normalize volume
    if normalize:
        max_val = torch.max(torch.abs(audio))
        if max_val > 0:
            audio = audio / (max_val + 1e-8)

    # Remove silence
    if remove_silence:
        # Convert to numpy for easier processing
        audio_np = audio.squeeze(0).numpy()

        # Calculate energy
        energy = np.abs(audio_np)

        # Find regions above threshold (speech)
        is_speech = energy > silence_threshold

        # Convert min_silence_duration to samples
        min_silence_samples = int(min_silence_duration * sample_rate)

        # Find speech segments
        speech_segments = []
        in_speech = False
        speech_start = 0

        for i in range(len(is_speech)):
            if is_speech[i] and not in_speech:
                # Start of speech segment
                in_speech = True
                speech_start = i
            elif not is_speech[i] and in_speech:
                # Potential end of speech segment
                # Only end if silence is long enough
                silence_count = 0
                for j in range(i, min(len(is_speech), i + min_silence_samples)):
                    if not is_speech[j]:
                        silence_count += 1
                    else:
                        break

                if silence_count >= min_silence_samples:
                    # End of speech segment
                    in_speech = False
                    speech_segments.append((speech_start, i))

        # Handle case where audio ends during speech
        if in_speech:
            speech_segments.append((speech_start, len(is_speech)))

        # Concatenate speech segments
        if not speech_segments:
            # If no speech found, return original audio
            processed_audio = audio
        else:
            # Add small buffer around segments
            buffer_samples = int(0.05 * sample_rate)  # 50ms buffer
            processed_segments = []

            for start, end in speech_segments:
                buffered_start = max(0, start - buffer_samples)
                buffered_end = min(len(audio_np), end + buffer_samples)
                processed_segments.append(audio_np[buffered_start:buffered_end])

            # Concatenate all segments
            processed_audio_np = np.concatenate(processed_segments)
            processed_audio = torch.tensor(processed_audio_np, device="cpu").unsqueeze(
                0
            )
    else:
        processed_audio = audio

    # Return to original device
    return processed_audio.to(device)


def audio_to_text(
    audio_input: str | bytes | BinaryIO | torch.Tensor | np.ndarray,
    model_size: str = "base",
    *,
    sample_rate: int | None = None,
) -> str:
    """
    Transcribe audio to text using Whisper.

    Args:
        audio_input: Audio in various formats
        model_size: Whisper model size ('tiny', 'base', 'small', 'medium', 'large')
        sample_rate: Sample rate of ``audio_input`` when it is a raw tensor or
            numpy array. Required for correct transcription of raw audio that
            is not at ``DFLT_ASSUMED_SAMPLE_RATE``; ignored when the input is a
            path, bytes or file-like object (those carry their own rate).

    Returns:
        Transcribed text

    Raises:
        ImportError: If whisper is not installed
    """
    whisper = optional_import("whisper")
    torch, torchaudio = optional_import("torch"), optional_import("torchaudio")

    # Resolve audio input
    audio, resolved_sample_rate = _resolve_audio_input(
        audio_input,
        assumed_sample_rate=(
            sample_rate if sample_rate is not None else DFLT_ASSUMED_SAMPLE_RATE
        ),
    )

    # Load whisper model
    model = whisper.load_model(model_size)

    # If audio is a torch tensor, convert to numpy array
    if isinstance(audio, torch.Tensor):
        # Ensure mono
        if len(audio.shape) > 1 and audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0)
        else:
            audio = audio.squeeze(0)

        # Convert to numpy
        audio_np = audio.cpu().numpy()
    else:
        audio_np = audio

    # Resample if needed -- Whisper expects WHISPER_SAMPLE_RATE
    if resolved_sample_rate != WHISPER_SAMPLE_RATE:
        # Use torchaudio for resampling
        audio_tensor = torch.tensor(audio_np).unsqueeze(0)
        audio_tensor = torchaudio.functional.resample(
            audio_tensor,
            orig_freq=resolved_sample_rate,
            new_freq=WHISPER_SAMPLE_RATE,
        )
        audio_np = audio_tensor.squeeze(0).numpy()

    # Transcribe
    result = model.transcribe(audio_np)

    return result["text"].strip()


# -----------------------------------------------------------------------------
# Main SpeechModel classes
# -----------------------------------------------------------------------------


@dataclass
class VoiceProfile:
    """Data class to store voice cloning information."""

    segment: Any  # Model-specific voice segment
    speaker_id: int
    model_type: str
    sample_rate: int
    metadata: dict[str, Any] | None = None


@dataclass
class Speech:
    """Synthesized speech: encoded audio plus what produced it.

    >>> import tempfile, os
    >>> speech = Speech(b"RIFF...", format="wav", backend="say", voice="Daniel")
    >>> path = speech.save(os.path.join(tempfile.mkdtemp(), "hi.wav"))
    >>> open(path, "rb").read()[:4]
    b'RIFF'
    """

    audio: bytes
    format: str  # container/codec: 'mp3', 'wav', 'opus', 'flac', 'aac', ...
    backend: str = ""
    voice: str | None = None
    sample_rate: int | None = None
    text: str | None = None
    #: served from a speech cache (no synthesis, no spend) rather than rendered
    cached: bool = False

    def save(self, path: str) -> str:
        """Write the audio to ``path`` (folders created) and return the path."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(self.audio)
        return path


@dataclass
class VoiceInfo:
    """A voice a backend offers (stock, designed, or cloned)."""

    voice_id: str
    name: str
    backend: str
    description: str = ""
    labels: dict[str, Any] | None = None


def tensor_to_wav_bytes(audio: torch.Tensor | np.ndarray, sample_rate: int) -> bytes:
    """Encode audio ([samples], [channels, samples] or [samples, channels]) as mono
    16-bit WAV.

    ``audio`` is a numpy array or a torch tensor (torch is not needed for arrays).
    Integer audio is taken as PCM and scaled to [-1, 1] first (8-bit PCM is
    unsigned). A 2-D input is ``[channels, samples]`` unless it has more rows than
    columns, which only ``[samples, channels]`` (soundfile's layout) can have (a
    square input is read channels-first); channels are averaged, and
    ``voxy.wavutil.write_wav`` does the encoding.

    >>> data = tensor_to_wav_bytes(np.zeros(160), 16000)
    >>> data[:4], len(data)
    (b'RIFF', 364)
    >>> tensor_to_wav_bytes(np.array([[0, 32767]], dtype=np.int16), 8000)[-2:]
    b'\\xff\\x7f'
    >>> tensor_to_wav_bytes(np.full((5, 2), 128, dtype=np.uint8), 8000)[-4:]  # silence
    b'\\x00\\x00\\x00\\x00'
    >>> tensor_to_wav_bytes(np.zeros((1, 2, 3)), 8000)
    Traceback (most recent call last):
      ...
    ValueError: Audio must be 1-D or 2-D (channels and samples), not 3-D
    """

    def as_array(audio) -> np.ndarray:
        # numpy has no bfloat16: widen sub-32-bit float tensors (wider ones keep
        # their precision, integer ones their dtype for the PCM scaling below)
        if is_tensor(audio):
            audio = audio.detach().cpu()
            if audio.is_floating_point() and audio.element_size() < 4:
                audio = audio.float()
            audio = audio.numpy()
        return np.asarray(audio)

    audio = as_array(audio)
    if audio.ndim > 2:
        raise ValueError(
            f"Audio must be 1-D or 2-D (channels and samples), not {audio.ndim}-D"
        )
    if audio.dtype == np.uint8:  # unsigned PCM: silence is 128
        audio = (audio.astype(np.float64) - 128) / 128
    elif not np.issubdtype(audio.dtype, np.floating):
        audio = audio.astype(np.float64) / np.iinfo(audio.dtype).max
    if audio.ndim == 2:
        channels_axis = 1 if audio.shape[0] > audio.shape[1] else 0
        audio = audio.mean(axis=channels_axis)
    return write_wav(audio, sample_rate)


class SpeechModel:
    """Base class for speech backends (local models or services).

    A backend implements whichever capabilities it has; the rest raise
    ``NotImplementedError`` naming the backend:

    - ``synthesize(text, voice) -> Speech``: the facade's one required method
      (the default renders ``generate_speech`` to WAV);
    - ``list_voices() -> list[VoiceInfo]``;
    - ``clone_voice(samples, ...) -> VoiceProfile``;
    - ``design_voice(description, ...) -> VoiceProfile``;
    - ``generate_speech(text, profile) -> torch.Tensor``.
    """

    #: Registry name of the backend (also each profile's ``model_type``).
    name: str = ""
    #: Voice used when the caller names none (``None``: the caller must).
    dflt_voice: str | None = None

    def _unsupported(self, capability: str):
        return NotImplementedError(
            f"The {self.name or type(self).__name__!r} backend can't {capability}"
        )

    def synthesize(
        self, text: str, voice: "VoiceProfile | str | None" = None, **kwargs
    ) -> Speech:
        """Render ``text`` in ``voice`` and return encoded audio.

        This default (for tensor-producing models such as CSM) needs a
        ``VoiceProfile`` or ``None``; services override it.
        """
        if isinstance(voice, str):
            raise ValueError(
                f"The {self.name!r} backend needs a VoiceProfile, not a voice name "
                f"({voice!r}); clone one first"
            )
        audio = self.generate_speech(text, voice, **kwargs)
        sample_rate = getattr(voice, "sample_rate", None) or self.sample_rate
        segment = getattr(voice, "segment", None)
        return Speech(
            tensor_to_wav_bytes(audio, sample_rate),
            format="wav",
            backend=self.name,
            voice=segment if isinstance(segment, str) else None,
            sample_rate=sample_rate,
            text=_resolve_text_input(text),
        )

    #: ``synthesize`` options that make it return WAV, used when voxy has to join
    #: parts of a text (pauses): ``{}`` for a backend that always returns WAV.
    @property
    def wav_synth_kwargs(self) -> dict:
        return {}

    def cache_settings(self, text, **synth_kwargs) -> dict:
        """What this model is set to that reaches the audio of ``text``, for the key of the
        speech cache (:mod:`voxy.speech_cache`).

        Only what is *not* at its default, so that the keys of a default model never
        change; ``model_id``, ``model`` and ``quality`` are in the key already, and so are
        ``synth_kwargs`` (a setting they override is left out). Name a setting as the
        :class:`Speech` field that records it, where there is one (``format``,
        ``sample_rate``). A subclass with a setting of its own adds it here.
        """
        return {}

    def native_break_s(self, **synth_kwargs) -> float:
        """The longest SSML ``<break>`` this backend renders itself, in seconds.

        ``0.0`` (the default): it renders none, so ``voxy.text_to_speech`` cuts
        the text at every break and joins the parts with real silence
        (``voxy.pauses``). ``synth_kwargs`` are the call's options, for a
        backend whose answer depends on them (ElevenLabs: the ``model_id``).
        """
        return 0.0

    def markup_dialect(self, **synth_kwargs):
        """How this backend takes delivery directions (``[dryly]``, ``[beat]``...).

        Looked up in ``voxy.direction``'s registry by backend name and model id
        (``model_id`` in ``synth_kwargs``, else this model's own), so a new model
        only needs ``voxy.register_dialect``. See ``voxy.direction``.
        """
        from voxy.direction import dialect_for

        return dialect_for(self.name, self._model_id(synth_kwargs))

    def _model_id(self, synth_kwargs) -> str | None:
        model_id = (
            synth_kwargs.get("model_id")
            or getattr(self, "model_id", None)
            or getattr(self, "model", None)
        )
        return model_id if isinstance(model_id, str) else None

    def language_option(self, **synth_kwargs):
        """How this backend's model takes a language (``voxy.language``): the option
        that pins it, if any, and whether the model guesses it per request otherwise.
        Looked up by backend name and model id, like :meth:`markup_dialect`."""
        from voxy.language import language_option

        return language_option(self.name, self._model_id(synth_kwargs))

    def list_voices(self) -> list[VoiceInfo]:
        """The voices this backend offers."""
        raise self._unsupported("list voices")

    def design_voice(self, description: str, **kwargs) -> VoiceProfile:
        """Create a new voice from a text description."""
        raise self._unsupported("design voices")

    def __init__(self, device: str | None = None):
        """
        Initialize the speech model.

        Args:
            device: Device for model inference ('cuda', 'cpu', 'mps'); default
                ``dflt_voxy_device()``, resolved on first use (so a service
                backend never imports torch to find out).
        """
        self._device = device

    @property
    def device(self) -> str:
        """The inference device (resolved on first use)."""
        if self._device is None:
            self._device = dflt_voxy_device()
        return self._device

    @device.setter
    def device(self, device: str) -> None:
        self._device = device

    def clone_voice(
        self,
        audio_input: str | bytes | BinaryIO | torch.Tensor | np.ndarray,
        transcript: str | None = None,
        speaker_id: int = 999,
        *,
        cleanup_audio_fn: Callable | None = cleanup_audio,
    ) -> VoiceProfile:
        """
        Create a voice profile from an audio sample and its transcript.

        Args:
            audio_input: Audio in various formats
            transcript: Text transcription of the audio (if None, auto-transcribed)
            speaker_id: Unique ID for this voice
            cleanup_audio_fn: Function to clean up audio (None to skip)

        Returns:
            VoiceProfile: A packaged voice profile
        """
        raise self._unsupported("clone voices")

    def generate_speech(
        self,
        text: str | bytes | io.TextIOBase,
        voice_profile: VoiceProfile | None = None,
        output_path: str | None = None,
        max_length_ms: int = 10000,
        **kwargs,
    ) -> torch.Tensor:
        """
        Generate speech using a voice profile.

        Args:
            text: Text to synthesize
            voice_profile: Voice profile from clone_voice()
            output_path: Path to save the audio (optional)
            max_length_ms: Maximum audio length in milliseconds
            **kwargs: Additional model-specific parameters

        Returns:
            Generated audio tensor
        """
        raise self._unsupported("generate speech tensors")


class CSMSpeechModel(SpeechModel):
    """Speech model implementation using Sesame's CSM-1B model."""

    name = "csm"

    # Class-level cache for model path to avoid repeated downloads
    _model_cache_path = None

    def __init__(self, model_path: str | None = None, device: str | None = None):
        """
        Initialize the CSM speech model.

        Args:
            model_path: Path to the model checkpoint (None to download from HF)
            device: Device for model inference ('cuda', 'cpu')
                    Note: 'mps' is not supported due to model architecture limitations
        """
        # Enforce CPU if MPS is requested, as CSM doesn't work on MPS
        if device == "mps":
            print("Warning: CSM model is not compatible with MPS. Falling back to CPU.")
            device = "cpu"

        super().__init__(device)
        self.model_path = model_path
        self._asked_model_path = model_path  # loading fills in the other
        self._generator = None  # Lazy initialization

    def cache_settings(self, text, **synth_kwargs) -> dict:
        path = self._asked_model_path
        return {} if path is None else {"model_path": str(path)}

    def _ensure_generator_loaded(self):
        """Ensure the generator is loaded."""
        if self._generator is None:
            # Import here to avoid dependencies if not using CSM
            from generator import load_csm_1b, Segment

            if self.model_path is None:
                # First check if we already have the model in the HF cache
                cache_dir = os.path.expanduser(VOXY_MODELS_CACHE_DIR)
                # Check if model already exists in cache
                possible_model_path = os.path.join(
                    cache_dir, "models--sesame--csm-1b/snapshots", "*", "ckpt.pt"
                )
                import glob

                cached_models = glob.glob(possible_model_path)

                if cached_models:
                    # Use the first match (most recent snapshot typically)
                    self.model_path = cached_models[0]
                    CSMSpeechModel._model_cache_path = self.model_path
                    print(f"Using existing model from cache: {self.model_path}")
                else:
                    # Check class cache
                    if CSMSpeechModel._model_cache_path is not None and os.path.exists(
                        CSMSpeechModel._model_cache_path
                    ):
                        self.model_path = CSMSpeechModel._model_cache_path
                        print(f"Using cached CSM model from: {self.model_path}")
                    else:
                        # Download the model if not provided
                        hf_hub_download = optional_import(
                            "huggingface_hub"
                        ).hf_hub_download
                        try:
                            # Create a consistent cache directory
                            os.makedirs(cache_dir, exist_ok=True)

                            print("Downloading CSM-1B model from Hugging Face Hub...")
                            self.model_path = hf_hub_download(
                                repo_id="sesame/csm-1b",
                                filename="ckpt.pt",
                                cache_dir=cache_dir,
                            )
                            # Update the class-level cache
                            CSMSpeechModel._model_cache_path = self.model_path
                            print(f"Model downloaded to: {self.model_path}")
                        except Exception as e:
                            raise RuntimeError(
                                "Failed to download CSM-1B model. Ensure you have huggingface-cli "
                                f"installed and are logged in with appropriate permissions: {e}"
                            )

            # Load the generator
            print(f"Loading CSM model on {self.device}...")
            self._generator = load_csm_1b(self.device)
            print("Model loaded successfully.")

            # Save a reference to the Segment class
            self.Segment = Segment

    @property
    def sample_rate(self) -> int:
        """Sample rate of the generated audio (loads the model)."""
        self._ensure_generator_loaded()
        return self._generator.sample_rate

    def clone_voice(
        self,
        audio_input: str | bytes | BinaryIO | torch.Tensor | np.ndarray,
        transcript: str | None = None,
        speaker_id: int = 999,
        *,
        cleanup_audio_fn: Callable | None = cleanup_audio,
    ) -> VoiceProfile:
        """
        Create a voice profile from an audio sample and its transcript.

        Args:
            audio_input: Audio in various formats
            transcript: Text transcription of the audio (if None, auto-transcribed)
            speaker_id: Unique ID for this voice
            cleanup_audio_fn: Function to clean up audio (None to skip)

        Returns:
            VoiceProfile: A packaged voice profile
        """
        torch, torchaudio = optional_import("torch"), optional_import("torchaudio")
        # Load model if not already loaded
        self._ensure_generator_loaded()

        # Resolve audio input
        audio_tensor, sample_rate = _resolve_audio_input(audio_input)

        # Clean up audio if requested
        if cleanup_audio_fn is not None:
            audio_tensor = cleanup_audio_fn(audio_tensor, sample_rate)

        # Convert to mono if stereo
        if audio_tensor.shape[0] > 1:
            audio_tensor = torch.mean(audio_tensor, dim=0, keepdim=True)

        # Squeeze out channel dimension if present
        audio_tensor = audio_tensor.squeeze(0)

        # Resample if needed
        if sample_rate != self._generator.sample_rate:
            audio_tensor = torchaudio.functional.resample(
                audio_tensor,
                orig_freq=sample_rate,
                new_freq=self._generator.sample_rate,
            )

        # Auto-transcribe if no transcript provided.
        # Pass the sample rate explicitly: audio_tensor has just been resampled
        # to the generator's rate, and a bare tensor carries no rate of its own,
        # so without this the audio would be transcribed as if it were at
        # DFLT_ASSUMED_SAMPLE_RATE (i.e. at the wrong speed).
        if transcript is None:
            transcript = audio_to_text(
                audio_tensor, sample_rate=self._generator.sample_rate
            )
        else:
            # Resolve transcript if not a string
            transcript = _resolve_text_input(transcript)

        # Create segment for voice profile
        segment = self.Segment(
            text=transcript, speaker=speaker_id, audio=audio_tensor.to(self.device)
        )

        # Create and return voice profile
        return VoiceProfile(
            segment=segment,
            speaker_id=speaker_id,
            model_type="csm",
            sample_rate=self._generator.sample_rate,
            metadata={
                "transcript_length": len(transcript),
                "audio_length_seconds": len(audio_tensor) / self._generator.sample_rate,
            },
        )

    def generate_speech(
        self,
        text: str | bytes | io.TextIOBase,
        voice_profile: VoiceProfile | None = None,
        output_path: str | None = None,
        max_length_ms: int = 10000,
        temperature: float = 0.7,
        topk: int = 30,
    ) -> torch.Tensor:
        """
        Generate speech using a voice profile.

        Args:
            text: Text to synthesize
            voice_profile: Voice profile from clone_voice()
            output_path: Path to save the audio (optional)
            max_length_ms: Maximum audio length in milliseconds
            temperature: Sampling temperature (lower = more deterministic)
            topk: Top-k sampling parameter

        Returns:
            Generated audio tensor
        """
        # Load model if not already loaded
        self._ensure_generator_loaded()

        # Resolve text input
        text = _resolve_text_input(text)

        # Set up context and speaker ID
        if voice_profile is not None:
            if voice_profile.model_type != "csm":
                raise ValueError(
                    f"Incompatible voice profile type: {voice_profile.model_type}"
                )

            context = [voice_profile.segment]
            speaker_id = voice_profile.speaker_id
        else:
            # No voice profile, use default speaker
            context = []
            speaker_id = 0

        # Add punctuation if missing to help with phrasing
        if not any(p in text for p in [".", ",", "!", "?"]):
            text = text + "."

        # Generate audio
        audio = self._generator.generate(
            text=text,
            speaker=speaker_id,
            context=context,
            max_audio_length_ms=max_length_ms,
            temperature=temperature,
            topk=topk,
        )

        # Save if path provided
        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            optional_import("torchaudio").save(
                output_path, audio.unsqueeze(0).cpu(), self._generator.sample_rate
            )

        return audio


# -----------------------------------------------------------------------------
# Factory function for creating speech models
# -----------------------------------------------------------------------------


def _lazy_factory(module: str, class_name: str) -> Callable[..., SpeechModel]:
    """A factory importing its backend on first use (backends import this module)."""

    def factory(**kwargs) -> SpeechModel:
        import importlib

        return getattr(importlib.import_module(module), class_name)(**kwargs)

    factory.__name__ = f"create_{class_name}"
    return factory


#: Backend name -> factory (keys lowercase). Add one with ``register_speech_model``.
speech_model_factories: dict[str, Callable[..., SpeechModel]] = {
    "csm": CSMSpeechModel,
    "elevenlabs": _lazy_factory("voxy.elevenlabs_model", "ElevenLabsSpeechModel"),
    "aix": _lazy_factory("voxy.aix_model", "AixSpeechModel"),
    "fal": _lazy_factory("voxy.fal_model", "FalSpeechModel"),
    "say": _lazy_factory("voxy.say_model", "SaySpeechModel"),
    "voicestudio": _lazy_factory("voxy.voicestudio_model", "VoiceStudioSpeechModel"),
    # Local voice cloning, each model in its own environment (voxy.local_clone)
    "f5tts": _lazy_factory("voxy.local_clone", "F5TTSSpeechModel"),
    "chatterbox": _lazy_factory("voxy.local_clone", "ChatterboxSpeechModel"),
    "xtts": _lazy_factory("voxy.local_clone", "XTTSSpeechModel"),
    "voxcpm": _lazy_factory("voxy.local_clone", "VoxCPMSpeechModel"),
    "qwen3tts": _lazy_factory("voxy.local_clone", "Qwen3TTSSpeechModel"),
    # Local stock voices, no reference clip (voxy.kokoro_model)
    "kokoro": _lazy_factory("voxy.kokoro_model", "KokoroSpeechModel"),
}


#: Other names for a backend -> its registry name (one model, one profile type).
backend_aliases: dict[str, str] = {
    "csm-1b": "csm",
    "f5-tts": "f5tts",
    "xtts-v2": "xtts",
    "xtts_v2": "xtts",
    "voxcpm2": "voxcpm",
    "qwen3-tts": "qwen3tts",
}


def canonical_backend(name: str) -> str:
    """The registry name of backend ``name`` (lowercased, aliases resolved).

    >>> canonical_backend("ElevenLabs"), canonical_backend("CSM-1B")
    ('elevenlabs', 'csm')
    """
    key = name.lower()
    return backend_aliases.get(key, key)


def register_speech_model(
    name: str, factory: Callable[..., SpeechModel], *, overwrite: bool = False
) -> Callable[..., SpeechModel]:
    """Register a backend (a class or ``**kwargs -> SpeechModel`` callable).

    Returns ``factory``, so it also works as a class decorator via ``functools.partial``.

    >>> class Echo(SpeechModel):
    ...     name = "echo"
    >>> _ = register_speech_model("echo", Echo)
    >>> type(create_speech_model("echo")).__name__
    'Echo'
    >>> register_speech_model("echo", Echo)
    Traceback (most recent call last):
      ...
    ValueError: A speech backend named 'echo' is already registered (pass overwrite=True)
    >>> del speech_model_factories["echo"]
    """
    key = name.lower()
    if key in speech_model_factories and not overwrite:
        raise ValueError(
            f"A speech backend named {name!r} is already registered "
            "(pass overwrite=True)"
        )
    speech_model_factories[key] = factory
    return factory


def create_speech_model(model_type: str = DFLT_VOXY_MODEL, **kwargs) -> SpeechModel:
    """
    Create a speech model of the specified type.

    Args:
        model_type: A key of ``speech_model_factories`` ('csm', 'csm-1b',
            'elevenlabs', 'aix', 'fal', 'say', 'voicestudio', or any registered); case-insensitive,
            aliases in ``backend_aliases`` accepted.
        **kwargs: Additional model-specific parameters

    Returns:
        SpeechModel instance

    Raises:
        ValueError: If the model type is not supported

    The returned model loads its (large) weights lazily, on first use:

    >>> model = create_speech_model("csm")
    >>> type(model).__name__
    'CSMSpeechModel'
    >>> type(create_speech_model("elevenlabs", api_key="unused")).__name__
    'ElevenLabsSpeechModel'
    >>> create_speech_model("no-such-model")
    Traceback (most recent call last):
      ...
    ValueError: Unsupported model type: no-such-model (supported: csm, elevenlabs, ...)
    """
    factories = {k.lower(): v for k, v in speech_model_factories.items()}
    factory = factories.get(canonical_backend(model_type))
    if factory is None:
        raise ValueError(
            f"Unsupported model type: {model_type} "
            f"(supported: {', '.join(speech_model_factories)})"
        )
    return factory(**kwargs)
