"""
Mono PCM WAV in and out as float arrays, plus the few edits narration needs.

Every local backend and the reference-prep step exchange 16-bit PCM WAV files;
this module turns them into ``float32`` arrays in ``[-1, 1]`` and back, trims
silence, and joins pieces with pauses, using only numpy and the standard library.

>>> import numpy as np
>>> data = write_wav(np.array([0.0, 0.5, -0.5], dtype=np.float32), 8000)
>>> samples, sr = read_wav(data)
>>> sr, np.round(samples, 3).tolist()
(8000, [0.0, 0.5, -0.5])
"""

import functools
import io
import os
import subprocess
import tempfile
import warnings
import wave
from collections.abc import Callable

import numpy as np

PCM_SAMPLE_WIDTH = 2
PCM_SCALE = 32767.0
#: WAV ``fmt`` format tags: integer PCM, IEEE float, and the extensible wrapper.
WAVE_FORMAT_PCM, WAVE_FORMAT_FLOAT, WAVE_FORMAT_EXTENSIBLE = 1, 3, 0xFFFE
DFLT_SILENCE_DB = -45.0
DFLT_KEEP_MS = 60
FRAME_MS = 10
#: Bitrate when a render is encoded to a lossy format (mp3, aac, opus) and none is given.
DFLT_LOSSY_BITRATE = "192k"
#: Formats whose encoder takes a bitrate (``-b:a``).
LOSSY_FORMATS = frozenset({"mp3", "aac", "opus", "ogg"})
#: Formats that state no duration at all unless the muxer can seek back and write it
#: in the header, which a pipe does not allow.
SEEKABLE_FORMATS = frozenset({"flac"})
#: Raw (headerless) formats voxy backends return, and ffmpeg's names for them.
RAW_FORMATS = {"pcm": "s16le", "ulaw": "mulaw", "alaw": "alaw"}
#: Audio formats ffmpeg_decode / ffmpeg_encode handle, with the muxer ffmpeg
#: calls each one when that is not its own name.
FFMPEG_MUXERS = {"mp3": "mp3", "flac": "flac", "ogg": "ogg", "opus": "opus",
                 "aac": "adts", **RAW_FORMATS}  # fmt: skip


#: Layer III: bitrates (kbit/s) by header index from 1, for MPEG 1 then MPEG 2 and 2.5;
#: MPEG 1 sample rates (halved for MPEG 2, and again for 2.5).
_MP3_KBPS = (
    (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
    (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
)
_MP3_RATES = (44100, 48000, 32000)
#: Bytes of a first mp3 frame that hold its Xing, Info or VBRI mark, if it has one.
_MP3_HEADER_BYTES = 48

#: ADTS's sampling_frequency_index, in order.
_ADTS_RATES = (96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050,
               16000, 12000, 11025, 8000, 7350)  # fmt: skip


def pcm_to_float(raw: bytes, width: int = PCM_SAMPLE_WIDTH) -> np.ndarray:
    """Little-endian PCM samples of ``width`` bytes as floats in about ``[-1, 1]``
    (the most negative sample is a hair below -1).

    8-bit PCM is unsigned (silence is 128); a trailing partial sample (a stream cut
    mid-sample) is dropped.

    >>> pcm_to_float(b"\\x00\\x00\\xff\\x7f\\x01").tolist()
    [0.0, 1.0]
    >>> pcm_to_float(bytes([0, 128, 255]), 1).tolist()
    [-1.0, 0.0, 0.9921875]
    >>> pcm_to_float(bytes([0xFF, 0xFF, 0x7F, 0x00, 0x00, 0x80]), 3).tolist()
    [1.0, -1.0000001192092896]
    """
    raw = raw[: len(raw) - len(raw) % width]
    if width == 1:
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    if width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / PCM_SCALE
    if width == 3:  # 24-bit: each sample in the top 3 bytes of an int32, shifted down
        padded = np.zeros((len(raw) // 3, 4), dtype=np.uint8)
        padded[:, 1:] = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        return (padded.view("<i4").ravel() >> 8).astype(np.float32) / 8388607.0
    if width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483647.0
    raise ValueError(f"Unsupported PCM sample width: {width} bytes")


def _wav_chunks(data: bytes):
    """``(chunk id, body)`` of a RIFF/WAVE payload, the bodies as memoryviews (no copies).

    The walk is the fleet's one RIFF walker, ``recode.wav_chunks`` (a ``data`` chunk
    with a streaming-placeholder size ends where the chunks after it begin, or at the
    end of the payload).
    """
    from recode import wav_chunks

    view = memoryview(data)
    for chunk_id, offset, size in wav_chunks(data):
        yield chunk_id, view[offset : offset + size]


def read_wav_channels(source: str | os.PathLike | bytes) -> tuple[np.ndarray, int]:
    """``(samples (frames, channels), sample_rate)`` of a WAV (path or bytes).

    Integer PCM (8, 16, 24, 32 bit) and 32-bit float, plain or extensible headers,
    and streamed files whose header carries a placeholder size (the audio then ends
    at a trailing chunk such as ``LIST``, or at the end of the file).
    """
    if not isinstance(source, bytes):
        with open(source, "rb") as f:
            source = f.read()
    fmt = None
    for chunk, body in _wav_chunks(source):
        if chunk == b"fmt ":
            if len(body) < 16:
                raise ValueError(f"WAV fmt chunk too short ({len(body)} bytes)")
            tag, channels, rate = (
                int.from_bytes(body[i:j], "little") for i, j in ((0, 2), (2, 4), (4, 8))
            )
            width = int.from_bytes(body[14:16], "little") // 8
            if not (channels and width):
                raise ValueError(
                    f"WAV fmt chunk has {channels} channels of {width} bytes"
                )
            if tag == WAVE_FORMAT_EXTENSIBLE:
                if len(body) < 26:
                    raise ValueError(
                        "WAV extensible fmt chunk too short for its sub-format"
                    )
                tag = int.from_bytes(body[24:26], "little")  # the sub-format's tag
            fmt = (tag, channels, rate, width)
        elif chunk == b"data":
            if fmt is None:
                raise ValueError("WAV data chunk before its fmt chunk")
            tag, channels, rate, width = fmt
            if tag == WAVE_FORMAT_FLOAT and width == 4:
                samples = np.frombuffer(
                    body[: len(body) - len(body) % 4], "<f4"
                ).astype(np.float32)
            elif tag == WAVE_FORMAT_PCM:
                samples = pcm_to_float(body, width)
            else:
                raise ValueError(f"Unsupported WAV format: tag {tag}, {8 * width} bit")
            samples = samples[: len(samples) - len(samples) % channels]
            return samples.reshape(-1, channels), rate
    raise ValueError("WAV payload has no data chunk")


def read_wav(source: str | os.PathLike | bytes) -> tuple[np.ndarray, int]:
    """``(samples, sample_rate)`` of a WAV (path or bytes), channels averaged; reads
    what :func:`read_wav_channels` reads."""
    samples, rate = read_wav_channels(source)
    return samples.mean(axis=1) if samples.shape[1] > 1 else samples[:, 0], rate


def write_wav(samples, sample_rate: int) -> bytes:
    """Mono 16-bit PCM WAV bytes from floats in ``[-1, 1]`` (clipped)."""
    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1, 1) * PCM_SCALE).astype(
        "<i2"
    )
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(PCM_SAMPLE_WIDTH)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    return buffer.getvalue()


def write_wav_channels(samples, sample_rate: int) -> bytes:
    """32-bit float WAV bytes of ``samples`` ``(frames, channels)`` (or 1-D: mono),
    lossless, for handing audio to another process.

    >>> import numpy as np
    >>> x = np.array([[0.25, -0.5], [1.5, 0.0]], dtype=np.float32)
    >>> back, sr = read_wav_channels(write_wav_channels(x, 8000))
    >>> sr, back.tolist()
    (8000, [[0.25, -0.5], [1.5, 0.0]])
    """
    samples = np.asarray(samples, dtype="<f4")
    if samples.ndim == 1:
        samples = samples[:, None]
    frames, channels = samples.shape
    data = samples.tobytes()
    block = channels * 4
    fmt = (
        WAVE_FORMAT_FLOAT.to_bytes(2, "little")
        + channels.to_bytes(2, "little")
        + int(sample_rate).to_bytes(4, "little")
        + (int(sample_rate) * block).to_bytes(4, "little")
        + block.to_bytes(2, "little")
        + (32).to_bytes(2, "little")
    )
    body = b"WAVE" + b"fmt " + len(fmt).to_bytes(4, "little") + fmt
    body += b"data" + len(data).to_bytes(4, "little") + data
    return b"RIFF" + len(body).to_bytes(4, "little") + body


def frame_db(samples: np.ndarray, sample_rate: int, *, frame_ms: int = FRAME_MS):
    """RMS level (dBFS) of consecutive ``frame_ms`` frames.

    >>> frame_db(np.zeros(160), 8000).round().tolist()
    [-100.0, -100.0]
    """
    size = max(1, int(sample_rate * frame_ms / 1000))
    n = len(samples) // size
    frames = np.asarray(samples[: n * size], dtype=np.float64).reshape(n, size)
    rms = np.sqrt((frames**2).mean(axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-5))


def trim_silence(
    samples: np.ndarray,
    sample_rate: int,
    *,
    threshold_db: float = DFLT_SILENCE_DB,
    keep_ms: int = DFLT_KEEP_MS,
) -> np.ndarray:
    """Drop leading and trailing frames quieter than ``threshold_db`` (keeping ``keep_ms``).

    >>> x = np.concatenate([np.zeros(800), 0.5 * np.ones(800), np.zeros(800)])
    >>> len(trim_silence(x, 8000, keep_ms=0))
    800
    """
    levels = frame_db(samples, sample_rate)
    loud = np.flatnonzero(levels > threshold_db)
    if loud.size == 0:
        return samples[:0]
    size = max(1, int(sample_rate * FRAME_MS / 1000))
    keep = int(sample_rate * keep_ms / 1000)
    start = max(0, loud[0] * size - keep)
    end = min(len(samples), (loud[-1] + 1) * size + keep)
    return samples[start:end]


def silence(ms: float, sample_rate: int) -> np.ndarray:
    """``ms`` milliseconds of silence.

    >>> len(silence(250, 8000))
    2000
    """
    return np.zeros(int(sample_rate * ms / 1000), dtype=np.float32)


#: Taps of the anti-aliasing filter applied before downsampling (odd).
DFLT_LOWPASS_TAPS = 255
#: The filter's cutoff, as a share of the target rate's Nyquist frequency.
DFLT_LOWPASS_SHARE = 0.95


def lowpass(
    samples: np.ndarray,
    cutoff_hz: float,
    sample_rate: int,
    *,
    taps: int = DFLT_LOWPASS_TAPS,
) -> np.ndarray:
    """``samples`` with what lies above ``cutoff_hz`` removed (windowed-sinc FIR,
    Blackman window, zero phase: same length, no delay).

    >>> sr = 48000; t = np.arange(sr) / sr
    >>> hiss = lowpass(np.sin(2 * np.pi * 12000 * t), 4000, sr)
    >>> bool(np.abs(hiss[1000:-1000]).max() < 0.01)
    True
    """
    taps = taps + 1 - taps % 2  # odd: a centred, delay-free kernel
    n = np.arange(taps) - taps // 2
    kernel = np.sinc(2 * cutoff_hz / sample_rate * n) * np.blackman(taps)
    kernel /= kernel.sum()
    x = np.asarray(samples, np.float64)
    full = np.convolve(x, kernel)  # "same" would return len(kernel) for a short input
    start = (len(kernel) - 1) // 2
    return full[start : start + len(x)].astype(np.float32)


#: Samples mirrored at each edge before band-limited interpolation, so the FFT does not
#: wrap the end of the signal onto its start (a click at both ends).
UPSAMPLE_EDGE = 1024


def _upsample(samples: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """Band-limited interpolation (zero-padded spectrum): nothing above the source's
    Nyquist frequency is invented, unlike linear interpolation's images."""
    x = np.asarray(samples, np.float64)
    edge = min(UPSAMPLE_EDGE, len(x) - 1)
    padded = np.pad(x, edge, mode="reflect") if edge > 0 else x
    if len(padded) % 2:  # an even length keeps the source's Nyquist bin
        padded = np.append(padded, padded[-1])
    n_in, n_out = len(padded), int(round(len(padded) * to_rate / from_rate))
    spectrum = np.zeros(n_out // 2 + 1, np.complex128)
    source = np.fft.rfft(padded)
    spectrum[: len(source)] = source
    if n_in % 2 == 0:  # the source's Nyquist bin was the sum of two halves
        spectrum[len(source) - 1] /= 2
    y = np.fft.irfft(spectrum, n_out) * (n_out / n_in)
    start = int(round(edge * to_rate / from_rate))
    length = int(round(len(x) * to_rate / from_rate))
    return y[start : start + length].astype(np.float32)


def resample(samples: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """Resampling for joining pieces (use ffmpeg or soxr for masters): band-limited
    interpolation when upsampling (a 24 kHz render put into a 48 kHz narration gets no
    images above 12 kHz); when downsampling, low-passed below the target's Nyquist
    frequency (so it does not alias), then linearly interpolated. The whole clip is
    held in memory (about 1 GB to take 10 minutes from 24 to 48 kHz): fine for
    rendered words and lines; use ffmpeg or soxr for long recordings.

    >>> len(resample(np.zeros(100), 8000, 16000)), len(resample(np.zeros(100), 16000, 8000))
    (200, 50)
    """
    if from_rate == to_rate:
        return samples
    if to_rate > from_rate and len(samples) > 1:
        return _upsample(samples, from_rate, to_rate)
    if to_rate < from_rate:
        samples = lowpass(samples, DFLT_LOWPASS_SHARE * to_rate / 2, from_rate)
    n = int(round(len(samples) * to_rate / from_rate))
    positions = np.linspace(0, len(samples) - 1, n)
    return np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)


def check_audio_format(audio_format: str) -> None:
    """Raise ``ValueError`` (before any paid work) for a format ffmpeg_* can't do."""
    if audio_format != "wav" and audio_format not in FFMPEG_MUXERS:
        raise ValueError(
            f"Can't join audio in {audio_format!r}: use one of "
            f"{sorted({'wav', *FFMPEG_MUXERS})}, or ask the backend for WAV"
        )


def _ffmpeg_path(ffmpeg: str | None) -> str:
    """``ffmpeg``, else the fleet's lookup (``mixing.util.ffmpeg_exe``: ``$MIXING_FFMPEG``,
    ``PATH``, then imageio-ffmpeg's bundled build)."""
    if ffmpeg:
        return ffmpeg
    from mixing.util import ffmpeg_exe

    try:
        return ffmpeg_exe()
    except RuntimeError as e:
        raise RuntimeError(
            "This needs ffmpeg and it was not found: install it (brew install "
            "ffmpeg / apt install ffmpeg). For speech output alone, asking the "
            f"backend for WAV or PCM avoids it ({e})"
        ) from e


def _run_ffmpeg(
    cmd: list[str],
    data: bytes,
    what: str,
    *,
    timeout: float | None = None,
    stacklevel: int = 3,  # the caller of the voxy function that ran ffmpeg
) -> bytes:
    """ffmpeg's stdout for ``data`` on its stdin, through the fleet's runner
    (``mixing.ffmpeg.run_ffmpeg``: stderr kept, a ``timeout`` kills the process tree)."""
    from mixing.ffmpeg import run_ffmpeg

    with run_ffmpeg(
        cmd, what=what, stdin=subprocess.PIPE, stdout=subprocess.PIPE, timeout=timeout
    ) as proc:
        out, _ = proc.communicate(data)
    if proc.message:  # exit 0 with errors (-loglevel error): a damaged input
        warnings.warn(
            f"ffmpeg, while it did {what!r}: {proc.message[-500:]}",
            stacklevel=stacklevel,
        )
    return out


#: One frame of a stream that states nothing about its whole length: ``head`` (its first
#: bytes) -> ``(bytes to the next frame, seconds)``, or ``None`` when no frame starts there.
_FrameReader = Callable[[bytes], "tuple[int, float] | None"]


def _adts_frame(head: bytes) -> tuple[int, float] | None:
    """A frame of raw AAC: 1024 samples per block, its length stated."""
    # twelve sync bits, then a layer of 00 (MPEG audio such as mp3 has another)
    if len(head) < 7 or head[0] != 0xFF or head[1] & 0xF6 != 0xF0:
        return None
    rate_index = head[2] >> 2 & 0x0F
    length = (head[3] & 0x03) << 11 | head[4] << 3 | head[5] >> 5
    if rate_index >= len(_ADTS_RATES) or length < 7:
        return None
    return length, 1024 * ((head[6] & 0x03) + 1) / _ADTS_RATES[rate_index]


def _mp3_frame(head: bytes) -> tuple[int, float] | None:
    """A frame of mp3 (MPEG audio layer III): its length follows from its bitrate."""
    # eleven sync bits, a version (01 is reserved), then the layer: 01 is III
    if len(head) < 4 or head[0] != 0xFF or head[1] & 0xE6 != 0xE2:
        return None
    version = head[1] >> 3 & 0x03  # 3: MPEG 1, 2: MPEG 2, 0: MPEG 2.5
    bitrate_index, rate_index = head[2] >> 4, head[2] >> 2 & 0x03
    if version == 1 or bitrate_index in (0, 15) or rate_index == 3:
        return None
    halvings = {3: 0, 2: 1, 0: 2}[version]
    rate = _MP3_RATES[rate_index] >> halvings
    kbps = _MP3_KBPS[version != 3][bitrate_index - 1]
    samples = 1152 if version == 3 else 576
    padding = head[2] >> 1 & 0x01
    return samples // 8 * kbps * 1000 // rate + padding, samples / rate


def _states_its_length(frame: bytes) -> bool:
    """Whether an mp3's first frame is the header that says how long the file is."""
    for mark in (b"Xing", b"Info"):
        at = frame.find(mark)
        if at != -1:  # then flags, whose lowest bit says a count of frames follows
            return len(frame) > at + 7 and bool(frame[at + 7] & 0x01)
    return b"VBRI" in frame


def _adts_ends(f, position: int, size: int) -> bool:
    """Whether raw AAC may end at ``position``: only a partial header or a closing ID3v1
    tag may trail the last frame. A last frame longer than the file is truncated, or its
    stated length is damaged."""
    f.seek(position)
    rest = size - position
    return 0 <= rest < 7 or (rest == 128 and f.read(3) == b"TAG")


def _mp3_ends(f, position: int, size: int) -> bool:
    """Whether an mp3 may end at ``position``: tags or zeros may trail the last frame. One
    longer than the file was cut short; its length is no guess (its header gives it, at
    most some 1400 bytes), so it is the last."""
    f.seek(position)
    head = f.read(32)
    if head[:8] == b"APETAGEX":  # its size counts all but this header
        position += 32 + int.from_bytes(head[12:16], "little")
        f.seek(position)
        head = f.read(32)
    rest = size - position
    if rest < 7 or (rest == 128 and head[:3] == b"TAG"):
        return True
    if any(head):
        return False
    return not any(any(chunk) for chunk in iter(lambda: f.read(1 << 16), b""))


def _counted_seconds(
    path, frame: _FrameReader, ends: Callable[..., bool]
) -> tuple[bool, float | None]:
    """``(does the file start with such a frame, its duration)``, by walking the frames.

    Nothing is decoded. The duration is ``None`` when the walk stops where the audio does
    not end (``ends(file, position, size)``): a damaged stream. ID3v2 tags before the
    audio are skipped.
    """
    with open(path, "rb") as f:
        size = f.seek(0, os.SEEK_END)
        start = _after_id3v2(f)
        seconds, position = 0.0, start
        while True:
            f.seek(position)
            head = f.read(7)
            found = frame(head)
            if found is None:
                break
            position += found[0]
            seconds += found[1]
        if position == start:
            return False, None
        return True, seconds if ends(f, position, size) else None


def _after_id3v2(f) -> int:
    """Where the audio of the open file ``f`` starts, after any ID3v2 tags."""
    start = 0
    while True:
        f.seek(start)
        head = f.read(10)
        if head[:3] != b"ID3" or len(head) < 10:
            return start
        tag = 0
        for byte in head[6:10]:  # four 7-bit groups
            tag = tag << 7 | byte & 0x7F
        start += 10 + tag + (10 if head[5] & 0x10 else 0)  # and the footer


def _adts_seconds(path) -> tuple[bool, float | None]:
    """``(is it raw ADTS AAC, its duration)`` (:func:`_counted_seconds`)."""
    return _counted_seconds(path, _adts_frame, _adts_ends)


def _mp3_seconds(path) -> tuple[bool, float | None]:
    """``(is it an mp3 that does not say how long it is, its duration)``.

    An mp3 written to a file has a first frame (Xing, Info or VBRI) with its length;
    one written to a pipe, or cut from another between two frames, has none
    (:func:`_counted_seconds`). One cut inside a frame is not recognised.
    """
    with open(path, "rb") as f:
        f.seek(_after_id3v2(f))
        first = f.read(_MP3_HEADER_BYTES)
    if _mp3_frame(first) is None or _states_its_length(first):
        return False, None
    return _counted_seconds(path, _mp3_frame, _mp3_ends)


def _media_seconds(path, *, ffmpeg: str | None = None) -> float:
    """Duration of an audio file, by the fleet's probe (``mixing.probe``, no ffprobe
    needed; ffmpeg's banner states it in 10 ms steps). A file whose header states
    none (FLAC written to a pipe) is decoded and its samples counted. For raw AAC,
    and an mp3 with no length in its first frame, ffmpeg states a guess from the bitrate
    that can be many times off, so the frames are counted instead."""
    from mixing.probe import DEFAULT_PROBE_DURATION_TIMEOUT, probe

    for counted in (_adts_seconds, _mp3_seconds):
        states_none, seconds = counted(path)
        if states_none:
            break
    else:
        seconds = probe(
            path,
            ffprobe=None,
            ffmpeg=_ffmpeg_path(ffmpeg),
            timeout=DEFAULT_PROBE_DURATION_TIMEOUT,  # a stalled file must not hang
        ).duration
    if seconds is None:
        with open(path, "rb") as f:
            samples, sample_rate = ffmpeg_decode(
                f.read(), ffmpeg=ffmpeg, timeout=DEFAULT_PROBE_DURATION_TIMEOUT
            )
        if not len(samples):
            raise RuntimeError(f"{path} states no duration and holds no audio")
        seconds = len(samples) / sample_rate
    return seconds


def ffmpeg_decode(
    audio: bytes,
    *,
    audio_format: str | None = None,
    sample_rate: int | None = None,
    ffmpeg: str | None = None,
    timeout: float | None = None,
) -> tuple[np.ndarray, int]:
    """``(samples, sample_rate)`` of audio in any format ffmpeg reads (mp3, ...),
    channels averaged, like :func:`read_wav`.

    A raw format (``RAW_FORMATS``: pcm, ulaw, alaw) has no header, so it needs
    ``audio_format`` and ``sample_rate``. Raises ``RuntimeError`` (naming the
    remedy) when ffmpeg is not installed.
    """
    cmd = [_ffmpeg_path(ffmpeg), "-hide_banner", "-loglevel", "error"]
    if audio_format in RAW_FORMATS:
        if not sample_rate:
            raise ValueError(f"Raw {audio_format!r} audio needs its sample_rate")
        cmd += ["-f", RAW_FORMATS[audio_format], "-ar", str(sample_rate), "-ac", "1"]
    cmd += ["-i", "pipe:0", "-f", "wav", "-c:a", "pcm_f32le", "pipe:1"]
    return read_wav(_run_ffmpeg(cmd, audio, "decode", timeout=timeout))


def ffmpeg_encode(
    samples,
    sample_rate: int,
    audio_format: str,
    *,
    bitrate: str | None = DFLT_LOSSY_BITRATE,
    ffmpeg: str | None = None,
    timeout: float | None = None,
) -> bytes:
    """``samples`` (floats in ``[-1, 1]``) as ``audio_format`` bytes ('mp3', 'flac', ...).

    ``bitrate`` applies to the lossy formats (``LOSSY_FORMATS``); ``None`` leaves
    the encoder's default; ``timeout`` (seconds) kills a stuck ffmpeg.
    libvorbis ('ogg') refuses a bitrate too high for the sample rate: the value
    ``DFLT_LOSSY_BITRATE``, passed or not, is then left to the encoder, any other
    is an error.
    """
    check_audio_format(audio_format)
    encode = functools.partial(
        _encode, samples, sample_rate, audio_format, ffmpeg=ffmpeg, timeout=timeout
    )
    try:
        return encode(bitrate=bitrate)
    except RuntimeError as e:
        refused = audio_format == "ogg" and "encoder setup failed" in str(e)
        if not refused or bitrate != DFLT_LOSSY_BITRATE:
            raise
        return encode(bitrate=None)


def _encode(samples, sample_rate, audio_format, *, bitrate, ffmpeg, timeout) -> bytes:
    cmd = [_ffmpeg_path(ffmpeg), "-hide_banner", "-loglevel", "error", "-i", "pipe:0"]
    if bitrate and audio_format in LOSSY_FORMATS:
        cmd += ["-b:a", bitrate]
    cmd += ["-f", FFMPEG_MUXERS[audio_format]]
    wav, what = write_wav(samples, sample_rate), f"encode {audio_format}"
    if audio_format not in SEEKABLE_FORMATS:
        return _run_ffmpeg([*cmd, "pipe:1"], wav, what, timeout=timeout, stacklevel=4)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, f"out.{audio_format}")
        _run_ffmpeg([*cmd, out], wav, what, timeout=timeout, stacklevel=4)
        with open(out, "rb") as f:
            return f.read()
