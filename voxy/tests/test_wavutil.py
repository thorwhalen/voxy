"""Tests for voxy.wavutil's one WAV decoder and the encoder's input layouts (#71)."""

import io
import shutil
import struct
import wave

import numpy as np
import pytest

from voxy.base import tensor_to_wav_bytes
from voxy.wavutil import (
    _ffmpeg_path,
    _adts_seconds,
    _media_seconds,
    _mp3_frame,
    _mp3_seconds,
    _run_ffmpeg,
    ffmpeg_decode,
    ffmpeg_encode,
    pcm_to_float,
    read_wav,
    write_wav,
)


def wav(
    frames: bytes,
    *,
    rate=8000,
    channels=1,
    width=2,
    tag=1,
    data_size=None,
    extensible=False,
):
    """A WAV payload built by hand (so headers the wave module won't write can be tested)."""
    block = channels * width
    if extensible:
        fmt = struct.pack(
            "<HHIIHH", 0xFFFE, channels, rate, rate * block, block, 8 * width
        )
        fmt += (
            struct.pack("<HHI", 22, 8 * width, 0)
            + struct.pack("<H", tag)
            + b"\x00" * 14
        )
    else:
        fmt = struct.pack(
            "<HHIIHH", tag, channels, rate, rate * block, block, 8 * width
        )
    size = len(frames) if data_size is None else data_size
    body = (
        b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", size)
        + frames
    )
    return b"RIFF" + struct.pack("<I", len(body)) + body


def test_round_trip_through_the_one_encoder_and_decoder():
    x = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
    samples, sr = read_wav(write_wav(x, 16000))
    assert sr == 16000 and np.allclose(samples, x, atol=1 / 32767)


def test_a_streamed_wav_with_a_placeholder_size_decodes():
    frames = np.array([0, 16384, -16384], "<i2").tobytes()
    for placeholder in (0, 0xFFFFFFFF):
        samples, _ = read_wav(wav(frames, data_size=placeholder))
        assert np.allclose(samples, [0, 0.5, -0.5], atol=1e-4)


def test_unsigned_8_bit_32_bit_float_and_extensible_headers():
    assert read_wav(wav(bytes([0, 128, 255]), width=1))[0].tolist() == [
        -1.0,
        0.0,
        0.9921875,
    ]
    floats = np.array([0.25, -0.75], "<f4").tobytes()
    assert read_wav(wav(floats, width=4, tag=3))[0].tolist() == [0.25, -0.75]
    pcm = np.array([32767, 0], "<i2").tobytes()
    assert read_wav(wav(pcm, extensible=True))[0].tolist() == [1.0, 0.0]


def test_channels_are_averaged():
    frames = np.array([32767, 0, 0, 32767], "<i2").tobytes()  # two stereo frames
    assert np.allclose(read_wav(wav(frames, channels=2))[0], [0.5, 0.5])


def test_it_reads_what_the_wave_module_writes_and_refuses_what_it_cannot():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(22050)
        w.writeframes(np.array([100, -100], "<i2").tobytes())
    assert read_wav(buffer.getvalue())[1] == 22050
    with pytest.raises(ValueError, match="Not WAV"):
        read_wav(b"ID3\x04" + b"\x00" * 40)
    with pytest.raises(ValueError, match="Unsupported WAV format"):
        read_wav(wav(b"\x00" * 8, width=4, tag=6))  # A-law


def test_pcm_decoding_drops_a_trailing_partial_sample():
    assert pcm_to_float(b"\x00\x00\xff").tolist() == [0.0]


def test_the_encoder_scales_unsigned_8_bit_around_128():
    silent = tensor_to_wav_bytes(np.full(4, 128, dtype=np.uint8), 8000)
    assert not read_wav(silent)[0].any()


def test_the_encoder_accepts_samples_by_channels():
    left_right = np.stack([np.full(100, 0.5), np.zeros(100)], axis=1)  # (100, 2)
    samples, _ = read_wav(tensor_to_wav_bytes(left_right, 8000))
    assert len(samples) == 100 and np.allclose(samples, 0.25, atol=1e-4)
    channels_first = left_right.T  # (2, 100)
    assert read_wav(tensor_to_wav_bytes(channels_first, 8000))[0].shape == (100,)


def test_a_trailing_chunk_after_placeholder_or_empty_data_is_not_audio():
    frames = np.array([0, 16384], "<i2").tobytes()
    info = b"LIST" + struct.pack("<I", 10) + b"INFOISFT\x02\x00"
    for placeholder in (0, 0xFFFFFFFF):
        samples, _ = read_wav(wav(frames + info, data_size=placeholder))
        assert np.allclose(samples, [0, 0.5], atol=1e-4)
    assert len(read_wav(wav(info, data_size=0))[0]) == 0  # really empty, then a LIST


def test_24_bit_pcm():
    frames = bytes([0xFF, 0xFF, 0x7F, 0x00, 0x00, 0x00])
    assert read_wav(wav(frames, width=3))[0].tolist() == [1.0, 0.0]


@pytest.mark.parametrize(
    "payload, match",
    [
        (b"RIFF\x00\x00\x00\x00WAVEfmt \x04\x00\x00\x00\x01\x00\x01\x00", "too short"),
        (None, "channels"),
    ],
)
def test_degenerate_fmt_chunks_are_refused(payload, match):
    if payload is None:
        payload = wav(b"\x00\x00", channels=0)
    with pytest.raises(ValueError, match=match):
        read_wav(payload)


def test_digital_silence_after_a_stray_chunk_id_is_still_audio():
    """b"LIST" inside the samples, then zeros: zeros must not read as zero-size chunks."""
    frames = np.zeros(1000, "<i2")
    frames[100:102] = np.frombuffer(b"LIST", "<i2")
    samples, _ = read_wav(wav(frames.tobytes(), data_size=0))
    assert len(samples) == 1000


def test_downsampling_does_not_alias():
    from voxy.wavutil import resample

    sr = 48000
    t = np.arange(sr) / sr
    above = resample(np.sin(2 * np.pi * 10000 * t), sr, 8000)  # above 8 kHz's Nyquist
    kept = resample(np.sin(2 * np.pi * 1000 * t), sr, 8000)
    rms = lambda y: float(np.sqrt(np.mean(y[500:-500] ** 2)))
    assert rms(above) < 0.01 and abs(rms(kept) - 0.707) < 0.02


def test_upsampling_invents_nothing_above_the_source_nyquist():
    """#105: a 24 kHz render into a 48 kHz narration gets no images above 12 kHz."""
    from voxy.wavutil import resample

    sr, out = 24000, 48000
    t = np.arange(sr) / sr
    y = resample(np.sin(2 * np.pi * 3000 * t), sr, out)
    middle = y[2000:-2000] * np.hanning(len(y) - 4000)
    spectrum = np.abs(np.fft.rfft(middle))
    freqs = np.fft.rfftfreq(len(middle), 1 / out)
    assert spectrum[freqs > 12500].max() / spectrum.max() < 1e-4  # below -80 dB
    ideal = np.sin(2 * np.pi * 3000 * np.arange(len(y)) / out)
    assert np.abs(y[2000:-2000] - ideal[2000:-2000]).max() < 1e-3


@pytest.mark.parametrize("n, src, dst", [(1, 16000, 48000), (2, 16000, 48000), (999, 24000, 44100), (10, 22050, 44100)])
def test_upsampling_lengths_and_short_inputs(n, src, dst):
    from voxy.wavutil import resample

    y = resample(np.ones(n, np.float32), src, dst)
    assert len(y) == round(n * dst / src) and np.isfinite(y).all()


def test_lowpass_keeps_the_length_of_a_short_input():
    from voxy.wavutil import lowpass

    for n in (1, 50, 254, 255, 1000):
        assert len(lowpass(np.ones(n), 4000, 48000)) == n


def test_a_placeholder_data_chunk_ends_at_a_trailing_chunk_of_any_id():
    """One walker (recode's) ends the placeholder data at a trailing chunk list that parses to the end (voxy#85)."""
    import struct

    frames = np.array([0, 16384, -16384, 8192], "<i2").tobytes()
    tail = b"ZZQX" + struct.pack("<I", 6) + b"abcdef"
    samples, _ = read_wav(wav(frames, data_size=0) + tail)
    assert samples.shape == (4,) and np.allclose(samples[:3], [0, 0.5, -0.5], atol=1e-4)


@pytest.mark.parametrize("piped", [False, True])
def test_flac_duration(tmp_path, piped):
    """Our FLAC states its duration; one written to a pipe is decoded instead."""
    try:
        ffmpeg = _ffmpeg_path(None)
    except RuntimeError:
        pytest.skip("needs ffmpeg")
    samples = np.zeros(12000, dtype=np.float32)
    if piped:
        cmd = [ffmpeg, "-loglevel", "error", "-i", "pipe:0", "-f", "flac", "pipe:1"]
        data = _run_ffmpeg(cmd, write_wav(samples, 8000), "encode")
    else:
        data = ffmpeg_encode(samples, 8000, "flac")
        # STREAMINFO's total-samples field: the low 36 bits of bytes 18-25
        assert int.from_bytes(data[18:26], "big") & (2**36 - 1) == len(samples)
    path = tmp_path / "a.flac"
    path.write_bytes(data)
    assert _media_seconds(path) == pytest.approx(1.5, abs=0.01)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("tags", [0, 1, 2])
def test_the_duration_of_raw_aac_is_counted_not_guessed(tmp_path, tags):
    sample_rate = 16_000
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, 2 * sample_rate)
    samples = np.concatenate([np.zeros(3 * sample_rate), noise]).astype(np.float32)
    path = tmp_path / "speech.aac"
    tag = b"ID3\x04\x00\x00\x00\x00\x00\x05" + b"\x00" * 5
    path.write_bytes(tag * tags + ffmpeg_encode(samples, sample_rate, "aac"))
    assert _media_seconds(path) == pytest.approx(5.0, abs=0.2)


def test_a_damaged_adts_stream_is_not_walked_to_a_wrong_duration(tmp_path):
    frame = bytes([0xFF, 0xF1, 0x60, 0x40, 0x01, 0x00, 0xFC, 0])  # 8 bytes at 16 kHz
    path = tmp_path / "x.aac"
    tag = b"TAG" + b"\x00" * 125
    for data, seconds in [
        (frame * 10, 10 * 1024 / 16000),
        (frame * 10 + tag, 10 * 1024 / 16000),
        (frame * 10 + tag + frame * 10, None),  # a tag that does not close the file
        (frame * 10 + frame[:7], None),  # a frame cut short, or a length too long
    ]:
        path.write_bytes(data)
        counted = _adts_seconds(path)
        assert counted[0] and counted[1] == (seconds and pytest.approx(seconds))


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("sample_rate, channels", [(44_100, 2), (22_050, 1), (8_000, 1)])
@pytest.mark.parametrize("header", [True, False])
def test_the_duration_of_a_variable_rate_mp3(tmp_path, header, sample_rate, channels):
    """Silence then noise: a guess from the first frames' bitrate is far off (#168)."""
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, 2 * sample_rate)
    samples = np.concatenate([np.zeros(3 * sample_rate), noise]).astype(np.float32)
    path = tmp_path / "speech.mp3"
    cmd = [_ffmpeg_path(None), "-loglevel", "error", "-i", "pipe:0", "-ac", str(channels),
           "-c:a", "libmp3lame", "-q:a", "4", "-write_xing", str(int(header)), str(path)]
    _run_ffmpeg(cmd, write_wav(samples, sample_rate), "encode")
    assert _mp3_seconds(path)[0] is not header
    # with no header, the encoder's padding (up to three frames) counts as audio
    slack = 0.01 if header else 3 * 1152 / sample_rate
    assert _media_seconds(path) == pytest.approx(5.0, abs=slack)
    if not header:
        decoded, rate = ffmpeg_decode(path.read_bytes())
        assert _media_seconds(path) == pytest.approx(len(decoded) / rate, abs=0.001)


def test_mp3_frames_are_counted_by_their_headers(tmp_path):
    def frame(second, third, length):
        return bytes([0xFF, second, third, 0xC4]) + b"\x00" * (length - 4)

    v1 = frame(0xFB, 0x90, 417)  # MPEG 1, 128 kbit/s, 44.1 kHz
    padded = frame(0xFB, 0x92, 418)
    louder = frame(0xFB, 0xE0, 1044)  # 320 kbit/s
    v2 = frame(0xF3, 0x80, 208)  # MPEG 2, 64 kbit/s, 22.05 kHz
    v25 = frame(0xE3, 0x48, 288)  # MPEG 2.5, 32 kbit/s, 8 kHz
    id3 = b"ID3\x04\x00\x00\x00\x00\x00\x05" + b"\x00" * 5
    end = b"TAG" + b"\x00" * 125
    ape = b"APETAGEX" + struct.pack("<IIII8x", 2000, 40, 1, 0xA0000000) + b"\x01" * 40
    path = tmp_path / "x.mp3"
    for data, seconds in [
        (v1 * 10, 10 * 1152 / 44100),
        (id3 + v1 + padded + louder + end, 3 * 1152 / 44100),
        (v2 * 10, 10 * 576 / 22050),
        (v25 * 10, 10 * 576 / 8000),
        (v1 * 10 + b"junk" * 10, None),  # damaged: not walked to a wrong duration
        (v1 * 10 + end + v1, None),  # a tag that does not close the file
        # cut in its last frame, zeros after it, an APE tag with or without an ID3v1 one
        (v1 * 9 + v1[:100], 10 * 1152 / 44100),
        (v1 * 10 + b"\x00" * 100_000, 10 * 1152 / 44100),
        (v1 * 10 + b"\x00" * 100_000 + b"x", None),
        (v1 * 10 + ape, 10 * 1152 / 44100),
        (v1 * 10 + ape + end, 10 * 1152 / 44100),
        (v1 * 10 + ape + v1, None),
        # a tag of 200 bytes (its size in 7-bit groups), with a footer
        (b"ID3\x04\x00\x10\x00\x00\x01\x48" + b"\x01" * 210 + v1 * 10, 10 * 1152 / 44100),
    ]:
        path.write_bytes(data)
        counted = _mp3_seconds(path)
        assert counted[0] and counted[1] == (seconds and pytest.approx(seconds))
    aac = bytes([0xFF, 0xF1, 0x60, 0x40, 0x01, 0x00, 0xFC, 0])
    for other in (b"", b"RIFF" * 20, aac * 10):
        path.write_bytes(other)
        assert _mp3_seconds(path) == (False, None)
    for at, mark, states in [
        (36, b"Xing\x00\x00\x00\x01", True),
        (38, b"Xing\x00\x00\x00\x0f", True),  # after a checksum
        (21, b"Info\x00\x00\x00\x01", True),
        (36, b"VBRI", True),
        (36, b"Xing\x00\x00\x00\x02", False),  # a mark that gives no count
    ]:
        path.write_bytes(v1[:at] + mark + v1[at + len(mark) :] + v1 * 10)
        assert _mp3_seconds(path)[0] is not states, (at, mark)


def test_every_mp3_header_gives_the_length_the_standard_says():
    kbps = {  # layer III, by version bits
        3: "32 40 48 56 64 80 96 112 128 160 192 224 256 320",
        2: "8 16 24 32 40 48 56 64 80 96 112 128 144 160",
    }
    rates = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000), 0: (11025, 12000, 8000)}
    for second in range(256):
        version, layer = second >> 3 & 3, second >> 1 & 3
        for third in range(256):
            got = _mp3_frame(bytes([0xFF, second, third, 0]))
            bitrate, rate = third >> 4, third >> 2 & 3
            if second < 0xE0 or version == 1 or layer != 1 or bitrate in (0, 15) or rate == 3:
                assert got is None
                continue
            hz = rates[version][rate]
            bits = 1000 * int(kbps[version or 2].split()[bitrate - 1])
            samples = 1152 if version == 3 else 576
            assert got == (samples * bits // (8 * hz) + (third >> 1 & 1), samples / hz)


@pytest.mark.parametrize("rate", [8000, 16000, 24000, 44100])
def test_ogg_encodes_at_any_rate_with_the_default_bitrate(rate):
    try:
        _ffmpeg_path(None)
    except RuntimeError:
        pytest.skip("needs ffmpeg")
    data = ffmpeg_encode(np.zeros(rate, dtype=np.float32), rate, "ogg")
    assert data[:4] == b"OggS"


def test_ogg_refuses_a_bitrate_the_caller_chose_and_cannot_have():
    try:
        _ffmpeg_path(None)
    except RuntimeError:
        pytest.skip("needs ffmpeg")
    with pytest.raises(RuntimeError):
        ffmpeg_encode(np.zeros(8000, dtype=np.float32), 8000, "ogg", bitrate="191k")


def test_ogg_asks_again_only_when_the_encoder_refuses(monkeypatch):
    import voxy.wavutil as wavutil

    asked = []

    def run(cmd, data, what, **kwargs):
        asked.append(cmd)
        raise RuntimeError("timed out")

    monkeypatch.setattr(wavutil, "_run_ffmpeg", run)
    with pytest.raises(RuntimeError, match="timed out"):
        ffmpeg_encode(np.zeros(10), 8000, "ogg", ffmpeg="ffmpeg")
    assert len(asked) == 1


def test_an_encode_warning_names_the_caller(monkeypatch):
    import contextlib

    import mixing.ffmpeg

    class Proc:
        message = "something odd"

        def communicate(self, data):
            return b"x", None

    monkeypatch.setattr(
        mixing.ffmpeg, "run_ffmpeg", lambda *a, **k: contextlib.nullcontext(Proc())
    )
    with pytest.warns(UserWarning) as caught:
        ffmpeg_encode(np.zeros(10), 8000, "mp3", ffmpeg="ffmpeg")
    assert caught[0].filename == __file__
