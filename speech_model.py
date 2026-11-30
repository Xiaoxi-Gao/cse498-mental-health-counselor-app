from functools import lru_cache
from io import BytesIO

import ctranslate2
from faster_whisper import WhisperModel


MODEL_NAME = "small.en"
LANGUAGE = "en"
BEAM_SIZE = 5


@lru_cache(maxsize=1)
def get_whisper_model():
    """
    Load the faster-whisper model once per Python process.

    The class project is designed for the Lehigh GPU server, so CUDA + FP16
    is preferred. If CUDA initialization fails, the function falls back to
    CPU + INT8 so the web app remains usable.
    """
    try:
        model = WhisperModel(
            MODEL_NAME,
            device="cuda",
            compute_type="float16",
        )
        return model, "cuda", "float16"
    except Exception:
        model = WhisperModel(
            MODEL_NAME,
            device="cpu",
            compute_type="int8",
        )
        return model, "cpu", "int8"


def transcribe_audio(audio_source):
    """
    Transcribe an English counselor response.

    Parameters
    ----------
    audio_source:
        May be a filesystem path, a Streamlit UploadedFile, a BytesIO object,
        or raw bytes.

    Returns
    -------
    dict with transcript, language information, model/device metadata, and
    per-segment timing information.
    """
    if audio_source is None:
        raise ValueError("No audio was provided.")

    if isinstance(audio_source, (bytes, bytearray)):
        audio_source = BytesIO(audio_source)

    # Streamlit UploadedFile and BytesIO are seekable file-like objects.
    if hasattr(audio_source, "seek"):
        audio_source.seek(0)

    model, device, compute_type = get_whisper_model()

    segments, info = model.transcribe(
        audio_source,
        language=LANGUAGE,
        beam_size=BEAM_SIZE,
        vad_filter=True,
    )

    # faster-whisper returns a generator; iterating actually performs inference.
    segment_list = list(segments)

    transcript = " ".join(
        segment.text.strip()
        for segment in segment_list
        if segment.text and segment.text.strip()
    ).strip()

    if not transcript:
        raise RuntimeError(
            "No speech could be transcribed. Please try a clearer or longer recording."
        )

    return {
        "text": transcript,
        "language": getattr(info, "language", LANGUAGE),
        "language_probability": float(
            getattr(info, "language_probability", 1.0) or 0.0
        ),
        "model": MODEL_NAME,
        "device": device,
        "compute_type": compute_type,
        "segments": [
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": segment.text.strip(),
            }
            for segment in segment_list
        ],
    }


def get_speech_backend_info():
    """Return lightweight backend information for debugging/reporting."""
    try:
        cuda_compute_types = sorted(
            ctranslate2.get_supported_compute_types("cuda")
        )
    except Exception:
        cuda_compute_types = []

    model, device, compute_type = get_whisper_model()

    return {
        "model": MODEL_NAME,
        "device": device,
        "compute_type": compute_type,
        "cuda_compute_types": cuda_compute_types,
    }
