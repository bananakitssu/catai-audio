"""Neural audio codec components."""

from catai_audio.models.codec.model import AudioCodec
from catai_audio.models.codec.quantizer import ResidualVectorQuantizer

__all__ = ["AudioCodec", "ResidualVectorQuantizer"]
