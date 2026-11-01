"""
Speech recognition and word/phrase timestamp alignment schema definitions.
"""

from typing import List

from pydantic import BaseModel, Field


class WordTimestamp(BaseModel):
    """
    Schema for a single word with microsecond start and end timestamps.
    """

    word: str = Field(..., description="Transcribed word text")
    start: float = Field(..., description="Start timestamp in seconds")
    end: float = Field(..., description="End timestamp in seconds")
    probability: float = Field(default=1.0, description="Confidence score (0.0 to 1.0)")


class SpeechSegment(BaseModel):
    """
    Schema for a sentence/phrase segment with word-level timestamps.
    """

    text: str = Field(..., description="Full text of sentence or phrase")
    start: float = Field(..., description="Segment start timestamp in seconds")
    end: float = Field(..., description="Segment end timestamp in seconds")
    words: List[WordTimestamp] = Field(default_factory=list, description="Word-level timestamps")


class SpeechAnalysis(BaseModel):
    """
    Complete speech recognition analysis container for audio or video files.
    """

    file_path: str = Field(..., description="Source audio/video file path")
    language: str = Field(default="en", description="Detected or specified speech language")
    duration: float = Field(..., description="Total audio duration in seconds")
    segments: List[SpeechSegment] = Field(default_factory=list, description="List of speech segments")
