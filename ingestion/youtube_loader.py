"""YouTube video transcript extractor.

Fetches captions via official/unofficial transcript APIs, with fallback audio downloading
and Whisper model transcription.
"""

import os
import re
import tempfile
from typing import Any, Dict, List
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from config.logging_config import get_logger

logger = get_logger(__name__)


def extract_youtube_video_id(url: str) -> str:
    """Extract 11-character YouTube video ID from various URL formats.

    Supports standard watch URLs, youtu.be short links, embed URLs, shorts, and live URLs.

    Args:
        url (str): YouTube video link.

    Returns:
        str: Extracted 11-character video ID.

    Raises:
        ValueError: If video ID cannot be parsed from the provided URL.
    """
    patterns = [
        r'(?:v=)([0-9A-Za-z_-]{11})',           # watch?v=
        r'(?:youtu\.be/)([0-9A-Za-z_-]{11})',     # short URL
        r'(?:embed/)([0-9A-Za-z_-]{11})',         # embed
        r'(?:shorts/)([0-9A-Za-z_-]{11})',        # shorts
        r'(?:live/)([0-9A-Za-z_-]{11})',          # live
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)

    # Direct ID string check
    if len(url) == 11 and re.match(r"^[0-9A-Za-z_-]{11}$", url):
        return url

    raise ValueError(f"Could not extract YouTube video ID from URL: {url}")


def get_transcript(video_url: str) -> List[Dict[str, Any]]:
    """Fetch caption transcript for YouTube video using youtube-transcript-api.

    Args:
        video_url (str): YouTube video URL or ID.

    Returns:
        List[Dict[str, Any]]: List of caption segments containing 'text' and 'start_seconds'.

    Raises:
        ValueError: If transcripts are disabled or not available.
    """
    video_id = extract_youtube_video_id(video_url)
    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=['en', 'en-US', 'en-GB'])
        segments: List[Dict[str, Any]] = []
        for item in transcript_list:
            text = item.get("text", "").strip()
            if text:
                segments.append({
                    "text": text,
                    "start_seconds": float(item.get("start", 0.0))
                })
        return segments
    except (TranscriptsDisabled, NoTranscriptFound) as exc:
        raise ValueError(f"No caption transcript available for video {video_id}: {str(exc)}") from exc
    except Exception as exc:
        raise ValueError(f"Failed to retrieve YouTube transcript: {str(exc)}") from exc


def transcribe_with_whisper(video_url: str) -> List[Dict[str, Any]]:
    """Fallback function: download audio via yt-dlp and transcribe using Whisper.

    Args:
        video_url (str): YouTube video URL.

    Returns:
        List[Dict[str, Any]]: List of transcribed segments with 'text' and 'start_seconds'.

    Raises:
        RuntimeError: If yt-dlp or whisper library is missing or audio extraction fails.
    """
    video_id = extract_youtube_video_id(video_url)
    
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp is required for Whisper audio fallback.") from exc

    try:
        import whisper
    except ImportError as exc:
        raise RuntimeError("openai-whisper library is not installed for audio fallback.") from exc

    with tempfile.TemporaryDirectory() as temp_dir:
        output_template = os.path.join(temp_dir, f"{video_id}.%(ext)s")
        ydl_opts = {
            'format': 'm4a/bestaudio/best',
            'outtmpl': output_template,
            'quiet': True,
            'no_warnings': True,
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'mp3',
                'preferredquality': '192',
            }],
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([video_url])
            
            mp3_path = os.path.join(temp_dir, f"{video_id}.mp3")
            if not os.path.exists(mp3_path):
                # Search for downloaded file in directory
                files = os.listdir(temp_dir)
                if not files:
                    raise FileNotFoundError("Audio download failed, no files created.")
                mp3_path = os.path.join(temp_dir, files[0])

            model = whisper.load_model("tiny")
            result = model.transcribe(mp3_path)

            segments: List[Dict[str, Any]] = []
            for seg in result.get("segments", []):
                text = seg.get("text", "").strip()
                if text:
                    segments.append({
                        "text": text,
                        "start_seconds": float(seg.get("start", 0.0))
                    })
            return segments

        except Exception as exc:
            raise RuntimeError(f"Whisper transcription fallback failed: {str(exc)}") from exc


def load_youtube(video_url: str) -> List[Dict[str, Any]]:
    """Primary entry point for YouTube video transcript loading.

    Tries youtube-transcript-api first; falls back to Whisper audio transcription if unavailable.

    Args:
        video_url (str): YouTube video URL or ID string.

    Returns:
        List[Dict[str, Any]]: List of transcript segments with timestamp metadata.

    Raises:
        ValueError: If both transcript extraction and Whisper fallback fail.
    """
    try:
        return get_transcript(video_url)
    except Exception as transcript_error:
        try:
            return transcribe_with_whisper(video_url)
        except Exception as whisper_error:
            raise ValueError(
                f"Failed to ingest YouTube video '{video_url}'. "
                f"Transcript error: {transcript_error}. Whisper fallback error: {whisper_error}"
            ) from whisper_error
