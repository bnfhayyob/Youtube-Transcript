#!/usr/bin/env python3
"""
YouTube Subtitle & Transcript Extractor
----------------------------------------
Extracts subtitles/transcripts from YouTube videos using two methods:
  1. youtube-transcript-api  (fast, no download needed)
  2. yt-dlp + openai-whisper (fallback for videos without subtitles)

Usage:
  python youtube_transcript.py <YOUTUBE_URL> [OPTIONS]

Options:
  --lang       Preferred subtitle language code (default: en)
  --whisper    Force Whisper transcription even if subtitles exist
  --format     Output format: txt | srt | both (default: both)
  --output     Output file base name (default: derived from video title)

Examples:
  python youtube_transcript.py https://www.youtube.com/watch?v=dQw4w9WgXcQ
  python youtube_transcript.py https://youtu.be/dQw4w9WgXcQ --lang fr --format srt
  python youtube_transcript.py https://www.youtube.com/watch?v=dQw4w9WgXcQ --whisper
"""

import argparse
import re
import sys
import os
import datetime

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def install_if_missing(package, import_name=None):
    """Auto-install a package if it's not already available."""
    import importlib, subprocess, site
    name = import_name or package
    try:
        importlib.import_module(name)
    except ImportError:
        print(f"[setup] Installing '{package}' ...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", package, "-q",
            "--index-url", "https://pypi.org/simple/",
        ])
        # Refresh import machinery so the newly installed package is discoverable
        importlib.invalidate_caches()
        try:
            user_site = site.getusersitepackages()
            if user_site not in sys.path:
                sys.path.insert(0, user_site)
        except AttributeError:
            pass


def sanitize_filename(name: str) -> str:
    return re.sub(r'[\\/*?:"<>|]', "_", name).strip()


def seconds_to_srt_time(seconds: float) -> str:
    td = datetime.timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    ms = int((seconds - int(seconds)) * 1000)
    h, rem = divmod(total_seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


# ─────────────────────────────────────────────────────────────────────────────
# Method 1 — youtube-transcript-api
# ─────────────────────────────────────────────────────────────────────────────

def fetch_via_transcript_api(video_id: str, lang: str):
    """Return list of transcript segments or None if unavailable."""
    install_if_missing("youtube-transcript-api", "youtube_transcript_api")
    from youtube_transcript_api import YouTubeTranscriptApi

    def normalise(raw):
        """Convert v1.x typed objects or v0.x dicts to a uniform list of dicts."""
        result = []
        for s in raw:
            if isinstance(s, dict):
                result.append(s)
            else:
                result.append({"text": s.text, "start": s.start, "duration": s.duration})
        return result

    try:
        api = YouTubeTranscriptApi()

        # v1.x renamed list_transcripts → list; try both
        list_fn = getattr(api, "list", None) or getattr(api, "list_transcripts", None)
        if list_fn:
            try:
                transcript_list = list_fn(video_id)
                for getter in [
                    lambda: transcript_list.find_transcript([lang]),
                    lambda: transcript_list.find_generated_transcript([lang]),
                ]:
                    try:
                        transcript = getter()
                        is_gen = getattr(transcript, "is_generated", False)
                        print(f"[✓] Found transcript: '{transcript.language}' "
                              f"({'auto-generated' if is_gen else 'manual'})")
                        return normalise(transcript.fetch())
                    except Exception:
                        continue
            except Exception:
                pass

        # Direct fetch fallback (v1.x: api.fetch; v0.x: api.get_transcript or class method)
        for fetch_fn, kwargs_list in [
            (getattr(api, "fetch", None), [{"languages": [lang]}]),
            (getattr(YouTubeTranscriptApi, "get_transcript", None), [{"languages": [lang]}]),
        ]:
            if not fetch_fn:
                continue
            for kwargs in kwargs_list:
                try:
                    raw = fetch_fn(video_id, **kwargs)
                    print("[✓] Fetched transcript via API")
                    return normalise(raw)
                except Exception:
                    continue

        print("[!] No transcript found via transcript API.")
        return None

    except Exception as e:
        print(f"[!] Transcript API error: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Method 2 — yt-dlp + Whisper
# ─────────────────────────────────────────────────────────────────────────────

def _setup_ffmpeg() -> str:
    """
    Return path to ffmpeg.exe, sourced from the imageio-ffmpeg bundle.
    The binary is copied once to ~/.yt_transcript_cache/ffmpeg.exe so that
    yt-dlp and Whisper (both look for 'ffmpeg' by name) can find it.
    """
    install_if_missing("imageio-ffmpeg", "imageio_ffmpeg")
    import imageio_ffmpeg, shutil

    cache_dir = os.path.join(os.path.expanduser("~"), ".yt_transcript_cache")
    os.makedirs(cache_dir, exist_ok=True)
    ffmpeg_dst = os.path.join(cache_dir, "ffmpeg.exe")

    if not os.path.exists(ffmpeg_dst):
        print("[setup] Caching ffmpeg binary ...")
        shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), ffmpeg_dst)

    if cache_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = cache_dir + os.pathsep + os.environ.get("PATH", "")

    return ffmpeg_dst


def fetch_via_whisper(url: str, lang: str = "en") -> list:
    """Download audio with yt-dlp then transcribe with Whisper."""
    install_if_missing("yt-dlp", "yt_dlp")
    install_if_missing("openai-whisper", "whisper")

    import yt_dlp, whisper, tempfile, glob

    ffmpeg_exe = _setup_ffmpeg()

    print("[*] Downloading audio with yt-dlp ...")
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_tpl = os.path.join(tmpdir, "audio.%(ext)s")
        ydl_opts = {
            # Download native audio format — no FFmpegExtractAudio postprocessor,
            # which requires ffprobe (not bundled with imageio-ffmpeg).
            "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio",
            "outtmpl": audio_tpl,
            "ffmpeg_location": ffmpeg_exe,
            "quiet": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        # Find the downloaded file
        files = glob.glob(os.path.join(tmpdir, "audio.*"))
        if not files:
            raise FileNotFoundError("Audio download failed.")

        audio_file = files[0]
        print(f"[✓] Audio downloaded: {os.path.basename(audio_file)}")
        print("[*] Transcribing with Whisper (this may take a minute) ...")

        model = whisper.load_model("base")
        # When the user wants English but the video may be in another language,
        # use Whisper's translate task to always output English.
        whisper_task = "translate" if lang == "en" else "transcribe"
        result = model.transcribe(audio_file, task=whisper_task, verbose=False)

    segments = [
        {
            "text": seg["text"].strip(),
            "start": seg["start"],
            "duration": seg["end"] - seg["start"],
        }
        for seg in result["segments"]
    ]
    print(f"[✓] Whisper transcription complete — {len(segments)} segments.")
    return segments


# ─────────────────────────────────────────────────────────────────────────────
# Output writers
# ─────────────────────────────────────────────────────────────────────────────

def write_txt(segments: list, path: str):
    with open(path, "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(seg["text"].strip() + "\n")
    print(f"[✓] Plain text saved → {path}")


def write_srt(segments: list, path: str):
    with open(path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            start = seg["start"]
            end = start + seg.get("duration", 2.0)
            f.write(f"{i}\n")
            f.write(f"{seconds_to_srt_time(start)} --> {seconds_to_srt_time(end)}\n")
            f.write(seg["text"].strip() + "\n\n")
    print(f"[✓] SRT subtitle file saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Video ID extractor
# ─────────────────────────────────────────────────────────────────────────────

def extract_video_id(url: str) -> str:
    patterns = [
        r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})",
        r"embed/([A-Za-z0-9_-]{11})",
        r"shorts/([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError(f"Could not extract video ID from URL: {url}")


def get_video_title(url: str) -> str:
    """Try to get the video title via yt-dlp (optional, best-effort)."""
    try:
        install_if_missing("yt-dlp", "yt_dlp")
        import yt_dlp
        with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True}) as ydl:
            info = ydl.extract_info(url, download=False)
            return sanitize_filename(info.get("title", "transcript"))
    except Exception:
        return "transcript"


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extract subtitles/transcript from a YouTube video."
    )
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument("--lang", default="en", help="Preferred language code (default: en)")
    parser.add_argument("--whisper", action="store_true",
                        help="Force Whisper transcription (ignores existing subtitles)")
    parser.add_argument("--format", choices=["txt", "srt", "both"], default="both",
                        help="Output format (default: both)")
    parser.add_argument("--output", default=None,
                        help="Base name for output files (without extension)")
    args = parser.parse_args()

    print(f"\n{'='*55}")
    print("  YouTube Transcript Extractor")
    print(f"{'='*55}")
    print(f"  URL    : {args.url}")
    print(f"  Lang   : {args.lang}")
    print(f"  Format : {args.format}")
    print(f"{'='*55}\n")

    # Extract video ID
    video_id = extract_video_id(args.url)
    print(f"[*] Video ID: {video_id}")

    # Determine output base name
    if args.output:
        base_name = sanitize_filename(args.output)
    else:
        print("[*] Fetching video title ...")
        base_name = get_video_title(args.url)

    print(f"[*] Output base name: {base_name}\n")

    # Get transcript segments
    segments = None

    if not args.whisper:
        print("[*] Trying youtube-transcript-api ...")
        segments = fetch_via_transcript_api(video_id, args.lang)

    if segments is None:
        print("\n[*] Falling back to yt-dlp + Whisper transcription ...")
        segments = fetch_via_whisper(args.url, args.lang)

    if not segments:
        print("\n[✗] Could not extract any transcript. Exiting.")
        sys.exit(1)

    print(f"\n[*] Total segments: {len(segments)}")

    # Write output files
    print()
    if args.format in ("txt", "both"):
        write_txt(segments, f"{base_name}.txt")
    if args.format in ("srt", "both"):
        write_srt(segments, f"{base_name}.srt")

    print("\n[✓] Done!")


if __name__ == "__main__":
    main()
