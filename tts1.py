"""
Podcast generator | Qwen3 TTS CLI

Commands
--------
  generate  Generate podcast from a .txt script
  regen     Regenerate a single segment
  list      List all recorded sessions
  show      Show all segments of a session
  play      Listen to a segment, range, or full podcast
"""

import os
import re
import sys
import json
import uuid
import argparse
import shutil
import subprocess
import threading
import numpy as np
import soundfile as sf
import torch
from pathlib import Path
from datetime import datetime
from pydub import AudioSegment
from local_config import MODEL_PATH

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
SCRIPT_DIR        = Path(__file__).parent
QWEN_MODEL_PATH   = MODEL_PATH
MUSIC_CLIP_PATH   = SCRIPT_DIR / "music_fade.mp3"   # 7-second intro/outro
BG_MUSIC_PATH     = SCRIPT_DIR / "full_bg_music.mp3" # soft background loop
BG_MUSIC_VOL_DB   = -30.5                            # volume reduction for bg
PODCASTS_DIR      = SCRIPT_DIR / "outputs" / "podcasts"
SAMPLE_RATE       = 24_000

PODCASTS_DIR.mkdir(parents=True, exist_ok=True)

# Standalone records file (mirrors storage/records.json but is independent).
STANDALONE_RECORDS_FILE = PODCASTS_DIR / "podcast_records.json"

# Default Qwen voice IDs passed to generate_custom_voice()
DEFAULT_HOST_VOICE  = "aiden"
DEFAULT_GUEST_VOICE = "ryan"

# Display / persona names shown in logs and saved to metadata
HOST_PERSONA_NAME  = "marcus"
GUEST_PERSONA_NAME = "david"


# ---------------------------------------------------------------------------
# pydub / ffmpeg patch
# ---------------------------------------------------------------------------
def _patch_pydub() -> None:
    """Ensure pydub can find ffmpeg, even on Windows where the exe name differs."""
    try:
        import imageio_ffmpeg as _ff
        _ffmpeg_path = _ff.get_ffmpeg_exe()
        _ffmpeg_dir  = os.path.dirname(_ffmpeg_path)
        _ffmpeg_copy = os.path.join(_ffmpeg_dir, "ffmpeg.exe")
        if not os.path.exists(_ffmpeg_copy):
            shutil.copy2(_ffmpeg_path, _ffmpeg_copy)
        os.environ["PATH"] = _ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")

        import pydub.utils as _pu

        _orig = _pu.mediainfo_json

        def _patched(filepath, read_ahead_limit=-1):
            try:
                return _orig(filepath, read_ahead_limit)
            except Exception:
                pass
            cmd = [_ffmpeg_copy, "-i", str(filepath), "-hide_banner", "-f", "null", "-"]
            res = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            _, se = res.communicate()
            se = se.decode("utf-8", "ignore")
            info: dict = {"streams": [], "format": {}}
            dm = re.search(r"Duration:\s*(\d+):(\d+):(\d+)\.(\d+)", se)
            if dm:
                h, m, s, cs = dm.groups()
                info["format"]["duration"] = str(
                    int(h) * 3600 + int(m) * 60 + int(s) + int(cs) / 100
                )
            am = re.search(r"Audio:\s*(\w+).*?(\d+)\s*Hz.*?(\w+).*?(\d+)\s*kb/s", se)
            if am:
                codec, sr2, _ch, br = am.groups()
                info["streams"].append({
                    "codec_type":     "audio",
                    "codec_name":     codec,
                    "sample_rate":    sr2,
                    "channels":       2 if "stereo" in se else 1,
                    "bit_rate":       str(int(br) * 1000),
                    "sample_fmt":     "fltp",
                    "bits_per_sample": 0,
                })
            elif "Audio:" in se:
                sm = re.search(r"Audio:\s*(\w+).*?(\d+)\s*Hz", se)
                stream: dict = {
                    "codec_type": "audio", "codec_name": "mp3",
                    "channels": 2, "sample_fmt": "fltp", "bits_per_sample": 0,
                }
                if sm:
                    stream["codec_name"]  = sm.group(1)
                    stream["sample_rate"] = sm.group(2)
                info["streams"].append(stream)
            return info

        _pu.mediainfo_json = _patched
        import pydub.audio_segment as _pa
        _pa.mediainfo_json = _patched
        AudioSegment.converter = _ffmpeg_copy
        print(f"[+] pydub patched -> {_ffmpeg_path}")

    except ImportError:
        print("[!] imageio_ffmpeg not installed - MP3 support may fail")
    except Exception as exc:
        print(f"[!] pydub patch failed: {exc}")


_patch_pydub()


# ---------------------------------------------------------------------------
# Qwen model - lazy singleton, loaded exactly once
# ---------------------------------------------------------------------------
_qwen_model      = None
_qwen_model_lock = threading.Lock()


def get_qwen_model():
    """Return the Qwen3 TTS model, loading it on first call (thread-safe)."""
    global _qwen_model
    if _qwen_model is not None:
        return _qwen_model
    with _qwen_model_lock:
        if _qwen_model is None:
            print("[>] Loading Qwen3 TTS model (first call - this may take a moment)...")
            from qwen_tts import Qwen3TTSModel
            _qwen_model = Qwen3TTSModel.from_pretrained(
                QWEN_MODEL_PATH,
                device_map="cpu",
                dtype=torch.float32,
            )
            print("[+] Qwen3 TTS model loaded.")
    return _qwen_model


# ---------------------------------------------------------------------------
# Script parser
# ---------------------------------------------------------------------------
_SEGMENT_RE = re.compile(
    r"^(host|guest)\s*:\s*(.*?)(?:\[instruct:\s*(.*?)\])?\s*$",
    re.IGNORECASE,
)


def parse_script(txt_path: str) -> list[dict]:
    """
    Parse a .txt file with lines like:
        host: Hello! [instruct: warm tone]
        guest: Thanks for having me.

    Returns a list of dicts: {role, text, instruct (or None)}.
    """
    segments: list[dict] = []
    with open(txt_path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            m = _SEGMENT_RE.match(line)
            if not m:
                if ":" in line:
                    print(f"[!] Line {lineno} skipped (unrecognised role): {line[:60]}")
                continue
            role    = m.group(1).lower()
            text    = m.group(2).strip()
            instruct = m.group(3).strip() if m.group(3) else None
            if not text:
                continue
            segments.append({"role": role, "text": text, "instruct": instruct})

    if not segments:
        raise ValueError(f"No valid host/guest lines found in '{txt_path}'")
    print(f"[+] Parsed {len(segments)} segments from '{txt_path}'")
    return segments


# ---------------------------------------------------------------------------
# Music helpers
# ---------------------------------------------------------------------------
def load_music_clip(target_sr: int) -> np.ndarray | None:
    """Load the intro/outro music clip as a mono float32 array."""
    if not MUSIC_CLIP_PATH.exists():
        print(f"[!] Intro/outro clip not found at {MUSIC_CLIP_PATH} - skipping")
        return None
    try:
        music   = AudioSegment.from_mp3(str(MUSIC_CLIP_PATH))
        music   = music.set_channels(1).set_frame_rate(target_sr)
        samples = np.array(music.get_array_of_samples(), dtype=np.float32) / 32768.0
        print(f"[+] Loaded intro/outro clip: {len(samples) / target_sr:.1f}s")
        return samples
    except Exception as exc:
        print(f"[!] Could not load intro/outro clip: {exc}")
        return None


def mix_background_music(audio_path: str, sample_rate: int, intro_s: float = 7.0) -> None:
    """
    Overlay background music softly on the body of the podcast, skipping
    the first and last `intro_s` seconds (which hold the intro/outro jingle).
    Overwrites the file in place.
    """
    if not BG_MUSIC_PATH.exists():
        print(f"[!] Background music not found at {BG_MUSIC_PATH} - skipping")
        return
    try:
        podcast  = AudioSegment.from_file(audio_path)
        total_ms = len(podcast)
        intro_ms = int(intro_s * 1000)
        if total_ms <= intro_ms * 2:
            print(f"[!] Podcast too short for background music ({total_ms / 1000:.1f}s) - skipping")
            return

        intro    = podcast[:intro_ms]
        body     = podcast[intro_ms:-intro_ms]
        outro    = podcast[-intro_ms:]
        body_ms  = len(body)

        bg = AudioSegment.from_file(str(BG_MUSIC_PATH))
        bg = bg + BG_MUSIC_VOL_DB
        bg = bg.set_frame_rate(podcast.frame_rate).set_channels(podcast.channels)

        # Loop background music to cover the body
        if len(bg) < body_ms:
            loops = (body_ms // len(bg)) + 1
            bg    = bg * loops
        bg = bg[:body_ms].fade_in(1000).fade_out(1000)

        final = intro + body.overlay(bg) + outro
        ext   = "wav" if audio_path.endswith(".wav") else "mp3"
        export_kwargs = {"bitrate": "192k"} if ext == "mp3" else {}
        final.export(audio_path, format=ext, **export_kwargs)
        print(f"[+] Background music mixed in ({len(final) / 1000:.1f}s total)")
    except Exception as exc:
        print(f"[!] Background music mixing failed: {exc}")


# ---------------------------------------------------------------------------
# Core: generate one TTS segment
# ---------------------------------------------------------------------------
def generate_segment(
    text: str,
    speaker: str,
    language: str = "English",
    instruct: str | None = None,
) -> tuple[np.ndarray, int]:
    """Generate audio for a single text segment. Returns (audio_array, sample_rate)."""
    model      = get_qwen_model()
    wavs, sr   = model.generate_custom_voice(
        text=text,
        language=language,
        speaker=speaker,
        instruct=instruct,
    )
    return wavs[0], sr


# ---------------------------------------------------------------------------
# Core: stitch segments + music into the final WAV
# ---------------------------------------------------------------------------
def stitch_podcast(
    segment_wav_paths: list[str],
    out_path: str,
    sample_rate: int,
    add_intro_outro: bool = True,
    add_bg_music: bool = True,
) -> tuple[np.ndarray, int]:
    """Read individual segment WAVs, stitch with music, and save to out_path."""
    parts: list[np.ndarray] = []
    music_clip = load_music_clip(sample_rate) if add_intro_outro else None

    if music_clip is not None:
        parts.append(music_clip)
    for p in segment_wav_paths:
        data, _ = sf.read(p)
        parts.append(data)
    if music_clip is not None:
        parts.append(music_clip)

    final = np.concatenate(parts)
    sf.write(out_path, final, sample_rate)

    if add_bg_music:
        mix_background_music(out_path, sample_rate)

    return final, sample_rate


# ---------------------------------------------------------------------------
# Save / update standalone records file
# ---------------------------------------------------------------------------
def _load_records_db() -> dict:
    """Load (or initialise) the standalone records JSON file."""
    if STANDALONE_RECORDS_FILE.exists():
        with open(STANDALONE_RECORDS_FILE, "r", encoding="utf-8") as fh:
            db = json.load(fh)
        if not isinstance(db, dict) or "records" not in db:
            db = {"records": []}
    else:
        db = {"records": []}
    return db


def save_to_records(record_id: str, metadata: dict) -> None:
    """
    Upsert a record into STANDALONE_RECORDS_FILE.

    The file format mirrors storage/records.json so it can be consumed by the
    same UI/tooling, but it is completely independent of the main project DB.

    Each entry:
        {
          "id":   "<uuid>",
          "data": {
            "id":          "<uuid>",
            "title":       "<podcast title>",
            "description": "<host & guest persona line>",
            "theme":       "standalone",
            "speakers":    [ {"title": "Marcus", ...}, {"title": "David", ...} ],
            "english":     { "filename": "...", "storage_path": "...", ... },
            "japanese":    null,
            "report_md":   null,
            "report_pdf":  null,
            "news_articles": null,
            "tts_segments": [ {...}, ... ],
            "created_at":  "<iso timestamp>"
          }
        }
    """
    db = _load_records_db()

    tts_segments = [
        {
            "role":             s["role"],
            "text":             s["text"],
            "speaker":          s["speaker"],
            "instruct":         s.get("instruct"),
            "duration_seconds": s["duration_seconds"],
        }
        for s in metadata.get("segments", [])
    ]

    podcast_file     = metadata.get("podcast_file", "")
    podcast_filename = Path(podcast_file).name if podcast_file else ""
    script_name      = Path(metadata.get("script_file", "podcast")).stem
    title            = script_name.replace("_", " ").replace("-", " ").title()
    host_name        = metadata.get("host_name",    HOST_PERSONA_NAME)
    guest_name       = metadata.get("guest_name",   GUEST_PERSONA_NAME)
    description      = f"Hosted by {host_name.title()}, featuring {guest_name.title()}"

    data = {
        "id":          record_id,
        "title":       title,
        "description": description,
        "theme":       "standalone",
        "speakers": [
            {
                "title":       host_name.title(),
                "description": f"Host · voice: {metadata.get('host_speaker', DEFAULT_HOST_VOICE)}",
            },
            {
                "title":       guest_name.title(),
                "description": f"Guest · voice: {metadata.get('guest_speaker', DEFAULT_GUEST_VOICE)}",
            },
        ],
        "english": {
            "filename":     podcast_filename,
            "storage_path": podcast_file,
            "content_type": "audio/wav",
            "public_url":   podcast_file,
        } if podcast_filename else None,
        "japanese":     None,
        "report_md":    None,
        "report_pdf":   None,
        "news_articles": None,
        "tts_segments": tts_segments or None,
        "created_at":   metadata.get("created_at", datetime.now().isoformat()),
    }

    entry       = {"id": record_id, "data": data}
    existing_ids = [r.get("id") for r in db["records"]]
    if record_id in existing_ids:
        idx = existing_ids.index(record_id)
        db["records"][idx] = entry
        print(f"[+] Records updated  (id: {record_id[:8]}...) -> {STANDALONE_RECORDS_FILE.name}")
    else:
        db["records"].insert(0, entry)   # newest first
        print(f"[+] Records appended (id: {record_id[:8]}...) -> {STANDALONE_RECORDS_FILE.name}")

    with open(STANDALONE_RECORDS_FILE, "w", encoding="utf-8") as fh:
        json.dump(db, fh, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Command: generate
# ---------------------------------------------------------------------------
def cmd_generate(args: argparse.Namespace) -> None:
    txt_path = args.script
    if not Path(txt_path).exists():
        print(f"[!] Script file not found: {txt_path}")
        sys.exit(1)

    host_speaker  = args.host
    guest_speaker = args.guest
    language      = args.language
    host_name     = HOST_PERSONA_NAME
    guest_name    = GUEST_PERSONA_NAME

    print(f"\n[>] Generating podcast from: {txt_path}")
    print(f"    Host    : {host_name} (Qwen voice: {host_speaker})")
    print(f"    Guest   : {guest_name} (Qwen voice: {guest_speaker})")
    print(f"    Language: {language}\n")

    segments      = parse_script(txt_path)
    timestamp     = datetime.now().strftime("%Y%m%d_%H%M%S")
    segment_records: list[dict] = []
    sample_rate   = SAMPLE_RATE

    for idx, seg in enumerate(segments):
        role     = seg["role"]
        text     = seg["text"]
        instruct = seg["instruct"]
        speaker  = host_speaker if role == "host" else guest_speaker
        persona  = host_name    if role == "host" else guest_name
        instruct_note = f" [instruct: {instruct}]" if instruct else ""

        print(
            f"  [{idx + 1}/{len(segments)}] {role.upper()} | {persona} (voice: {speaker})"
            f"{instruct_note}"
            f"\n      {text[:80]}{'...' if len(text) > 80 else ''}"
        )

        audio_data, sr = generate_segment(text, speaker, language, instruct)
        sample_rate    = sr

        seg_name = f"segment_{timestamp}_{idx + 1:03d}_{role}.wav"
        seg_path = PODCASTS_DIR / seg_name
        sf.write(str(seg_path), audio_data, sample_rate)

        duration = round(len(audio_data) / sample_rate, 2)
        segment_records.append({
            "index":            idx + 1,
            "role":             role,
            "persona_name":     persona,
            "speaker":          speaker,
            "text":             text,
            "instruct":         instruct,
            "audio_file":       str(seg_path),
            "duration_seconds": duration,
        })
        print(f"      [+] {duration:.1f}s -> {seg_path.name}")

    # Stitch all segments into one file
    print(f"\n[>] Stitching {len(segment_records)} segments...")
    podcast_name = f"podcast_{timestamp}.wav"
    podcast_path = str(PODCASTS_DIR / podcast_name)
    seg_wav_paths = [r["audio_file"] for r in segment_records]
    final_audio, sample_rate = stitch_podcast(seg_wav_paths, podcast_path, sample_rate)

    total_dur = round(len(final_audio) / sample_rate, 2)
    print(f"[+] Full podcast saved: {podcast_path} ({total_dur:.1f}s)")

    record_id = str(uuid.uuid4())

    metadata = {
        "record_id":      record_id,
        "podcast_file":   podcast_path,
        "script_file":    str(Path(txt_path).resolve()),
        "host_name":      host_name,
        "guest_name":     guest_name,
        "host_speaker":   host_speaker,
        "guest_speaker":  guest_speaker,
        "language":       language,
        "sample_rate":    sample_rate,
        "total_duration": total_dur,
        "segments":       segment_records,
        "created_at":     datetime.now().isoformat(),
    }
    meta_path = str(PODCASTS_DIR / f"podcast_{timestamp}_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)
    print(f"[+] Metadata saved: {meta_path}")

    save_to_records(record_id, metadata)
    print("\n[+] Done!\n")


# ---------------------------------------------------------------------------
# Command: regen (regenerate one segment)
# ---------------------------------------------------------------------------
def _resolve_meta(path_str: str) -> Path:
    """Resolve a metadata path, falling back to PODCASTS_DIR."""
    meta_path = Path(path_str)
    if not meta_path.exists():
        meta_path = PODCASTS_DIR / meta_path.name
    if not meta_path.exists():
        print(f"[!] Metadata file not found: {path_str}")
        sys.exit(1)
    return meta_path


def cmd_regen(args: argparse.Namespace) -> None:
    meta_path = _resolve_meta(args.metadata)
    with open(meta_path, "r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    segments  = metadata["segments"]
    seg_idx   = args.segment_index  # 1-based

    if seg_idx < 1 or seg_idx > len(segments):
        print(f"[!] Segment index {seg_idx} out of range (1-{len(segments)})")
        sys.exit(1)

    seg      = segments[seg_idx - 1]
    text     = args.text     if args.text     else seg["text"]
    speaker  = args.speaker  if args.speaker  else seg["speaker"]
    instruct = args.instruct if args.instruct else seg.get("instruct")
    language = args.language if args.language else metadata.get("language", "English")
    role     = seg["role"]

    print(f"\n[>] Regenerating segment {seg_idx}/{len(segments)}")
    print(f"    Role    : {role}")
    print(f"    Speaker : {speaker}")
    print(f"    Language: {language}")
    if instruct:
        print(f"    Instruct: {instruct}")
    print(f"    Text    : {text[:120]}{'...' if len(text) > 120 else ''}\n")

    audio_data, sr = generate_segment(text, speaker, language, instruct)
    sample_rate    = sr

    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_seg_name = f"segment_{timestamp}_{seg_idx:03d}_{role}_regen.wav"
    new_seg_path = str(PODCASTS_DIR / new_seg_name)
    sf.write(new_seg_path, audio_data, sample_rate)
    print(f"[+] New segment saved: {new_seg_name} ({len(audio_data) / sr:.1f}s)")

    # Patch segment record
    seg.update({
        "audio_file":       new_seg_path,
        "text":             text,
        "speaker":          speaker,
        "instruct":         instruct,
        "duration_seconds": round(len(audio_data) / sr, 2),
    })
    metadata["segments"][seg_idx - 1] = seg

    # Re-stitch full podcast
    print("\n[>] Re-stitching full podcast...")
    seg_wav_paths = [s["audio_file"] for s in metadata["segments"]]
    podcast_name  = f"podcast_{timestamp}_restitched.wav"
    podcast_path  = str(PODCASTS_DIR / podcast_name)
    final_audio, sr = stitch_podcast(seg_wav_paths, podcast_path, sample_rate)

    total_dur = round(len(final_audio) / sr, 2)
    print(f"[+] Re-stitched podcast: {podcast_path} ({total_dur:.1f}s)")

    metadata["podcast_file"]    = podcast_path
    metadata["total_duration"]  = total_dur
    metadata["last_regen"]      = datetime.now().isoformat()

    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)
    print(f"[+] Metadata updated: {meta_path}")

    record_id = metadata.get("record_id")
    if record_id:
        save_to_records(record_id, metadata)
    else:
        print("[!] No record_id in metadata - records file not updated (re-generate to fix)")

    print("\n[+] Done!\n")


# ---------------------------------------------------------------------------
# Command: list sessions
# ---------------------------------------------------------------------------
def cmd_list(_args: argparse.Namespace) -> None:
    metas = sorted(PODCASTS_DIR.glob("*_metadata.json"), reverse=True)
    if not metas:
        print("No sessions found in", PODCASTS_DIR)
        return
    print(f"\n{'#':<4} {'Created':<22} {'Segments':<10} {'Duration':<12} File")
    print("-" * 90)
    for i, mp in enumerate(metas, 1):
        try:
            with open(mp, "r", encoding="utf-8") as fh:
                m = json.load(fh)
            created = m.get("created_at", "?")[:19]
            n_segs  = len(m.get("segments", []))
            dur     = f"{m.get('total_duration', 0):.1f}s"
            print(f"{i:<4} {created:<22} {n_segs:<10} {dur:<12} {mp.name}")
        except Exception as exc:
            print(f"{i:<4} (could not read: {exc})")
    print()


# ---------------------------------------------------------------------------
# Command: show segments of a session
# ---------------------------------------------------------------------------
def cmd_show(args: argparse.Namespace) -> None:
    meta_path = _resolve_meta(args.metadata)
    with open(meta_path, "r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    host_name  = metadata.get("host_name",  HOST_PERSONA_NAME)
    guest_name = metadata.get("guest_name", GUEST_PERSONA_NAME)
    print(f"\n[>] Session: {meta_path.name}")
    print(
        f"    Host : {host_name} (voice: {metadata.get('host_speaker')})"
        f"  |  Guest: {guest_name} (voice: {metadata.get('guest_speaker')})"
    )
    print(f"    Lang : {metadata.get('language')}  |  Duration: {metadata.get('total_duration')}s")
    print(f"    File : {metadata.get('podcast_file')}\n")

    print(f"{'#':<5} {'Role':<8} {'Persona':<10} {'Voice':<12} {'Dur':<8} {'Instruct':<25} Text")
    print(" " + "-" * 110)
    for seg in metadata.get("segments", []):
        idx          = seg.get("index", "?")
        role         = seg.get("role", "?").upper()
        persona      = seg.get("persona_name", "-")
        speaker      = seg.get("speaker", "?")
        dur          = f"{seg.get('duration_seconds', 0):.1f}s"
        instruct     = seg.get("instruct") or "-"
        text_preview = seg.get("text", "")[:50]
        if len(seg.get("text", "")) > 50:
            text_preview += "..."
        print(f" {idx:<5} {role:<8} {persona:<10} {speaker:<12} {dur:<8} {instruct:<25} {text_preview}")
    print()


# ---------------------------------------------------------------------------
# Command: play
# ---------------------------------------------------------------------------
def _play_audio(data: np.ndarray, sr: int) -> None:
    """Play a numpy audio array and wait for completion or Ctrl+C."""
    import sounddevice as sd
    try:
        sd.play(data, sr)
        sd.wait()
    except KeyboardInterrupt:
        sd.stop()
        print("\n[>] Stopped.")


def cmd_play(args: argparse.Namespace) -> None:
    meta_path = _resolve_meta(args.metadata)
    with open(meta_path, "r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    segments = metadata.get("segments", [])

    # Full podcast
    if args.segment_index is None:
        podcast_file = metadata.get("podcast_file", "")
        if not podcast_file or not Path(podcast_file).exists():
            print(f"[!] Podcast file not found: {podcast_file}")
            sys.exit(1)
        print(f"\n[>] Playing full podcast ({metadata.get('total_duration', '?')}s)")
        print(f"    {Path(podcast_file).name}")
        print("    Press Ctrl+C to stop.\n")
        data, sr = sf.read(podcast_file)
        _play_audio(data, sr)
        return

    # Parse range (e.g. "2-5") or single index
    raw = str(args.segment_index)
    if "-" in raw:
        try:
            start_s, end_s = raw.split("-", 1)
            start_idx, end_idx = int(start_s), int(end_s)
        except ValueError:
            print(f"[!] Invalid range '{raw}'. Use e.g. '2-5' or a single number.")
            sys.exit(1)
    else:
        try:
            start_idx = end_idx = int(raw)
        except ValueError:
            print(f"[!] Invalid segment index '{raw}'.")
            sys.exit(1)

    if start_idx < 1 or end_idx > len(segments) or start_idx > end_idx:
        print(f"[!] Segment range {start_idx}-{end_idx} out of bounds (1-{len(segments)})")
        sys.exit(1)

    selected = segments[start_idx - 1 : end_idx]

    # Single segment
    if len(selected) == 1:
        seg = selected[0]
        wav = seg.get("audio_file", "")
        if not wav or not Path(wav).exists():
            print(f"[!] Audio file not found: {wav}")
            sys.exit(1)
        persona = seg.get("persona_name", seg.get("role", "?"))
        print(
            f"\n[>] Segment {seg['index']} [{seg['role'].upper()} | {persona}]"
            f" ({seg['duration_seconds']}s)"
        )
        print(f"    \"{seg['text'][:100]}{'...' if len(seg['text']) > 100 else ''}\"")
        if seg.get("instruct"):
            print(f"    instruct: {seg['instruct']}")
        print("    Press Ctrl+C to stop.\n")
        data, sr = sf.read(wav)
        _play_audio(data, sr)
        return

    # Range of segments: concatenate and play
    print(f"\n[>] Playing segments {start_idx}-{end_idx} ({len(selected)} segments)")
    parts: list[np.ndarray] = []
    sr_ref = None
    for seg in selected:
        wav = seg.get("audio_file", "")
        if not wav or not Path(wav).exists():
            print(f"[!] Skipping segment {seg['index']} - file not found: {wav}")
            continue
        persona = seg.get("persona_name", seg.get("role", "?"))
        print(
            f"  {seg['index']:>3}. [{seg['role'].upper():<5} | {persona:<8}]"
            f" {seg['duration_seconds']}s  "
            f"{seg['text'][:60]}{'...' if len(seg['text']) > 60 else ''}"
        )
        data, sr = sf.read(wav)
        if sr_ref is None:
            sr_ref = sr
        parts.append(data)

    if not parts:
        print("[!] No valid segment files found.")
        sys.exit(1)

    combined = np.concatenate(parts)
    total    = round(len(combined) / sr_ref, 1)
    print(f"\n    Total: {total}s  |  Press Ctrl+C to stop.\n")
    _play_audio(combined, sr_ref)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Podcast generator | Qwen3 TTS CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest="command", required=True)

    # generate
    gen = sub.add_parser("generate", help="Generate a podcast from a .txt script")
    gen.add_argument("script", help="Path to the .txt script file")
    gen.add_argument(
        "--host", default=DEFAULT_HOST_VOICE,
        help=f"Qwen voice ID for the host (default: {DEFAULT_HOST_VOICE})",
    )
    gen.add_argument(
        "--guest", default=DEFAULT_GUEST_VOICE,
        help=f"Qwen voice ID for the guest (default: {DEFAULT_GUEST_VOICE})",
    )
    gen.add_argument(
        "--language", default="English",
        help="TTS language: English | Japanese (default: English)",
    )

    # regen
    rg = sub.add_parser("regen", help="Regenerate a single segment")
    rg.add_argument("metadata",       help="Path to the session *_metadata.json")
    rg.add_argument("segment_index",  type=int, help="1-based segment number to regenerate")
    rg.add_argument("--text",     default=None, help="Override the segment text")
    rg.add_argument("--speaker",  default=None, help="Override the speaker voice ID")
    rg.add_argument("--instruct", default=None, help="Voice style instruction (e.g. 'speak slowly')")
    rg.add_argument("--language", default=None, help="Override TTS language for this segment")

    # list
    sub.add_parser("list", help="List all recorded sessions")

    # show
    sh = sub.add_parser("show", help="Show all segments of a session")
    sh.add_argument("metadata", help="Path to the session *_metadata.json")

    # play
    pl = sub.add_parser("play", help="Listen to a segment, range, or full podcast")
    pl.add_argument("metadata", help="Path to the session *_metadata.json")
    pl.add_argument(
        "segment_index", nargs="?", default=None,
        help="Segment to play: single number (3), range (2-5), or omit for the full podcast",
    )

    return p


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = build_parser()
    args   = parser.parse_args()

    dispatch = {
        "generate": cmd_generate,
        "regen":    cmd_regen,
        "list":     cmd_list,
        "show":     cmd_show,
        "play":     cmd_play,
    }
    dispatch[args.command](args)