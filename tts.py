"""
Podcast generator | Qwen3 TTS CLI

Commands
--------
  generate Generate podcast from a .txt script
  regen Regenerate a single segment
  list List all recorded sessions
  show Show all segments of a session
  play Listen to a segment, range, or full podcast
"""

import os
import re
import sys
import json
import uuid
import argparse
import shutil
import subprocess
import numpy as np
import soundfile as sf
import torch
import sounddevice as sd
from pathlib import Path
from datetime import datetime
from pydub import AudioSegment
from local_config import MODEL_PATH

# --------------------------------------------------------------------------------
# -  Paths & constants (mirrors core/config.py)
# --------------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).parent
QWEN_MODEL_PATH = MODEL_PATH
MUSIC_CLIP_PATH = SCRIPT_DIR / "music_fade.mp3" # 7-s intro/outro clip
BG_MUSIC_PATH = SCRIPT_DIR / "full_bg_music.mp3" # soft background loop
BG_MUSIC_VOL_DB = -30.5 # volume reduction for bg
PODCASTS_DIR = SCRIPT_DIR / "outputs" / "podcasts"
SAMPLE_RATE = 24000
PODCASTS_DIR.mkdir(parents=True, exist_ok=True)

# Standalone records file - mirrors storage/records.json format but is fully
# independent of the main project database. The UI (or any other consumer)
# can point at this file to display podcasts created by podcast_gen.py.
STANDALONE_RECORDS_FILE = PODCASTS_DIR / "podcast_records.json"

# Default Qwen voice IDs fed to generate_custom_voice()
DEFAULT_HOST_VOICE = "aiden" # Qwen speaker for the host role
DEFAULT_GUEST_VOICE = "ryan" # Qwen speaker for the guest role

# Display / persona names shown in logs and saved to metadata
HOST_PERSONA_NAME = "marcus"
GUEST_PERSONA_NAME = "david"

# --------------------------------------------------------------------------------
# -  pydub / ffmpeg patch (identical to core/config.py)
# --------------------------------------------------------------------------------
def _patch_pydub():
    try:
        import imageio_ffmpeg as _ff
        _ffmpeg_path = _ff.get_ffmpeg_exe()
        _ffmpeg_dir = os.path.dirname(_ffmpeg_path)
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
            info = {"streams": [], "format": {}}
            dm = re.search(r"Duration:\s*(\d+):(\d+):(\d+)\.(\d+)", se)
            if dm:
                h, m, s, cs = dm.groups()
                info["format"]["duration"] = str(int(h)*3600 + int(m)*60 + int(s) + int(cs)/100)
            am = re.search(r"Audio:\s*(\w+).*?(\d+)\s*Hz.*?(\w+).*?(\d+)\s*kb/s", se)
            if am:
                codec, sr2, ch, br = am.groups()
                info["streams"].append({
                    "codec_type": "audio", "codec_name": codec, "sample_rate": sr2,
                    "channels": 2 if "stereo" in se else 1,
                    "bit_rate": str(int(br)*1000), "sample_fmt": "fltp", "bits_per_sample": 0
                })
            elif "Audio:" in se:
                sm = re.search(r"Audio:\s*(\w+).*?(\d+)\s*Hz", se)
                stream = {"codec_type": "audio", "codec_name": "mp3", "channels": 2,
                          "sample_fmt": "fltp", "bits_per_sample": 0}
                if sm:
                    stream["codec_name"] = sm.group(1)
                    stream["sample_rate"] = sm.group(2)
                info["streams"].append(stream)
            return info

        _pu.mediainfo_json = _patched
        import pydub.audio_segment as _pa
        _pa.mediainfo_json = _patched
        AudioSegment.converter = _ffmpeg_copy
        print(f"âœ… pydub patched -> {_ffmpeg_path}")
    except ImportError:
        print("âš ï¸ imageio_ffmpeg not installed -  MP3 support may fail")
    except Exception as e:
        print(f"âš ï¸ pydub patch failed: {e}")

_patch_pydub()

# --------------------------------------------------------------------------------
# â Qwen model (lazy singleton)
# --------------------------------------------------------------------------------
_qwen_model = None

def get_qwen_model():
    global _qwen_model
    if _qwen_model is None:
        print("â¬œ Loading Qwen3 TTS model (first time, takes a moment)â€¦")
        from qwen_tts import Qwen3TTSModel
        _qwen_model = Qwen3TTSModel.from_pretrained(
            QWEN_MODEL_PATH,
            device_map="cpu",
            dtype=torch.float32,
        )
        print("âœ… Qwen3 TTS model loaded.")
    return _qwen_model

# --------------------------------------------------------------------------------
# -  Script parser
# --------------------------------------------------------------------------------
_SEGMENT_RE = re.compile(
    r"^(host|guest)\s*:\s*(.*?)(?:\[instruct:\s*(.*?)\])?\s*$",
    re.IGNORECASE
)

def parse_script(txt_path: str) -> list[dict]:
    """
    Parse a .txt file with lines like:
      host: Hello! [instruct: warm tone]
      guest: Thanks for having me.
    Returns a list of dicts: {role, text, instruct (or None)}
    """
    segments = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            m = _SEGMENT_RE.match(line)
            if not m:
                # Line doesn't match - warn and skip
                if ":" in line:
                    print(f" âš ï¸ Line {lineno} skipped (unrecognised role): {line[:60]}")
                continue
            role = m.group(1).lower() # "host" or "guest"
            text = m.group(2).strip()
            instruct = m.group(3).strip() if m.group(3) else None
            if not text:
                continue
            segments.append({"role": role, "text": text, "instruct": instruct})

    if not segments:
        raise ValueError(f"No valid host/guest: lines found in '{txt_path}'")
    print(f"â¬œ Parsed {len(segments)} segments from '{txt_path}'")
    return segments

# --------------------------------------------------------------------------------
# -  Music helpers (mirrors core/tts_helpers.py)
# --------------------------------------------------------------------------------
def load_music_clip(target_sr: int) -> np.ndarray | None:
    """Load the 7-second intro/outro music clip as a mono float32 numpy array."""
    if not MUSIC_CLIP_PATH.exists():
        print(f" âš ï¸ Intro/outro clip not found at {MUSIC_CLIP_PATH}, skipping")
        return None
    try:
        music = AudioSegment.from_mp3(str(MUSIC_CLIP_PATH))
        music = music.set_channels(1).set_frame_rate(target_sr)
        samples = np.array(music.get_array_of_samples(), dtype=np.float32) / 32768.0
        print(f" ðŸŽµ Loaded intro/outro clip: {len(samples)/target_sr:.1f}s")
        return samples
    except Exception as e:
        print(f" âš ï¸ Could not load intro/outro clip: {e}")
        return None


def mix_background_music(audio_path: str, sample_rate: int, intro_s: float = 7.0):
    """
    Overlay BG_MUSIC_PATH softly on the body of the podcast (skipping
    first/last `intro_s` seconds which hold the intro/outro jingle).
    Overwrites the file in place.
    """
    if not BG_MUSIC_PATH.exists():
        print(f" âš ï¸ BG music not found at {BG_MUSIC_PATH}, skipping")
        return
    try:
        podcast = AudioSegment.from_file(audio_path)
        total_ms = len(podcast)
        intro_ms = int(intro_s * 1000)
        if total_ms <= intro_ms * 2:
            print(f" âš ï¸ Podcast too short for BG music ({total_ms/1000:.1f}s), skipping")
            return

        intro = podcast[:intro_ms]
        body = podcast[intro_ms:-intro_ms]
        outro = podcast[-intro_ms:]
        body_ms = len(body)

        bg = AudioSegment.from_file(str(BG_MUSIC_PATH))
        bg = bg + BG_MUSIC_VOL_DB
        bg = bg.set_frame_rate(podcast.frame_rate).set_channels(podcast.channels)

        # Loop BG music to cover the body
        if len(bg) < body_ms:
            loops = (body_ms // len(bg)) + 1
            bg = bg * loops
        bg = bg[:body_ms].fade_in(1000).fade_out(1000)

        final = intro + body.overlay(bg) + outro
        ext = "wav" if audio_path.endswith(".wav") else "mp3"
        final.export(audio_path, format=ext, **{"bitrate": "192k"} if ext == "mp3" else {})
        print(f" ðŸŽ¼ BG music mixed in ({len(final)/1000:.1f}s total)")
    except Exception as e:
        print(f" âš ï¸ BG music mixing failed: {e}")


# --------------------------------------------------------------------------------
# -  Core: generate one TTS segment
# --------------------------------------------------------------------------------
def generate_segment(
    text: str,
    speaker: str,
    language: str = "English",
    instruct: str | None = None,
) -> tuple[np.ndarray, int]:
    """Generate audio for a single text segment. Returns (audio_array, sample_rate)."""
    model = get_qwen_model()
    wavs, sr = model.generate_custom_voice(
        text=text,
        language=language,
        speaker=speaker,
        instruct=instruct,
    )
    return wavs[0], sr


# --------------------------------------------------------------------------------
# -  Core: stitch segments + music -> final WAV
# --------------------------------------------------------------------------------
def stitch_podcast(
        segment_wav_paths: list[str],
        out_path: str,
        sample_rate: int,
        add_intro_outro: bool = True,
        add_bg_music: bool = True,
):
    """Read individual segment WAVs, stitch with music, save to out_path."""
    parts = []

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


# --------------------------------------------------------------------------------
# -  Save / update standalone records file
# --------------------------------------------------------------------------------
def save_to_records(record_id: str, metadata: dict):
    """
    Upsert a record entry into STANDALONE_RECORDS_FILE (outputs/podcasts/podcast_records.json).

    The file format mirrors storage/records.json so it can be consumed by the
    same UI/tooling -  but it is completely independent of the main project DB.

    Structure written per entry:
    {
      "id": "<uuid>",
      "data": {
        "id": "<uuid>",
        "title": "<podcast title>",
        "description": "<host & guest persona line>",
        "theme": "standalone",
        "speakers": [ {"title": "marcus", ...}, {"title": "david", ...} ],
        "english": { "filename": "...", "storage_path": "...", ... },
        "japanese": null,
        "report_md": null,
        "report_pdf": null,
        "news_articles": null,
        "tts_segments": [ {"role":"host","text":"...","speaker":"...","duration_seconds":N}, ... ],
        "created_at": "<iso timestamp>"
      }
    }
    """
    # Load existing records or create fresh structure
    if STANDALONE_RECORDS_FILE.exists():
        with open(STANDALONE_RECORDS_FILE, "r", encoding="utf-8") as f:
            db = json.load(f)
        if not isinstance(db, dict) or "records" not in db:
            db = {"records": []}
    else:
        db = {"records": []}

    # Build tts_segments from the metadata segments list
    tts_segments = [
        {
            "role" : s["role"],
            "text" : s["text"],
            "speaker" : s["speaker"],
            "instruct" : s.get("instruct"),
            "duration_seconds" : s["duration_seconds"],
        }
        for s in metadata.get("segments", [])
    ]

    # Build english audio entry using the final podcast file path
    podcast_file = metadata.get("podcast_file", "")
    podcast_filename = Path(podcast_file).name if podcast_file else ""

    # Human-readable title: derive from source script filename
    script_name = Path(metadata.get("script_file", "podcast")).stem
    title = script_name.replace("_", " ").replace("-", " ").title()

    # Description: host and guest persona
    host_name = metadata.get("host_name", HOST_PERSONA_NAME)
    guest_name = metadata.get("guest_name", GUEST_PERSONA_NAME)
    description = f"Hosted by {host_name.title()}, featuring {guest_name.title()}"

    data = {
        "id" : record_id,
        "title" : title,
        "description" : description,
        "theme" : "standalone",
        "speakers" : [
            {"title": host_name.title(), "description": f"Host Â· voice: {metadata.get('host_speaker', DEFAULT_HOST_VOICE)}"},
            {"title": guest_name.title(), "description": f"Guest Â· voice: {metadata.get('guest_speaker', DEFAULT_GUEST_VOICE)}"},
        ],
        "english" : {
            "filename" : podcast_filename,
            "storage_path" : podcast_file,
            "content_type" : "audio/wav",
            "public_url" : podcast_file,
        } if podcast_filename else None,
        "japanese" : None,
        "report_md" : None,
        "report_pdf" : None,
        "news_articles": None,
        "tts_segments" : tts_segments if tts_segments else None,
        "created_at" : metadata.get("created_at", datetime.now().isoformat()),
    }

    entry = {"id": record_id, "data": data}

    # Upsert: replace existing entry with same id, or append
    existing_ids = [r.get("id") for r in db["records"]]
    if record_id in existing_ids:
        idx = existing_ids.index(record_id)
        db["records"][idx] = entry
        print(f" ðŸ“‹ Records file updated (id: {record_id[:8]}â€¦) -> {STANDALONE_RECORDS_FILE.name}")
    else:
        db["records"].insert(0, entry) # newest first
        print(f" ðŸ“‹ Records file appended (id: {record_id[:8]}â€¦) -> {STANDALONE_RECORDS_FILE.name}")

    with open(STANDALONE_RECORDS_FILE, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2, ensure_ascii=False)


# --------------------------------------------------------------------------------
# -  COMMAND: generate
# --------------------------------------------------------------------------------
def cmd_generate(args):
    txt_path = args.script
    if not Path(txt_path).exists():
        print(f"âœ— Script file not found: {txt_path}")
        sys.exit(1)

    host_speaker = args.host # Qwen voice ID (e.g. "aiden")
    guest_speaker = args.guest # Qwen voice ID (e.g. "ryan")
    language = args.language

    # Persona display names (always Marcus / David regardless of voice override)
    host_name = HOST_PERSONA_NAME # "marcus"
    guest_name = GUEST_PERSONA_NAME # "david"

    print(f"\nâ¬œ Generating podcast from: {txt_path}")
    print(f" Host : {host_name} (Qwen voice: {host_speaker})")
    print(f" Guest : {guest_name} (Qwen voice: {guest_speaker})")
    print(f" Language : {language}\n")

    segments = parse_script(txt_path)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    segment_records = []
    sample_rate = SAMPLE_RATE

    for idx, seg in enumerate(segments):
        role = seg["role"]
        text = seg["text"]
        instruct = seg["instruct"]
        speaker = host_speaker if role == "host" else guest_speaker
        persona = host_name if role == "host" else guest_name

        print(f" [{idx+1}/{len(segments)}] {role.upper()} | {persona} (voice: {speaker})"
              + (f" [instruct: {instruct}]" if instruct else "")
              + f"\n -> {text[:80]}{'â€¦' if len(text)>80 else ''}")

        audio_data, sr = generate_segment(text, speaker, language, instruct)
        sample_rate = sr

        seg_name = f"segment_{timestamp}_{idx+1:03d}_{role}.wav"
        seg_path = PODCASTS_DIR / seg_name
        sf.write(str(seg_path), audio_data, sample_rate)

        duration = round(len(audio_data) / sample_rate, 2)
        segment_records.append({
            "index" : idx + 1,
            "role" : role,
            "persona_name" : persona,
            "speaker" : speaker,
            "text" : text,
            "instruct" : instruct,
            "audio_file" : str(seg_path),
            "duration_seconds": duration,
        })
        print(f" âœ… {duration:.1f}s -> {seg_path.name}")

    # Stitch
    print(f"\nðŸ§© Stitching {len(segment_records)} segmentsâ€¦")
    podcast_name = f"podcast_{timestamp}.wav"
    podcast_path = str(PODCASTS_DIR / podcast_name)
    seg_wav_paths = [r["audio_file"] for r in segment_records]
    final_audio, sample_rate = stitch_podcast(seg_wav_paths, podcast_path, sample_rate)

    total_dur = round(len(final_audio) / sample_rate, 2)
    print(f" âœ… Full podcast saved: {podcast_path} ({total_dur:.1f}s)")

    # Generate a stable record_id for this session (used in records file)
    record_id = str(uuid.uuid4())

    # Save metadata for regen / resume
    metadata = {
        "record_id" : record_id,
        "podcast_file" : podcast_path,
        "script_file" : str(Path(txt_path).resolve()),
        "host_name" : host_name,
        "guest_name" : guest_name,
        "host_speaker" : host_speaker,
        "guest_speaker" : guest_speaker,
        "language" : language,
        "sample_rate" : sample_rate,
        "total_duration" : total_dur,
        "segments" : segment_records,
        "created_at" : datetime.now().isoformat(),
    }
    meta_path = str(PODCASTS_DIR / f"podcast_{timestamp}_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f" ðŸ“‹ Metadata saved : {meta_path}")

    # Write to standalone records file (mirrors storage/records.json format)
    save_to_records(record_id, metadata)

    print("\nâœ… Done!\n")


# --------------------------------------------------------------------------------
# -  COMMAND: regen (regenerate one segment)
# --------------------------------------------------------------------------------
def cmd_regen(args):
    meta_path = Path(args.metadata)
    if not meta_path.exists():
        # Try locating it inside PODCASTS_DIR
        meta_path = PODCASTS_DIR / meta_path.name
    if not meta_path.exists():
        print(f"âœ— Metadata file not found: {args.metadata}")
        sys.exit(1)

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    seg_idx = args.segment_index # 1-based
    segments = metadata["segments"]

    if seg_idx < 1 or seg_idx > len(segments):
        print(f"âœ— Segment index {seg_idx} out of range (1â€“{len(segments)})")
        sys.exit(1)

    seg = segments[seg_idx - 1]

    # Allow CLI overrides
    text = args.text if args.text else seg["text"]
    speaker = args.speaker if args.speaker else seg["speaker"]
    instruct = args.instruct if args.instruct else seg.get("instruct")
    language = args.language if args.language else metadata.get("language", "English")
    role = seg["role"]

    print(f"\nâ¬œ Regenerating segment {seg_idx}/{len(segments)}")
    print(f" Role : {role}")
    print(f" Speaker : {speaker}")
    print(f" Language: {language}")
    if instruct:
        print(f" Instruct: {instruct}")
    print(f" Text : {text[:120]}{'â€¦' if len(text)>120 else ''}\n")

    audio_data, sr = generate_segment(text, speaker, language, instruct)
    sample_rate = sr

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_seg_name = f"segment_{timestamp}_{seg_idx:03d}_{role}_regen.wav"
    new_seg_path = str(PODCASTS_DIR / new_seg_name)
    sf.write(new_seg_path, audio_data, sample_rate)
    print(f" âœ… New segment saved: {new_seg_name} ({len(audio_data)/sr:.1f}s)")

    # Patch segment record
    seg["audio_file"] = new_seg_path
    seg["text"] = text
    seg["speaker"] = speaker
    seg["instruct"] = instruct
    seg["duration_seconds"] = round(len(audio_data) / sr, 2)
    metadata["segments"][seg_idx - 1] = seg

    # Re-stitch full podcast
    print(f"\nðŸ§© Re-stitching full podcastâ€¦")
    seg_wav_paths = [s["audio_file"] for s in metadata["segments"]]
    podcast_name = f"podcast_{timestamp}_restitched.wav"
    podcast_path = str(PODCASTS_DIR / podcast_name)
    final_audio, sr = stitch_podcast(seg_wav_paths, podcast_path, sample_rate)

    total_dur = round(len(final_audio) / sr, 2)
    print(f" âœ… Re-stitched podcast: {podcast_path} ({total_dur:.1f}s)")

    # Update metadata
    metadata["podcast_file"] = podcast_path
    metadata["total_duration"] = total_dur
    metadata["last_regen"] = datetime.now().isoformat()

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f" ðŸ“‹ Metadata updated : {meta_path}")

    # Keep standalone records file in sync after regen
    record_id = metadata.get("record_id")
    if record_id:
        save_to_records(record_id, metadata)
    else:
        print(" âš ï¸ No record_id in metadata -  records file not updated (re-generate to create one)")

    print("\nâœ… Done!\n")


# --------------------------------------------------------------------------------
# -  COMMAND: list sessions
# --------------------------------------------------------------------------------
def cmd_list(args):
    metas = sorted(PODCASTS_DIR.glob("*_metadata.json"), reverse=True)
    if not metas:
        print("No sessions found in", PODCASTS_DIR)
        return
    print(f"\n{'#':<4} {'Created':<22} {'Segments':<10} {'Duration':<12} {'File'}")
    print("-" * 90)
    for i, mp in enumerate(metas, 1):
        try:
            with open(mp, "r", encoding="utf-8") as f:
                m = json.load(f)
            created = m.get("created_at", "?")[:19]
            n_segs = len(m.get("segments", []))
            dur = f"{m.get('total_duration', 0):.1f}s"
            print(f"{i:<4} {created:<22} {n_segs:<10} {dur:<12} {mp.name}")
        except Exception as e:
            print(f"{i:<4} (could not read: {e})")
    print()


# --------------------------------------------------------------------------------
# -  COMMAND: show segments of a session
# --------------------------------------------------------------------------------
def cmd_show(args):
    meta_path = Path(args.metadata)
    if not meta_path.exists():
        meta_path = PODCASTS_DIR / meta_path.name
    if not meta_path.exists():
        print(f"âœ— Metadata not found: {args.metadata}")
        sys.exit(1)

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    print(f"\nâ¬œ Session: {meta_path.name}")
    print(f" Host : {metadata.get('host_name', HOST_PERSONA_NAME)} (voice: {metadata.get('host_speaker')})"
          f" | Guest: {metadata.get('guest_name', GUEST_PERSONA_NAME)} (voice: {metadata.get('guest_speaker')})")
    print(f" Lang : {metadata.get('language')} | Duration: {metadata.get('total_duration')}s")
    print(f" Podcast: {metadata.get('podcast_file')}\n")

    print(f"{'#':<5} {'Role':<8} {'Persona':<10} {'Voice':<12} {'Dur':<8} {'Instruct':<25} Text")
    print(" " + "-" * 110)
    for seg in metadata.get("segments", []):
        idx = seg.get("index", "?")
        role = seg.get("role", "?").upper()
        persona = seg.get("persona_name", "-")
        speaker = seg.get("speaker", "?")
        dur = f"{seg.get('duration_seconds', 0):.1f}s"
        instruct = seg.get("instruct") or "-"
        text = seg.get("text", "")
        text_preview = text[:50] + ("â€¦" if len(text) > 50 else "")
        print(f" {idx:<5} {role:<8} {persona:<10} {speaker:<12} {dur:<8} {instruct:<25} {text_preview}")
    print()


# --------------------------------------------------------------------------------
# -  COMMAND: play (listen to a segment or the full podcast in the terminal)
# --------------------------------------------------------------------------------
def cmd_play(args):
    meta_path = Path(args.metadata)
    if not meta_path.exists():
        meta_path = PODCASTS_DIR / meta_path.name
    if not meta_path.exists():
        print(f"âœ— Metadata not found: {args.metadata}")
        sys.exit(1)

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    segments = metadata.get("segments", [])

    # -  full podcast - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - 
    if args.segment_index is None:
        podcast_file = metadata.get("podcast_file", "")
        if not podcast_file or not Path(podcast_file).exists():
            print(f"âœ— Podcast file not found: {podcast_file}")
            sys.exit(1)
        print(f"\nâ–¶ Playing full podcast ({metadata.get('total_duration', '?')}s)")
        print(f" {Path(podcast_file).name}")
        print(" Press Ctrl+C to stop.\n")
        data, sr = sf.read(podcast_file)
        try:
            sd.play(data, sr)
            sd.wait()
        except KeyboardInterrupt:
            sd.stop()
            print("\nâ¬› Stopped.")
        return

    # -  range e.g. 2-5 - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - 
    raw = str(args.segment_index)
    if "-" in raw:
        try:
            start_s, end_s = raw.split("-", 1)
            start_idx = int(start_s)
            end_idx = int(end_s)
        except ValueError:
            print(f"âœ— Invalid range '{raw}'. Use e.g. 2-5 or a single number.")
            sys.exit(1)
    else:
        try:
            start_idx = end_idx = int(raw)
        except ValueError:
            print(f"âœ— Invalid segment index '{raw}'.")
            sys.exit(1)

    if start_idx < 1 or end_idx > len(segments) or start_idx > end_idx:
        print(f"âœ— Segment range {start_idx}â€“{end_idx} out of bounds (1â€“{len(segments)})")
        sys.exit(1)

    selected = segments[start_idx - 1 : end_idx]

    # -  single segment - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - 
    if len(selected) == 1:
        seg = selected[0]
        wav = seg.get("audio_file", "")
        if not wav or not Path(wav).exists():
            print(f"âœ— Audio file not found: {wav}")
            sys.exit(1)
        persona = seg.get("persona_name", seg.get("role", "?"))
        print(f"\nâ–¶ Segment {seg['index']} [{seg['role'].upper()} | {persona}] ({seg['duration_seconds']}s)")
        print(f" \"{seg['text'][:100]}{'â€¦' if len(seg['text'])>100 else ''}\"")
        if seg.get("instruct"):
            print(f" instruct: {seg['instruct']}")
        print(" Press Ctrl+C to stop.\n")
        data, sr = sf.read(wav)
        try:
            sd.play(data, sr)
            sd.wait()
        except KeyboardInterrupt:
            sd.stop()
            print("\nâ¬› Stopped.")
        return

    # -  range of segments: concatenate and play - - - - - - - - - - - - - - - - - - - - 
    print(f"\nâ–¶ Playing segments {start_idx}â€“{end_idx} ({len(selected)} segments)")
    parts = []
    sr_ref = None
    for seg in selected:
        wav = seg.get("audio_file", "")
        if not wav or not Path(wav).exists():
            print(f" âš ï¸ Skipping segment {seg['index']} -  file not found: {wav}")
            continue
        persona = seg.get("persona_name", seg.get("role", "?"))
        print(f" {seg['index']:>3}. [{seg['role'].upper():<5} | {persona:<8}] {seg['duration_seconds']}s "
              f" {seg['text'][:60]}{'â€¦' if len(seg['text'])>60 else ''}")
        data, sr = sf.read(wav)
        if sr_ref is None:
            sr_ref = sr
        parts.append(data)

    if not parts:
        print("âœ— No valid segment files found.")
        sys.exit(1)

    combined = np.concatenate(parts)
    total = round(len(combined) / sr_ref, 1)
    print(f"\n Total: {total}s | Press Ctrl+C to stop.\n")
    try:
        sd.play(combined, sr_ref)
        sd.wait()
    except KeyboardInterrupt:
        sd.stop()
        print("\nâ¬› Stopped.")


# --------------------------------------------------------------------------------
# -  Argument parser
# --------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Podcast generator | Qwen3 TTS CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest="command", required=True)

    # -  generate - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - 
    gen = sub.add_parser("generate", help="Generate podcast from a .txt script")
    gen.add_argument("script", help="Path to the .txt script file")
    gen.add_argument("--host", default=DEFAULT_HOST_VOICE,
                     help=f"Qwen voice for host (default: {DEFAULT_HOST_VOICE})")
    gen.add_argument("--guest", default=DEFAULT_GUEST_VOICE,
                     help=f"Qwen voice for guest (default: {DEFAULT_GUEST_VOICE})")
    gen.add_argument("--language", default="English",
                     help="TTS language: English | Japanese (default: English)")

    # -  regen - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - 
    rg = sub.add_parser("regen", help="Regenerate a single segment")
    rg.add_argument("metadata", help="Path to the session *_metadata.json")
    rg.add_argument("segment_index", type=int,
                    help="1-based segment number to regenerate")
    rg.add_argument("--text", default=None, help="Override the segment text")
    rg.add_argument("--speaker", default=None, help="Override the speaker name")
    rg.add_argument("--instruct", default=None,
                    help="Voice style instruction (e.g. 'speak slowly and clearly')")
    rg.add_argument("--language", default=None,
                    help="Override TTS language for this segment")

    # -  list - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - 
    sub.add_parser("list", help="List all recorded sessions")

    # -  show - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - 
    sh = sub.add_parser("show", help="Show all segments of a session")
    sh.add_argument("metadata", help="Path to the session *_metadata.json")

    # -  play - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - 
    pl = sub.add_parser("play", help="Listen to a segment, range, or full podcast")
    pl.add_argument("metadata",
                    help="Path to the session *_metadata.json")
    pl.add_argument("segment_index", nargs="?", default=None,
                    help="Segment to play: single number (3), range (2-5), "
                         "or omit to play the full stitched podcast")

    return p


# --------------------------------------------------------------------------------
# -  Entry point
# --------------------------------------------------------------------------------
if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "generate":
        cmd_generate(args)
    elif args.command == "regen":
        cmd_regen(args)
    elif args.command == "list":
        cmd_list(args)
    elif args.command == "show":
        cmd_show(args)
    elif args.command == "play":
        cmd_play(args)