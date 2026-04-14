import argparse
import json
import re

import librosa
import numpy as np
import stable_whisper


# ── pitch / energy extraction ──────────────────────────────────────────────

def extract_features(y, sr, start, end):
    s = int(start * sr)
    e = int(end * sr)
    clip = y[s:e]
    if len(clip) < 2:
        return None, None

    rms = librosa.feature.rms(y=clip)[0]
    energy = float(np.mean(rms))

    f0, voiced_flag, _ = librosa.pyin(
        clip,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
    )
    voiced_f0 = f0[voiced_flag] if voiced_flag is not None else np.array([])
    pitch = float(np.median(voiced_f0)) if len(voiced_f0) > 0 else None

    return pitch, energy


# ── null interpolation ─────────────────────────────────────────────────────

def interpolate_field(entries, field):
    """Linearly interpolate null values in `field` using surrounding non-null values."""
    n = len(entries)
    known = [(i, entries[i][field]) for i in range(n) if entries[i][field] is not None]

    if not known:
        return

    first_idx, first_val = known[0]
    for i in range(first_idx):
        entries[i][field] = first_val

    last_idx, last_val = known[-1]
    for i in range(last_idx + 1, n):
        entries[i][field] = last_val

    for (i0, v0), (i1, v1) in zip(known, known[1:]):
        for i in range(i0 + 1, i1):
            t = (i - i0) / (i1 - i0)
            entries[i][field] = round(v0 + t * (v1 - v0), 6)


# ── filename helpers ───────────────────────────────────────────────────────

def parse_filename_meta(path):
    """Try to extract date and title from a filename like '20240404-hockn.txt'."""
    name = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    m = re.match(r"^(\d{4})(\d{2})(\d{2})-(.+)$", name)
    if m:
        date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        title = m.group(4)
    else:
        date = None
        title = name
    return date, title


# ── main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Full poem alignment pipeline: whisper → pitch → clean → JSON"
    )
    parser.add_argument("audio", help="Path to input audio file (e.g. poem.mp3)")
    parser.add_argument("transcript", help="Path to input text file (e.g. poem.txt)")
    parser.add_argument("output", help="Path to output JSON file")
    parser.add_argument("--model", default="base", help="Whisper model size (default: base)")
    parser.add_argument("--title", help="Title for the poem (default: parsed from filename)")
    parser.add_argument("--date", help="Date string for the poem (default: parsed from filename)")
    args = parser.parse_args()

    # ── read transcript ────────────────────────────────────────────────────
    with open(args.transcript, "r", encoding="utf-8") as f:
        text = f.read().strip()

    lines = text.splitlines()

    # ── meta: title and date ───────────────────────────────────────────────
    parsed_date, parsed_title = parse_filename_meta(args.transcript)
    title = args.title if args.title else parsed_title
    date = args.date if args.date else (parsed_date or "")

    # ── step 1: whisper alignment ──────────────────────────────────────────
    print(f"Loading whisper model '{args.model}'...")
    model = stable_whisper.load_model(args.model)

    print("Aligning transcript to audio...")
    result = model.align(args.audio, text, language="de")

    raw = result.to_dict()

    if isinstance(raw, list):
        words = raw
    else:
        words = [w for seg in raw["segments"] for w in seg["words"]]

    # ── step 2: pitch and energy extraction ───────────────────────────────
    print("Loading audio for pitch/energy extraction...")
    y, sr = librosa.load(args.audio, sr=None, mono=True)

    print(f"Extracting pitch and energy for {len(words)} words...")
    enriched = []
    for entry in words:
        pitch, energy = extract_features(y, sr, entry["start"], entry["end"])
        enriched.append({
            **entry,
            "pitch_hz": round(pitch, 2) if pitch is not None else None,
            "energy": round(energy, 6) if energy is not None else None,
        })

    # ── step 3: interpolate nulls ──────────────────────────────────────────
    print("Interpolating null pitch/energy values...")
    for field in ("pitch_hz", "energy"):
        interpolate_field(enriched, field)

    # ── step 4: assemble output JSON ───────────────────────────────────────
    output = {
        "title": title,
        "date": date,
        "input_text": lines,
        "words": enriched,
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"Done. {len(enriched)} words written to {args.output}")


if __name__ == "__main__":
    main()
