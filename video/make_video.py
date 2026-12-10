"""Narration (edge-tts) -> tour/timings.json -> Playwright capture of ?tour=1 -> ffmpeg mux (EN + AR).

Usage:
  python video/make_video.py tts            # synthesize clips, write timings + SRTs
  python video/make_video.py capture        # record the tour (server must serve web/ on --url)
  python video/make_video.py assemble       # build MP4s
"""
from __future__ import annotations

import os
import asyncio
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VID = ROOT / "video"
AUD = VID / "audio"
RAW = VID / "raw"
VOICES = {"en": "en-US-AndrewNeural", "ar": "ar-EG-ShakirNeural"}
GAP = 0.7      # seconds of silence after each scene's narration
LEAD = 1.0     # silence before the first scene
TITLE_S = 2.0  # still title card prepended by ffmpeg
END_S = 2.0    # still end card appended by ffmpeg


def parse_script(path: Path) -> list[dict]:
    """Scenes are '## <id> | <caption>' headings followed by narration paragraphs."""
    scenes, cur = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^##\s+(\w+)\s*\|\s*(.*)$", line)
        if m:
            cur = {"id": m.group(1), "caption": m.group(2).strip(), "text": ""}
            scenes.append(cur)
        elif cur is not None and line.strip() and not line.startswith("#") and not line.startswith(">"):
            cur["text"] += (" " if cur["text"] else "") + line.strip()
    return scenes


def duration(p: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


async def _tts(text, voice, out, rate):
    import edge_tts

    await edge_tts.Communicate(text, voice, rate=rate).save(str(out))


def tts():
    AUD.mkdir(parents=True, exist_ok=True)
    en = parse_script(VID / "narration_en.md")
    ar = parse_script(VID / "narration_ar.md")
    assert [s["id"] for s in en] == [s["id"] for s in ar], "EN and AR scene ids must match"
    for lang, scenes in (("en", en), ("ar", ar)):
        for s in scenes:
            out = AUD / f"{lang}_{s['id']}.mp3"
            if out.exists() and out.stat().st_size > 0 and not os.environ.get("TTS_FORCE"):
                s["dur"] = duration(out); print(f"{lang} {s['id']:12s} {s['dur']:.1f}s (cached)"); continue
            for k in range(5):
                try:
                    asyncio.run(_tts(s["text"], VOICES[lang], out, "+0%"))
                    break
                except Exception as e:  # network hiccups
                    print("tts retry", s["id"], e)
                    time.sleep(3)
            s["dur"] = duration(out)
            print(f"{lang} {s['id']:12s} {s['dur']:.1f}s  {len(s['text'].split())} words")
    t = LEAD
    timeline = []
    for se, sa in zip(en, ar):
        d = max(se["dur"], sa["dur"]) + GAP
        timeline.append({"id": se["id"], "start": round(t, 2), "duration": round(d, 2), "caption_en": se["caption"],
                         "caption_ar": sa["caption"], "en_s": round(se["dur"], 2), "ar_s": round(sa["dur"], 2),
                         "words_en": len(se["text"].split())})
        t += d
    timings = {"scenes": timeline, "total_s": round(t + 1.0, 2), "lead_s": LEAD, "gap_s": GAP,
               "voices": VOICES, "video_total_s": round(t + 1.0 + TITLE_S + END_S, 2)}
    (ROOT / "tour").mkdir(exist_ok=True)
    (ROOT / "tour" / "timings.json").write_text(json.dumps(timings, indent=2, ensure_ascii=False), encoding="utf-8")
    for lang, scenes in (("en", en), ("ar", ar)):
        write_srt(scenes, timeline, VID / f"subtitles_{lang}.srt", offset=TITLE_S)
    print("tour total", timings["total_s"], "s; video", timings["video_total_s"], "s")
    if timings["video_total_s"] > 300:
        sys.exit("TOO LONG: shorten the script")


def _ts(x):
    h, r = divmod(x, 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s - int(s)) * 1000)):03d}"


def write_srt(scenes, timeline, out, offset):
    n, lines = 1, []
    for s, tl in zip(scenes, timeline):
        sents = [x.strip() for x in re.split(r"(?<=[.!?؟])\s+", s["text"]) if x.strip()]
        total = sum(len(x) for x in sents)
        t = tl["start"] + offset
        for x in sents:
            d = s["dur"] * len(x) / total
            lines += [str(n), f"{_ts(t)} --> {_ts(t + d)}", x, ""]
            n += 1
            t += d
    out.write_text("\n".join(lines), encoding="utf-8")


def capture(url="http://127.0.0.1:8765/?tour=1"):
    from playwright.sync_api import sync_playwright

    RAW.mkdir(parents=True, exist_ok=True)
    timings = json.loads((ROOT / "tour" / "timings.json").read_text(encoding="utf-8"))
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", args=["--autoplay-policy=no-user-gesture-required"])
        ctx = b.new_context(viewport={"width": 1920, "height": 1080}, record_video_dir=str(RAW),
                            record_video_size={"width": 1920, "height": 1080}, device_scale_factor=1)
        t_page = time.time() * 1000
        page = ctx.new_page()
        page.goto(url)
        page.wait_for_function("window.__tourT0 !== undefined", timeout=180000)
        t0 = page.evaluate("window.__tourT0")
        page.wait_for_function("window.__tourState === 'done'", timeout=int((timings["total_s"] + 120) * 1000), polling=500)
        traces = page.evaluate("window.__tourTraces || []")
        video = page.video.path()
        ctx.close()
        b.close()
    meta = {"tour_offset_s": (t0 - t_page) / 1000, "video": str(video), "captured_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (RAW / "capture.json").write_text(json.dumps(meta, indent=2))
    (VID / "tour_traces.json").write_text(json.dumps(traces, indent=2, ensure_ascii=False), encoding="utf-8")
    print(meta)


def card(text_lines, out):
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (1920, 1080), (11, 22, 32))
    d = ImageDraw.Draw(im)
    y = 380
    for i, (t, size, color) in enumerate(text_lines):
        try:
            f = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf" if i == 0 else "C:/Windows/Fonts/segoeui.ttf", size)
        except OSError:
            f = ImageFont.load_default()
        w = d.textlength(t, font=f)
        d.text(((1920 - w) / 2, y), t, font=f, fill=color)
        y += int(size * 1.6)
    im.save(out)


def assemble():
    timings = json.loads((ROOT / "tour" / "timings.json").read_text(encoding="utf-8"))
    cap = json.loads((RAW / "capture.json").read_text())
    off = cap["tour_offset_s"]
    total = timings["total_s"]
    card([("AdaptEdge AI", 110, (230, 238, 245)), ("Risk-aware autonomous edge inspection", 46, (45, 212, 191)),
          ("Ahmed Nasr · Youssef Allam · Omar Tamer · Supervisor: Dr. Mohamed Tolba", 34, (138, 161, 180)),
          ("Arab Open University AI Summit 2026 Hackathon", 30, (138, 161, 180))], VID / "title.png")
    sc = json.loads((ROOT / "tour" / "scenario.json").read_text())
    card([("Thank you", 100, (230, 238, 245)), (f"Demo: {sc['demo_url']}", 38, (45, 212, 191)),
          (f"Code: {sc['repo_url']}", 38, (45, 212, 191)),
          ("VisA © Amazon Science, CC BY 4.0 · Research prototype: humans remain responsible", 28, (138, 161, 180))],
         VID / "end.png")
    for lang in ("en", "ar"):
        clips = [(s, AUD / f"{lang}_{s['id']}.mp3") for s in timings["scenes"]]
        inputs, filt = [], []
        for i, (s, f) in enumerate(clips):
            inputs += ["-i", str(f)]
            ms = int((s["start"] + TITLE_S) * 1000)
            filt.append(f"[{i + 3}:a]adelay={ms}|{ms},aformat=channel_layouts=stereo[a{i}]")
        mix = "".join(f"[a{i}]" for i in range(len(clips)))
        srt = (VID / f"subtitles_{lang}.srt").as_posix().replace(":", r"\:")
        style = "FontName=Segoe UI,FontSize=13,PrimaryColour=&H00FFFFFF,BackColour=&H99000000,BorderStyle=4,MarginV=18"
        vf = (f"[1:v]trim=start={off:.3f}:duration={total:.3f},setpts=PTS-STARTPTS,fps=30,scale=1920:1080,setsar=1[tour];"
              f"[0:v]scale=1920:1080,setsar=1,fps=30[t];[2:v]scale=1920:1080,setsar=1,fps=30[e];"
              f"[t][tour][e]concat=n=3:v=1:a=0[vcat];[vcat]subtitles='{srt}':force_style='{style}'[v]")
        af = ";".join(filt) + f";{mix}amix=inputs={len(clips)}:normalize=0,apad[aout]"
        out = VID / f"AdaptEdge_demo_{lang.upper()}.mp4"
        cmd = ["ffmpeg", "-y", "-loop", "1", "-t", str(TITLE_S), "-i", str(VID / "title.png"), "-i", cap["video"],
               "-loop", "1", "-t", str(END_S), "-i", str(VID / "end.png"), *inputs,
               "-filter_complex", vf + ";" + af, "-map", "[v]", "-map", "[aout]",
               "-t", f"{TITLE_S + total + END_S:.2f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)]
        subprocess.run(cmd, check=True)
        print(out, f"{duration(out):.1f}s")


if __name__ == "__main__":
    {"tts": tts, "capture": capture, "assemble": assemble}[sys.argv[1]]()
