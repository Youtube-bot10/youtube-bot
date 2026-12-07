import os
import json
import time
import random
import asyncio
import textwrap
import urllib.parse
import subprocess
from concurrent.futures import ThreadPoolExecutor
import requests
import edge_tts
from PIL import Image, ImageDraw, ImageFont
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# ================= CONFIGURATION (100% FREE LIFETIME STACK) =================
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
PEXELS_API_KEY = os.getenv("PEXELS_API_KEY", "")  # Free Pexels key (highly recommended)
YT_CLIENT_ID = os.environ["YT_CLIENT_ID"]
YT_CLIENT_SECRET = os.environ["YT_CLIENT_SECRET"]
YT_REFRESH_TOKEN = os.environ["YT_REFRESH_TOKEN"]
UPLOAD_SHORT_TOO = os.getenv("UPLOAD_SHORT_TOO", "true").lower() == "true"

NICHE = "Hidden Indian Philosophy, Forgotten History & Deep Human Psychology Explained in Simple Conversational Hindi"
HISTORY_FILE = "history.json"
BGM_PATH = "assets/ambient_music.mp3"  # Optional: YouTube Audio Library ka 1 free calm track

client = genai.Client(api_key=GEMINI_API_KEY)

# Multi-Character Free Neural Hindi Voices (Edge-TTS)
VOICES = {
    "narrator":    {"voice": "hi-IN-MadhurNeural", "rate": "-5%", "pitch": "-2Hz"},
    "sage":        {"voice": "hi-IN-MadhurNeural", "rate": "-10%", "pitch": "-6Hz"},
    "character_m": {"voice": "hi-IN-MadhurNeural", "rate": "+1%", "pitch": "+4Hz"},
    "character_f": {"voice": "hi-IN-SwaraNeural",  "rate": "-3%", "pitch": "+0Hz"},
}


# ================= HELPERS =================
def load_font(size):
    for fpath in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "arial.ttf",
    ]:
        if os.path.exists(fpath):
            return ImageFont.truetype(fpath, size)
    return ImageFont.load_default()


def fmt_timestamp(seconds):
    total = int(seconds)
    m, s = divmod(total, 60)
    return f"{m:02d}:{s:02d}"


def fmt_srt_time(seconds):
    ms = int((seconds - int(seconds)) * 1000)
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def get_audio_duration(path):
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path
    ]
    return float(subprocess.check_output(cmd).decode().strip())


# ================= 1. YOUTUBE AUTH & SELF-LEARNING ANALYTICS =================
def get_youtube_client():
    creds = Credentials(
        token=None,
        refresh_token=YT_REFRESH_TOKEN,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=YT_CLIENT_ID,
        client_secret=YT_CLIENT_SECRET,
        scopes=[
            "https://www.googleapis.com/auth/youtube.upload",
            "https://www.googleapis.com/auth/youtube.readonly",
        ],
    )
    creds.refresh(Request())
    return build("youtube", "v3", credentials=creds)


def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"videos": []}


def save_history(data):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def analyze_past_videos(yt, history):
    recent = history.get("videos", [])[-5:]
    video_ids = [v["video_id"] for v in recent if v.get("video_id")]
    if not video_ids:
        return "Channel naya hai. Ek blockbuster high-curiosity topic chuno jo Indian audience ko 15 minute tak baandh kar rakhe."

    try:
        res = yt.videos().list(part="snippet,statistics", id=",".join(video_ids)).execute()
        stats = []
        for item in res.get("items", []):
            st = item.get("statistics", {})
            stats.append({
                "title": item["snippet"]["title"],
                "views": st.get("viewCount", 0),
                "likes": st.get("likeCount", 0),
            })
        return json.dumps(stats, ensure_ascii=False)
    except Exception:
        return "Stats unavailable, fresh viral storytelling topic chuno."


# ================= 2. MULTI-CHAPTER 12-16 MIN SCRIPT ENGINE =================
def generate_master_outline(past_report, past_topics):
    prompt = f"""
    Tum ek elite Hindi YouTube documentary strategist ho (UnoZen / cinematic storytelling style).
    Fixed Niche: {NICHE}

    Pichle videos ka report:
    {past_report}

    Ye topics pehle ban chuke hain (kabhi repeat mat karna):
    {json.dumps(past_topics, ensure_ascii=False)}

    Ek 13 se 16 minute lambi high-retention YouTube video ka 5-Chapter Blueprint banao:
    - Chapter 1: The Hook & Paradox (viewer ko pehle 30 sec me shock/curiosity se pakad lo)
    - Chapter 2: The Hidden Backstory / Real Incident
    - Chapter 3: The Deep Core Secret / Turning Point
    - Chapter 4: Modern Life Connection & Psychological Breakdown
    - Chapter 5: Common Mistakes, Practical Takeaway & Memorable Ending

    Sirf valid JSON return karo:
    {{
      "strategy_note": "Yeh topic kyun chalega",
      "topic": "Short unique topic name",
      "title": "High-CTR YouTube Title (Hindi + English mix, under 72 chars)",
      "short_title": "Viral 50-sec YouTube Short Title with #Shorts (under 75 chars)",
      "description_intro": "2-3 compelling SEO paragraphs + ek comment engagement question",
      "tags": ["indian philosophy", "hindi storytelling", "psychology", "history"],
      "thumbnail_kit": {{
        "line1": "2-3 words bold hook",
        "line2": "2-3 words power punch",
        "badge": "1-2 words tag",
        "bg_prompt": "Ultra dramatic dark cinematic artwork for YouTube thumbnail, warm golden lighting, deep shadows, no text"
      }},
      "chapters": [
        {{
          "chapter_num": 1,
          "chapter_title": "Short Punchy English/Hinglish Chapter Title (3-5 words)",
          "focus": "Is chapter me kya story, twists aur deep points cover karne hain"
        }}
      ]
    }}
    """
    resp = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(resp.text)


def generate_chapter_scenes(outline, chapter, chapter_idx):
    prompt = f"""
    Video Topic: {outline['topic']}
    Title: {outline['title']}
    Current Chapter ({chapter['chapter_num']}/5): {chapter['chapter_title']}
    Chapter Focus: {chapter['focus']}

    Is single chapter ke liye EXACTLY 9 detailed scenes likho taaki poori 5-chapter video 13 se 16 minute lambi bane.
    Strict Rules:
    1. Har scene ke "text" me 45 se 60 natural spoken Hindi words (Devanagari script me) hone chahiye.
    2. Conversational storytelling tone rakho ("do doston ki baat" jaisa, bilkul bore ya textbook lecture nahi).
    3. Chapter 1 ke Scene 1 me koi "Hello friends" nahi — seedha shocking sawaal ya kahani se start karo.
    4. Har chapter ke aakhiri scene me agle chapter ke liye ek strong curiosity cliffhanger (open loop) chhodo.
    5. Speakers sirf inme se chuno: "narrator", "sage", "character_m", "character_f".
    6. Visual mix: 6 scenes "ai_image" (dark moody golden/crimson cinematic illustration prompt in English, safe & non-violent), 3 scenes "stock_video" (2-3 word Pexels query jaise "dark ocean storm", "burning candle temple", "silhouette night city").
    7. Har chapter me 2-3 key scenes par "overlay_quote" do (max 5-6 punchy words in ALL CAPS English/Hinglish), baaki scenes me "" chhodo.

    Sirf valid JSON return karo:
    {{
      "scenes": [
        {{
          "speaker": "narrator",
          "text": "45-60 words natural Hindi narration in Devanagari...",
          "visual_type": "ai_image",
          "visual_prompt": "Dark cinematic digital painting, moody golden rim lighting, atmospheric mist, 8k",
          "overlay_quote": ""
        }}
      ]
    }}
    """
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model="gemini-3.1-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            data = json.loads(resp.text)
            if len(data.get("scenes", [])) >= 6:
                return data["scenes"]
        except Exception as e:
            print(f"Chapter {chapter_idx + 1} retry {attempt + 1}: {e}")
            time.sleep(6)
    raise RuntimeError(f"Chapter {chapter_idx + 1} generate nahi ho paya.")


# ================= 3. MONETIZATION POLICY SAFETY AUDIT =================
def monetization_safety_check(outline, all_chapters_scenes):
    total_scenes = sum(len(ch) for ch in all_chapters_scenes)
    total_words = sum(len(s["text"].split()) for ch in all_chapters_scenes for s in ch)
    print(f"Script Stats -> Total Scenes: {total_scenes} | Total Words: {total_words} (~{total_words / 138:.1f} min)")

    sample_text = " ".join([s["text"] for s in all_chapters_scenes[0][:3]])
    prompt = f"""
    YouTube Partner Program (YPP) Monetization Auditor bano.
    Check karo:
    - Title: {outline['title']}
    - Total Scenes: {total_scenes}, Total Words: {total_words}
    - Opening Sample: {sample_text}

    Verify karo ki isme original storytelling value hai (repetitious spam nahi), aur koi hate speech, graphic violence, medical misinformation ya copyright violation trigger nahi hai.
    JSON return karo: {{"safe": true, "score": 92, "reason": "ok"}}
    """
    resp = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    audit = json.loads(resp.text)
    print("Monetization Safety Audit:", audit)
    if not audit.get("safe") or audit.get("score", 0) < 80 or total_scenes < 30:
        raise RuntimeError(f"Monetization check failed: {audit}")


# ================= 4. AUDIO, VISUALS & GRAPHICS =================
async def generate_voice(text, speaker, out_mp3):
    cfg = VOICES.get(speaker, VOICES["narrator"])
    for attempt in range(3):
        try:
            comm = edge_tts.Communicate(text, cfg["voice"], rate=cfg["rate"], pitch=cfg["pitch"])
            await comm.save(out_mp3)
            if os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 1000:
                return
        except Exception:
            await asyncio.sleep(3)
    raise RuntimeError("Edge-TTS audio generate nahi ho paya.")


def generate_fallback_dark_image(out_path, seed=1):
    random.seed(seed)
    img = Image.new("RGB", (1280, 720), (10, 12, 18))
    draw = ImageDraw.Draw(img)
    cx, cy = random.randint(420, 860), random.randint(240, 480)
    for r in range(460, 40, -25):
        c = max(12, min(72, int(72 - r / 7)))
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(c + 18, c + 7, c))
    img.save(out_path, "JPEG", quality=90)


def fetch_pexels_photo(query, out_path):
    if not PEXELS_API_KEY:
        return False
    try:
        headers = {"Authorization": PEXELS_API_KEY}
        r = requests.get(
            f"https://api.pexels.com/v1/search?query={urllib.parse.quote(query)}&orientation=landscape&per_page=3",
            headers=headers, timeout=20
        )
        photos = r.json().get("photos", [])
        if photos:
            link = random.choice(photos)["src"]["large2x"]
            img_r = requests.get(link, timeout=30)
            if img_r.status_code == 200 and len(img_r.content) > 15000:
                with open(out_path, "wb") as f:
                    f.write(img_r.content)
                return True
    except Exception:
        pass
    return False


def fetch_ai_image(prompt, out_path, seed):
    full_prompt = f"{prompt}, dark cinematic moody lighting, rich shadows, masterpiece digital painting, no text, no watermark"
    encoded = urllib.parse.quote(full_prompt)
    url = f"https://image.pollinations.ai/prompt/{encoded}?width=1280&height=720&seed={seed}&nologo=true&model=flux"
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200 and len(r.content) > 12000:
                with open(out_path, "wb") as f:
                    f.write(r.content)
                return True
        except Exception:
            pass
        time.sleep(3 * (attempt + 1))

    # Layer 2 Fallback: Pexels HD photo
    short_query = " ".join(prompt.split()[:3])
    if fetch_pexels_photo(short_query, out_path):
        return True
    # Layer 3 Fallback: Dark ambient canvas (never crash)
    generate_fallback_dark_image(out_path, seed=seed)
    return False


def fetch_pexels_video(query, out_path):
    if not PEXELS_API_KEY:
        return False
    try:
        headers = {"Authorization": PEXELS_API_KEY}
        r = requests.get(
            f"https://api.pexels.com/videos/search?query={urllib.parse.quote(query)}&orientation=landscape&per_page=4",
            headers=headers, timeout=25
        )
        videos = r.json().get("videos", [])
        if not videos:
            return False
        chosen = random.choice(videos)
        files = sorted(chosen["video_files"], key=lambda x: x.get("width", 0))
        link = next((f["link"] for f in files if f.get("width", 0) >= 1280), files[-1]["link"])
        v = requests.get(link, timeout=60)
        if v.status_code == 200 and len(v.content) > 50000:
            with open(out_path, "wb") as f:
                f.write(v.content)
            return True
    except Exception:
        pass
    return False


def create_quote_overlay(quote_text, out_png):
    img = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [(130, 535), (1150, 665)], radius=18,
        fill=(8, 10, 16, 210), outline=(234, 179, 8, 235), width=3
    )
    font = load_font(34)
    wrapped = textwrap.fill(quote_text.upper(), width=38)
    draw.multiline_text((640, 600), wrapped, fill=(254, 240, 138, 255), font=font, anchor="mm", align="center")
    img.save(out_png)


def create_chapter_card_video(chapter_num, chapter_title, out_mp4):
    png_path = out_mp4.replace(".mp4", ".png")
    img = Image.new("RGB", (1280, 720), (8, 9, 14))
    draw = ImageDraw.Draw(img)

    # Subtle golden border frame
    draw.rectangle([(48, 48), (1232, 672)], outline=(202, 138, 4), width=3)
    draw.rectangle([(60, 60), (1220, 660)], outline=(113, 63, 18), width=1)

    font_small = load_font(30)
    font_big = load_font(56)

    draw.text((640, 275), f"CHAPTER 0{chapter_num}", fill=(250, 204, 21), font=font_small, anchor="mm")
    draw.rectangle([(520, 310), (760, 314)], fill=(234, 179, 8))

    wrapped = textwrap.fill(chapter_title.upper(), width=26)
    draw.multiline_text((640, 405), wrapped, fill=(248, 250, 252), font=font_big, anchor="mm", align="center")
    img.save(png_path)

    dur = 3.0
    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", png_path,
        "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
        "-vf", "fade=t=in:st=0:d=0.45,fade=t=out:st=2.55:d=0.45,format=yuv420p",
        "-t", f"{dur:.2f}", "-r", "25", "-video_track_timescale", "90000",
        "-c:v", "libx264", "-profile:v", "high", "-level", "4.0", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
        out_mp4
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return dur


# ================= 5. PRO FFMPEG CINEMATIC RENDERER =================
def render_image_scene(img_path, aud_path, out_mp4, duration, motion_idx, quote_png=None):
    frames = max(int(duration * 25), 25)
    fade_out_start = max(0.0, duration - 0.35)

    mode = motion_idx % 4
    if mode == 0:    # Smooth Zoom In
        zp = f"z='1+0.12*on/{frames}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif mode == 1:  # Smooth Zoom Out
        zp = f"z='1.12-0.12*on/{frames}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif mode == 2:  # Slow Pan Left -> Right
        zp = f"z='1.12':x='(iw-iw/zoom)*on/{frames}':y='ih/2-(ih/zoom/2)'"
    else:            # Slow Pan Right -> Left
        zp = f"z='1.12':x='(iw-iw/zoom)*(1-on/{frames})':y='ih/2-(ih/zoom/2)'"

    base_vf = (
        f"scale=2560:1440:force_original_aspect_ratio=increase,crop=2560:1440,"
        f"zoompan={zp}:d={frames}:s=1280x720:fps=25,"
        f"vignette=PI/5,eq=contrast=1.06:saturation=1.05:brightness=-0.02"
    )

    cmd = ["ffmpeg", "-y", "-i", img_path, "-i", aud_path]
    if quote_png:
        cmd += ["-i", quote_png]
        fc = (
            f"[0:v]{base_vf}[bg];"
            f"[bg][2:v]overlay=0:0,"
            f"fade=t=in:st=0:d=0.35,fade=t=out:st={fade_out_start:.2f}:d=0.35,format=yuv420p[vout]"
        )
        cmd += ["-filter_complex", fc, "-map", "[vout]", "-map", "1:a"]
    else:
        vf = f"{base_vf},fade=t=in:st=0:d=0.35,fade=t=out:st={fade_out_start:.2f}:d=0.35,format=yuv420p"
        cmd += ["-vf", vf, "-map", "0:v", "-map", "1:a"]

    cmd += [
        "-af", "apad",
        "-t", f"{duration:.2f}", "-r", "25", "-video_track_timescale", "90000",
        "-c:v", "libx264", "-profile:v", "high", "-level", "4.0", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
        out_mp4
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def render_video_scene(vid_path, aud_path, out_mp4, duration, quote_png=None):
    fade_out_start = max(0.0, duration - 0.35)
    base_vf = (
        "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,fps=25,"
        "vignette=PI/4,eq=contrast=1.08:saturation=0.88:brightness=-0.05"
    )

    cmd = ["ffmpeg", "-y", "-stream_loop", "-1", "-i", vid_path, "-i", aud_path]
    if quote_png:
        cmd += ["-i", quote_png]
        fc = (
            f"[0:v]{base_vf}[bg];"
            f"[bg][2:v]overlay=0:0,"
            f"fade=t=in:st=0:d=0.35,fade=t=out:st={fade_out_start:.2f}:d=0.35,format=yuv420p[vout]"
        )
        cmd += ["-filter_complex", fc, "-map", "[vout]", "-map", "1:a"]
    else:
        vf = f"{base_vf},fade=t=in:st=0:d=0.35,fade=t=out:st={fade_out_start:.2f}:d=0.35,format=yuv420p"
        cmd += ["-vf", vf, "-map", "0:v", "-map", "1:a"]

    cmd += [
        "-af", "apad",
        "-t", f"{duration:.2f}", "-r", "25", "-video_track_timescale", "90000",
        "-c:v", "libx264", "-profile:v", "high", "-level", "4.0", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
        out_mp4
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def process_single_scene(task):
    idx, scene, aud_path, dur = task
    out_mp4 = f"work/scene_{idx:03d}.mp4"
    quote_png = None

    if scene.get("overlay_quote", "").strip():
        quote_png = f"work/quote_{idx:03d}.png"
        create_quote_overlay(scene["overlay_quote"].strip(), quote_png)

    used_stock = False
    if scene.get("visual_type") == "stock_video":
        vid_path = f"work/stock_{idx:03d}.mp4"
        if fetch_pexels_video(scene["visual_prompt"], vid_path):
            render_video_scene(vid_path, aud_path, out_mp4, dur, quote_png)
            used_stock = True

    if not used_stock:
        img_path = f"work/img_{idx:03d}.jpg"
        fetch_ai_image(scene["visual_prompt"], img_path, seed=3000 + idx)
        render_image_scene(img_path, aud_path, out_mp4, dur, idx, quote_png)

    return out_mp4


def merge_final_video(clip_files, final_mp4):
    with open("concat_list.txt", "w", encoding="utf-8") as f:
        for cf in clip_files:
            f.write(f"file '{os.path.abspath(cf)}'\n")

    raw_mp4 = "work/raw_merged.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "concat_list.txt", "-c", "copy", raw_mp4],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

    # Studio Audio Loudness Normalization + Soft Ambient BGM
    if os.path.exists(BGM_PATH):
        subprocess.run([
            "ffmpeg", "-y", "-i", raw_mp4, "-stream_loop", "-1", "-i", BGM_PATH,
            "-filter_complex",
            "[0:a]loudnorm=I=-16:TP=-1.5:LRA=11[voice];"
            "[1:a]volume=0.08[bgm];"
            "[voice][bgm]amix=inputs=2:duration=first:dropout_transition=2[aout]",
            "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", final_mp4
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        subprocess.run([
            "ffmpeg", "-y", "-i", raw_mp4,
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", final_mp4
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def build_vertical_short(hook_clips, out_short_mp4):
    with open("short_concat.txt", "w", encoding="utf-8") as f:
        for hc in hook_clips:
            f.write(f"file '{os.path.abspath(hc)}'\n")

    raw_short = "work/raw_short.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "short_concat.txt", "-c", "copy", raw_short],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

    # Vertical 9:16 crop (1080x1920), max 55 sec
    subprocess.run([
        "ffmpeg", "-y", "-i", raw_short,
        "-t", "55",
        "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,format=yuv420p",
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k", out_short_mp4
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ================= 6. YOUTUBE PRIVATE UPLOAD =================
def upload_to_youtube(yt, video_path, title, description, tags):
    body = {
        "snippet": {
            "title": title[:95],
            "description": description[:4900],
            "tags": tags[:15],
            "categoryId": "27",  # Education
        },
        "status": {
            "privacyStatus": "private",  # Thumbnail + 1-min check ke baad Public karo
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": True,
        },
    }
    media = MediaFileUpload(video_path, chunksize=-1, resumable=True)
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    res = req.execute()
    return res["id"]


# ================= MAIN PIPELINE =================
async def main():
    os.makedirs("work", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    history = load_history()
    yt = get_youtube_client()

    print("1. Pichle videos analyze ho rahe hain...")
    past_report = analyze_past_videos(yt, history)
    past_topics = [v["topic"] for v in history.get("videos", [])]

    print("2. 5-Chapter 13-16 Min Master Blueprint ban raha hai...")
    outline = generate_master_outline(past_report, past_topics)
    print(f"Topic: {outline['topic']} | Title: {outline['title']}")

    all_chapters_scenes = []
    for c_idx, ch in enumerate(outline["chapters"]):
        print(f"   -> Expanding Chapter {ch['chapter_num']}/5: {ch['chapter_title']}")
        scenes = generate_chapter_scenes(outline, ch, c_idx)
        all_chapters_scenes.append(scenes)
        time.sleep(5)  # Gemini free tier rate-limit safe

    print("3. Monetization Policy Audit chal raha hai...")
    monetization_safety_check(outline, all_chapters_scenes)

    # Save Thumbnail Studio Kit (HTML Studio ke liye)
    tk = outline.get("thumbnail_kit", {})
    fetch_ai_image(tk.get("bg_prompt", outline["topic"]), "output/thumbnail_bg.jpg", seed=9999)
    with open("output/thumbnail_text.txt", "w", encoding="utf-8") as f:
        f.write(
            f"LONG TITLE: {outline['title']}\n"
            f"SHORT TITLE: {outline.get('short_title', '')}\n"
            f"LINE 1: {tk.get('line1', '')}\n"
            f"LINE 2: {tk.get('line2', '')}\n"
            f"BADGE: {tk.get('badge', '')}\n"
        )

    print("4. Multi-character voiceovers aur exact timestamps generate ho rahe hain...")
    flat_tasks = []
    timeline_structure = []  # Tracks chapter cards & scenes in exact order
    srt_entries = []
    chapter_timestamps = []
    current_sec = 0.0
    global_idx = 0

    for c_idx, (ch, scenes) in enumerate(zip(outline["chapters"], all_chapters_scenes)):
        chapter_timestamps.append(f"{fmt_timestamp(current_sec)} {ch['chapter_title']}")
        # Chapter 1 seedha hook se start hoga; Chapter 2-5 se pehle 3s documentary card aayega
        if c_idx > 0:
            card_mp4 = f"work/chapter_card_{c_idx + 1}.mp4"
            card_dur = create_chapter_card_video(ch["chapter_num"], ch["chapter_title"], card_mp4)
            timeline_structure.append(("card", card_mp4))
            current_sec += card_dur

        for scene in scenes:
            aud_path = f"work/aud_{global_idx:03d}.mp3"
            await generate_voice(scene["text"], scene["speaker"], aud_path)
            dur = get_audio_duration(aud_path) + 0.35

            srt_entries.append(
                f"{global_idx + 1}\n"
                f"{fmt_srt_time(current_sec)} --> {fmt_srt_time(current_sec + dur - 0.1)}\n"
                f"{scene['text']}\n"
            )
            flat_tasks.append((global_idx, scene, aud_path, dur))
            timeline_structure.append(("scene", global_idx))
            current_sec += dur
            global_idx += 1

    print(f"Estimated Final Video Duration: {current_sec / 60:.2f} minutes!")

    # Save exact SRT subtitle file
    with open("output/captions.srt", "w", encoding="utf-8") as f:
        f.write("\n".join(srt_entries))

    print(f"5. {len(flat_tasks)} scenes parallel render ho rahe hain (2 FFmpeg workers)...")
    rendered_map = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for task, mp4_path in zip(flat_tasks, pool.map(process_single_scene, flat_tasks)):
            rendered_map[task[0]] = mp4_path

    final_sequence = []
    hook_clips = []
    hook_dur = 0.0
    for kind, val in timeline_structure:
        if kind == "card":
            final_sequence.append(val)
        else:
            mp4 = rendered_map[val]
            final_sequence.append(mp4)
            if hook_dur < 48.0 and len(hook_clips) < 3:
                hook_clips.append(mp4)
                hook_dur += flat_tasks[val][3]

    print("6. Final 12-16 Min HD Video merge aur studio audio normalize ho raha hai...")
    final_mp4 = "output/final_long_video.mp4"
    merge_final_video(final_sequence, final_mp4)

    # Full SEO Description with auto-generated exact Chapter Timestamps
    full_description = (
        f"{outline['description_intro']}\n\n"
        f"Timestamps:\n" + "\n".join(chapter_timestamps) + "\n\n"
        f"Note: Visuals are AI-assisted cinematic illustrations created for educational storytelling."
    )

    print("7. Long Video YouTube par Private upload ho raha hai...")
    video_id = upload_to_youtube(yt, final_mp4, outline["title"], full_description, outline.get("tags", []))
    print(f"DONE! Long Video Uploaded (Private). Video ID: {video_id}")

    short_id = None
    if UPLOAD_SHORT_TOO and hook_clips:
        print("8. Matching 9:16 Vertical YouTube Short ban kar upload ho raha hai...")
        short_mp4 = "output/daily_short.mp4"
        build_vertical_short(hook_clips, short_mp4)
        short_title = outline.get("short_title") or f"{outline['topic']} #Shorts"
        if "#Shorts" not in short_title:
            short_title = f"{short_title[:85]} #Shorts"
        short_desc = f"Full 15-minute video channel par dekhein!\n\n#{outline['topic'].replace(' ', '')} #Shorts #HindiStory"
        short_id = upload_to_youtube(yt, short_mp4, short_title, short_desc, outline.get("tags", []) + ["Shorts"])
        print(f"DONE! Matching Short Uploaded (Private). Short ID: {short_id}")

    history["videos"].append({
        "topic": outline["topic"],
        "title": outline["title"],
        "video_id": video_id,
        "short_id": short_id,
        "duration_min": round(current_sec / 60, 2),
        "strategy_note": outline.get("strategy_note", ""),
    })
    save_history(history)


if __name__ == "__main__":
    asyncio.run(main())
