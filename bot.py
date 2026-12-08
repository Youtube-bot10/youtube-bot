import os
import re
import json
import time
import wave
import asyncio
import urllib.parse
import subprocess
import requests
import numpy as np
import edge_tts
from gtts import gTTS
from datetime import datetime, timezone, timedelta
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from google import genai
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# --- CONFIG ---
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
CLIENT_ID = os.environ["YT_CLIENT_ID"]
CLIENT_SECRET = os.environ["YT_CLIENT_SECRET"]
REFRESH_TOKEN = os.environ["YT_REFRESH_TOKEN"]

NICHE = "Famous Indian Philosophy, Controversial Ancient Books, Dark Human Psychology & Untold History (Hindi)"

TOPIC_PILLARS = [
    "Famous or Controversial Indian Ancient Books & Their Real Meaning (e.g. Ashtavakra Gita, Garuda Purana, Chanakya Niti, Shiv Sutra, Katha Upanishad, Yoga Vasistha, Vigyan Bhairav Tantra, Avadhuta Gita, Vidura Niti, Arthashastra)",
    "Deep Human Psychology & Modern Mind Traps via Ancient Wisdom (e.g. Ego Death, Why Overthinking Ruins Peace, Dopamine & Desire Trap, Fear of Being Alone, Manipulation & Attachment, Bhagavad Gita vs Stoicism, Why Intelligent People Feel Empty)",
    "Untold Psychological Angles of Famous Indian History & Epics (e.g. Karna's Biggest Psychological Flaw, Lost Library of Nalanda, Emperor Ashoka's Real Transformation, Bhishma's Dilemma of Duty, Chola Empire's Forgotten Brilliance, Ashwatthama's Curse & Mind)",
    "Mysteries of Mind, Dreams & Consciousness (e.g. Maya vs Simulation Theory, Ancient Yoga & Lucid Dreaming, Near-Death Experience & Awareness, Why Time Feels Faster With Age, Power of Silence & Vipassana)",
]

client = genai.Client(api_key=GEMINI_API_KEY)

VOICE_PROFILES = {
    ("narrator", "hook"):       {"voice": "hi-IN-MadhurNeural", "rate": "+7%", "pitch": "+1Hz"},
    ("narrator", "intense"):    {"voice": "hi-IN-MadhurNeural", "rate": "+6%", "pitch": "+0Hz"},
    ("narrator", "calm"):       {"voice": "hi-IN-MadhurNeural", "rate": "+3%", "pitch": "-1Hz"},
    ("narrator", "reflection"): {"voice": "hi-IN-MadhurNeural", "rate": "+1%", "pitch": "-2Hz"},
    ("sage", "calm"):           {"voice": "hi-IN-MadhurNeural", "rate": "+1%", "pitch": "-3Hz"},
    ("sage", "intense"):        {"voice": "hi-IN-MadhurNeural", "rate": "+3%", "pitch": "-3Hz"},
    ("seeker", "intense"):      {"voice": "hi-IN-MadhurNeural", "rate": "+7%", "pitch": "+3Hz"},
    ("seeker", "calm"):         {"voice": "hi-IN-MadhurNeural", "rate": "+5%", "pitch": "+2Hz"},
    ("female", "calm"):         {"voice": "hi-IN-SwaraNeural",  "rate": "+4%", "pitch": "+0Hz"},
    ("female", "intense"):      {"voice": "hi-IN-SwaraNeural",  "rate": "+6%", "pitch": "+1Hz"},
}


def run_ffmpeg(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("FFmpeg Error Output:\n", (res.stderr or "")[-800:])
        raise subprocess.CalledProcessError(res.returncode, cmd)


def safe_json_parse(raw_text):
    text = (raw_text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    # Fix trailing commas before } or ]
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return json.loads(text)


def gemini_json(prompt):
    models = ["gemini-3.1-flash-lite", "gemini-2.5-flash-lite", "gemini-3-flash-preview"]
    wait_times = [10, 25, 45, 60]
    last_err = None
    for model_name in models:
        for attempt in range(4):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "temperature": 0.75,
                    },
                )
                raw = response.text or ""
                if not raw.strip():
                    raise ValueError("Empty response from Gemini")
                return safe_json_parse(raw)
            except Exception as e:
                last_err = e
                wait_s = wait_times[min(attempt, len(wait_times) - 1)]
                print(f"Gemini ({model_name}, try {attempt+1}/4) error: {type(e).__name__}: {str(e)[:180]} -> waiting {wait_s}s...")
                time.sleep(wait_s)
    raise RuntimeError(f"Saare Gemini models fail ho gaye: {last_err}")


def get_youtube_client():
    creds = Credentials(
        token=None,
        refresh_token=REFRESH_TOKEN,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=CLIENT_ID,
        client_secret=CLIENT_SECRET,
        scopes=[
            "https://www.googleapis.com/auth/youtube.upload",
            "https://www.googleapis.com/auth/youtube.readonly",
        ],
    )
    creds.refresh(Request())
    return build("youtube", "v3", credentials=creds)


def load_history():
    if os.path.exists("history.json"):
        with open("history.json", "r", encoding="utf-8") as f:
            return json.load(f)
    return {"videos": []}


def save_history(data):
    with open("history.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def analyze_past_videos(yt, history):
    recent = history.get("videos", [])[-6:]
    if not recent:
        return "Channel bilkul naya hai. Aisa famous Indian topic chuno jiska naam aam viewers ne thoda-bahut pehle suna ho taaki curiosity se click karein."

    video_ids = ",".join([v["video_id"] for v in recent if v.get("video_id")])
    if not video_ids:
        return "Abhi koi published stats nahi hain."

    try:
        res = yt.videos().list(part="snippet,statistics", id=video_ids).execute()
        report = []
        for item in res.get("items", []):
            stats = item.get("statistics", {})
            report.append({
                "title": item["snippet"]["title"],
                "views": stats.get("viewCount", 0),
                "likes": stats.get("likeCount", 0),
            })
        return json.dumps(report, ensure_ascii=False)
    except Exception:
        return "Stats fetch nahi ho paye; high-curiosity familiar topic chuno."


# --- STEP 1: MASTER 5-CHAPTER BLUEPRINT ---
def plan_episode(past_report, past_topics, history):
    pillar_idx = len(past_topics) % len(TOPIC_PILLARS)
    today_pillar = TOPIC_PILLARS[pillar_idx]
    planned_next = (history.get("next_topic_plan") or {}).get("topic", "")

    prompt = f"""
    Tum India ke top high-retention faceless YouTube documentary director ho (UnoZen, AstroVOX, Vox Hindi style).
    Aaj ka Content Pillar: {today_pillar}
    Pichle videos ka report: {past_report}
    Pehle ban chuke topics (INHE KABHI REPEAT MAT KARNA): {json.dumps(past_topics, ensure_ascii=False)}
    Suggested upcoming topic (agar yeh pehle nahi bana aur zabardast hai toh ise use kar sakte ho): "{planned_next}"

    STRICT RULES:
    1. Aisa topic chuno jiske baare mein Indian audience ko THODA-BAHUT pehle se pata ho, par uske andar ka asli gehra ya chaunkane wala sach na pata ho. Boring ya anjaan academic topic mat chunna.
    2. 5-Chapter Documentary Blueprint banao jisme har chapter ke end mein agle chapter ka curiosity open-loop ho:
       - Chapter 1: Shocking Story Hook + 3-Point Promise (pehle 30 sec mein viewer ko pakad lo)
       - Chapter 2: Real Origin Story / Dramatic Incident (kahani aur dialogues ke saath)
       - Chapter 3: The Core Mind-Blowing Secret / Philosophy (rozmarra ke relatable examples ke saath)
       - Chapter 4: The Twist & 3 Common Misunderstandings (log kya galat samajhte hain)
       - Chapter 5: Practical Real-Life Application (aaj ki zindagi mein kaise utaarein) + Comment Question
    3. "visual_style": Bright, rich, well-lit golden-hour warm Indian graphic novel painterly art style (kabhi bhi dark/black/pitch-dark style mat likhna!).

    Sirf valid JSON return karo:
    {{
      "analysis_note": "Yeh topic kyun high-CTR hai aur audience kyun poora video dekhegi (1-2 lines Hindi mein)",
      "topic": "Short Famous Topic Name",
      "title": "High-CTR Curiosity Hindi/Hinglish Title (under 65 chars)",
      "description_intro": "3-4 line engaging Hindi description hook",
      "tags": ["indian philosophy", "hindi documentary", "psychology hindi", "storytelling"],
      "visual_style": "Vibrant well-lit Indian graphic novel illustration, warm sunlit golden-hour and rich turquoise palette, crisp painterly details, clear visible faces and environments, no text, no watermark",
      "next_topic_plan": {{
        "topic": "Agle din ke liye alag pillar ka zabardast famous topic",
        "reason": "Agle din yeh topic kyun chalega (1 line Hindi mein)"
      }},
      "chapters": [
        {{
          "chapter_num": 1,
          "title_hindi": "छोटा और दमदार हिंदी चैप्टर नाम (3-5 words)",
          "title_en": "Short English label for YouTube timestamp",
          "goal": "Is chapter mein kaunsi kahani, example, aur open-loop cover hoga"
        }}
      ]
    }}
    """
    blueprint = gemini_json(prompt)
    if len(blueprint.get("chapters", [])) < 5:
        raise RuntimeError("Blueprint mein 5 chapters nahi aaye.")
    return blueprint


# --- STEP 2: WRITE EACH CHAPTER SEPARATELY (12 Scenes/Chapter = 60 Scenes = ~10-13 Min) ---
def write_chapter_scenes(blueprint, chapter, prev_ending=""):
    prompt = f"""
    Tum Hindi ke best conversational storyteller ho. Ek dost ki tarah baat karo—koi boring lecture ya bhari-bharkam kitabi bhasha nahi!
    Topic: {blueprint['topic']}
    Chapter {chapter['chapter_num']}/5: {chapter['title_hindi']}
    Chapter Goal: {chapter['goal']}
    Visual Style Bible: {blueprint['visual_style']}
    Pichle chapter ki aakhiri line: "{prev_ending}"

    STRICT ANTI-BOREDOM RULES:
    1. Is chapter ke liye exact **12 tej-raftar scenes** likho (har scene mein **22 se 30 Hindi words**).
    2. Bolchaal ki natural Hindi-Urdu use karo, chhote punchy vakya aur natural pauses (`...`, `—`, `?`) daalo taaki voice insaan jaisi lage.
    3. Har 4 scenes ke baad ek **Pattern Interrupt / Curiosity Re-Hook** daalo (jaise "लेकिन रुकिए...", "यहीं पर पूरा खेल पलट जाता है...", "ज़रा एक पल के लिए सोचो...").
    4. Rozmarra ke relatable examples daalo (naya phone, raat ko overthinking, cinema hall ka parda, traffic ka gussa).
    5. JSON ke andar double quotes (`"`) ka use mat karna, single quotes (`'`) use karna.
    6. Har scene ke liye choose karo:
       - "speaker": "narrator", "sage", "seeker", ya "female"
       - "mood": "hook", "intense", "calm", ya "reflection"
       - "overlay_type":
         * "quote" -> jab koi zabardast dialogue ya shloka ho (chapter mein 2-3 scenes). "overlay_text" mein max 10 Hindi words.
         * "keyword" -> jab koi bada concept aaye (chapter mein 2 scenes, jaise "साक्षी भाव", "अहंकार का जाल"). "overlay_text" mein 1-3 words.
         * "none" -> baaki scenes mein clean full-screen visual ("overlay_text": "").
    7. "image_prompt": Bright, clear, visually rich English scene description (well-lit warm sunlight, lamps, palaces, temples, expressive characters — NO dark/pitch-black shadows, NO blood/gore, NO text).

    Sirf valid JSON return karo:
    {{
      "scenes": [
        {{
          "speaker": "narrator",
          "mood": "hook",
          "overlay_type": "none",
          "overlay_text": "",
          "text": "सोचो... एक इंसान के पास दुनिया की हर दौलत है, फिर भी रात को उसे नींद नहीं आती। आखिर इसके पीछे असली कारण क्या है?",
          "image_prompt": "Warm sunlit wide shot of a grand ancient Indian palace courtyard with a thoughtful king looking over golden pillars and blooming courtyard trees, rich vivid colors, clear details"
        }}
      ]
    }}
    """
    data = gemini_json(prompt)
    return data.get("scenes", [])[:12]


def write_short_script(blueprint):
    prompt = f"""
    Topic "{blueprint['topic']}" ke sabse chaunkane wale 45-second YouTube Short ke liye **7 punchy vertical scenes** likho.
    Har scene mein 14-20 Hindi words hon. Pehli line 2 second mein viewer ko rok le.
    Visual Style (bright and clear): {blueprint['visual_style']}

    Sirf valid JSON return karo:
    {{
      "short_title": "Catchy Hindi Short Title (under 55 chars)",
      "scenes": [
        {{
          "speaker": "narrator",
          "mood": "hook",
          "overlay_type": "keyword",
          "overlay_text": "चौंकाने वाला सच",
          "text": "...",
          "image_prompt": "Vertical 9:16 bright vivid golden-hour Indian graphic novel illustration..."
        }}
      ]
    }}
    """
    return gemini_json(prompt)


# --- AUDIO ENGINE: RESILIENT EDGE-TTS (5 RETRIES + GTTS FALLBACK) + STUDIO MASTERING ---
def clean_tts_text(text):
    t = (text or "").replace("—", ", ").replace("–", ", ").replace("*", "").replace("#", "")
    t = re.sub(r"\s+", " ", t).strip()
    return t if len(t) > 1 else "आगे सुनिए।"


async def create_studio_voice(text, speaker, mood, output_wav):
    cfg = VOICE_PROFILES.get((speaker, mood)) or VOICE_PROFILES.get((speaker, "calm")) or VOICE_PROFILES[("narrator", "calm")]
    raw_mp3 = output_wav + ".raw.mp3"
    clean_text = clean_tts_text(text)

    await asyncio.sleep(1.1)

    alt_voice = "hi-IN-SwaraNeural" if cfg["voice"] == "hi-IN-MadhurNeural" else "hi-IN-MadhurNeural"
    attempts = [
        (cfg["voice"], cfg["rate"], cfg["pitch"]),
        (cfg["voice"], cfg["rate"], cfg["pitch"]),
        (cfg["voice"], "+3%", "+0Hz"),
        (alt_voice,    "+3%", "+0Hz"),
        ("hi-IN-MadhurNeural", "+0%", "+0Hz"),
    ]

    used_gtts = False
    tts_success = False
    for i, (v_name, v_rate, v_pitch) in enumerate(attempts):
        try:
            if os.path.exists(raw_mp3):
                os.remove(raw_mp3)
            comm = edge_tts.Communicate(clean_text, v_name, rate=v_rate, pitch=v_pitch)
            await comm.save(raw_mp3)
            if os.path.exists(raw_mp3) and os.path.getsize(raw_mp3) > 1500:
                tts_success = True
                break
        except Exception as e:
            wait_sec = 3 * (i + 1)
            print(f"  Edge-TTS retry {i+1}/5 ({v_name}) after {wait_sec}s: {type(e).__name__}")
            await asyncio.sleep(wait_sec)

    if not tts_success:
        print("  Switching to gTTS backup for this scene so run continues smoothly...")
        tts_obj = gTTS(text=clean_text, lang="hi", slow=False)
        tts_obj.save(raw_mp3)
        used_gtts = True

    tempo_prefix = "atempo=1.12," if used_gtts else ""
    af = (
        f"{tempo_prefix}"
        "silenceremove=start_periods=1:start_duration=0.04:start_threshold=-45dB,"
        "areverse,"
        "silenceremove=start_periods=1:start_duration=0.04:start_threshold=-45dB,"
        "areverse,"
        "highpass=f=75,"
        "equalizer=f=170:t=q:w=1.2:g=3.2,"
        "equalizer=f=3000:t=q:w=1.5:g=2.0,"
        "acompressor=threshold=0.125:ratio=2.8:attack=15:release=140,"
        "dynaudnorm=f=150:g=15:p=0.90"
    )
    try:
        run_ffmpeg([
            "ffmpeg", "-y", "-i", raw_mp3,
            "-af", af, "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", output_wav
        ])
        if not os.path.exists(output_wav) or os.path.getsize(output_wav) < 4000:
            raise RuntimeError("Empty mastered audio")
    except Exception:
        run_ffmpeg([
            "ffmpeg", "-y", "-i", raw_mp3,
            "-af", f"{tempo_prefix}highpass=f=75,dynaudnorm=f=150:g=15:p=0.90",
            "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", output_wav
        ])

    if os.path.exists(raw_mp3):
        os.remove(raw_mp3)


def get_duration(file_path):
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", file_path
    ]
    return max(float(subprocess.check_output(cmd).decode().strip()), 1.5)


def generate_cinematic_bgm(output_wav="bgm.wav", duration_sec=90):
    sr = 44100
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    signal = np.zeros_like(t)

    chord_freqs = [
        [65.41, 98.00, 130.81, 155.56],
        [58.27, 87.31, 116.54, 146.83],
        [51.91, 77.78, 103.83, 130.81],
        [49.00, 73.42, 98.00, 123.47],
    ]
    seg_len = duration_sec / len(chord_freqs)
    for i, freqs in enumerate(chord_freqs):
        center = (i + 0.5) * seg_len
        env = np.exp(-0.5 * ((t - center) / (seg_len * 0.48)) ** 2)
        for j, f in enumerate(freqs):
            detune = 1.0 + (j - 1.5) * 0.0025
            breath = 0.8 + 0.2 * np.sin(2 * np.pi * (0.06 + j * 0.015) * t + i)
            signal += (0.22 / (j + 1)) * env * breath * np.sin(2 * np.pi * f * detune * t)

    fade = int(sr * 3.0)
    signal[:fade] *= np.linspace(0, 1, fade)
    signal[-fade:] *= np.linspace(1, 0, fade)
    signal = signal / (np.max(np.abs(signal)) + 1e-6) * 0.55

    raw_wav = "bgm_raw.wav"
    with wave.open(raw_wav, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((signal * 32767).astype(np.int16).tobytes())

    run_ffmpeg([
        "ffmpeg", "-y", "-i", raw_wav,
        "-af", "lowpass=f=380,aecho=0.8:0.88:70:0.32,aresample=44100",
        "-ac", "2", "-c:a", "pcm_s16le", output_wav
    ])
    if os.path.exists(raw_wav):
        os.remove(raw_wav)


def generate_sfx():
    sr = 44100
    dur = 0.38
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    noise = np.random.normal(0, 1, len(t))
    filtered = np.convolve(noise, np.ones(35) / 35.0, mode="same")
    env = np.sin(np.pi * (t / dur)) ** 2
    sub = 0.28 * np.sin(2 * np.pi * (120 - 65 * (t / dur)) * t)
    whoosh = (filtered * 0.65 + sub) * env
    whoosh = whoosh / (np.max(np.abs(whoosh)) + 1e-6) * 0.35
    stereo = np.column_stack((whoosh, whoosh)).ravel()
    with wave.open("whoosh.wav", "w") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((stereo * 32767).astype(np.int16).tobytes())

    dur_c = 2.2
    tc = np.linspace(0, dur_c, int(sr * dur_c), endpoint=False)
    chime = (
        0.55 * np.sin(2 * np.pi * 216 * tc) * np.exp(-1.6 * tc) +
        0.30 * np.sin(2 * np.pi * 432 * tc) * np.exp(-2.3 * tc) +
        0.15 * np.sin(2 * np.pi * 648 * tc) * np.exp(-3.1 * tc)
    )
    attack = int(sr * 0.03)
    chime[:attack] *= np.linspace(0, 1, attack)
    chime = chime / (np.max(np.abs(chime)) + 1e-6) * 0.42
    stereo_c = np.column_stack((chime, chime)).ravel()
    with wave.open("chime.wav", "w") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((stereo_c * 32767).astype(np.int16).tobytes())


# --- VISUAL ENGINE: BRIGHT, CLEAR ARTWORK + AUTO-BRIGHTNESS GUARD ---
def validate_and_brighten_image(img_path, target_w, target_h):
    im = Image.open(img_path).convert("RGB")
    if im.size[0] < 320 or im.size[1] < 320:
        return False

    arr = np.asarray(im.convert("L"), dtype=np.float32)
    mean_lum = float(arr.mean())
    std_lum = float(arr.std())

    if std_lum < 14.0 or mean_lum < 18.0:
        return False

    if mean_lum < 95.0:
        boost = min(115.0 / max(mean_lum, 30.0), 1.75)
        im = ImageEnhance.Brightness(im).enhance(boost)

    im = ImageEnhance.Contrast(im).enhance(1.08)
    im = ImageEnhance.Color(im).enhance(1.12)
    im = im.resize((target_w, target_h), Image.Resampling.LANCZOS)
    im.save(img_path, quality=94)
    return True


def make_safe_fallback_image(output_path, prev_valid_img, width, height):
    if prev_valid_img and os.path.exists(prev_valid_img):
        try:
            im = Image.open(prev_valid_img).convert("RGB")
            w, h = im.size
            crop_box = (int(w * 0.08), int(h * 0.06), int(w * 0.92), int(h * 0.94))
            im = im.crop(crop_box).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            im = im.resize((width, height), Image.Resampling.LANCZOS)
            im.save(output_path, quality=93)
            return
        except Exception:
            pass

    img = Image.new("RGB", (width, height), (54, 42, 32))
    draw = ImageDraw.Draw(img)
    for y in range(height):
        ratio = y / max(height, 1)
        r_c = int(165 - 85 * ratio)
        g_c = int(120 - 60 * ratio)
        b_c = int(68 - 25 * ratio)
        draw.line([(0, y), (width, y)], fill=(r_c, g_c, b_c))
    img.save(output_path, quality=93)


def download_artwork(prompt, style_bible, output_path, seed, prev_valid_img=None, width=1280, height=720):
    full_prompt = (
        f"{prompt}. Style: {style_bible}, bright warm golden-hour lighting, vivid clear colors, "
        "highly visible subjects and faces, cinematic illustration, no dark black background, no text, no watermark"
    )
    encoded = urllib.parse.quote(full_prompt)

    attempts = [("flux", seed), ("flux", seed + 77), ("turbo", seed + 151)]
    for model, s_val in attempts:
        url = f"https://image.pollinations.ai/prompt/{encoded}?width={width}&height={height}&seed={s_val}&nologo=true&model={model}"
        try:
            r = requests.get(url, timeout=55)
            if r.status_code == 200 and len(r.content) > 12000:
                with open(output_path, "wb") as f:
                    f.write(r.content)
                if validate_and_brighten_image(output_path, width, height):
                    return True
        except Exception:
            pass
        time.sleep(3)

    make_safe_fallback_image(output_path, prev_valid_img, width, height)
    return False


def format_ass_time(sec):
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def sanitize_ass(text):
    return (text or "").replace("{", "").replace("}", "").replace("\n", " ").strip()


def write_ass_overlay(ass_path, overlay_type, overlay_text, duration, is_vertical=False):
    clean = sanitize_ass(overlay_text)
    if not clean or overlay_type == "none":
        return None

    res_x, res_y = (720, 1280) if is_vertical else (1280, 720)
    end_t = format_ass_time(max(duration - 0.1, 0.5))

    if overlay_type == "quote":
        font_size = 38 if not is_vertical else 40
        alignment = 8 if is_vertical else 9
        margin_v = 125 if is_vertical else 52
        margin_lr = 50 if is_vertical else 56
        style_line = (
            f"Style: Quote,Noto Sans Devanagari,{font_size},&H00E8F6FF,&H000000FF,"
            f"&H30141822,&H40000000,-1,0,0,0,100,100,0,0,3,16,0,{alignment},{margin_lr},{margin_lr},{margin_v},1"
        )
        dialogue = f"Dialogue: 0,0:00:00.12,{end_t},Quote,,0,0,0,,{{\\fad(200,200)}}{clean}"
    elif overlay_type == "chapter":
        font_size = 64 if not is_vertical else 56
        style_line = (
            f"Style: Chapter,Noto Sans Devanagari,{font_size},&H00A8ECFF,&H000000FF,"
            f"&H00101218,&H80000000,-1,0,0,0,100,100,1.2,0,1,4,2,5,70,70,40,1"
        )
        dialogue = f"Dialogue: 0,0:00:00.15,{end_t},Chapter,,0,0,0,,{{\\fad(300,300)}}{clean}"
    else:
        font_size = 72 if not is_vertical else 66
        margin_v = 165 if is_vertical else 78
        style_line = (
            f"Style: Keyword,Noto Sans Devanagari,{font_size},&H008CE6FF,&H000000FF,"
            f"&H00101218,&H80000000,-1,0,0,0,100,100,0.8,0,1,4,3,2,60,60,{margin_v},1"
        )
        dialogue = f"Dialogue: 0,0:00:00.15,{end_t},Keyword,,0,0,0,,{{\\fad(220,220)}}{clean}"

    ass_content = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {res_x}
PlayResY: {res_y}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{style_line}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
{dialogue}
"""
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(ass_content)
    return ass_path


def render_chapter_card(chapter_num, chapter_title, bg_img_path, out_mp4):
    dur = 2.2
    fps = 24
    card_bg = f"work/card_bg_{chapter_num}.jpg"

    im = Image.open(bg_img_path).convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS)
    im = im.filter(ImageFilter.GaussianBlur(radius=14))
    im = ImageEnhance.Brightness(im).enhance(0.55)
    im.save(card_bg, quality=92)

    ass_path = f"work/chap_{chapter_num}.ass"
    label = f"अध्याय {chapter_num}\\N{chapter_title}"
    write_ass_overlay(ass_path, "chapter", label, dur, is_vertical=False)

    frames = int((dur + 1.0) * fps)
    vf = (
        f"scale=1600:900:force_original_aspect_ratio=increase,crop=1600:900,"
        f"zoompan=z='min(zoom+0.001,1.12)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1280x720:fps={fps},"
        f"ass={ass_path}"
    )
    cmd = [
        "ffmpeg", "-y",
        "-i", card_bg, "-i", "chime.wav",
        "-vf", vf,
        "-map", "0:v", "-map", "1:a",
        "-t", f"{dur:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
        "-r", str(fps), "-video_track_timescale", "24000", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2", out_mp4
    ]
    run_ffmpeg(cmd)
    return dur


def render_scene_clip(img_path, audio_path, ass_path, out_mp4, duration, scene_idx, is_vertical=False, is_first=False, is_last=False):
    fps = 24
    frames = max(int((duration + 1.5) * fps), 48)
    out_w, out_h = (720, 1280) if is_vertical else (1280, 720)
    scale_w, scale_h = (1080, 1920) if is_vertical else (1920, 1080)

    motion_type = scene_idx % 4
    if motion_type == 0:
        zp = f"zoompan=z='min(zoom+0.0008,1.15)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={out_w}x{out_h}:fps={fps}"
    elif motion_type == 1:
        zp = f"zoompan=z='if(lte(zoom,1.0),1.15,max(1.001,zoom-0.0008))':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={out_w}x{out_h}:fps={fps}"
    elif motion_type == 2:
        zp = f"zoompan=z='1.12':d={frames}:x='(iw-iw/zoom)*(on/{frames})':y='ih/2-(ih/zoom/2)':s={out_w}x{out_h}:fps={fps}"
    else:
        zp = f"zoompan=z='1.12':d={frames}:x='(iw-iw/zoom)*(1-on/{frames})':y='ih/2-(ih/zoom/2)':s={out_w}x{out_h}:fps={fps}"

    vf_parts = [
        f"scale={scale_w}:{scale_h}:force_original_aspect_ratio=increase",
        f"crop={scale_w}:{scale_h}",
        zp,
    ]
    if is_first:
        vf_parts.append("fade=t=in:st=0:d=0.4")
    if is_last:
        vf_parts.append(f"fade=t=out:st={max(duration - 0.5, 0.5):.2f}:d=0.5")
    if ass_path and os.path.exists(ass_path):
        vf_parts.append(f"ass={ass_path}")
    vf = ",".join(vf_parts)

    use_whoosh = (scene_idx > 1 and scene_idx % 4 == 0 and os.path.exists("whoosh.wav"))
    if use_whoosh:
        fc = (
            f"[0:v]{vf}[vout];"
            f"[2:a]volume=0.20[sfx];"
            f"[1:a][sfx]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
        )
        cmd = [
            "ffmpeg", "-y", "-i", img_path, "-i", audio_path, "-i", "whoosh.wav",
            "-filter_complex", fc,
            "-map", "[vout]", "-map", "[aout]",
            "-t", f"{duration:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-r", str(fps), "-video_track_timescale", "24000", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2", out_mp4
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-i", img_path, "-i", audio_path,
            "-vf", vf,
            "-map", "0:v", "-map", "1:a",
            "-t", f"{duration:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-r", str(fps), "-video_track_timescale", "24000", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2", out_mp4
        ]
    run_ffmpeg(cmd)


def merge_with_bgm(clip_files, final_output, bgm_path="bgm.wav"):
    list_file = final_output + ".txt"
    with open(list_file, "w") as f:
        for cf in clip_files:
            if os.path.exists(cf) and os.path.getsize(cf) > 5000:
                f.write(f"file '{cf}'\n")

    raw_video = final_output + ".raw.mp4"
    run_ffmpeg([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", list_file, "-c", "copy", raw_video
    ])

    run_ffmpeg([
        "ffmpeg", "-y", "-i", raw_video, "-stream_loop", "-1", "-i", bgm_path,
        "-filter_complex", "[1:a]volume=0.11[bgm];[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]",
        "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", final_output
    ])


def format_timestamp(sec):
    m = int(sec // 60)
    s = int(sec % 60)
    return f"{m:02d}:{s:02d}"


def upload_to_youtube(video_file, title, description, tags):
    file_mb = os.path.getsize(video_file) / (1024 * 1024)
    print(f"Uploading {video_file} ({file_mb:.1f} MB) in 8 MB resumable chunks...")

    body = {
        "snippet": {
            "title": title[:95],
            "description": description,
            "tags": tags,
            "categoryId": "27",
        },
        "status": {
            "privacyStatus": "private",
            "selfDeclaredMadeForKids": False,
        },
    }

    for outer_try in range(3):
        try:
            yt_fresh = get_youtube_client()
            media = MediaFileUpload(
                video_file,
                mimetype="video/mp4",
                chunksize=8 * 1024 * 1024,
                resumable=True,
            )
            req = yt_fresh.videos().insert(part="snippet,status", body=body, media_body=media)

            response = None
            chunk_retries = 0
            while response is None:
                try:
                    status, response = req.next_chunk()
                    chunk_retries = 0
                    if status:
                        print(f"  Upload progress: {int(status.progress() * 100)}%")
                except Exception as chunk_err:
                    chunk_retries += 1
                    if chunk_retries > 5:
                        raise
                    wait_s = 5 * chunk_retries
                    print(f"  Chunk retry {chunk_retries}/5 after {wait_s}s: {type(chunk_err).__name__}")
                    time.sleep(wait_s)

            return response["id"]
        except Exception as e:
            print(f"Upload attempt {outer_try+1}/3 failed: {type(e).__name__}: {e}")
            if outer_try == 2:
                raise
            time.sleep(10)


async def main():
    os.makedirs("work", exist_ok=True)
    print("0. Warm ambient BGM & SFX taiyaar ho rahe hain...")
    generate_cinematic_bgm("bgm.wav", duration_sec=90)
    generate_sfx()

    history = load_history()
    yt = get_youtube_client()
    past_report = analyze_past_videos(yt, history)
    past_topics = [v["topic"] for v in history.get("videos", [])]

    print("1. Master 5-Chapter Documentary Blueprint ban raha hai...")
    blueprint = plan_episode(past_report, past_topics, history)
    print(f"Chosen Topic: {blueprint['topic']}")
    print(f"Title: {blueprint['title']}")

    all_clips = []
    timestamps_lines = []
    current_sec = 0.0
    global_scene_idx = 0
    prev_ending = ""
    last_valid_img = None

    total_chapters = len(blueprint["chapters"])
    for c_idx, chap in enumerate(blueprint["chapters"]):
        c_num = chap["chapter_num"]
        print(f"\n--- Chapter {c_num}/{total_chapters}: {chap['title_hindi']} ---")

        try:
            scenes = write_chapter_scenes(blueprint, chap, prev_ending=prev_ending)
        except Exception as chap_err:
            print(f"Chapter {c_num} script skip hua ({chap_err}) — ab tak bane hue chapters se video complete kar rahe hain...")
            if len(all_clips) >= 12:
                break
            raise

        if not scenes:
            continue

        timestamps_lines.append(f"{format_timestamp(current_sec)} {chap['title_en']} ({chap['title_hindi']})")

        first_chap_img = f"work/chap_first_{c_num}.jpg"
        ok_first = download_artwork(
            scenes[0]["image_prompt"], blueprint["visual_style"], first_chap_img,
            seed=4000 + c_num * 97, prev_valid_img=last_valid_img, width=1280, height=720
        )
        if ok_first:
            last_valid_img = first_chap_img

        if c_num > 1:
            card_mp4 = f"work/card_{c_num}.mp4"
            card_dur = render_chapter_card(c_num, chap["title_hindi"], first_chap_img, card_mp4)
            all_clips.append(card_mp4)
            current_sec += card_dur

        for s_pos, s in enumerate(scenes):
            global_scene_idx += 1
            is_first_overall = (global_scene_idx == 1)
            is_last_overall = (c_idx == total_chapters - 1 and s_pos == len(scenes) - 1)
            print(f"  Scene {global_scene_idx}: [{s.get('mood','calm')}] {s.get('overlay_type','none')}")

            aud = f"work/aud_{global_scene_idx}.wav"
            img = f"work/img_{global_scene_idx}.jpg"
            ass = f"work/sub_{global_scene_idx}.ass"
            vid = f"work/vid_{global_scene_idx}.mp4"

            await create_studio_voice(s["text"], s.get("speaker", "narrator"), s.get("mood", "calm"), aud)
            dur = get_duration(aud)

            if s_pos == 0 and os.path.exists(first_chap_img):
                img = first_chap_img
            else:
                ok = download_artwork(
                    s["image_prompt"], blueprint["visual_style"], img,
                    seed=5000 + global_scene_idx * 13, prev_valid_img=last_valid_img, width=1280, height=720
                )
                if ok:
                    last_valid_img = img

            ass_file = write_ass_overlay(
                ass, s.get("overlay_type", "none"), s.get("overlay_text", ""), dur, is_vertical=False
            )
            render_scene_clip(
                img, aud, ass_file, vid, dur, global_scene_idx,
                is_vertical=False, is_first=is_first_overall, is_last=is_last_overall
            )

            all_clips.append(vid)
            current_sec += dur
            prev_ending = s["text"]
            time.sleep(0.8)

    print("\n2. Final Documentary merge ho rahi hai...")
    long_mp4 = "long_final.mp4"
    merge_with_bgm(all_clips, long_mp4, bgm_path="bgm.wav")

    full_description = (
        f"{blueprint['description_intro']}\n\n"
        f"Timestamps:\n" + "\n".join(timestamps_lines) + "\n\n"
        f"#HindiDocumentary #IndianPhilosophy #PsychologyHindi #Storytelling"
    )

    print("3. Long Video YouTube par Private upload ho raha hai...")
    video_id = upload_to_youtube(
        long_mp4, blueprint["title"], full_description, blueprint.get("tags", [])
    )
    print(f"Long Video Uploaded! ID: {video_id}")

    # Build matching high-retention 9:16 Short
    short_id = None
    try:
        print("4. Matching 9:16 Short ban kar upload ho raha hai...")
        short_data = write_short_script(blueprint)
        short_clips = []
        last_short_img = None
        short_scenes = short_data.get("scenes", [])[:7]
        for idx, s in enumerate(short_scenes):
            aud = f"work/s_aud_{idx}.wav"
            img = f"work/s_img_{idx}.jpg"
            ass = f"work/s_sub_{idx}.ass"
            vid = f"work/s_vid_{idx}.mp4"

            await create_studio_voice(s["text"], s.get("speaker", "narrator"), s.get("mood", "hook"), aud)
            dur = get_duration(aud)
            ok = download_artwork(
                s["image_prompt"], blueprint["visual_style"], img,
                seed=9000 + idx * 17, prev_valid_img=last_short_img, width=720, height=1280
            )
            if ok:
                last_short_img = img
            ass_file = write_ass_overlay(
                ass, s.get("overlay_type", "keyword"), s.get("overlay_text", ""), dur, is_vertical=True
            )
            render_scene_clip(
                img, aud, ass_file, vid, dur, idx + 1,
                is_vertical=True, is_first=(idx == 0), is_last=(idx == len(short_scenes) - 1)
            )
            short_clips.append(vid)
            time.sleep(0.8)

        if short_clips:
            short_mp4 = "short_final.mp4"
            merge_with_bgm(short_clips, short_mp4, bgm_path="bgm.wav")
            short_title = f"{short_data.get('short_title', blueprint['topic'])} #Shorts"
            short_desc = f"{blueprint['description_intro']}\n\nFull Video: https://youtu.be/{video_id}\n#Shorts #HindiStory"
            short_id = upload_to_youtube(short_mp4, short_title, short_desc, blueprint.get("tags", []))
            print(f"Short Uploaded! ID: {short_id}")
    except Exception as e:
        print(f"Short skip hua (Long video safe hai): {e}")

    ist_time = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%d %b %Y, %I:%M %p IST")
    history["niche"] = NICHE
    history["next_topic_plan"] = blueprint.get("next_topic_plan", {})
    history["videos"].append({
        "topic": blueprint["topic"],
        "title": blueprint["title"],
        "video_id": video_id,
        "short_id": short_id,
        "analysis_note": blueprint["analysis_note"],
        "created_at": ist_time,
    })
    save_history(history)
    print("All Done! Dashboard aur History update ho gayi.")


if __name__ == "__main__":
    asyncio.run(main())
