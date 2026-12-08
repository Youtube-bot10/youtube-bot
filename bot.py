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
AVAILABLE_MODELS = []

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


def discover_working_models():
    """Dynamically discovers all text models available on this API key so 404 never happens."""
    preferred_order = [
        "gemini-3.1-flash-lite",
        "gemini-3-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-flash-latest",
        "gemma-3-27b-it",
        "gemma-3-12b-it",
        "gemini-3.1-pro",
        "gemini-2.5-pro",
    ]
    blocked_words = (
        "embedding", "imagen", "veo", "tts", "audio", "live",
        "aqa", "robotics", "computer-use", "lyria", "bisheng"
    )
    discovered = []
    try:
        for m in client.models.list():
            raw_name = getattr(m, "name", "") or ""
            short_name = raw_name.replace("models/", "").strip()
            if not short_name:
                continue
            low = short_name.lower()
            if not ("gemini" in low or "gemma" in low):
                continue
            if any(b in low for b in blocked_words):
                continue
            actions = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            if actions and "generateContent" not in actions:
                continue
            discovered.append(short_name)
    except Exception as e:
        print(f"Model list warning: {e}")

    if not discovered:
        return preferred_order

    def rank(name):
        low = name.lower()
        for idx, pref in enumerate(preferred_order):
            if low == pref or low.startswith(pref):
                return idx
        return 100

    unique_sorted = sorted(set(discovered), key=rank)
    print("Available AI Models on Key:", unique_sorted[:8])
    return unique_sorted


def safe_json_parse(raw_text):
    text = (raw_text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return json.loads(text)


def gemini_json(prompt):
    global AVAILABLE_MODELS
    if not AVAILABLE_MODELS:
        AVAILABLE_MODELS = discover_working_models()

    last_err = None
    for model_name in AVAILABLE_MODELS:
        is_gemma = "gemma" in model_name.lower()
        cfg = {"temperature": 0.75} if is_gemma else {"response_mime_type": "application/json", "temperature": 0.75}

        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=cfg,
                )
                raw = response.text or ""
                if not raw.strip():
                    raise ValueError("Empty response")
                return safe_json_parse(raw)
            except Exception as e:
                last_err = e
                err_str = str(e)
                print(f"Model [{model_name}] try {attempt+1} failed: {err_str[:160]}")

                # Immediately switch model if 404 or Daily Quota exhausted (0s waste!)
                if any(k in err_str for k in ("404", "NOT_FOUND", "PerDay", "Daily", "not supported", "INVALID_ARGUMENT")):
                    break

                # Short wait for temporary per-minute rate limit
                time.sleep(15)

    raise RuntimeError(f"Saare available AI models ki aaj ki free limit poori ho gayi hai: {last_err}")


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


# --- CALL 1 OF 3: MASTER BLUEPRINT + CHAPTERS 1 & 2 (24 SCENES) ---
def generate_part1_blueprint_and_chapters(past_report, past_topics, history):
    pillar_idx = len(past_topics) % len(TOPIC_PILLARS)
    today_pillar = TOPIC_PILLARS[pillar_idx]
    planned_next = (history.get("next_topic_plan") or {}).get("topic", "")

    prompt = f"""
    Tum India ke top high-retention faceless YouTube documentary director ho (UnoZen, AstroVOX, Vox Hindi style).
    Aaj ka Content Pillar: {today_pillar}
    Pichle videos ka report: {past_report}
    Pehle ban chuke topics (INHE KABHI REPEAT MAT KARNA): {json.dumps(past_topics, ensure_ascii=False)}
    Suggested upcoming topic (agar yeh pehle nahi bana aur zabardast hai toh ise use kar sakte ho): "{planned_next}"

    TASK (PART 1):
    1. Aisa famous Indian topic chuno jiske baare mein viewers ne THODA-BAHUT pehle se suna ho, par uske andar ka asli gehra sach na pata ho.
    2. 5-Chapter Documentary Blueprint banao (Chapter 1: Shocking Hook + 3-Point Promise, Chapter 2: Dramatic Origin Story, Chapter 3: Deep Core Philosophy/Secret, Chapter 4: The Twist & 3 Misunderstandings, Chapter 5: Real-Life Practice + Comment Question).
    3. Saath hi **Chapter 1 ke 12 scenes** aur **Chapter 2 ke 12 scenes** (total 24 scenes) likho.
    4. Har scene mein **22 se 30 Hindi words** hon. Natural dostana Hindi-Urdu bolchaal use karo, chhote punchy vakya aur pauses (`...`, `—`, `?`) daalo. Har 4 scenes par ek curiosity re-hook daalo.
    5. JSON ke andar double quotes (`"`) ka use mat karna, single quotes (`'`) use karna.
    6. Har scene mein:
       - "speaker": "narrator", "sage", "seeker", ya "female"
       - "mood": "hook", "intense", "calm", ya "reflection"
       - "overlay_type": "quote" (max 10 Hindi words), "keyword" (1-3 Hindi words), ya "none" ("")
       - "image_prompt": Bright, well-lit warm golden-hour Indian graphic novel illustration in English (NO dark/black shadows, NO gore, NO text).

    Sirf valid JSON return karo:
    {{
      "analysis_note": "Yeh topic kyun high-CTR hai (1-2 lines Hindi mein)",
      "topic": "Short Famous Topic Name",
      "title": "High-CTR Curiosity Hindi/Hinglish Title (under 65 chars)",
      "description_intro": "3-4 line engaging Hindi description hook",
      "tags": ["indian philosophy", "hindi documentary", "psychology hindi", "storytelling"],
      "visual_style": "Vibrant well-lit Indian graphic novel illustration, warm sunlit golden-hour and rich turquoise palette, crisp painterly details, clear visible faces, no text, no watermark",
      "next_topic_plan": {{
        "topic": "Agle din ke liye alag pillar ka zabardast famous topic",
        "reason": "Agle din yeh topic kyun chalega (1 line Hindi mein)"
      }},
      "chapters": [
        {{"chapter_num": 1, "title_hindi": "चैप्टर 1 नाम", "title_en": "Chapter 1", "goal": "..."}},
        {{"chapter_num": 2, "title_hindi": "चैप्टर 2 नाम", "title_en": "Chapter 2", "goal": "..."}},
        {{"chapter_num": 3, "title_hindi": "चैप्टर 3 नाम", "title_en": "Chapter 3", "goal": "..."}},
        {{"chapter_num": 4, "title_hindi": "चैप्टर 4 नाम", "title_en": "Chapter 4", "goal": "..."}},
        {{"chapter_num": 5, "title_hindi": "चैप्टर 5 नाम", "title_en": "Chapter 5", "goal": "..."}}
      ],
      "chapter_1_scenes": [
        {{
          "speaker": "narrator",
          "mood": "hook",
          "overlay_type": "none",
          "overlay_text": "",
          "text": "सोचो... एक इंसान के पास दुनिया की हर दौलत है, फिर भी रात को उसे नींद नहीं आती। आखिर इसके पीछे असली कारण क्या है?",
          "image_prompt": "Warm sunlit wide shot of a grand ancient Indian palace courtyard with a thoughtful king looking over golden pillars, rich vivid colors"
        }}
      ],
      "chapter_2_scenes": []
    }}
    """
    data = gemini_json(prompt)
    if len(data.get("chapters", [])) < 5 or not data.get("chapter_1_scenes"):
        raise RuntimeError("Part 1 blueprint incomplete aaya.")
    return data


# --- CALL 2 OF 3: CHAPTERS 3 & 4 (24 SCENES) ---
def generate_part2_chapters_3_and_4(blueprint, prev_ending):
    ch3 = blueprint["chapters"][2]
    ch4 = blueprint["chapters"][3]
    prompt = f"""
    Tum Hindi ke best conversational storyteller ho. Kahani ko aage badhao—ek dost ki tarah baat karo!
    Topic: {blueprint['topic']}
    Visual Style: {blueprint['visual_style']}
    Pichli line: "{prev_ending}"

    Chapter 3 ({ch3['title_hindi']}): {ch3['goal']}
    Chapter 4 ({ch4['title_hindi']}): {ch4['goal']}

    RULES:
    1. **chapter_3_scenes** mein exact **12 scenes** aur **chapter_4_scenes** mein exact **12 scenes** likho (total 24 scenes).
    2. Har scene mein **22 se 30 Hindi words** hon. Rozmarra ke relatable examples (naya phone, raat ko overthinking, cinema hall ka parda) aur har 4 scenes par curiosity re-hook daalo.
    3. JSON ke andar double quotes (`"`) mat use karna, single quotes (`'`) use karna.
    4. Bright, warm golden-hour English `image_prompt` likho (no dark shadows, no text).

    Sirf valid JSON return karo:
    {{
      "chapter_3_scenes": [
        {{
          "speaker": "narrator",
          "mood": "calm",
          "overlay_type": "keyword",
          "overlay_text": "असली रहस्य",
          "text": "...",
          "image_prompt": "..."
        }}
      ],
      "chapter_4_scenes": []
    }}
    """
    return gemini_json(prompt)


# --- CALL 3 OF 3: CHAPTER 5 (12 SCENES) + MATCHING SHORT (7 SCENES) ---
def generate_part3_chapter5_and_short(blueprint, prev_ending):
    ch5 = blueprint["chapters"][4]
    prompt = f"""
    Tum Hindi ke best conversational storyteller ho. Kahani ka zabardast climax aur practical ending likho!
    Topic: {blueprint['topic']}
    Visual Style: {blueprint['visual_style']}
    Pichli line: "{prev_ending}"

    Chapter 5 ({ch5['title_hindi']}): {ch5['goal']}

    RULES:
    1. **chapter_5_scenes** mein exact **12 scenes** likho (har scene mein 22-30 Hindi words)—aaj ki zindagi mein utaarne ke 3 aasan tarike + aakhir mein viewers ke liye ek comment question.
    2. **short_scenes** mein isi topic ke sabse chaunkane wale 45-second YouTube Short ke liye **7 punchy vertical scenes** likho (14-20 Hindi words/scene).
    3. JSON ke andar double quotes (`"`) mat use karna, single quotes (`'`) use karna.

    Sirf valid JSON return karo:
    {{
      "chapter_5_scenes": [
        {{
          "speaker": "narrator",
          "mood": "reflection",
          "overlay_type": "none",
          "overlay_text": "",
          "text": "...",
          "image_prompt": "..."
        }}
      ],
      "short_title": "Catchy Hindi Short Title (under 55 chars)",
      "short_scenes": [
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


# --- AUDIO ENGINE: RESILIENT EDGE-TTS + GTTS FALLBACK + STUDIO MASTERING ---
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
        print("  Switching to gTTS backup for this scene...")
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


async def render_chapter_block(c_num, chap, scenes, style_bible, all_clips, timestamps_lines, current_sec, global_scene_idx, last_valid_img, is_final_chapter=False):
    if not scenes:
        return current_sec, global_scene_idx, last_valid_img, ""

    print(f"\n--- Rendering Chapter {c_num}/5: {chap['title_hindi']} ({len(scenes)} scenes) ---")
    timestamps_lines.append(f"{format_timestamp(current_sec)} {chap['title_en']} ({chap['title_hindi']})")

    first_chap_img = f"work/chap_first_{c_num}.jpg"
    ok_first = download_artwork(
        scenes[0]["image_prompt"], style_bible, first_chap_img,
        seed=4000 + c_num * 97, prev_valid_img=last_valid_img, width=1280, height=720
    )
    if ok_first:
        last_valid_img = first_chap_img

    if c_num > 1:
        card_mp4 = f"work/card_{c_num}.mp4"
        card_dur = render_chapter_card(c_num, chap["title_hindi"], first_chap_img, card_mp4)
        all_clips.append(card_mp4)
        current_sec += card_dur

    prev_ending = ""
    for s_pos, s in enumerate(scenes):
        global_scene_idx += 1
        is_first_overall = (global_scene_idx == 1)
        is_last_overall = (is_final_chapter and s_pos == len(scenes) - 1)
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
                s["image_prompt"], style_bible, img,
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
        time.sleep(0.6)

    return current_sec, global_scene_idx, last_valid_img, prev_ending


async def main():
    os.makedirs("work", exist_ok=True)
    print("0. Warm ambient BGM & SFX taiyaar ho rahe hain...")
    generate_cinematic_bgm("bgm.wav", duration_sec=90)
    generate_sfx()

    history = load_history()
    yt = get_youtube_client()
    past_report = analyze_past_videos(yt, history)
    past_topics = [v["topic"] for v in history.get("videos", [])]

    print("1. AI Call 1/3: Blueprint + Chapters 1 & 2 likhe ja rahe hain...")
    part1 = generate_part1_blueprint_and_chapters(past_report, past_topics, history)
    print(f"Chosen Topic: {part1['topic']}")
    print(f"Title: {part1['title']}")

    all_clips = []
    timestamps_lines = []
    current_sec = 0.0
    global_scene_idx = 0
    last_valid_img = None

    # Render Chapters 1 & 2
    current_sec, global_scene_idx, last_valid_img, prev_ending = await render_chapter_block(
        1, part1["chapters"][0], part1.get("chapter_1_scenes", [])[:12],
        part1["visual_style"], all_clips, timestamps_lines, current_sec, global_scene_idx, last_valid_img
    )
    current_sec, global_scene_idx, last_valid_img, prev_ending = await render_chapter_block(
        2, part1["chapters"][1], part1.get("chapter_2_scenes", [])[:12],
        part1["visual_style"], all_clips, timestamps_lines, current_sec, global_scene_idx, last_valid_img
    )

    # AI Call 2/3: Chapters 3 & 4
    part3 = {}
    try:
        print("\n2. AI Call 2/3: Chapters 3 & 4 likhe ja rahe hain...")
        part2 = generate_part2_chapters_3_and_4(part1, prev_ending)
        current_sec, global_scene_idx, last_valid_img, prev_ending = await render_chapter_block(
            3, part1["chapters"][2], part2.get("chapter_3_scenes", [])[:12],
            part1["visual_style"], all_clips, timestamps_lines, current_sec, global_scene_idx, last_valid_img
        )
        current_sec, global_scene_idx, last_valid_img, prev_ending = await render_chapter_block(
            4, part1["chapters"][3], part2.get("chapter_4_scenes", [])[:12],
            part1["visual_style"], all_clips, timestamps_lines, current_sec, global_scene_idx, last_valid_img
        )

        # AI Call 3/3: Chapter 5 + Short
        print("\n3. AI Call 3/3: Chapter 5 + Short likhe ja rahe hain...")
        part3 = generate_part3_chapter5_and_short(part1, prev_ending)
        current_sec, global_scene_idx, last_valid_img, prev_ending = await render_chapter_block(
            5, part1["chapters"][4], part3.get("chapter_5_scenes", [])[:12],
            part1["visual_style"], all_clips, timestamps_lines, current_sec, global_scene_idx, last_valid_img,
            is_final_chapter=True
        )
    except Exception as mid_err:
        print(f"Aage ke chapters quota ki wajah se skip hue ({mid_err}) — ab tak bane hue chapters ko upload kar rahe hain...")

    print("\n4. Final Documentary merge ho rahi hai...")
    long_mp4 = "long_final.mp4"
    merge_with_bgm(all_clips, long_mp4, bgm_path="bgm.wav")

    full_description = (
        f"{part1['description_intro']}\n\n"
        f"Timestamps:\n" + "\n".join(timestamps_lines) + "\n\n"
        f"#HindiDocumentary #IndianPhilosophy #PsychologyHindi #Storytelling"
    )

    print("5. Long Video YouTube par Private upload ho raha hai...")
    video_id = upload_to_youtube(
        long_mp4, part1["title"], full_description, part1.get("tags", [])
    )
    print(f"Long Video Uploaded! ID: {video_id}")

    # Build matching high-retention 9:16 Short
    short_id = None
    try:
        short_scenes = part3.get("short_scenes", [])[:7]
        if short_scenes:
            print("6. Matching 9:16 Short ban kar upload ho raha hai...")
            short_clips = []
            last_short_img = None
            for idx, s in enumerate(short_scenes):
                aud = f"work/s_aud_{idx}.wav"
                img = f"work/s_img_{idx}.jpg"
                ass = f"work/s_sub_{idx}.ass"
                vid = f"work/s_vid_{idx}.mp4"

                await create_studio_voice(s["text"], s.get("speaker", "narrator"), s.get("mood", "hook"), aud)
                dur = get_duration(aud)
                ok = download_artwork(
                    s["image_prompt"], part1["visual_style"], img,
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
                time.sleep(0.6)

            if short_clips:
                short_mp4 = "short_final.mp4"
                merge_with_bgm(short_clips, short_mp4, bgm_path="bgm.wav")
                short_title = f"{part3.get('short_title', part1['topic'])} #Shorts"
                short_desc = f"{part1['description_intro']}\n\nFull Video: https://youtu.be/{video_id}\n#Shorts #HindiStory"
                short_id = upload_to_youtube(short_mp4, short_title, short_desc, part1.get("tags", []))
                print(f"Short Uploaded! ID: {short_id}")
    except Exception as e:
        print(f"Short skip hua (Long video safe hai): {e}")

    ist_time = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%d %b %Y, %I:%M %p IST")
    history["niche"] = NICHE
    history["next_topic_plan"] = part1.get("next_topic_plan", {})
    history["videos"].append({
        "topic": part1["topic"],
        "title": part1["title"],
        "video_id": video_id,
        "short_id": short_id,
        "analysis_note": part1["analysis_note"],
        "created_at": ist_time,
    })
    save_history(history)
    print("All Done! Dashboard aur History update ho gayi.")


if __name__ == "__main__":
    asyncio.run(main())
