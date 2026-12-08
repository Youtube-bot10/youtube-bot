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

NICHE = "True-Feel Indian Horror Stories, Haunted Villages, Midnight Highway & Paranormal Suspense (Hindi)"

HORROR_PILLARS = [
    "Haunted Indian Villages, Cursed Havelis & Old Ancestral Mansions (e.g. Bhangarh-style cursed fort, deserted Rajasthan haveli, ancestral village house locked for 40 years, old well behind peepal tree)",
    "Midnight Highway, Last Local Train & Haunted Railway Station Horror (e.g. lonely forest highway lift at 2 AM, abandoned railway crossing guard, last sleeper coach passenger who vanished, foggy ghat road dhaba)",
    "Hill Station British Bungalows & Haunted Forest Dak-Bungalows (e.g. Shimla/Mussoorie/Darjeeling misty caretaker bungalow, Uttarakhand jungle rest house, haunted pine forest trail)",
    "Urban Hostel, Locked Room 304 & Night-Shift Watchman Horror (e.g. college hostel locked room, hospital night-shift morgue corridor, empty corporate floor at 3 AM, rented old flat with a sealed mirror)",
    "Indian Folklore, Tantrik Mysteries & Cursed Objects (e.g. cursed brass lantern, locked temple bells ringing at midnight, old antique diary, mysterious shadow following a traveler — psychological dread, no graphic gore)",
]

client = genai.Client(api_key=GEMINI_API_KEY)
AVAILABLE_MODELS = []

# Multi-character horror voice profiles with distinct tone, pace & eerie FX
VOICE_PROFILES = {
    ("narrator", "whisper"):       {"voice": "hi-IN-MadhurNeural", "rate": "-4%", "pitch": "-5Hz", "fx": "room"},
    ("narrator", "calm"):          {"voice": "hi-IN-MadhurNeural", "rate": "-2%", "pitch": "-4Hz", "fx": "room"},
    ("narrator", "tense"):         {"voice": "hi-IN-MadhurNeural", "rate": "+2%", "pitch": "-4Hz", "fx": "room"},
    ("narrator", "scare"):         {"voice": "hi-IN-MadhurNeural", "rate": "+7%", "pitch": "-2Hz", "fx": "room"},
    ("victim_male", "panic"):      {"voice": "hi-IN-MadhurNeural", "rate": "+9%", "pitch": "+3Hz", "fx": "close"},
    ("victim_male", "tense"):      {"voice": "hi-IN-MadhurNeural", "rate": "+5%", "pitch": "+2Hz", "fx": "close"},
    ("victim_female", "panic"):    {"voice": "hi-IN-SwaraNeural",  "rate": "+8%", "pitch": "+2Hz", "fx": "close"},
    ("victim_female", "tense"):    {"voice": "hi-IN-SwaraNeural",  "rate": "+3%", "pitch": "+1Hz", "fx": "close"},
    ("elder", "calm"):             {"voice": "hi-IN-MadhurNeural", "rate": "-6%", "pitch": "-7Hz", "fx": "room"},
    ("elder", "tense"):            {"voice": "hi-IN-MadhurNeural", "rate": "-4%", "pitch": "-7Hz", "fx": "room"},
    ("ghost_female", "whisper"):   {"voice": "hi-IN-SwaraNeural",  "rate": "-7%", "pitch": "-6Hz", "fx": "ghost"},
    ("ghost_female", "scare"):     {"voice": "hi-IN-SwaraNeural",  "rate": "-4%", "pitch": "-7Hz", "fx": "ghost"},
    ("ghost_male", "whisper"):     {"voice": "hi-IN-MadhurNeural", "rate": "-8%", "pitch": "-9Hz", "fx": "ghost"},
    ("ghost_male", "scare"):       {"voice": "hi-IN-MadhurNeural", "rate": "-6%", "pitch": "-9Hz", "fx": "ghost"},
}


def run_ffmpeg(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("FFmpeg Error Output:\n", (res.stderr or "")[-800:])
        raise subprocess.CalledProcessError(res.returncode, cmd)


def discover_working_models():
    """Dynamically lists all working text models on the user's API key (prevents 404)."""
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
        cfg = {"temperature": 0.8} if is_gemma else {"response_mime_type": "application/json", "temperature": 0.8}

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
                if any(k in err_str for k in ("404", "NOT_FOUND", "PerDay", "Daily", "not supported", "INVALID_ARGUMENT")):
                    break
                time.sleep(15)

    raise RuntimeError(f"Saare available AI models fail/quota-exhausted ho gaye: {last_err}")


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
        return "Channel bilkul naya Hindi Horror channel hai. Pehli kahani itni spine-chilling aur real-feel honi chahiye ki log headphone laga kar poori sunein."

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
        return "Stats fetch nahi ho paye; super-engaging Indian horror story chuno."


# --- CALL 1 OF 3: HORROR STORY BLUEPRINT + CHAPTERS 1 & 2 (24 SCENES) ---
def generate_part1_horror(past_report, past_topics, history):
    pillar_idx = len(past_topics) % len(HORROR_PILLARS)
    today_pillar = HORROR_PILLARS[pillar_idx]
    planned_next = (history.get("next_topic_plan") or {}).get("topic", "")

    prompt = f"""
    Tum India ke sabse darawne aur mashhoor Hindi Horror Radio Storyteller ho (jaise Khooni Monday, Haunted Nights aur Neelesh Misra ka horror andaaz).
    Aaj ka Horror Pillar: {today_pillar}
    Pichle videos ka report: {past_report}
    Pehle ban chuki kahaniyan (INHE KABHI REPEAT MAT KARNA): {json.dumps(past_topics, ensure_ascii=False)}
    Suggested upcoming story (agar yeh pehle nahi bani aur zabardast hai toh ise use kar sakte ho): "{planned_next}"

    STRICT HORROR STORYTELLING RULES:
    1. Aisi **asli jaisi lagne wali Bharatiya darawni kahani** banao jisme ek real Indian jagah (Rajasthan, Uttarakhand, Himachal, UP, Bihar, Bengal ya Maharashtra ka koi gaon/station/highway/hostel), real characters (jaise Rohan, Meera, Budha Chowkidar Ramu Kaka), aur dheere-dheere badhta hua khauf ho.
    2. **YouTube Monetization Safe:** Kahani mein gehra psychological dar, ajeeb aawazein, parchhaiyan aur chaukane wale twists hon — lekin koi graphic gore, khoon-kharaba, ya self-harm mat likhna taaki ads kabhi limit na hon.
    3. 5-Chapter Horror Blueprint banao:
       - Chapter 1: Raat 2 Baje Ka Khaufnak Hook (seedha sabse darawne pal se shuru karo + phir flashback)
       - Chapter 2: Anjaan Jagah Aur Pehla Ajeeb Ishara (chowkidar ya gaon wale ki chetavni)
       - Chapter 3: Raat Ka Sannata Aur Parchhai (jab dar sach ban jata hai — multi-character dialogues)
       - Chapter 4: Purana Shaapit Raaz (asli kahani khulna + aatma se aamna-samna)
       - Chapter 5: Khaufnak Climax, Bach Kar Nikalna & Chilling Final Twist + Viewer Question
    4. Saath hi **Chapter 1 ke 12 scenes** aur **Chapter 2 ke 12 scenes** (total 24 scenes) likho.
    5. Har scene mein **22 se 30 Hindi words** hon. Natural bolchaal ki Hindi-Urdu, dhadkan rokne wale pauses (`...`, `?`) aur character dialogues (victim, elder, ghost) ka khoob istemal karo taaki alag-alag voices aayein!
    6. JSON ke andar double quotes (`"`) ka use mat karna, single quotes (`'`) use karna.
    7. Har scene ke fields:
       - "speaker": sirf inmein se: "narrator", "victim_male", "victim_female", "elder", "ghost_female", "ghost_male"
       - "mood": sirf inmein se: "whisper", "calm", "tense", "panic", "scare"
       - "sfx": "none", "heartbeat" (suspense scenes mein), "scare" (sudden horror reveal par), ya "whoosh" (scene shift par)
       - "overlay_type": "quote" (darawne ghost dialogue par, max 10 Hindi words), "keyword" (chilling moment par 1-3 words jaise "दरवाज़े के पीछे...", "रात 2:17 बजे"), ya "none" ("")
       - "image_prompt": Atmospheric Indian horror scene in English lit by **glowing warm brass lantern light and bright silver full moonlight** (clearly visible foggy haveli, mist, glowing windows, silhouettes — NEVER pitch black void, NO blood/gore, NO text).

    Sirf valid JSON return karo:
    {{
      "analysis_note": "Yeh horror kahani viewers ko kyun raat bhar baandh kar rakhegi (1-2 lines Hindi mein)",
      "topic": "Short Story Name (e.g. Room 304 Ka Sannata)",
      "title": "Spine-Chilling High-CTR Hindi Horror Title (under 68 chars)",
      "description_intro": "3-4 line spooky Hindi description hook encouraging headphones",
      "tags": ["hindi horror stories", "bhoot ki kahani", "darawni kahani", "real horror story hindi", "haunted stories"],
      "visual_style": "Atmospheric Indian horror graphic novel illustration, glowing warm brass lantern candlelight and bright silver moonlight piercing misty blue-teal fog, crisp visible architecture and expressions, eerie painterly textures, no pitch black screen, no text, no watermark",
      "next_topic_plan": {{
        "topic": "Agle din ke liye alag pillar ki zabardast horror kahani",
        "reason": "Agle din yeh kahani kyun chalegi (1 line Hindi mein)"
      }},
      "chapters": [
        {{"chapter_num": 1, "title_hindi": "रात 2 बजे की दस्तक", "title_en": "Chapter 1: Midnight Knock", "goal": "..."}},
        {{"chapter_num": 2, "title_hindi": "चौकीदार की चेतावनी", "title_en": "Chapter 2: The Warning", "goal": "..."}},
        {{"chapter_num": 3, "title_hindi": "सन्नाटे में परछाई", "title_en": "Chapter 3: Shadow in Silence", "goal": "..."}},
        {{"chapter_num": 4, "title_hindi": "शापित अतीत का सच", "title_en": "Chapter 4: The Cursed Secret", "goal": "..."}},
        {{"chapter_num": 5, "title_hindi": "आखिरी खौफनाक मोड़", "title_en": "Chapter 5: The Final Twist", "goal": "..."}}
      ],
      "chapter_1_scenes": [
        {{
          "speaker": "narrator",
          "mood": "whisper",
          "sfx": "heartbeat",
          "overlay_type": "keyword",
          "overlay_text": "रात 2:15 बजे...",
          "text": "अगर आप यह कहानी रात में अकेले सुन रहे हैं... तो एक बार अपने कमरे के दरवाज़े की कुंडी ज़रूर चेक कर लीजिए।",
          "image_prompt": "Atmospheric Indian old wooden bedroom door slightly ajar at night, bright silver moonlight streaming through a misty window, glowing warm amber bedside lantern illuminating dust motes in the air"
        }}
      ],
      "chapter_2_scenes": []
    }}
    """
    data = gemini_json(prompt)
    if len(data.get("chapters", [])) < 5 or not data.get("chapter_1_scenes"):
        raise RuntimeError("Part 1 horror blueprint incomplete aaya.")
    return data


# --- CALL 2 OF 3: CHAPTERS 3 & 4 (24 SCENES — PEAK SUSPENSE & GHOST CONFRONTATION) ---
def generate_part2_horror(blueprint, prev_ending):
    ch3 = blueprint["chapters"][2]
    ch4 = blueprint["chapters"][3]
    prompt = f"""
    Tum Hindi Horror kahani ko aage badha rahe ho—ab khauf aur suspense apne charam par hona chahiye!
    Story: {blueprint['topic']}
    Visual Style: {blueprint['visual_style']}
    Pichli line: "{prev_ending}"

    Chapter 3 ({ch3['title_hindi']}): {ch3['goal']}
    Chapter 4 ({ch4['title_hindi']}): {ch4['goal']}

    RULES:
    1. **chapter_3_scenes** mein exact **12 scenes** aur **chapter_4_scenes** mein exact **12 scenes** likho (total 24 scenes).
    2. Har scene mein **22 se 30 Hindi words** hon. Is hisse mein **ghost_female / ghost_male** ke darawne dialogues aur **victim** ki ghabrahat wale dialogues zaroor daalo taaki alag-alag voices ka asar dikhe!
    3. Har 3-4 scenes par suspense badhao (`"sfx": "heartbeat"` ya `"scare"`).
    4. JSON ke andar double quotes (`"`) mat use karna, single quotes (`'`) use karna.
    5. Clearly visible moonlight & glowing brass lantern `image_prompt` likho (no pitch black void, no gore/blood, no text).

    Sirf valid JSON return karo:
    {{
      "chapter_3_scenes": [
        {{
          "speaker": "ghost_female",
          "mood": "whisper",
          "sfx": "scare",
          "overlay_type": "quote",
          "overlay_text": "तुम यहाँ से ज़िंदा नहीं जाओगे...",
          "text": "...",
          "image_prompt": "..."
        }}
      ],
      "chapter_4_scenes": []
    }}
    """
    return gemini_json(prompt)


# --- CALL 3 OF 3: CHAPTER 5 CLIMAX + MATCHING 45-SEC HORROR SHORT ---
def generate_part3_horror(blueprint, prev_ending):
    ch5 = blueprint["chapters"][4]
    prompt = f"""
    Hindi Horror kahani ka ronge khade kar dene wala climax aur aakhiri chilling twist likho!
    Story: {blueprint['topic']}
    Visual Style: {blueprint['visual_style']}
    Pichli line: "{prev_ending}"

    Chapter 5 ({ch5['title_hindi']}): {ch5['goal']}

    RULES:
    1. **chapter_5_scenes** mein exact **12 scenes** likho (har scene mein 22-30 Hindi words)—chaukane wala climax, aakhiri twist (jo viewer ke dimaag mein raat bhar ghoome), aur aakhir mein ek comment question ("क्या आपके साथ कभी ऐसा कुछ अजीब हुआ है? कमेंट में ज़रूर बताइए...").
    2. **short_scenes** mein isi kahani ke sabse darawne 45-second YouTube Short ke liye **7 punchy vertical scenes** likho (14-20 Hindi words/scene) jo aakhir mein Full Video dekhne par majboor kar de.
    3. JSON ke andar double quotes (`"`) mat use karna, single quotes (`'`) use karna.

    Sirf valid JSON return karo:
    {{
      "chapter_5_scenes": [
        {{
          "speaker": "narrator",
          "mood": "whisper",
          "sfx": "heartbeat",
          "overlay_type": "none",
          "overlay_text": "",
          "text": "...",
          "image_prompt": "..."
        }}
      ],
      "short_title": "Scary Hindi Horror Short Title (under 55 chars)",
      "short_scenes": [
        {{
          "speaker": "narrator",
          "mood": "scare",
          "sfx": "scare",
          "overlay_type": "keyword",
          "overlay_text": "अकेले मत सुनना",
          "text": "...",
          "image_prompt": "Vertical 9:16 eerie Indian horror illustration lit by glowing amber lantern and silver moonlight..."
        }}
      ]
    }}
    """
    return gemini_json(prompt)


# --- HORROR VOICE ENGINE (MULTI-CHARACTER + HAUNTED REVERB + 5 RETRIES + GTTS BACKUP) ---
def clean_tts_text(text):
    t = (text or "").replace("—", ", ").replace("–", ", ").replace("*", "").replace("#", "")
    t = re.sub(r"\s+", " ", t).strip()
    return t if len(t) > 1 else "सन्नाटा और गहरा हो गया।"


async def create_horror_voice(text, speaker, mood, output_wav):
    cfg = (
        VOICE_PROFILES.get((speaker, mood))
        or VOICE_PROFILES.get((speaker, "tense"))
        or VOICE_PROFILES.get((speaker, "whisper"))
        or VOICE_PROFILES[("narrator", "tense")]
    )
    raw_mp3 = output_wav + ".raw.mp3"
    clean_text = clean_tts_text(text)

    await asyncio.sleep(1.1)

    alt_voice = "hi-IN-SwaraNeural" if cfg["voice"] == "hi-IN-MadhurNeural" else "hi-IN-MadhurNeural"
    attempts = [
        (cfg["voice"], cfg["rate"], cfg["pitch"]),
        (cfg["voice"], cfg["rate"], cfg["pitch"]),
        (cfg["voice"], "+0%", "-3Hz"),
        (alt_voice,    "+0%", "-3Hz"),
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

    tempo_prefix = "atempo=1.06," if used_gtts else ""
    fx_mode = cfg.get("fx", "room")

    # Voice character acoustic FX:
    # - ghost: spooky multi-tap haunted haveli echo + eerie mid presence
    # - room: warm deep midnight radio host chest bass + subtle dark room reverb
    # - close: crisp panicked character right next to microphone
    if fx_mode == "ghost":
        fx_chain = (
            "highpass=f=110,"
            "equalizer=f=2200:t=q:w=1.5:g=3.0,"
            "aecho=0.8:0.78:90|185:0.40|0.22,"
            "acompressor=threshold=0.125:ratio=3.0:attack=15:release=140,"
            "dynaudnorm=f=150:g=15:p=0.88"
        )
    elif fx_mode == "close":
        fx_chain = (
            "highpass=f=85,"
            "equalizer=f=2800:t=q:w=1.4:g=2.4,"
            "acompressor=threshold=0.125:ratio=2.8:attack=12:release=120,"
            "dynaudnorm=f=150:g=15:p=0.90"
        )
    else:
        fx_chain = (
            "highpass=f=65,"
            "equalizer=f=135:t=q:w=1.2:g=4.0,"
            "equalizer=f=2800:t=q:w=1.4:g=1.8,"
            "aecho=0.8:0.88:38:0.14,"
            "acompressor=threshold=0.125:ratio=2.8:attack=15:release=140,"
            "dynaudnorm=f=150:g=15:p=0.90"
        )

    af = (
        f"{tempo_prefix}"
        "silenceremove=start_periods=1:start_duration=0.04:start_threshold=-45dB,"
        "areverse,"
        "silenceremove=start_periods=1:start_duration=0.04:start_threshold=-45dB,"
        "areverse,"
        f"{fx_chain}"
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
    return max(float(subprocess.check_output(cmd).decode().strip()), 1.6)


# --- PROCEDURAL HORROR SOUNDSCAPE (RAIN + WIND + CRICKETS + DARK SUB-BASS DRONE) ---
def generate_horror_ambience(output_wav="horror_bgm.wav", duration_sec=90):
    """Creates a realistic multi-layered haunted midnight soundscape (100% copyright-free)."""
    sr = 44100
    n = int(sr * duration_sec)
    t = np.linspace(0, duration_sec, n, endpoint=False)
    rng = np.random.default_rng(42)

    # 1. Soft pattering midnight rain (filtered noise with gentle swells)
    white = rng.normal(0, 1, n)
    rain = np.convolve(white, np.ones(12) / 12.0, mode="same")
    rain_env = 0.72 + 0.28 * np.sin(2 * np.pi * 0.035 * t)
    rain = rain * rain_env * 0.16

    # 2. Eerie low howling wind (heavily smoothed noise)
    wind_raw = rng.normal(0, 1, n)
    wind = np.convolve(wind_raw, np.ones(140) / 140.0, mode="same")
    wind_env = 0.5 + 0.5 * np.sin(2 * np.pi * 0.055 * t + 1.2)
    wind = wind * wind_env * 0.95

    # 3. Subtle distant night crickets (pulsed 4.2kHz chirps)
    cricket_carrier = 0.6 * np.sin(2 * np.pi * 4150 * t) + 0.4 * np.sin(2 * np.pi * 4320 * t)
    pulse_fast = np.maximum(0.0, np.sin(2 * np.pi * 24 * t)) ** 3
    chirp_gate = (np.sin(2 * np.pi * 0.42 * t) > 0.62).astype(np.float32)
    crickets = cricket_carrier * pulse_fast * chirp_gate * 0.032

    # 4. Ominous haunted cello & sub-bass tension drone (A minor + dark tritone swells)
    drone = (
        0.34 * np.sin(2 * np.pi * 55.00 * t) * (0.75 + 0.25 * np.sin(2 * np.pi * 0.04 * t)) +
        0.22 * np.sin(2 * np.pi * 58.27 * t) * (0.50 + 0.50 * np.sin(2 * np.pi * 0.03 * t + 1.7)) +
        0.18 * np.sin(2 * np.pi * 77.78 * t) * (0.50 + 0.50 * np.sin(2 * np.pi * 0.05 * t + 0.6)) +
        0.14 * np.sin(2 * np.pi * 110.0 * t) * (0.70 + 0.30 * np.sin(2 * np.pi * 0.07 * t + 2.3))
    ) * 0.34

    mix = rain + wind + crickets + drone
    fade = int(sr * 3.0)
    mix[:fade] *= np.linspace(0, 1, fade)
    mix[-fade:] *= np.linspace(1, 0, fade)
    mix = mix / (np.max(np.abs(mix)) + 1e-6) * 0.68

    raw_wav = "horror_bgm_raw.wav"
    with wave.open(raw_wav, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((mix * 32767).astype(np.int16).tobytes())

    run_ffmpeg([
        "ffmpeg", "-y", "-i", raw_wav,
        "-af", "lowpass=f=4800,aecho=0.8:0.85:85:0.28,aresample=44100",
        "-ac", "2", "-c:a", "pcm_s16le", output_wav
    ])
    if os.path.exists(raw_wav):
        os.remove(raw_wav)


def generate_horror_sfx():
    sr = 44100
    rng = np.random.default_rng(13)

    # 1. Suspense Heartbeat (lub-dub ... lub-dub ...)
    dur_hb = 3.2
    th = np.linspace(0, dur_hb, int(sr * dur_hb), endpoint=False)
    hb = np.zeros_like(th)
    for beat_t in [0.15, 0.42, 1.20, 1.47, 2.25, 2.52]:
        dt = th - beat_t
        mask = (dt >= 0) & (dt < 0.22)
        hb[mask] += np.sin(2 * np.pi * (56 - 24 * (dt[mask] / 0.22)) * dt[mask]) * np.exp(-16 * dt[mask])
    hb = hb / (np.max(np.abs(hb)) + 1e-6) * 0.65
    stereo_hb = np.column_stack((hb, hb)).ravel()
    with wave.open("heartbeat.wav", "w") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((stereo_hb * 32767).astype(np.int16).tobytes())

    # 2. Spine-Chilling Horror Reveal Sting (deep sub-boom + eerie dissonant metallic shriek)
    dur_st = 1.8
    ts = np.linspace(0, dur_st, int(sr * dur_st), endpoint=False)
    boom = 0.70 * np.sin(2 * np.pi * (85 * np.exp(-2.2 * ts) + 32) * ts) * np.exp(-2.2 * ts)
    screech = (
        0.16 * np.sin(2 * np.pi * (740 + 45 * np.sin(14 * ts)) * ts) +
        0.14 * np.sin(2 * np.pi * (784 + 35 * np.cos(11 * ts)) * ts)
    ) * np.exp(-2.0 * ts)
    noise_hit = np.convolve(rng.normal(0, 1, len(ts)), np.ones(16) / 16.0, mode="same") * np.exp(-5.0 * ts) * 0.35
    sting = boom + screech + noise_hit
    sting[:int(sr * 0.015)] *= np.linspace(0, 1, int(sr * 0.015))
    sting = sting / (np.max(np.abs(sting)) + 1e-6) * 0.60
    stereo_st = np.column_stack((sting, sting)).ravel()
    with wave.open("sting.wav", "w") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((stereo_st * 32767).astype(np.int16).tobytes())

    # 3. Eerie Dark Whoosh
    dur_w = 0.45
    tw = np.linspace(0, dur_w, int(sr * dur_w), endpoint=False)
    w_noise = np.convolve(rng.normal(0, 1, len(tw)), np.ones(30) / 30.0, mode="same")
    whoosh = (w_noise * 0.7 + 0.3 * np.sin(2 * np.pi * (105 - 55 * (tw / dur_w)) * tw)) * (np.sin(np.pi * tw / dur_w) ** 2)
    whoosh = whoosh / (np.max(np.abs(whoosh)) + 1e-6) * 0.40
    stereo_w = np.column_stack((whoosh, whoosh)).ravel()
    with wave.open("whoosh.wav", "w") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((stereo_w * 32767).astype(np.int16).tobytes())

    # 4. Haunted Old Temple / Haveli Bell Toll for Chapter Cards
    dur_b = 2.6
    tb = np.linspace(0, dur_b, int(sr * dur_b), endpoint=False)
    bell = (
        0.52 * np.sin(2 * np.pi * 165.0 * tb) * np.exp(-1.1 * tb) +
        0.30 * np.sin(2 * np.pi * 331.5 * tb) * np.exp(-1.6 * tb) +
        0.18 * np.sin(2 * np.pi * 493.0 * tb) * np.exp(-2.3 * tb) +
        0.10 * np.sin(2 * np.pi * 668.0 * tb) * np.exp(-3.1 * tb)
    )
    bell[:int(sr * 0.015)] *= np.linspace(0, 1, int(sr * 0.015))
    bell = bell / (np.max(np.abs(bell)) + 1e-6) * 0.50
    stereo_b = np.column_stack((bell, bell)).ravel()
    with wave.open("bell.wav", "w") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((stereo_b * 32767).astype(np.int16).tobytes())


# --- HORROR VISUAL ENGINE (MOODY MOONLIGHT & LANTERN VISIBILITY — NEVER PITCH BLACK!) ---
def validate_and_balance_horror_image(img_path, target_w, target_h):
    im = Image.open(img_path).convert("RGB")
    if im.size[0] < 320 or im.size[1] < 320:
        return False

    arr = np.asarray(im.convert("L"), dtype=np.float32)
    mean_lum = float(arr.mean())
    std_lum = float(arr.std())

    if std_lum < 13.0 or mean_lum < 15.0:
        return False

    # Keep horror scenes moody yet clearly visible on mobile screens (never pitch black!)
    if mean_lum < 72.0:
        boost = min(88.0 / max(mean_lum, 24.0), 1.85)
        im = ImageEnhance.Brightness(im).enhance(boost)

    im = ImageEnhance.Contrast(im).enhance(1.12)
    im = ImageEnhance.Color(im).enhance(1.08)
    im = im.resize((target_w, target_h), Image.Resampling.LANCZOS)
    im.save(img_path, quality=94)
    return True


def make_safe_horror_fallback(output_path, prev_valid_img, width, height):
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

    # Misty midnight teal-to-amber fallback gradient (never ugly solid black)
    img = Image.new("RGB", (width, height), (20, 32, 42))
    draw = ImageDraw.Draw(img)
    for y in range(height):
        ratio = y / max(height, 1)
        r_c = int(38 + 48 * ratio)
        g_c = int(52 + 12 * (1 - ratio))
        b_c = int(68 - 28 * ratio)
        draw.line([(0, y), (width, y)], fill=(r_c, g_c, b_c))
    img.save(output_path, quality=93)


def download_artwork(prompt, style_bible, output_path, seed, prev_valid_img=None, width=1280, height=720):
    full_prompt = (
        f"{prompt}. Style: {style_bible}, glowing warm lantern light and bright silver moonlight, "
        "visible foggy atmosphere, crisp eerie details, no pitch-black void, no gore, no blood, no text, no watermark"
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
                if validate_and_balance_horror_image(output_path, width, height):
                    return True
        except Exception:
            pass
        time.sleep(3)

    make_safe_horror_fallback(output_path, prev_valid_img, width, height)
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
        # Chilling bone-white ghost dialogue inside a dark crimson-tinted card
        font_size = 38 if not is_vertical else 40
        alignment = 8 if is_vertical else 9
        margin_v = 130 if is_vertical else 52
        margin_lr = 50 if is_vertical else 56
        style_line = (
            f"Style: Quote,Noto Sans Devanagari,{font_size},&H00E6EBF5,&H000000FF,"
            f"&H28101028,&H45000000,-1,0,0,0,100,100,0.4,0,3,16,0,{alignment},{margin_lr},{margin_lr},{margin_v},1"
        )
        dialogue = f"Dialogue: 0,0:00:00.12,{end_t},Quote,,0,0,0,,{{\\fad(220,220)}}{clean}"
    elif overlay_type == "chapter":
        # Haunting glowing crimson-gold chapter title
        font_size = 64 if not is_vertical else 56
        style_line = (
            f"Style: Chapter,Noto Sans Devanagari,{font_size},&H00668CFF,&H000000FF,"
            f"&H00080814,&H80000000,-1,0,0,0,100,100,1.4,0,1,4,2,5,70,70,40,1"
        )
        dialogue = f"Dialogue: 0,0:00:00.15,{end_t},Chapter,,0,0,0,,{{\\fad(320,320)}}{clean}"
    else:
        # Bold blood-amber horror keyword at lower center
        font_size = 72 if not is_vertical else 66
        margin_v = 170 if is_vertical else 76
        style_line = (
            f"Style: Keyword,Noto Sans Devanagari,{font_size},&H005575FF,&H000000FF,"
            f"&H00080812,&H85000000,-1,0,0,0,100,100,0.9,0,1,4,3,2,60,60,{margin_v},1"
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
    dur = 2.5
    fps = 24
    card_bg = f"work/card_bg_{chapter_num}.jpg"

    im = Image.open(bg_img_path).convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS)
    im = im.filter(ImageFilter.GaussianBlur(radius=14))
    im = ImageEnhance.Brightness(im).enhance(0.50)
    im.save(card_bg, quality=92)

    ass_path = f"work/chap_{chapter_num}.ass"
    label = f"अध्याय {chapter_num}\\N{chapter_title}"
    write_ass_overlay(ass_path, "chapter", label, dur, is_vertical=False)

    frames = int((dur + 1.0) * fps)
    vf = (
        f"scale=1600:900:force_original_aspect_ratio=increase,crop=1600:900,"
        f"zoompan=z='min(zoom+0.001,1.12)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1280x720:fps={fps},"
        f"noise=alls=6:allf=t+u,vignette=PI/4,ass={ass_path}"
    )
    cmd = [
        "ffmpeg", "-y",
        "-i", card_bg, "-i", "bell.wav",
        "-vf", vf,
        "-map", "0:v", "-map", "1:a",
        "-t", f"{dur:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
        "-r", str(fps), "-video_track_timescale", "24000", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2", out_mp4
    ]
    run_ffmpeg(cmd)
    return dur


def render_horror_scene(img_path, audio_path, ass_path, out_mp4, duration, scene_idx, mood="tense", sfx="none", is_vertical=False, is_first=False, is_last=False):
    fps = 24
    frames = max(int((duration + 1.5) * fps), 48)
    out_w, out_h = (720, 1280) if is_vertical else (1280, 720)
    scale_w, scale_h = (1080, 1920) if is_vertical else (1920, 1080)

    # Eerie fear-shake punch on scare beats; slow haunting drift on normal beats
    if mood == "scare" or sfx == "scare":
        zp = (
            f"zoompan=z='min(1.10+on*0.0014,1.22)':d={frames}:"
            f"x='iw/2-(iw/zoom/2)+sin(on*1.9)*5':y='ih/2-(ih/zoom/2)+cos(on*2.3)*4':s={out_w}x{out_h}:fps={fps}"
        )
    else:
        motion_type = scene_idx % 4
        if motion_type == 0:
            zp = f"zoompan=z='min(zoom+0.0007,1.15)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={out_w}x{out_h}:fps={fps}"
        elif motion_type == 1:
            zp = f"zoompan=z='if(lte(zoom,1.0),1.15,max(1.001,zoom-0.0007))':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={out_w}x{out_h}:fps={fps}"
        elif motion_type == 2:
            zp = f"zoompan=z='1.12':d={frames}:x='(iw-iw/zoom)*(on/{frames})':y='ih/2-(ih/zoom/2)':s={out_w}x{out_h}:fps={fps}"
        else:
            zp = f"zoompan=z='1.12':d={frames}:x='(iw-iw/zoom)*(1-on/{frames})':y='ih/2-(ih/zoom/2)':s={out_w}x{out_h}:fps={fps}"

    # Subtle animated film grain + light outer vignette makes every frame feel alive and cinematic
    vf_parts = [
        f"scale={scale_w}:{scale_h}:force_original_aspect_ratio=increase",
        f"crop={scale_w}:{scale_h}",
        zp,
        "noise=alls=6:allf=t+u",
        "vignette=PI/5",
    ]
    if is_first:
        vf_parts.append("fade=t=in:st=0:d=0.5")
    if is_last:
        vf_parts.append(f"fade=t=out:st={max(duration - 0.6, 0.5):.2f}:d=0.6")
    if ass_path and os.path.exists(ass_path):
        vf_parts.append(f"ass={ass_path}")
    vf = ",".join(vf_parts)

    sfx_file = None
    sfx_vol = 0.28
    if sfx == "scare" and os.path.exists("sting.wav"):
        sfx_file, sfx_vol = "sting.wav", 0.42
    elif sfx == "heartbeat" and os.path.exists("heartbeat.wav"):
        sfx_file, sfx_vol = "heartbeat.wav", 0.35
    elif (sfx == "whoosh" or (scene_idx > 1 and scene_idx % 5 == 0)) and os.path.exists("whoosh.wav"):
        sfx_file, sfx_vol = "whoosh.wav", 0.24

    if sfx_file:
        fc = (
            f"[0:v]{vf}[vout];"
            f"[2:a]volume={sfx_vol}[sfx];"
            f"[1:a][sfx]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
        )
        cmd = [
            "ffmpeg", "-y", "-i", img_path, "-i", audio_path, "-i", sfx_file,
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


def merge_with_horror_ambience(clip_files, final_output, bgm_path="horror_bgm.wav"):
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

    # Blend rich rain/wind/cricket/sub-bass ambience right beneath voices
    run_ffmpeg([
        "ffmpeg", "-y", "-i", raw_video, "-stream_loop", "-1", "-i", bgm_path,
        "-filter_complex", "[1:a]volume=0.20[bgm];[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]",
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
            "categoryId": "24",  # Entertainment (Best for Hindi Horror Stories)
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
        speaker = s.get("speaker", "narrator")
        mood = s.get("mood", "tense")
        sfx = s.get("sfx", "none")
        print(f"  Scene {global_scene_idx}: [{speaker}/{mood}] sfx={sfx}")

        aud = f"work/aud_{global_scene_idx}.wav"
        img = f"work/img_{global_scene_idx}.jpg"
        ass = f"work/sub_{global_scene_idx}.ass"
        vid = f"work/vid_{global_scene_idx}.mp4"

        await create_horror_voice(s["text"], speaker, mood, aud)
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
        render_horror_scene(
            img, aud, ass_file, vid, dur, global_scene_idx,
            mood=mood, sfx=sfx, is_vertical=False, is_first=is_first_overall, is_last=is_last_overall
        )

        all_clips.append(vid)
        current_sec += dur
        prev_ending = s["text"]
        time.sleep(0.6)

    return current_sec, global_scene_idx, last_valid_img, prev_ending


async def main():
    os.makedirs("work", exist_ok=True)
    print("0. Haunted Midnight Ambience (Rain + Wind + Crickets + Sub-Bass) & Horror SFX taiyaar ho rahe hain...")
    generate_horror_ambience("horror_bgm.wav", duration_sec=90)
    generate_horror_sfx()

    history = load_history()
    yt = get_youtube_client()
    past_report = analyze_past_videos(yt, history)
    past_topics = [v["topic"] for v in history.get("videos", [])]

    print("1. AI Call 1/3: Horror Story Blueprint + Chapters 1 & 2 likhe ja rahe hain...")
    part1 = generate_part1_horror(past_report, past_topics, history)
    print(f"Chosen Horror Story: {part1['topic']}")
    print(f"Title: {part1['title']}")

    all_clips = []
    timestamps_lines = []
    current_sec = 0.0
    global_scene_idx = 0
    last_valid_img = None

    current_sec, global_scene_idx, last_valid_img, prev_ending = await render_chapter_block(
        1, part1["chapters"][0], part1.get("chapter_1_scenes", [])[:12],
        part1["visual_style"], all_clips, timestamps_lines, current_sec, global_scene_idx, last_valid_img
    )
    current_sec, global_scene_idx, last_valid_img, prev_ending = await render_chapter_block(
        2, part1["chapters"][1], part1.get("chapter_2_scenes", [])[:12],
        part1["visual_style"], all_clips, timestamps_lines, current_sec, global_scene_idx, last_valid_img
    )

    part3 = {}
    try:
        print("\n2. AI Call 2/3: Chapters 3 & 4 (Peak Horror & Ghost Confrontation) likhe ja rahe hain...")
        part2 = generate_part2_horror(part1, prev_ending)
        current_sec, global_scene_idx, last_valid_img, prev_ending = await render_chapter_block(
            3, part1["chapters"][2], part2.get("chapter_3_scenes", [])[:12],
            part1["visual_style"], all_clips, timestamps_lines, current_sec, global_scene_idx, last_valid_img
        )
        current_sec, global_scene_idx, last_valid_img, prev_ending = await render_chapter_block(
            4, part1["chapters"][3], part2.get("chapter_4_scenes", [])[:12],
            part1["visual_style"], all_clips, timestamps_lines, current_sec, global_scene_idx, last_valid_img
        )

        print("\n3. AI Call 3/3: Chapter 5 (Climax Twist) + Horror Short likha ja raha hai...")
        part3 = generate_part3_horror(part1, prev_ending)
        current_sec, global_scene_idx, last_valid_img, prev_ending = await render_chapter_block(
            5, part1["chapters"][4], part3.get("chapter_5_scenes", [])[:12],
            part1["visual_style"], all_clips, timestamps_lines, current_sec, global_scene_idx, last_valid_img,
            is_final_chapter=True
        )
    except Exception as mid_err:
        print(f"Aage ke chapters quota ki wajah se skip hue ({mid_err}) — ab tak bane hue chapters upload kar rahe hain...")

    print("\n4. Final Horror Story merge ho rahi hai...")
    long_mp4 = "long_final.mp4"
    merge_with_horror_ambience(all_clips, long_mp4, bgm_path="horror_bgm.wav")

    full_description = (
        f"{part1['description_intro']}\n\n"
        f"🎧 बेहतर अनुभव के लिए हेडफ़ोन लगाकर सुनें।\n\n"
        f"अध्याय (Timestamps):\n" + "\n".join(timestamps_lines) + "\n\n"
        f"⚠️ अस्वीकरण: यह कहानी केवल मनोरंजन के लिए काल्पनिक रूप से बनाई गई है।\n\n"
        f"#HindiHorrorStories #BhootKiKahani #DarawniKahani #HauntedStories #HorrorAudioStory"
    )

    print("5. Long Horror Video YouTube par Private upload ho raha hai...")
    video_id = upload_to_youtube(
        long_mp4, part1["title"], full_description, part1.get("tags", [])
    )
    print(f"Long Horror Video Uploaded! ID: {video_id}")

    short_id = None
    try:
        short_scenes = part3.get("short_scenes", [])[:7]
        if short_scenes:
            print("6. Matching 9:16 Horror Short ban kar upload ho raha hai...")
            short_clips = []
            last_short_img = None
            for idx, s in enumerate(short_scenes):
                aud = f"work/s_aud_{idx}.wav"
                img = f"work/s_img_{idx}.jpg"
                ass = f"work/s_sub_{idx}.ass"
                vid = f"work/s_vid_{idx}.mp4"

                speaker = s.get("speaker", "narrator")
                mood = s.get("mood", "scare")
                sfx = s.get("sfx", "heartbeat")
                await create_horror_voice(s["text"], speaker, mood, aud)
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
                render_horror_scene(
                    img, aud, ass_file, vid, dur, idx + 1,
                    mood=mood, sfx=sfx, is_vertical=True, is_first=(idx == 0), is_last=(idx == len(short_scenes) - 1)
                )
                short_clips.append(vid)
                time.sleep(0.6)

            if short_clips:
                short_mp4 = "short_final.mp4"
                merge_with_horror_ambience(short_clips, short_mp4, bgm_path="horror_bgm.wav")
                short_title = f"{part3.get('short_title', part1['topic'])} #Shorts #Horror"
                short_desc = f"{part1['description_intro']}\n\nपूरी कहानी यहाँ सुनें: https://youtu.be/{video_id}\n#Shorts #HindiHorror #BhootKiKahani"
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
    print("All Done! Nayi Hindi Horror Story & Short YouTube Studio mein Private upload ho gayi.")


if __name__ == "__main__":
    asyncio.run(main())
