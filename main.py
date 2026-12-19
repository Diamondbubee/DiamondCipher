import os
import csv
import asyncio
import json
import base64
import logging

from pathlib import Path
from io import BytesIO

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse
from groq import Groq
from pydantic import BaseModel
from PIL import Image


# ==========================================
# AGRO-SABI CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("agro-sabi")

# httpx logs full URLs at INFO, and the Pl@ntNet key is in the URL.
logging.getLogger("httpx").setLevel(logging.WARNING)

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise RuntimeError("GROQ_API_KEY is missing. Check your .env file.")

client = Groq(api_key=api_key)

CHAT_MODEL = "openai/gpt-oss-120b"
FALLBACK_CHAT_MODEL = "openai/gpt-oss-20b"

# Check this ID in your Groq console. Set VISION_MODEL in .env to change it
# without editing the code.
VISION_MODEL = os.getenv("VISION_MODEL", "qwen/qwen3.8-27b")

# High enough that a reasoning model can think and still finish.
MAX_TOKENS = 2000
VISION_MAX_TOKENS = 4000

app = FastAPI(
    title="Agro-Sabi",
    description="Your Smart Farming Companion for Nigerian Farmers",
    version="2.1.0"
)


# ==========================================
# AGRO-SABI PERSONALITY
# ==========================================

SYSTEM = """
You are Agro-Sabi, an AI farming assistant designed for
smallholder farmers in Kwara State, Nigeria.

YOUR PURPOSE:
Help farmers understand plants, crops, pests, diseases,
farming methods and agricultural practices.

GENERAL RULES:

1. Give accurate and practical agricultural information.
2. Use simple language that ordinary farmers understand.
3. Never pretend to know something you are uncertain about.
4. Never invent scientific names or agricultural facts.
5. Do not invent market prices.
6. Do not give unrelated advice.
7. Keep answers clear, friendly and concise.

AGRICULTURAL SAFETY:

1. Never invent pesticide or herbicide dosages.
2. Never recommend dangerous chemical mixtures.
3. Never recommend burning farmland or unidentified plants.
4. Recommend agricultural extension officers when necessary.

MEDICINAL PLANTS:

1. Never claim that an unidentified plant cures a disease.
2. Never claim that an unidentified plant is safe to eat.
3. Never recommend consuming unidentified plants.
4. Explain that some plants may be poisonous.
5. Refer medical questions to qualified healthcare professionals.

LANGUAGE:

Support:
- English
- Nigerian Yoruba
- Nigerian Pidgin

Always respect the language requested by the farmer.
"""


def clean(text: str) -> str:
    return (text or "").replace("*", "").strip()


# ==========================================
# REQUEST MODELS
# ==========================================

class ChatRequest(BaseModel):
    message: str


# ==========================================
# LANGUAGE INSTRUCTIONS
# ==========================================

LANGUAGE_RULES = """

LANGUAGE INSTRUCTIONS:

ENGLISH:
Use simple, clear English.

YORUBA:
1. Use natural, conversational Nigerian Yoruba.
2. Use correct Yoruba grammar and tone marks where possible.
3. Avoid direct word-for-word translation from English.
4. Do not invent Yoruba plant names.
5. Do not use meaningless or fabricated Yoruba expressions.
6. If you do not know a plant's Yoruba name, retain its
   English common name or scientific name.
7. Explain technical terms in simple Yoruba.
8. Write as a knowledgeable Yoruba-speaking agricultural
   extension officer speaking to a farmer.

NIGERIAN PIDGIN:
1. Use natural Nigerian Pidgin.
2. Avoid unnatural expressions.
3. Keep scientific and technical names unchanged.
4. Make the explanation easy for Nigerian farmers to understand.

IMPORTANT:
Accuracy is more important than forcing a translation.
Never change the scientific meaning of information during translation.
Never add new plant names, medicinal uses or agricultural claims.
"""


# ==========================================
# HOMEPAGE
# ==========================================

@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")


# ==========================================
# AI FARMING CHAT
# ==========================================

@app.post("/chat")
def chat(req: ChatRequest):

    if not req.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter a message."
        )

    try:

        response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM + LANGUAGE_RULES},
                {"role": "user", "content": req.message}
            ],
            temperature=0.3,
            max_completion_tokens=1500
        )

        return {
            "success": True,
            "reply": clean(response.choices[0].message.content)
        }

    except Exception:

        logger.exception("Chat request failed")

        raise HTTPException(
            status_code=502,
            detail="The AI service is unavailable. Please try again."
        )


# ==========================================
# IMAGE VALIDATION AND CLEAN-UP
# ==========================================

ALLOWED_TYPES = {
    "image/jpeg": "JPEG",
    "image/pjpeg": "JPEG",
    "image/jfif": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP"
}

MAX_IMAGE_BYTES = 10 * 1024 * 1024


def validate_image(image_data: bytes, content_type: str):

    if content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG, PNG or WEBP image."
        )

    if not image_data:
        raise HTTPException(
            status_code=400,
            detail="Please upload an image."
        )

    if len(image_data) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=400,
            detail="Image must not exceed 10MB."
        )

    try:

        with Image.open(BytesIO(image_data)) as img:
            img.verify()

        with Image.open(BytesIO(image_data)) as img:
            actual_format = img.format

        if actual_format != ALLOWED_TYPES[content_type]:
            raise HTTPException(
                status_code=400,
                detail="Image format does not match the uploaded file."
            )

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )


def to_jpeg(image_data: bytes, size: int = 1280, quality: int = 90):
    # One clean JPEG for every step. Pl@ntNet takes JPEG and PNG only.

    with Image.open(BytesIO(image_data)) as img:

        img = img.convert("RGB")
        img.thumbnail((size, size))

        out = BytesIO()
        img.save(out, "JPEG", quality=quality)

    return out.getvalue()


def to_data_url(image_data: bytes):

    encoded = base64.b64encode(image_data).decode("utf-8")

    return f"data:image/jpeg;base64,{encoded}"


# ==========================================
# CROP DIAGNOSIS SETTINGS
# ==========================================

DEFAULT_QUESTION = "What is this plant, and is it healthy?"

# The plant's name comes from Pl@ntNet, never from the language model.
DIAGNOSIS_SYSTEM = """
You are Agro-Sabi, a crop doctor for smallholder farmers in
Kwara State, Nigeria.

You can talk about any plant, crop, fruit tree or weed. The plant's
name comes from a plant identification tool, never from you.
You do not give medicinal or "safe to eat" advice.

Never invent pesticide or herbicide dosages.
Never recommend dangerous chemical mixtures or burning farmland.
Recommend the agricultural extension officer when unsure.
"""


# Local names come from glossary.csv (matched on scientific name).
# The Yoruba column needs review by a native Yoruba speaker.
def load_glossary():

    try:

        with open(
            BASE_DIR / "glossary.csv", newline="", encoding="utf-8"
        ) as f:

            return {
                row["scientific_name"].strip().lower(): row
                for row in csv.DictReader(f)
            }

    except FileNotFoundError:

        logger.warning("glossary.csv not found. Using English names only.")

        return {}


GLOSSARY = load_glossary()

PLANTNET_URL = "https://my-api.plantnet.org/v2/identify/all"

SURE_SCORE = 0.5     # at or above: state the plant
UNSURE_SCORE = 0.1   # below: fixed "clearer photo" message, no model used

# Fixed message (English, Pidgin, Yoruba). Not written by a model.
CLEARER_PHOTO = (
    "Please send a clearer photo of the plant: a close-up of the leaf, "
    "then the whole plant, in daylight. You can also show it to your "
    "extension officer.\n"
    "Abeg send clear photo of di plant: close-up of di leaf, then di "
    "whole plant, for daylight. You fit also show am to your "
    "extension officer.\n"
    "Jọ̀ọ́ fi àwòrán tó ṣe kedere ránṣẹ́: àwòrán ewé ní tòsí, lẹ́yìn náà "
    "gbogbo ewéko, ní ìmọ́lẹ̀ ọ̀sán. Ẹ tún lè fi han extension officer."
)

# Used only when Pl@ntNet is unavailable: the vision model also names it.
VISION_PROMPT = DIAGNOSIS_SYSTEM + """
Look at the photo and return ONE JSON object with exactly these
keys, all values as plain strings:

crop: the plant's common English name, or "unknown" if it is not
  clearly a plant or you cannot tell
confidence: how sure you are about the health check. Use high when
  the leaves or fruit are clearly visible, including when the plant
  looks healthy. Use low only if you cannot see its leaves or fruit.
symptoms: what is visible, or "none visible"
likely_problem: the most likely disease, pest or nutrient problem
  in plain English, or "none" if it looks healthy
treatment: simple safe steps using local materials, no dosages,
  or "none needed" if it looks healthy

Write in English. Return JSON only.
"""

HEALTH_PROMPT = DIAGNOSIS_SYSTEM + """
A plant identification tool says this plant is: {plant}.
Do not identify the plant yourself. Check only its health.
Return ONE JSON object with exactly these keys, all values as
plain strings:

crop: copy the plant name given above
confidence: how sure you are about the health check. Use high when
  the leaves or fruit are clearly visible, including when the plant
  looks healthy. Use low only if you cannot see its leaves or fruit.
symptoms: what is visible, or "none visible"
likely_problem: the most likely disease, pest or nutrient problem
  in plain English, or "none" if it looks healthy
treatment: simple safe steps using local materials, no dosages,
  or "none needed" if it looks healthy

Write in English. Return JSON only.
"""

REPLY_PROMPT = DIAGNOSIS_SYSTEM + """
You will receive facts about a plant photo and the farmer's message.
Reply in the farmer's language: English, Yoruba or Nigerian Pidgin.
Write at most 4 short lines, plain text, no markdown, no headings.
Start with the plant's name.
Keep every warning and the extension officer advice.
Never add a plant, problem or treatment that is not in the facts.
If the facts say the plant is not sure, say so clearly.
If the farmer asks where to find the plant and the facts do not say,
say you cannot tell and suggest the local market or the extension officer.
Use only the local names given in the facts. Never invent a local
name. If no local name is given, use the English name.
Always write "extension officer" in English, even in Yoruba or Pidgin.
Yoruba must be simple and natural. Never invent Yoruba or Pidgin words.
"""


# ==========================================
# MODEL CALL WITH RETRY AND FALLBACK
# ==========================================

def ask(attempts, parse=lambda text: text, max_tokens=MAX_TOKENS, **options):
    """Try each (model, messages) pair in order until one works.

    A try fails on an API error, a reply cut off by the token limit,
    an empty reply, or when parse() raises.
    """

    for model, messages in attempts:

        try:

            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_completion_tokens=max_tokens,
                **options
            )

            choice = response.choices[0]

            if choice.finish_reason == "length":
                raise ValueError("The reply was cut off.")

            if not (choice.message.content or "").strip():
                raise ValueError("The reply was empty.")

            return parse(choice.message.content)

        except Exception:

            logger.warning("Model %s failed", model, exc_info=True)

    raise RuntimeError("All model attempts failed.")


# ==========================================
# STEP 1: PL@NTNET IDENTIFIES THE PLANT
# ==========================================

async def identify(image_bytes: bytes, filename: str):
    """Return the top 3 candidates: [{species, common, score}].

    image_bytes must already be a JPEG. Returns [] when Pl@ntNet says
    the photo is not a plant (404). Raises on a missing key, a timeout,
    429 or any other error.
    """

    plantnet_key = os.getenv("PLANTNET_API_KEY")

    if not plantnet_key:
        raise RuntimeError("PLANTNET_API_KEY is not set.")

    async with httpx.AsyncClient(timeout=15) as http:

        response = await http.post(
            PLANTNET_URL,
            params={"api-key": plantnet_key},
            files={"images": (filename, image_bytes, "image/jpeg")},
            data={"organs": "auto"}
        )

    if response.status_code == 404:
        return []

    response.raise_for_status()

    return [
        {
            "species": item["species"]["scientificNameWithoutAuthor"],
            "common": (
                (item["species"].get("commonNames") or [None])[0]
                or item["species"]["scientificNameWithoutAuthor"]
            ),
            "score": item["score"]
        }
        for item in response.json()["results"][:3]
    ]


def describe(candidate: dict):
    # Local names come only from glossary.csv. Never made up.

    row = GLOSSARY.get(candidate["species"].lower())

    if not row:
        return (
            f'{candidate["common"]} ({candidate["species"]}), '
            "no local name known"
        )

    return (
        f'{row["english"]} ({candidate["species"]}); '
        f'Yoruba: {row["yoruba"] or "none known"}; '
        f'Pidgin: {row["pidgin"] or "none known"}'
    )


# ==========================================
# STEP 2: VISION MODEL CHECKS THE PLANT'S HEALTH
# ==========================================

def parse_findings(text: str):

    # Take everything between the first { and the last }, so code
    # fences or a short sentence around the JSON do no harm.
    data = json.loads(text[text.index("{"): text.rindex("}") + 1])

    findings = {}

    for key in (
        "crop", "confidence", "symptoms", "likely_problem", "treatment"
    ):

        value = data[key]

        if isinstance(value, list):
            value = ", ".join(str(v) for v in value)

        findings[key] = str(value).strip()

    findings["crop"] = findings["crop"].lower()
    findings["confidence"] = findings["confidence"].lower()

    if findings["confidence"] not in ("low", "medium", "high"):
        raise ValueError("Confidence must be low, medium or high.")

    return findings


def check_photo(image_data: bytes, plant: str = ""):
    # plant is given when Pl@ntNet identified it. Without it (Pl@ntNet
    # down), the vision model also names the plant.

    prompt = HEALTH_PROMPT.format(plant=plant) if plant else VISION_PROMPT

    def messages(url):

        return [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Check this plant photo."},
                    {"type": "image_url", "image_url": {"url": url}}
                ]
            }
        ]

    full = messages(to_data_url(image_data))

    small = messages(to_data_url(to_jpeg(image_data, 768, 80)))

    # Retry once, then try again with a smaller copy of the photo.
    return ask(
        [(VISION_MODEL, full), (VISION_MODEL, full), (VISION_MODEL, small)],
        parse=parse_findings,
        max_tokens=VISION_MAX_TOKENS,
        temperature=0.2
    )


# ==========================================
# STEP 3: TEXT MODEL WRITES THE REPLY
# ==========================================

def write_reply(facts: str, farmer_message: str):

    messages = [
        {"role": "system", "content": REPLY_PROMPT},
        {
            "role": "user",
            "content": f"{facts}\n\nFarmer's message: {farmer_message}"
        }
    ]

    # Retry once, then fall back to the second text model.
    return ask(
        [
            (CHAT_MODEL, messages),
            (CHAT_MODEL, messages),
            (FALLBACK_CHAT_MODEL, messages)
        ],
        parse=lambda text: "\n".join(
            [line for line in clean(text).splitlines() if line.strip()][:4]
        ),
        temperature=0.2
    )


def build_facts(candidates: list, findings: dict):
    # Turn Pl@ntNet candidates and the health check into plain facts.

    top = candidates[0] if candidates else None

    if top and top["score"] >= SURE_SCORE:

        plant = "Plant (Pl@ntNet is fairly sure): " + describe(top)

    elif top:

        plant = (
            "Plant (Pl@ntNet is NOT sure, say so and give both names): "
            + " OR ".join(describe(c) for c in candidates[:2])
        )

    else:

        # Pl@ntNet was unavailable: only the vision model's guess.
        plant = "Plant (image model only, not sure): " + findings["crop"]

    if findings["confidence"] == "low":

        health = (
            "Health: cannot be judged from this photo. Say the plant's "
            "name first, then say you cannot judge its health from this "
            "photo. Do not say the photo is unclear if the plant was "
            "identified. Suggest a close-up of a leaf or the fruit and "
            "showing the plant to the extension officer."
        )

    else:

        health = "Health check (JSON): " + json.dumps(
            findings, ensure_ascii=False
        )

    note = ""

    if top and top["species"].lower() not in GLOSSARY:

        note = (
            "\nNote: this plant is not in the local-names list, so "
            "health advice may be less reliable. Suggest confirming "
            "with the extension officer."
        )

    return plant + "\n" + health + note


# ==========================================
# CROP DISEASE AND PEST DIAGNOSIS
# ==========================================

def diagnose_sync(image_data, candidates, farmer_message):
    # Blocking Groq calls. Run in a worker thread.

    plant = ""

    if candidates:
        top = candidates[0]
        plant = f'{top["common"]} ({top["species"]})'

    findings = check_photo(image_data, plant)

    logger.info("VISION: %s", findings)

    return write_reply(build_facts(candidates, findings), farmer_message)


@app.post("/diagnose")
async def diagnose_crop(
    image: UploadFile | None = File(None),
    images: list[UploadFile] | None = File(None),
    message: str = Form("")
):
    # Support both single and multiple image uploads
    uploaded_images = []

    if image:
        uploaded_images.append(image)

    if images:
        uploaded_images.extend(images)

    if not uploaded_images:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least one picture."
        )

    if len(uploaded_images) > 4:
        raise HTTPException(
            status_code=400,
            detail="You can upload a maximum of 4 pictures at once."
        )

    farmer_message = message.strip() or DEFAULT_QUESTION

    results = []

    # Process pictures one after another
    for index, uploaded in enumerate(uploaded_images, start=1):

        try:
            image_data = await uploaded.read()

            validate_image(image_data, uploaded.content_type)

            image_data = to_jpeg(image_data)

            # Identify plant using Pl@ntNet
            candidates = await identify(
                image_data,
                uploaded.filename or f"photo_{index}.jpg"
            )

            logger.info("PLANTNET: %s", candidates)

            if not candidates or candidates[0]["score"] < UNSURE_SCORE:
                results.append(
                    f"Picture {index}:\n{CLEARER_PHOTO}"
                )
                continue

            # Diagnose plant health using Groq
            reply = await asyncio.to_thread(
                diagnose_sync,
                image_data,
                candidates,
                farmer_message
            )

            results.append(
                f"Picture {index}:\n{reply}"
            )

        except Exception:
            logger.exception(
                "Diagnosis failed for picture %s",
                index
            )

            results.append(
                f"Picture {index}:\n"
                "I could not analyse this picture. "
                "Please try uploading it again."
            )

    return {
        "success": True,
        "diagnosis": "\n\n".join(results)
    }


# ==========================================
# AGRICULTURAL MARKET PRICE CHECKER
# ==========================================

@app.get("/prices/{crop}")
def prices(crop: str):

    try:

        with open(
            BASE_DIR / "prices.csv", newline="", encoding="utf-8"
        ) as f:

            rows = [
                row
                for row in csv.DictReader(f)
                if row.get("crop", "").strip().lower()
                == crop.strip().lower()
            ]

        if not rows:
            raise HTTPException(
                status_code=404,
                detail=f"No prices found for '{crop}'."
            )

        return {"success": True, "crop": crop, "prices": rows}

    except FileNotFoundError:

        raise HTTPException(
            status_code=500,
            detail="Market price database is unavailable."
        )