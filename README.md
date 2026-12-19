# Agro-Sabi 🌱

An AI farming assistant for smallholder farmers in Kwara, Nigeria.

## What it does
- **Chat:** a web page where farmers ask farming questions and get short, practical answers in English, Yoruba or Pidgin (powered by the Groq API).
- **Market prices:** look up crop prices from a small CSV (`prices.csv`) at `/prices/{crop}`.
- **Crop photo diagnosis:** upload a JPG, PNG or WEBP photo (max 5MB) on the chat page, optionally with a message in the same send (e.g. "my leaves dey turn yellow"). The plant is identified with Pl@ntNet, its health is checked by an AI vision model, and you get a short reply (4 lines at most) in your language from `POST /diagnose`. If the photo is unclear, it asks for a clearer photo and points you to the extension officer instead of guessing.

> The prices in `prices.csv` are illustrative placeholders. Replace them with real market data.

## How to run
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then put your real key in .env
uvicorn main:app --reload
```
Open http://127.0.0.1:8000 for the chat page.

Keys go in `.env`, which is git-ignored (never commit it):
- `GROQ_API_KEY`: required. Free key at https://console.groq.com
- `PLANTNET_API_KEY`: optional but recommended. Free key at https://my.plantnet.org. Without it, diagnosis still works using the vision model alone.

## Endpoints
| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Chat web page |
| POST | `/chat` | Body `{"message": "..."}` returns `{"reply": "..."}` |
| POST | `/diagnose` | Multipart form with an `image` file and an optional `message` text, returns `{"diagnosis": "..."}` |
| GET | `/prices/{crop}` | Prices for a crop, e.g. `/prices/maize` |

Interactive API docs are at `/docs`.

## Project files
- `main.py`: FastAPI app
- `static/index.html`: chat page
- `prices.csv`: market price data
- `glossary.csv`: local crop names (`scientific_name, english, yoruba, pidgin`)
- `.env.example`: template for your API keys

## How diagnosis works
1. **Pl@ntNet** (`/v2/identify/all`) returns the top 3 plant species with scores.
2. The top score decides what happens:
   - **0.5 or more:** the reply states the plant.
   - **0.2 to 0.5:** the reply gives the top two names and says it is not sure.
   - **Below 0.2, or not a plant:** a fixed "send a clearer photo" message in English, Pidgin and Yoruba is returned. No AI model is used.
3. **Vision call** (`qwen/qwen3.8-27b`, temperature 0.2): checks only the plant's health and returns JSON (`symptoms`, `likely_problem`, `treatment`, `confidence`). It does not identify the plant.
4. **Text call** (`openai/gpt-oss-120b`): writes the reply in English, Yoruba or Pidgin, 4 lines at most.
5. **Local names** come only from `glossary.csv`. If a plant is not listed, the English name is used. A local name is never invented.
6. If Pl@ntNet is down, over its daily limit (429) or has no key, diagnosis falls back to the vision model alone, and the app keeps working.
7. Each AI call is retried once. Then the vision call retries with a smaller copy of the photo, and the text call falls back to `openai/gpt-oss-20b`.

The Yoruba names in `glossary.csv` need review by a native Yoruba speaker.

## Privacy
Agro-Sabi does not store your photos. They are read into memory, sent for analysis, and then discarded. They are not saved to disk or written to logs. While a photo is being analysed it is sent to **Pl@ntNet** (plant identification) and **Groq** (AI analysis), and their own privacy policies apply to what they do with it.

## AI agents and tools used
- **Cline**: AI coding agent used to build this project, in VS Code
- **Groq API**: runs the AI models. `openai/gpt-oss-120b` and `openai/gpt-oss-20b` for chat and replies, `qwen/qwen3.8-27b` for photo health checks
- **Pl@ntNet API**: identifies the plant species in a photo
- **httpx**: calls the Pl@ntNet API
- **FastAPI** and **Uvicorn**: web framework and server
- **python-dotenv**: loads the API key from `.env`
- **VS Code**: editor
