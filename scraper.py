import os
import time
import feedparser
import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# 1. Read Secrets
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()
SUPABASE_URL = os.environ["SUPABASE_URL"].strip().rstrip("/")
SUPABASE_KEY = os.environ["SUPABASE_SERVICE_KEY"].strip()

client = genai.Client(api_key=GEMINI_API_KEY)

SUPABASE_HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json",
    "Prefer": "return=minimal",
}

# 2. Curated Chinese, French, and English Critical Mineral Feeds
FEEDS = [
    {"url": "http://www.mofcom.gov.cn/article/b/e/rss.xml", "lang": "ZH", "name": "China MOFCOM Policy"},
    {"url": "https://news.metal.com/rss/rare-earth", "lang": "ZH", "name": "SMM Rare Earth Dispatch"},
    {"url": "https://www.mining.com/feed/", "lang": "EN", "name": "Mining.com Global"},
    {"url": "https://www.radiookapi.net/feed", "lang": "FR", "name": "Radio Okapi DRC Mining"},
    {"url": "https://www.agenceecofin.com/mines/rss", "lang": "FR", "name": "Agence Ecofin Mines"},
]

# 3. Strict JSON Schema for Gemini Output
class MineralRiskAlert(BaseModel):
    is_relevant: bool = Field(
        description="True ONLY if the article impacts supply, export controls, quotas, strikes, or refining of rare earths, cobalt, lithium, graphite, gallium, germanium, or antimony."
    )
    mineral: str = Field(description="Primary mineral affected (e.g., Cobalt, Dysprosium, Graphite, Lithium, Gallium).")
    country: str = Field(description="Primary country or region affected (e.g., China, DRC, EU, Global).")
    executive_summary: str = Field(description="2-sentence plain-English translation and summary for Western supply chain buyers.")
    risk_score: int = Field(description="Supply disruption severity from 1 (routine noise) to 10 (immediate export ban or force majeure).")
    procurement_action: str = Field(description="1 concrete, actionable step for a corporate procurement manager.")

SYSTEM_PROMPT = """
You are a senior critical minerals and geopolitical supply chain analyst.
Analyze the incoming news item (which may be in Chinese, French, or English) and extract structured procurement intelligence.
Focus specifically on export licensing (e.g., China MOFCOM notices), export bans/quotas (e.g., DRC ARECOMS cobalt decrees), refining bottlenecks, and mine disruptions.
If the article is unrelated to critical minerals or energy supply chains, set is_relevant to false.
"""

def url_exists(link: str) -> bool:
    resp = requests.get(
        f"{SUPABASE_URL}/rest/v1/mineral_alerts",
        headers=SUPABASE_HEADERS,
        params={"select": "id", "source_url": f"eq.{link}"},
        timeout=15,
    )
    resp.raise_for_status()
    return len(resp.json()) > 0

def insert_alert(row: dict):
    resp = requests.post(
        f"{SUPABASE_URL}/rest/v1/mineral_alerts",
        headers=SUPABASE_HEADERS,
        json=row,
        timeout=15,
    )
    resp.raise_for_status()

def fetch_clean_text(url: str, fallback_summary: str) -> str:
    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        paragraphs = [p.get_text(strip=True) for p in soup.find_all("p") if len(p.get_text(strip=True)) > 40]
        text = " ".join(paragraphs[:8])
        return text if len(text) > 120 else fallback_summary
    except Exception:
        return fallback_summary

def run_pipeline():
    saved_count = 0
    for feed in FEEDS:
        print(f"Checking feed: {feed['name']}...")
        parsed = feedparser.parse(feed["url"])
        for entry in parsed.entries[:6]:
            link = entry.get("link", "").strip()
            title = entry.get("title", "").strip()
            summary = entry.get("summary", "").strip()
            pub_date = entry.get("published", "")[:16]

            if not link:
                continue

            try:
                if url_exists(link):
                    continue

                article_body = fetch_clean_text(link, summary)
                prompt_content = f"Source: {feed['name']} ({feed['lang']})\nTitle: {title}\nContent: {article_body}"

                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt_content,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=MineralRiskAlert,
                        temperature=0.1,
                    ),
                )
                alert = MineralRiskAlert.model_validate_json(response.text)

                if alert.is_relevant and alert.risk_score >= 5:
                    insert_alert({
                        "published_date": pub_date,
                        "mineral": alert.mineral,
                        "country": alert.country,
                        "source_language": feed["lang"],
                        "source_url": link,
                        "executive_summary": alert.executive_summary,
                        "risk_score": alert.risk_score,
                        "procurement_action": alert.procurement_action,
                    })
                    saved_count += 1
                    print(f"Saved [{alert.risk_score}/10] {alert.mineral}: {title[:60]}")

                time.sleep(1)  # Gentle pause between API calls
            except Exception as e:
                print(f"Skipped item due to error: {e}")

    print(f"Done! Total new alerts saved: {saved_count}")

if __name__ == "__main__":
    run_pipeline()
