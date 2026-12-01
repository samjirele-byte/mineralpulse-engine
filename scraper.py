import os
import feedparser
import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from supabase import create_client

# 1. Initialize Gemini & Supabase clients from GitHub Secrets
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
supabase = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_SERVICE_KEY"]
)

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
    for feed in FEEDS:
        parsed = feedparser.parse(feed["url"])
        for entry in parsed.entries[:6]:  # Check latest 6 articles per feed
            link = entry.get("link", "")
            title = entry.get("title", "")
            summary = entry.get("summary", "")
            pub_date = entry.get("published", "")[:16]

            if not link:
                continue

            # Skip if URL already exists in Supabase
            existing = supabase.table("mineral_alerts").select("id").eq("source_url", link).execute()
            if existing.data:
                continue

            article_body = fetch_clean_text(link, summary)
            prompt_content = f"Source: {feed['name']} ({feed['lang']})\nTitle: {title}\nContent: {article_body}"

            try:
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
                    supabase.table("mineral_alerts").insert({
                        "published_date": pub_date,
                        "mineral": alert.mineral,
                        "country": alert.country,
                        "source_language": feed["lang"],
                        "source_url": link,
                        "executive_summary": alert.executive_summary,
                        "risk_score": alert.risk_score,
                        "procurement_action": alert.procurement_action,
                    }).execute()
                    print(f"Saved: [{alert.risk_score}/10] {alert.mineral} - {title[:50]}")
            except Exception as e:
                print(f"Error processing {link}: {e}")

if __name__ == "__main__":
    run_pipeline()
