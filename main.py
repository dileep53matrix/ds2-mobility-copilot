import os
import json
import asyncio
from datetime import datetime, timezone
from typing import Dict, Any, List
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai

load_dotenv()

app = FastAPI(title="DS2 Urban Mobility & Clean-Air Copilot")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

DATASETS = {
    "cluj_vehicles": {
        "pilot": "Romania — City Scape (Cluj-Napoca)",
        "name": "CTP Cluj Live Vehicle Positions",
        "url": os.getenv("CLUJ_VEHICLES_URL", "").strip(),
        "token": os.getenv("CLUJ_VEHICLES_TOKEN", "").strip(),
    },
    "cluj_bikes": {
        "pilot": "Romania — City Scape (Cluj-Napoca)",
        "name": "ClujBike Stations",
        "url": os.getenv("CLUJ_BIKES_URL", "").strip(),
        "token": os.getenv("CLUJ_BIKES_TOKEN", "").strip(),
    },
    "moms_traffic": {
        "pilot": "Slovenia — Green Deal (Murska Sobota)",
        "name": "MOMS Traffic Count v2",
        "url": os.getenv("MOMS_TRAFFIC_URL", "").strip(),
        "token": os.getenv("MOMS_TRAFFIC_TOKEN", "").strip(),
    },
    "moms_air": {
        "pilot": "Slovenia — Green Deal (Murska Sobota)",
        "name": "MOMS Air Quality Measurements v2",
        "url": os.getenv("MOMS_AIR_URL", "").strip(),
        "token": os.getenv("MOMS_AIR_TOKEN", "").strip(),
    },
}


async def fetch_ds2_dataset(key: str, page_size: int = 30) -> Dict[str, Any]:
    cfg = DATASETS[key]
    if not cfg["url"] or not cfg["token"]:
        return {
            "key": key,
            "pilot": cfg["pilot"],
            "name": cfg["name"],
            "status": "not_configured",
            "total": 0,
            "sample_items": [],
            "quality_report": {"missing_values": 0, "fields": [], "note": "Endpoint or token missing in .env"},
        }

    headers_variants = [
        {"Authorization": cfg["token"], "Accept": "application/json"},
        {"Authorization": f"Bearer {cfg['token']}", "Accept": "application/json"},
    ]

    async with httpx.AsyncClient(timeout=20.0, verify=False) as http:
        last_err = None
        for headers in headers_variants:
            try:
                resp = await http.get(
                    cfg["url"],
                    params={"page": 1, "pageSize": page_size},
                    headers=headers,
                )
                if resp.status_code == 200:
                    payload = resp.json()
                    items = payload.get("items") if isinstance(payload, dict) else payload
                    if not isinstance(items, list):
                        items = [payload] if payload else []
                    total = payload.get("total", len(items)) if isinstance(payload, dict) else len(items)

                    # Normalization & Quality Check
                    fields = list(items[0].keys()) if items and isinstance(items[0], dict) else []
                    null_count = 0
                    for row in items:
                        if isinstance(row, dict):
                            null_count += sum(1 for v in row.values() if v is None or v == "")

                    return {
                        "key": key,
                        "pilot": cfg["pilot"],
                        "name": cfg["name"],
                        "status": "live",
                        "endpoint": cfg["url"],
                        "total": total,
                        "fetched_count": len(items),
                        "sample_items": items[:12],
                        "quality_report": {
                            "schema_fields": fields,
                            "null_or_empty_cells": null_count,
                            "completeness_pct": round(
                                100.0 * (1 - null_count / max(1, len(items) * max(1, len(fields)))), 1
                            ),
                        },
                    }
                last_err = f"HTTP {resp.status_code}: {resp.text[:180]}"
            except Exception as exc:
                last_err = str(exc)

    return {
        "key": key,
        "pilot": cfg["pilot"],
        "name": cfg["name"],
        "status": "error",
        "error": last_err,
        "total": 0,
        "sample_items": [],
        "quality_report": {},
    }


class AskRequest(BaseModel):
    question: str
    language: str = "English"


@app.get("/api/live-data")
async def get_live_data():
    results = await asyncio.gather(*(fetch_ds2_dataset(k) for k in DATASETS))
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "connectors": results,
    }


@app.post("/api/ask")
async def ask_agent(req: AskRequest):
    if not client:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is missing in .env")

    results = await asyncio.gather(*(fetch_ds2_dataset(k, page_size=25) for k in DATASETS))
    live_context = json.dumps(results, indent=2, default=str)[:28000]

    prompt = f"""You are the DS2 Cross-Pilot Urban Mobility & Clean-Air Copilot built on top of the Intelligent Data Tool (IDT) and DS2 Consumer Connector APIs.
You have live JSON data retrieved directly from two DS2 pilots:
1. Romania (City Scape — Cluj-Napoca): CTP live public transport vehicles & ClujBike stations.
2. Slovenia (Green Deal — Murska Sobota): MOMS traffic counts & air quality measurements.

USER QUESTION:
{req.question}

TARGET RESPONSE LANGUAGE: {req.language}

LIVE DS2 CONNECTOR DATA & QUALITY REPORTS:
{live_context}

INSTRUCTIONS:
- Write your entire response in **{req.language}** (if English is not selected, translate headings and insights naturally into {req.language}).
- Ground your answer strictly in the live DS2 Connector records provided above—cite concrete street names, station IDs, vehicle routes, traffic volumes, or air quality readings from the JSON.
- Explicitly compare **Cluj-Napoca (Romania)** and **Murska Sobota (Slovenia)** side-by-side wherever relevant.
- Include a brief **Data Quality & Normalization Note** summarizing record totals, schema completeness, and any missing/anomalous values detected across the Connector feeds.
- Keep the structure crisp with clear bullet points and actionable recommendations for a city mobility officer or commuter."""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return {
            "answer": response.text,
            "language": req.language,
            "connectors": results,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gemini error: {exc}")


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()