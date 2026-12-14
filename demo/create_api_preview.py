"""Render the saved live HTTP responses as a compact demo image."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "demo" / "api_demo_results.json"
OUTPUT = ROOT / "demo" / "api_demo_preview.png"


def main() -> None:
    demo = json.loads(INPUT.read_text(encoding="utf-8"))
    results = demo["batch_ranking_request"]["response"]["customers"]
    font = ImageFont.load_default(size=21)
    small = ImageFont.load_default(size=16)
    width, height = 1320, 520
    image = Image.new("RGB", (width, height), "#F4F7FA")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((36, 28, width - 36, height - 28), radius=22, fill="white", outline="#D8E1EA", width=2)
    draw.rounded_rectangle((36, 28, width - 36, 142), radius=22, fill="#14324A")
    draw.rectangle((36, 112, width - 36, 142), fill="#14324A")
    draw.text((72, 58), "Live FastAPI Prediction Demo", font=ImageFont.load_default(size=30), fill="white")
    draw.text((72, 103), "Five individual and one batch POST /predict call | XGBoost churn risk ranking", font=small, fill="#DCEAF5")

    x_edges = [72, 170, 475, 730, 930, 1110, 1245]
    headers = ["Request", "Customer ID", "Churn score", "Risk band", "Rank", "HTTP"]
    y = 174
    for i, label in enumerate(headers):
        draw.text((x_edges[i], y), label, font=small, fill="#536678")
    draw.line((72, 204, 1248, 204), fill="#D8E1EA", width=2)

    for i, customer in enumerate(results[:5]):
        y_top = 213 + i * 48
        if i % 2 == 0:
            draw.rounded_rectangle((64, y_top - 4, 1250, y_top + 39), radius=8, fill="#F7F9FB")
        draw.text((x_edges[0], y_top + 6), str(i + 1), font=font, fill="#14324A")
        draw.text((x_edges[1], y_top + 6), customer["customer_id"], font=font, fill="#14324A")
        draw.text((x_edges[2], y_top + 6), f'{customer["churn_probability"]:.6f}', font=font, fill="#14324A")
        band_color = "#B3413E" if customer["risk_band"] == "high" else "#397364"
        draw.rounded_rectangle((x_edges[3] - 8, y_top + 2, x_edges[3] + 104, y_top + 32), radius=10, fill=band_color)
        draw.text((x_edges[3] + 7, y_top + 8), customer["risk_band"].upper(), font=small, fill="white")
        draw.text((x_edges[4], y_top + 6), str(customer["risk_rank"]), font=font, fill="#14324A")
        draw.text((x_edges[5], y_top + 6), str(demo["batch_ranking_request"]["http_status"]), font=font, fill="#397364")

    draw.text((72, 470), "Responses captured from the running local service; model scores are not calibrated to Indian operator data.", font=small, fill="#647789")
    image.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
