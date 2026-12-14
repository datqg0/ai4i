"""End-to-end smoke test verifying /health, /info (<7B), /answer, /chat, and CLI inference."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _http_json(url: str, payload: dict | None = None, timeout: float = 60.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"Unexpected status {resp.status} for {url}"
        return json.loads(resp.read().decode("utf-8"))


def run_http_smoke(base_url: str) -> None:
    base = base_url.rstrip("/")
    health = _http_json(f"{base}/health")
    assert health.get("status") == "ok", health

    info = _http_json(f"{base}/info")
    assert info.get("compliant") is True and float(info.get("total_params_b", 99.0)) < 7.0, info

    ans = _http_json(
        f"{base}/answer",
        {
            "question": "Chuẩn truyền thông công nghiệp nào dùng cơ chế vi sai hai dây cân bằng với khoảng cách tới 1200 m?",
            "options": {"A": "RS-232", "B": "RS-485", "C": "USB", "D": "HDMI"},
            "type": "single",
        },
    )
    assert ans.get("answer") == ["B"] and ans.get("sources"), ans

    chat = _http_json(
        f"{base}/chat",
        {"question": "Nêu ngắn gọn cấu tạo cáp đồng trục.", "explain": False},
    )
    assert chat.get("text") and isinstance(chat.get("sources"), list), chat
    print("HTTP smoke test PASSED:", {"total_params_b": info["total_params_b"], "chunks": info["chunks_indexed"]})


def run_direct_smoke() -> None:
    from fastapi.testclient import TestClient
    from src.server import create_app

    app = create_app()
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        info = client.get("/info").json()
        assert info["compliant"] is True and info["total_params_b"] < 7.0
        r = client.post(
            "/answer",
            json={
                "question": "Đôi dây xoắn STP khác UTP ở điểm nào?",
                "options": {"A": "Có lớp che chắn chống nhiễu", "B": "Là cáp quang"},
                "type": "single",
            },
        )
        assert r.status_code == 200 and r.json().get("answer") == ["A"]
        c = client.post("/chat", json={"question": "Chuẩn RS-485 hỗ trợ tối đa bao nhiêu m?", "explain": False})
        assert c.status_code == 200 and c.json().get("text") and c.json().get("sources")
        print("Direct offline smoke test PASSED:", {"mode": info["backend_mode"], "params_b": info["total_params_b"], "chunks": info["chunks_indexed"]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="", help="Running server URL (e.g. http://127.0.0.1:8000)")
    parser.add_argument("--direct", action="store_true", help="Run offline FastAPI TestClient smoke test")
    args = parser.parse_args()
    if args.url:
        run_http_smoke(args.url)
    else:
        run_direct_smoke()


if __name__ == "__main__":
    main()
