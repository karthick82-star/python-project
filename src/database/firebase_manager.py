"""Firebase Realtime Database REST client for syncing analytics and prediction logs."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import requests

DEFAULT_FIREBASE_DB_URL = "https://python-project-406a2-default-rtdb.asia-southeast1.firebasedatabase.app"


class FirebaseManager:
    """Syncs processed analytics summaries and ML predictions to Firebase Realtime Database."""

    def __init__(self, database_url: str | None = None, auth_token: str | None = None) -> None:
        self.database_url = (database_url or os.getenv("FIREBASE_DATABASE_URL") or DEFAULT_FIREBASE_DB_URL).rstrip("/")
        self.auth_token = auth_token or os.getenv("FIREBASE_AUTH_TOKEN")
        self.last_status: dict[str, Any] = {
            "enabled": True,
            "database_url": self.database_url,
            "synced": False,
            "last_synced_at": None,
            "error": None,
        }

    def _endpoint(self, path: str) -> str:
        clean_path = path.strip("/")
        url = f"{self.database_url}/{clean_path}.json"
        if self.auth_token:
            url += f"?auth={self.auth_token}"
        return url

    def _put(self, path: str, payload: Any) -> None:
        resp = requests.put(self._endpoint(path), json=payload, timeout=8)
        resp.raise_for_status()

    def _post(self, path: str, payload: Any) -> None:
        resp = requests.post(self._endpoint(path), json=payload, timeout=8)
        resp.raise_for_status()

    def sync_analytics_snapshot(
        self,
        analytics: dict[str, Any],
        cleaning_summary: dict[str, Any],
        ml_results: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Push executive KPIs, geography, and ML metrics to Firebase RTDB."""
        now_iso = datetime.now(timezone.utc).isoformat()
        payload = {
            "updated_at": now_iso,
            "kpis": analytics.get("module1_overall", {}),
            "geography_summary": analytics.get("module6_geography", {}).get("state_performance", []),
            "cleaning_summary": cleaning_summary,
            "ml_summary": {
                "best_model": ml_results.get("best_model") if ml_results else None,
                "late_rate_pct": ml_results.get("late_rate_pct") if ml_results else None,
            },
        }
        try:
            self._put("delivery_analytics/latest_snapshot", payload)
            self.last_status = {
                "enabled": True,
                "database_url": self.database_url,
                "synced": True,
                "last_synced_at": now_iso,
                "error": None,
            }
        except Exception as exc:
            self.last_status = {
                "enabled": True,
                "database_url": self.database_url,
                "synced": False,
                "last_synced_at": now_iso,
                "error": str(exc),
            }
        return self.last_status

    def log_prediction(self, order_input: dict[str, Any], prediction_result: dict[str, Any]) -> bool:
        """Append a late-delivery prediction record to Firebase RTDB."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "input": order_input,
            "result": prediction_result,
        }
        try:
            self._post("delivery_analytics/predictions", record)
            return True
        except Exception:
            return False
