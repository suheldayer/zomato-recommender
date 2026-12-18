"""A small HTTP client for the recommendation API, used by the Streamlit UI."""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx


@dataclass
class ApiError(Exception):
    """Anything that stops the UI from getting an answer, with a message for the user."""

    message: str
    kind: str  # "unreachable" | "timeout" | "invalid" | "rate_limited" | "server" | "other"
    status: int | None = None
    field_name: str | None = None  # for "invalid": which input was wrong
    suggestions: list[str] = field(default_factory=list)
    request_id: str | None = None

    def __str__(self) -> str:
        return self.message


def _error_from_response(response: httpx.Response) -> ApiError:
    request_id = response.headers.get("X-Request-ID")
    try:
        body = response.json()
    except ValueError:
        body = {}
    detail = body.get("detail") if isinstance(body, dict) else None
    status = response.status_code

    if status == 422 and isinstance(detail, list) and detail:  # UI-05
        first = detail[0] if isinstance(detail[0], dict) else {}
        loc = first.get("loc") or []
        return ApiError(
            message=str(first.get("msg") or "Some of the preferences aren't valid."),
            kind="invalid",
            status=status,
            field_name=str(loc[-1]) if loc else None,
            suggestions=list(first.get("suggestions") or []),
            request_id=request_id,
        )
    if status == 429:  # rate limit (deployment-plan.md §8.3)
        wait = response.headers.get("Retry-After", "")
        message = "Too many searches."
        message += f" Try again in {wait} seconds." if wait.isdigit() else " Try again shortly."
        return ApiError(message=message, kind="rate_limited", status=status, request_id=request_id)
    if status >= 500:  # UI-06
        return ApiError(
            message="Something went wrong on the server.",
            kind="server",
            status=status,
            request_id=(body.get("request_id") if isinstance(body, dict) else None) or request_id,
        )
    text = detail if isinstance(detail, str) else f"The API answered with status {status}."
    return ApiError(message=text, kind="other", status=status, request_id=request_id)


class ApiClient:
    def __init__(self, base_url: str, timeout_s: float):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _call(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = httpx.request(
                method, f"{self.base_url}{path}", timeout=self.timeout_s, **kwargs
            )
        except httpx.TimeoutException as exc:  # UI-02
            raise ApiError(
                f"The API didn't answer within {self.timeout_s:g} seconds.", kind="timeout"
            ) from exc
        except httpx.HTTPError as exc:  # UI-01
            raise ApiError(
                f"Can't reach the recommendation API at {self.base_url}.", kind="unreachable"
            ) from exc
        if response.status_code != 200:
            raise _error_from_response(response)
        return response.json()

    def get_meta(self) -> dict:
        return self._call("GET", "/meta")

    def recommend(self, body: dict) -> dict:
        return self._call("POST", "/recommendations", json=body)
