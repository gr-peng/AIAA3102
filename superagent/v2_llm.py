"""Audited LLM client for SuperAgent v2.0 with official-rate budget enforcement."""
import fcntl
import json
import os
import re
import time
import uuid
from decimal import Decimal
from pathlib import Path

import requests

from .accounting import ledger_totals
from .planner import BudgetStop, token_cost, validate_provider


def _extract_json_object(raw_text: str) -> dict:
    """Parse JSON from raw response text or fenced markdown blocks."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for block in fenced:
        try:
            parsed = json.loads(block.strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start:end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Could not parse a JSON object from LLM response")


def _extract_python_block(raw_text: str) -> str | None:
    """Extract the largest fenced ```python ... ``` (or ```py ... ```) block from text."""
    text = raw_text or ""
    blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    blocks = [b.strip() for b in blocks if b.strip()]
    if not blocks:
        return None
    return max(blocks, key=len)


class AuditedLLMClient:
    """OpenAI-compatible Qwen/DeepSeek client with exclusive ledger lock and RMB 20 cap."""

    def __init__(self, config: dict, journal, ledger_path: Path, budget_limit_rmb: Decimal = Decimal("20")):
        validate_provider(config)
        self.config = config
        self.journal = journal
        self.budget_limit = Decimal(str(budget_limit_rmb))
        if self.budget_limit > Decimal("20") or self.budget_limit <= 0:
            raise ValueError("Budget limit must be in (0, 20] RMB")
        self.key = os.environ.get(config["api_key_env"], "").strip()
        if not self.key:
            raise ValueError(f"Set {config['api_key_env']} in the environment")
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_handle = self.ledger_path.with_suffix(".lock").open("a")
        fcntl.flock(self.lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from .audit import Journal
        self.ledger = Journal(self.ledger_path)
        rows = []
        if self.ledger.path.exists():
            rows = [json.loads(line) for line in self.ledger.path.read_text().splitlines() if line.strip()]
        totals = ledger_totals(rows)
        self.spent = totals["spent"]
        self.known_spent = totals["known"]
        self.unconfirmed_reserve = totals["reserved"]
        self.run_spent = Decimal(0)
        self.run_calls = 0
        if totals["pending"]:
            raise BudgetStop("A previous request in this task ledger has unknown usage; reconcile it first")

    def close(self) -> None:
        if getattr(self, "lock_handle", None):
            try:
                fcntl.flock(self.lock_handle, fcntl.LOCK_UN)
                self.lock_handle.close()
            except Exception:
                pass
            self.lock_handle = None

    def _raw_chat(self, messages: list, role_tag: str, *, disable_thinking: bool = False) -> tuple[str, dict, str | None]:
        c = self.config
        payload_bytes = len(json.dumps(messages, ensure_ascii=False).encode("utf-8"))
        # Conservative upper bound: utf-8 bytes >= tokens for ASCII/code, plus margin; capped at context limit.
        prompt_bound = min(int(c["context_limit_tokens"]), payload_bytes + 2048)
        if payload_bytes + int(c["max_output_tokens"]) > int(c["context_limit_tokens"]):
            raise BudgetStop("Planner request exceeds provider context window bound")
        reserve = token_cost({
            "prompt_tokens": prompt_bound,
            "completion_tokens": int(c["max_output_tokens"]),
        }, c)
        if self.spent + reserve > self.budget_limit:
            raise BudgetStop(
                f"Budget ceiling reached: spent={self.spent} + reserve={reserve} > limit={self.budget_limit}"
            )

        use_stream = bool(c.get("stream", False))
        body = {
            "model": c["model"],
            "messages": messages,
            "max_tokens": int(c["max_output_tokens"]),
            "stream": use_stream,
        }
        if use_stream:
            body["stream_options"] = {"include_usage": True}
        if disable_thinking:
            body["chat_template_kwargs"] = {"thinking": False}
        else:
            if c.get("chat_template_kwargs"):
                body["chat_template_kwargs"] = c["chat_template_kwargs"]
            if c.get("thinking_mode") in {"enabled", "disabled"}:
                body["thinking"] = {"type": c["thinking_mode"]}
            if c.get("reasoning_effort"):
                body["reasoning_effort"] = c["reasoning_effort"]

        call_id = str(uuid.uuid4())
        self.ledger.log(
            "request",
            call_id=call_id,
            role_tag=role_tag,
            reserved_rmb=str(reserve),
            run_log=str(self.journal.path.resolve()),
        )
        self.journal.log(
            "llm_request",
            call_id=call_id,
            role_tag=role_tag,
            request=body,
            provider=c,
            cumulative_before_rmb=str(self.spent),
        )
        try:
            url = c["base_url"].rstrip("/") + "/chat/completions"
            headers = {"Authorization": "Bearer " + self.key}
            if not use_stream:
                response = requests.post(url, headers=headers, json=body, timeout=(20, 300), allow_redirects=False)
                response.raise_for_status()
                data = response.json()
            else:
                t0 = time.monotonic()
                content_parts, reasoning_parts = [], []
                resp_id, resp_model, finish_reason, usage_obj = None, c["model"], None, None
                with requests.post(url, headers=headers, json=body, timeout=(20, 120), stream=True, allow_redirects=False) as response:
                    response.raise_for_status()
                    for raw_line in response.iter_lines(decode_unicode=True):
                        if time.monotonic() - t0 > 600:
                            raise TimeoutError("Streaming response exceeded 600s wall-clock cap")
                        if not raw_line:
                            continue
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        payload_str = line[5:].strip()
                        if payload_str == "[DONE]":
                            break
                        chunk = json.loads(payload_str)
                        resp_id = resp_id or chunk.get("id")
                        if chunk.get("model"):
                            resp_model = chunk["model"]
                        if chunk.get("usage"):
                            usage_obj = chunk["usage"]
                        for ch in chunk.get("choices") or []:
                            if ch.get("finish_reason"):
                                finish_reason = ch["finish_reason"]
                            delta = ch.get("delta") or {}
                            if delta.get("content"):
                                content_parts.append(delta["content"])
                            if delta.get("reasoning_content"):
                                reasoning_parts.append(delta["reasoning_content"])
                msg = {"role": "assistant", "content": "".join(content_parts)}
                if reasoning_parts:
                    msg["reasoning_content"] = "".join(reasoning_parts)
                data = {
                    "id": resp_id,
                    "model": resp_model,
                    "usage": usage_obj,
                    "choices": [{"index": 0, "finish_reason": finish_reason, "message": msg}],
                }
        except Exception as exc:
            detail = str(exc).replace(self.key, "[REDACTED]")
            status = getattr(getattr(exc, "response", None), "status_code", None)
            self.journal.log(
                "llm_unknown_usage",
                call_id=call_id,
                role_tag=role_tag,
                error_type=type(exc).__name__,
                detail=detail,
                http_status=status,
            )
            raise BudgetStop("API request failed; usage is unknown. Automatic retries are disabled") from exc

        self.journal.log("llm_response", call_id=call_id, role_tag=role_tag, response=data)
        try:
            cost = token_cost(data["usage"], c)
        except (KeyError, ValueError, TypeError) as exc:
            raise BudgetStop("Missing or invalid usage in response; cost cannot be established") from exc

        self.spent += cost
        self.known_spent += cost
        self.run_spent += cost
        self.run_calls += 1
        self.ledger.log("usage", call_id=call_id, role_tag=role_tag, usage=data["usage"], cost_rmb=str(cost))
        self.journal.log(
            "llm_usage",
            call_id=call_id,
            role_tag=role_tag,
            usage=data["usage"],
            cost_rmb=str(cost),
            run_cumulative_rmb=str(self.run_spent),
            cumulative_rmb=str(self.spent),
        )
        if self.spent > self.budget_limit:
            raise BudgetStop(f"Provider charge exceeded budget limit {self.budget_limit}: {self.spent}")
        if data.get("model") not in c["allowed_response_models"]:
            raise BudgetStop(f"Unexpected response model identity: {data.get('model')}")

        choice = data["choices"][0]
        message = choice["message"]
        return (message.get("content") or ""), message, choice.get("finish_reason")

    def call_json(
        self,
        system: str,
        user_payload: dict,
        role_tag: str = "planner",
        max_json_retries: int = 1,
        code_key: str | None = None,
        disable_thinking: bool = False,
    ) -> dict:
        """Send structured JSON request; supports optional separate ```python``` code block extraction."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        raw_text, _, finish_reason = self._raw_chat(messages, role_tag=role_tag, disable_thinking=disable_thinking)
        last_err = None
        for attempt in range(max_json_retries + 1):
            try:
                parsed = _extract_json_object(raw_text)
                if code_key and not parsed.get(code_key):
                    py_code = _extract_python_block(raw_text)
                    if py_code:
                        parsed[code_key] = py_code
                    elif parsed.get("action") != "stop":
                        raise ValueError(f"Missing ```python``` code block for '{code_key}'")
                return parsed
            except Exception as exc:
                last_err = exc
                if attempt >= max_json_retries:
                    break
                if not raw_text.strip() and finish_reason == "length":
                    # Previous attempt spent entire output budget on reasoning; retry directly with thinking disabled.
                    raw_text, _, finish_reason = self._raw_chat(
                        messages, role_tag=f"{role_tag}_fast_retry", disable_thinking=True
                    )
                    continue
                messages.append({"role": "assistant", "content": raw_text[:6000]})
                repair_hint = (
                    "Reply with ONLY a compact ```json ... ``` metadata object followed by a raw ```python ... ``` code block (do NOT put code inside JSON)."
                    if code_key
                    else "Reply with ONLY a single valid JSON object matching the requested schema, with properly escaped strings."
                )
                messages.append({
                    "role": "user",
                    "content": f"Your previous output could not be parsed as a valid JSON object ({exc}). {repair_hint}",
                })
                raw_text, _, finish_reason = self._raw_chat(
                    messages, role_tag=f"{role_tag}_json_repair", disable_thinking=True
                )
        raise ValueError(f"Failed to parse JSON after repair attempt: {last_err}")
