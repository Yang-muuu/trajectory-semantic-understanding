"""Call the competition's OpenAI-compatible gateway using the standard library."""

import json
import math
import os
import re
import time
from http.client import HTTPException, IncompleteRead
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from threading import Lock
from typing import TypeVar
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

if __package__:
    from .common import PRINT_LOCK, emit_line
else:
    from common import PRINT_LOCK, emit_line


_Item = TypeVar("_Item")
_Result = TypeVar("_Result")
_state_lock = Lock()
_PRINT_LOCK = PRINT_LOCK
_logged_startup = False
_supports_chat_template_kwargs: dict[str, bool] = {}
_THINK = re.compile(r"<think\b[^>]*>.*?(?:</think\s*>|\Z)|</think\s*>", re.IGNORECASE | re.DOTALL)
_JSON_START = re.compile(r"[\[{]")
_JSON_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|```|[\[\]{}]')
_SCHEMA_KEYS = {
    "answer", "选项", "结果", "choice", "ranked_track_ids",
    "events", "transitions", "overlaps", "region_relations", "rank_by_union_duration",
    "date_iso", "time_of_day", "start_time_hms", "end_time_hms",
    "global_alt_min", "global_alt_max", "global_spd_min", "global_spd_max", "speed_modifier",
}
_RETRY_COUNT = 3


def _read_config(sample_id: str) -> tuple[str, str, str]:
    """Read the runtime environment and emit the organizer's masked config log."""
    global _logged_startup
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    # Query parameters and URL userinfo can contain gateway credentials.
    try:
        parsed = urlsplit(base_url)
        host = parsed.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        if parsed.port is not None:
            host += f":{parsed.port}"
        visible_url = urlunsplit((parsed.scheme, host, parsed.path, "", ""))
    except ValueError:
        visible_url = "<无效地址>"
    visible = {
        "LLM_BASE_URL": visible_url or "<未设置>",
        "LLM_API_KEY": f"<已设置，长度 {len(api_key)}>" if api_key else "<未设置>",
        "LLM_MODEL": model or "<未设置>",
    }
    with _state_lock:
        if not _logged_startup:
            print(f"[启动] 模型配置 {json.dumps(visible, ensure_ascii=False)}", flush=True)
            _logged_startup = True
        if os.getenv("LLM_VERBOSE_LOG") == "1":
            print(f"[{sample_id}] 模型配置 {json.dumps(visible, ensure_ascii=False)}", flush=True)
    return base_url, api_key, model


def _endpoint_url(base_url: str) -> str:
    """Accept an HTTP(S) API root or an explicit chat-completions URL."""
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("LLM_BASE_URL must be an HTTP(S) API root")
    path = parsed.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return urlunsplit(parsed._replace(path=path, fragment=""))


def _strip_think(text: str) -> str:
    """Remove reasoning blocks before attempting to parse the answer."""
    closing = list(re.finditer(r"</think\s*>", text, re.I))
    if closing:
        text = text[closing[-1].end():]
    return _THINK.sub("", text).strip()


def _reasoning_excerpt(raw: str) -> str:
    """Keep the excerpt visible to templates that discard historical thinking blocks."""
    tail = re.sub(r"</?think\b[^>]*>", "", raw, flags=re.I).strip()[-2000:]
    return "前期核验摘录：\n" + tail


def _reject_json_constant(value: str) -> None:
    """Reject Python's JSON extensions for non-finite numbers."""
    raise ValueError(f"invalid JSON constant {value}")


def _finite_json_float(value: str) -> float:
    """Reject JSON numbers whose exponent overflows the runtime float format."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number is outside finite float range")
    return number


def _skip_malformed_container(text: str, start: int) -> int:
    """Skip a malformed candidate without accepting its nested objects as answers."""
    depth = 0
    for token in _JSON_TOKEN.finditer(text, start):
        if token[0] == "```":
            return token.end()
        if token[0] in ("{", "["):
            depth += 1
        elif token[0] in ("}", "]"):
            depth -= 1
            if depth == 0:
                return token.end()
    return len(text)


def _extract_json_object(text: str, *, required_keys: Iterable[str] | None = None) -> dict:
    """Resolve the top-level objects across fenced blocks, plain JSON, and prose."""
    text = _strip_think(text)
    decoder = json.JSONDecoder(parse_constant=_reject_json_constant, parse_float=_finite_json_float)
    objects = []
    cursor = 0
    while match := _JSON_START.search(text, cursor):
        try:
            value, cursor = decoder.raw_decode(text, match.start())
        except ValueError:
            cursor = _skip_malformed_container(text, match.start())
            continue
        if isinstance(value, dict):
            objects.append(value)
    if not objects:
        raise ValueError("LLM response contains no valid JSON object")
    keys = set(required_keys or ())
    matches = [obj for obj in objects if keys and keys <= obj.keys()]
    if not matches:
        matches = [obj for obj in objects if _SCHEMA_KEYS & obj.keys()] or objects
    first = matches[0]
    if len(matches) > 1 and len({json.dumps(obj, sort_keys=True) for obj in matches}) > 1:
        raise ValueError("ambiguous multiple JSON objects")
    return first


def _rejects_template_field(error_body: bytes) -> bool:
    """Recognize gateway errors indicating that a request field is unsupported."""
    body = error_body.decode("utf-8", errors="replace").lower()
    unknown_field = (
        "unknown field", "unknown parameter", "unknown argument", "unrecognized field",
        "unrecognized request argument", "extra inputs", "extra_forbidden", "extra fields",
        "unexpected field", "unexpected keyword", "additional properties", "unrecognized parameter",
    )
    return ("chat_template_kwargs" in body and any(marker in body for marker in unknown_field)) or (
        "chat_template_kwargs" in body and any(
            marker in body for marker in ("unsupported", "not supported", "not allowed", "not permitted", "unknown")
        )
    )


def _request_content(
    endpoint: str, api_key: str, payload: dict, timeout: float, *,
    enable_thinking: bool, deadline: float | None = None,
) -> str:
    """POST a completion request, retrying transient errors and optional-field rejection."""
    failures = 0
    request_deadline = time.monotonic() + max(timeout * 1.25, timeout + 60.0)
    deadline = request_deadline if deadline is None else min(deadline, request_deadline)
    while True:
        with _state_lock:
            use_template = _supports_chat_template_kwargs.get(endpoint, True)
        body = {**payload, "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)}} if use_template else payload
        request = Request(
            endpoint, data=json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}, method="POST",
        )
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise RuntimeError("模型调用已超出问题时限")
        try:
            with urlopen(request, timeout=min(timeout, remaining)) as response:
                result = json.load(response)
        except HTTPError as exc:
            with exc:
                rejects_template = exc.code in (400, 422) and use_template and _rejects_template_field(exc.read(65536))
            if rejects_template:
                with _state_lock:
                    _supports_chat_template_kwargs[endpoint] = False
                continue
            if not (exc.code == 429 or 500 <= exc.code <= 599) or failures >= _RETRY_COUNT or time.monotonic() >= deadline:
                raise RuntimeError(f"模型服务返回 HTTP {exc.code}") from None
        except TimeoutError:
            # Never repost a slow request that already consumed its full timeout budget.
            if failures >= _RETRY_COUNT or (deadline - time.monotonic()) < 0.5 * timeout:
                raise RuntimeError("无法连接模型服务或请求超时") from None
        except (URLError, ConnectionError, IncompleteRead, HTTPException) as exc:
            is_timeout = isinstance(exc, URLError) and isinstance(exc.reason, TimeoutError)
            if (
                failures >= _RETRY_COUNT
                or time.monotonic() >= deadline
                or (is_timeout and (deadline - time.monotonic()) < 0.5 * timeout)
            ):
                raise RuntimeError("无法连接模型服务或请求超时") from None
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise RuntimeError("模型服务返回了无效的 JSON 响应") from None
        else:
            choices = result.get("choices") if isinstance(result, dict) else None
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise RuntimeError("模型响应缺少 choices[0].message.content")
            choice = choices[0]
            message = choice.get("message")
            if not isinstance(message, dict):
                raise RuntimeError("模型响应缺少 choices[0].message.content")
            content = message.get("content")
            if isinstance(content, list):
                # Only visible text fragments are answers. Exclude separate reasoning blocks.
                content = "".join(part["text"] for part in content if isinstance(part,dict)
                                  and part.get("type") in ("text","output_text") and isinstance(part.get("text"),str))
            if content is not None and not isinstance(content, str):
                raise RuntimeError("模型响应的 message.content 应为文本")
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if choice.get("finish_reason") == "length" and payload.get("response_format"):
                has_unclosed_think = bool(
                    enable_thinking
                    and not _strip_think(content or "")
                    and ((isinstance(reasoning, str) and reasoning.strip()) or "<think" in (content or "").lower())
                )
                if not has_unclosed_think:
                    raise OutputError("truncated")
            if not (content or "").strip() and (choice.get("finish_reason") == "length" or enable_thinking):
                if isinstance(reasoning, str) and reasoning.strip():
                    # Keep reasoning out of JSON extraction even if the gateway includes closing tags.
                    return "<think>\n" + re.sub(r"</?think\b[^>]*>", "", reasoning, flags=re.I)
            return content or ""
        backoff = 0.5 * 2**failures
        if backoff >= deadline - time.monotonic():
            raise RuntimeError("模型调用已超出问题时限")
        time.sleep(backoff)
        failures += 1


class OutputError(ValueError):
    """A recoverable model-output failure. Messages never contain generated text."""


def failure_kind(exc):
    """Emit only a controlled category, never a model reply, prompt or connection credential."""
    if isinstance(exc,OutputError):
        return str(exc)
    if isinstance(exc,(ValueError,TypeError)):
        return "json"
    if isinstance(exc,TimeoutError) or any(w in str(exc) for w in ("超时","时限")):
        return "timeout"
    if "HTTP 400" in str(exc) or "HTTP 422" in str(exc):
        return "unsupported"
    return "transport"


def _strict_object(text):
    """Require one object, permitting only an optional single outer JSON fence."""
    if not text.strip():
        raise OutputError("empty")
    match=re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*",text,re.I|re.S)
    def unique(pairs):
        """Reject duplicate keys before the JSON decoder collapses them."""
        result=dict(pairs)
        if len(pairs)!=len(result):
            raise OutputError("duplicate_key")
        return result
    try:
        obj=json.loads(match[1] if match else text,object_pairs_hook=unique,parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise OutputError("json") from exc
    if not isinstance(obj,dict):
        raise OutputError("type")
    return obj


def _response_schema(name,properties):
    """A single mandatory object with no extra fields."""
    return {"type":"json_schema","json_schema":{"name":name,"strict":True,"schema":{
        "type":"object","properties":properties,"required":list(properties),"additionalProperties":False}}}


def _rank_schema(offered, k):
    """Require the exact requested number of one-based candidate indices."""
    return _response_schema("ranking",{"ranked_indices":{"type":"array","minItems":k,"maxItems":k,
        "items":{"type":"integer","enum":list(range(1,offered+1))}}})


def _log_salvage(sample_id, kind):
    metric = {"stage": "salvage", "sample": sample_id, "kind": kind}
    emit_line("[METRIC] " + json.dumps(metric, ensure_ascii=False, separators=(",", ":")))


def call_llm_json(
    messages: Iterable[dict], *, sample_id: str, max_tokens: int | None = None,
    timeout: float = 120, simulate: bool | None = None, enable_thinking: bool = False,
    required_keys: Iterable[str] | None = None, deadline: float | None = None, allow_repair: bool = True,
    choice_mode: str | None = None, ranking: tuple[int,int] | None = None, use_schema: bool = True,
    allowed_choices: Iterable[str] | None = None,
) -> dict:
    """Return one JSON object from a deterministic completion, with one fast repair attempt."""
    base_url, api_key, model = _read_config(sample_id)
    if simulate is True or (simulate is None and os.getenv("LLM_SIMULATE") == "1"):
        return {"simulated": True}
    config = {"LLM_BASE_URL": base_url, "LLM_API_KEY": api_key, "LLM_MODEL": model}
    missing = [name for name, value in config.items() if not value]
    if missing:
        raise ValueError("真实调用缺少环境变量：" + ", ".join(missing))
    endpoint = _endpoint_url(base_url)
    conversation = list(messages)
    resolved_max_tokens = (2048 if enable_thinking else 1024) if max_tokens is None else max_tokens
    payload = {
        "model": model, "messages": conversation, "temperature": 0, "seed": 42,
        "max_tokens": resolved_max_tokens, "stream": False,
    }
    choice_schema_ok = os.getenv("B01_CHOICE_SCHEMA", "1") == "1"
    thinking_schema_ok = os.getenv("B01_CHOICE_SCHEMA_THINKING", "1") == "1"
    rank_schema_ok = os.getenv("B01_RANK_SCHEMA", "1") == "1"
    rank_thinking_ok = os.getenv("B01_RANK_SCHEMA_THINKING", os.getenv("B01_CHOICE_SCHEMA_THINKING", "1")) == "1"
    valid_letters = tuple(dict.fromkeys(str(c).strip().upper() for c in allowed_choices)) if allowed_choices else ("A", "B", "C", "D")
    if use_schema and ranking and rank_schema_ok and (not enable_thinking or rank_thinking_ok):
        payload["response_format"] = _rank_schema(*ranking)
    if use_schema and choice_mode in ("json", "primary") and choice_schema_ok and (not enable_thinking or thinking_schema_ok):
        payload["response_format"] = _response_schema("choice", {"answer": {"type": "string", "enum": list(valid_letters)}})
    keys = tuple(required_keys or ())
    req_kw = {"enable_thinking": enable_thinking}
    if deadline is not None:
        req_kw["deadline"] = deadline
    raw_content = _request_content(endpoint, api_key, payload, timeout, **req_kw)
    content = _strip_think(raw_content)
    if ranking or choice_mode:
        if not content and raw_content.strip():
            # When primary thinking or ranking thinking hits max_tokens inside <think>, salvage in one fast closing call.
            if enable_thinking and (choice_mode == "primary" or ranking) and (deadline is None or time.monotonic() < deadline):
                if ranking:
                    offered_n, top_k_n = ranking
                    close_prompt = (
                        f"思考预算已到，请立刻根据以上推理给出最终排序。"
                        f'只返回 JSON {{"ranked_indices":[...]}}，恰好 {top_k_n} 个互不相同的 1 至 {offered_n} 整数，不要解释。'
                    )
                    salvage_max = 192
                else:
                    opts_tag = "|".join(valid_letters)
                    close_prompt = f'思考预算已到，请立刻根据以上推理给出最终唯一选项。只返回 JSON {{"answer":"<{opts_tag}>"}}，不要解释。'
                    salvage_max = 64
                salvage_payload = {
                    "model": model,
                    "messages": [
                        *conversation,
                        {"role": "assistant", "content": _reasoning_excerpt(raw_content)},
                        {"role": "user", "content": close_prompt},
                    ],
                    "temperature": 0,
                    "seed": 42,
                    "max_tokens": salvage_max,
                    "stream": False,
                }
                if ranking and use_schema and rank_schema_ok:
                    salvage_payload["response_format"] = _rank_schema(*ranking)
                elif not ranking and use_schema and choice_schema_ok:
                    salvage_payload["response_format"] = _response_schema("choice", {"answer": {"type": "string", "enum": list(valid_letters)}})
                salvage_kw = {"enable_thinking": False}
                if deadline is not None:
                    salvage_kw["deadline"] = deadline
                _log_salvage(sample_id, "ranking" if ranking else "choice")
                salvage_raw = _request_content(endpoint, api_key, salvage_payload, min(timeout, 90.0), **salvage_kw)
                content = _strip_think(salvage_raw)
            if not content:
                raise OutputError("truncated")
        if choice_mode=="letter" and re.fullmatch("[A-Za-z]", content) and content.upper() in valid_letters:
            return {"answer":content.upper()}
        obj=_strict_object(content)
        if ranking:
            return obj
        if set(obj)!={"answer"} or not isinstance(obj.get("answer"),str):
            raise OutputError("invalid_choice")
        letter=obj["answer"].strip().upper()
        if letter not in valid_letters:
            raise OutputError("invalid_choice")
        return {"answer":letter}
    try:
        return _extract_json_object(content, required_keys=keys)
    except ValueError:
        if not allow_repair:
            raise
        repair_timeout = max(min(timeout, 600.0), 300.0) if timeout >= 30.0 else max(timeout, 5.0)
        if not content and raw_content.strip():
            # First turn exhausted max_tokens inside <think>: preserve tail reasoning and request immediate JSON.
            _log_salvage(sample_id, "json")
            repair_payload = {
                **payload,
                "max_tokens": min(max(resolved_max_tokens // 2, 384), 768),
                "messages": [
                    *conversation,
                    {"role": "assistant", "content": _reasoning_excerpt(raw_content)},
                    {"role": "user", "content": "Finish immediately. Return only one valid JSON object matching the required schema without further reasoning."},
                ],
            }
        else:
            repair_payload = {
                **payload,
                "max_tokens": min(resolved_max_tokens, 768) if enable_thinking else resolved_max_tokens,
                "messages": [
                    *conversation, {"role": "assistant", "content": content},
                    {"role": "user", "content": "Repair your previous answer. Return exactly one valid JSON object without markdown or explanation."},
                ],
            }
        rep_kw = {"enable_thinking": False}
        if deadline is not None:
            rep_kw["deadline"] = deadline
        repaired = _request_content(endpoint, api_key, repair_payload, repair_timeout, **rep_kw)
    try:
        return _extract_json_object(repaired, required_keys=keys)
    except ValueError as exc:
        raise ValueError(f"[{sample_id}] LLM response remains invalid after JSON repair") from exc


def batch_execute(
    items: Iterable[_Item], fn: Callable[[_Item], _Result], max_workers: int | None = None,
) -> list[_Result]:
    """Run jobs concurrently, return in input order, and cancel queued work on first failure."""
    if max_workers is None:
        max_workers = int(os.getenv("LLM_MAX_WORKERS", "4"))
    item_list = list(items)
    if not item_list:
        return []
    executor = ThreadPoolExecutor(max_workers=max_workers)
    futures = [executor.submit(fn, item) for item in item_list]
    try:
        pending = set(futures)
        while pending:
            done, pending = wait(pending, return_when=FIRST_EXCEPTION)
            for fut in done:
                exc = fut.exception()
                if exc is not None:
                    for p in pending:
                        p.cancel()
                    raise exc
        return [fut.result() for fut in futures]
    except BaseException:
        for fut in futures:
            fut.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)
