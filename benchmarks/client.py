"""Local vLLM benchmark client. Never write prompts, answers, or headers to results."""

from __future__ import annotations

import json
import re
import secrets
import time
import urllib.error
import urllib.request

CJK = re.compile(
    "[\u3005\u3040-\u30ff\u3100-\u312f\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U000323af]"
)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def user(text):
    return {"role": "user", "content": text}


def stream(lines, start, clock=time.perf_counter):
    """Assemble OpenAI SSE, including multi-chunk tools, and time the first nonempty fragment."""
    first = finish = usage = None
    content, thinking, calls = [], [], {}
    done = False
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        event = json.loads(data)
        if "error" in event:
            raise RuntimeError("Server returned an error in the stream")
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            d = choice.get("delta", {})
            if first is None and any(
                d.get(k)
                for k in ("content", "reasoning", "reasoning_content", "tool_calls")
            ):
                first = clock()
            content.append(d.get("content") or "")
            thinking.append(d.get("reasoning") or d.get("reasoning_content") or "")
            for c in d.get("tool_calls") or []:
                entry = calls.setdefault(
                    c["index"],
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                entry["id"] += c.get("id") or ""
                for field in ("name", "arguments"):
                    entry["function"][field] += (c.get("function") or {}).get(
                        field
                    ) or ""
            finish = choice.get("finish_reason") or finish
    end = clock()
    if not done or not usage or not finish or first is None or end <= start:
        raise RuntimeError("Incomplete streamed completion")
    msg = {"role": "assistant", "content": "".join(content)}
    if calls:
        msg["tool_calls"] = [calls[k] for k in sorted(calls)]
    reason = "".join(thinking)
    generated = usage["completion_tokens"]
    return dict(
        prompt=usage["prompt_tokens"],
        gen=generated,
        finish=finish,
        wall=end - start,
        ttft=first - start,
        cjk=len(CJK.findall(msg["content"])),
        think_cjk=len(CJK.findall(reason)),
        visible=len(msg["content"]),
    ), msg


class Client:
    def __init__(self, port, model, key):
        self.base = f"http://127.0.0.1:{int(port)}"
        self.model = model
        self.key = key
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        )
        self.fresh()

    def fresh(self):
        self.salt = secrets.token_hex(16)

    def request(self, path, payload=None):
        headers = {"Content-Type": "application/json"}
        key = self.key
        if key:
            headers["Authorization"] = "Bearer " + key
        body = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.base + path, headers=headers, data=body)
        try:
            return self.opener.open(req, timeout=240)
        except urllib.error.HTTPError as e:
            e.close()
            raise RuntimeError(f"vLLM returned HTTP {e.code} on {path}") from None

    def tokenize(self, **params):
        with self.request("/tokenize", dict(model=self.model, **params)) as response:
            return json.load(response)["tokens"]

    def chat(self, msgs, *, server_defaults=False, **params):
        payload = dict(
            model=self.model,
            messages=msgs,
            stream=True,
            stream_options={"include_usage": True},
            cache_salt=self.salt,
            max_tokens=256,
        )
        if not server_defaults:
            payload.update(
                temperature=0, chat_template_kwargs={"reasoning_effort": "off"}
            )
        payload.update(params)
        start = time.perf_counter()
        with self.request("/v1/chat/completions", payload) as response:
            return stream(response, start)
