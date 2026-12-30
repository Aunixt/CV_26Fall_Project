"""Stateless Qwen-VL adapter. One HTTPS POST per ask, without implicit retries."""

import base64
import json
from http.client import HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit

from cv_agent.core.contracts import Reply


def encode_image(path):
    path = Path(path)
    mime = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".webp": "webp"}[path.suffix.lower()]
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{data}"}}


def unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate field")
    return result


class Qwen:
    def __init__(self, model, endpoint, key, *, prompts, temperature=0):
        self.temperature = temperature
        self.prompts = dict(prompts)
        url = urlsplit(endpoint)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username
            or url.query
            or url.fragment
            or not url.path.endswith("/chat/completions")
        ):
            raise ValueError("expected an HTTPS chat/completions endpoint")
        self.model, self.url, self.key = model, url, key

    def _post(self, body):
        conn = HTTPSConnection(self.url.netloc, timeout=90)
        try:
            conn.request(
                "POST",
                self.url.path,
                json.dumps(body).encode("utf8"),
                {"Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
            )
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError("provider failure")
            return json.loads(response.read())
        finally:
            conn.close()

    def ask(self, images, instruction, schema):
        prompt = (
            self.prompts[schema]
            + "\nReturn one JSON object only. No markdown.\nQuery: "
            + instruction
        )
        content = [encode_image(path) for path in images]
        content.append({"type": "text", "text": prompt})
        data = self._post(
            dict(
                model=self.model,
                temperature=self.temperature,
                stream=False,
                enable_thinking=False,
                messages=[{"role": "user", "content": content}],
            )
        )
        usage = data["usage"]
        choice = data["choices"][0]
        try:
            payload = json.loads(choice["message"]["content"], object_pairs_hook=unique_object)
        except (ValueError, TypeError):
            payload = {}
        if choice.get("finish_reason") != "stop" or not isinstance(payload, dict):
            payload = {}
        # An invalid payload fails the schema downstream, preserving any billed tokens.
        return Reply(payload, usage["prompt_tokens"], usage["completion_tokens"], None)
