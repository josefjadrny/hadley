"""OpenAI as a tool for agents (`hadley openai-mcp`).

A stdio MCP server that calls OpenAI with OPENAI_API_KEY. The agent itself
still runs on Claude (your subscription or API key); only these calls are
billed by OpenAI. Tools:

- `ask(prompt, model, ...)`: ask any OpenAI model anything, optionally with
  images from the working folder; follow up with `previous_response_id`.
- `generate_image(prompt, path, ...)`: make an image and save it in the
  working folder; with `references`, edit or build on existing images.
- `list_models()`: the model ids the key can use.

There is no built-in model: each call names one, or the project file sets one
with `--model` / `--image-model`. Each call's token use is recorded in Hadley's
database against the agent's job (`hadley status RUN` shows it).

Give it to one agent through `mcp_servers` and that agent's `mcp` list:

    mcp_servers:
      openai:
        command: hadley
        args: [openai-mcp]
        env: {OPENAI_API_KEY: "${OPENAI_API_KEY}"}
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import mimetypes
import os
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

API_KEY_VAR = "OPENAI_API_KEY"
API = "https://api.openai.com/v1"
TIMEOUT_SECONDS = 600  # reasoning models and high-quality images can take minutes
IMAGE_FORMATS = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp"}
MAX_INPUT_IMAGE_BYTES = 20 * 1024 * 1024
MAX_REFERENCES = 16

# A file to upload: (form field, file name, bytes, mime type).
Upload = tuple[str, str, bytes, str]
# (method, path, body or None, files) -> parsed JSON. With files the body is sent as form fields.
# Raises RuntimeError with a message for the agent.
Request = Callable[[str, str, "dict | None", "list[Upload] | None"], dict]
# (kind, model, input tokens, output tokens, images): called after each successful call.
UsageSink = Callable[[str, str, int, int, int], None]


def _multipart(fields: dict, files: list[Upload]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = bytearray()
    for name, value in fields.items():
        out += f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
    for name, filename, data, mime in files:
        out += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode()
        out += data + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def http_request(api_key: str) -> Request:
    def request(method: str, path: str, body: dict | None, files: list[Upload] | None = None) -> dict:
        headers = {"Authorization": f"Bearer {api_key}"}
        data = None
        if files:
            data, headers["Content-Type"] = _multipart(body or {}, files)
        elif body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
        req = urllib.request.Request(API + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            try:
                message = json.loads(e.read()).get("error", {}).get("message") or str(e)
            except Exception:
                message = str(e)
            raise RuntimeError(f"OpenAI returned {e.code}: {message}") from None
        except urllib.error.URLError as e:
            raise RuntimeError(f"could not reach OpenAI: {e.reason}") from None

    return request


def _inside(root: Path, path: str) -> Path | str:
    """`path` resolved inside `root`, or an error message."""
    if not path.strip():
        return "the path is empty"
    root = root.resolve()
    target = (root / path).resolve()
    if not target.is_relative_to(root):
        return f"{path} is outside the working folder ({root})"
    return target


def _read_image(root: Path, path: str) -> tuple[Path, bytes, str] | str:
    """An input image from the working folder: (path, bytes, mime), or an error message."""
    target = _inside(root, path)
    if isinstance(target, str):
        return f"ERROR: {target}."
    if not target.is_file():
        return f"ERROR: {path} does not exist."
    if target.stat().st_size > MAX_INPUT_IMAGE_BYTES:
        return f"ERROR: {path} is larger than 20 MB."
    return target, target.read_bytes(), mimetypes.guess_type(target.name)[0] or "image/png"


def _tokens(resp: dict) -> tuple[int, int]:
    usage = resp.get("usage") or {}
    return int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)


@dataclass
class OpenAITools:
    root: Path  # the agent's working folder: images are read from and saved inside it
    request: Request | None  # None: no API key
    model: str | None = None  # used when a call names no model (--model)
    image_model: str | None = None  # the same for images (--image-model)
    allowed: list[str] = field(default_factory=list)  # models a call may pick; empty: any
    on_usage: UsageSink | None = None

    def _check(self, model: str | None, flag: str) -> str | None:
        if not model:
            return (
                f"ERROR: no model given. Pass `model` (see list_models), or set {flag} for this "
                "server in the project file."
            )
        if self.request is None:
            return f"ERROR: {API_KEY_VAR} is not set for the OpenAI MCP server. Tell the user; do not retry."
        if self.allowed and model not in self.allowed:
            return f"ERROR: model {model} is not allowed here. Allowed: {', '.join(self.allowed)}."
        return None

    def _record(self, kind: str, model: str, resp: dict, images: int = 0) -> None:
        if self.on_usage:
            with contextlib.suppress(Exception):  # bookkeeping must never fail a call OpenAI already billed
                self.on_usage(kind, model, *_tokens(resp), images)

    def ask(
        self,
        prompt: str,
        model: str | None = None,
        instructions: str | None = None,
        images: list[str] | None = None,
        effort: str | None = None,
        previous_response_id: str | None = None,
    ) -> str:
        model = model or self.model
        if problem := self._check(model, "--model"):
            return problem
        if not prompt.strip():
            return "ERROR: `prompt` is empty."
        content: list[dict] = [{"type": "input_text", "text": prompt}]
        for path in images or []:
            found = _read_image(self.root, path)
            if isinstance(found, str):
                return found
            _, data, mime = found
            content.append(
                {"type": "input_image", "image_url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}
            )
        body: dict = {"model": model, "input": [{"role": "user", "content": content}]}
        if instructions:
            body["instructions"] = instructions
        if effort:
            body["reasoning"] = {"effort": effort}
        if previous_response_id:
            body["previous_response_id"] = previous_response_id
        try:
            resp = self.request("POST", "/responses", body, None)
        except RuntimeError as e:
            return f"ERROR: {e}"
        used = resp.get("model") or model
        self._record("ask", used, resp)
        texts = [
            c.get("text", "")
            for item in resp.get("output") or []
            if item.get("type") == "message"
            for c in item.get("content") or []
            if c.get("type") == "output_text"
        ]
        answer = "\n".join(t for t in texts if t).strip()
        if not answer:
            reason = (resp.get("incomplete_details") or {}).get("reason")
            return f"ERROR: {model} gave no text answer" + (f" ({reason})." if reason else ".")
        return f"{answer}\n\n[model {used} · response id {resp.get('id')} for a follow-up]"

    def generate_image(
        self,
        prompt: str,
        path: str,
        size: str = "auto",
        quality: str = "auto",
        background: str = "auto",
        model: str | None = None,
        references: list[str] | None = None,
    ) -> str:
        model = model or self.image_model
        if problem := self._check(model, "--image-model"):
            return problem
        if not prompt.strip():
            return "ERROR: `prompt` is empty."
        target = _inside(self.root, path)
        if isinstance(target, str):
            return f"ERROR: {target}. Give a file path such as assets/hero.png."
        if target.suffix.lower() not in IMAGE_FORMATS:
            return "ERROR: `path` must end in .png, .jpg, .jpeg or .webp."
        if len(references or []) > MAX_REFERENCES:
            return f"ERROR: at most {MAX_REFERENCES} reference images."
        uploads: list[Upload] = []
        for ref in references or []:
            found = _read_image(self.root, ref)
            if isinstance(found, str):
                return found
            ref_path, data, mime = found
            uploads.append(("image[]", ref_path.name, data, mime))
        body = {
            "model": model,
            "prompt": prompt,
            "n": 1,
            "size": size,
            "quality": quality,
            "background": background,
            "output_format": IMAGE_FORMATS[target.suffix.lower()],
        }
        try:
            if uploads:
                resp = self.request("POST", "/images/edits", body, uploads)
            else:
                resp = self.request("POST", "/images/generations", body, None)
            data = resp["data"][0]
        except RuntimeError as e:
            return f"ERROR: {e}"
        except (KeyError, IndexError, TypeError):
            return "ERROR: OpenAI's answer held no image."
        self._record("image", model, resp, images=1)
        if not data.get("b64_json"):
            return "ERROR: OpenAI's answer held no image data."
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(data["b64_json"]))
        note = f"Saved {target.relative_to(self.root.resolve())} ({target.stat().st_size // 1024} KB, model {model})."
        if data.get("revised_prompt"):
            note += f"\nOpenAI used this prompt: {data['revised_prompt']}"
        return note

    def list_models(self) -> str:
        if self.request is None:
            return f"ERROR: {API_KEY_VAR} is not set for the OpenAI MCP server. Tell the user; do not retry."
        if self.allowed:
            return "Models you may use: " + ", ".join(self.allowed)
        try:
            ids = sorted(m["id"] for m in self.request("GET", "/models", None, None).get("data", []))
        except RuntimeError as e:
            return f"ERROR: {e}"
        preset = [f"{self.model} (ask)"] if self.model else []
        preset += [f"{self.image_model} (images)"] if self.image_model else []
        head = f"Set for this project: {', '.join(preset)}.\n" if preset else ""
        return f"{head}Available:\n" + "\n".join(ids)


def hadley_usage_sink() -> UsageSink | None:
    """Records usage in Hadley's database when the server runs for a Hadley job, else None."""
    try:
        run_id, job_id = int(os.environ["HADLEY_RUN_ID"]), int(os.environ["HADLEY_JOB_ID"])
    except (KeyError, ValueError):
        return None
    from .store import Store

    store = Store()

    def sink(kind: str, model: str, input_tokens: int, output_tokens: int, images: int) -> None:
        store.add_vendor_usage(
            run_id,
            job_id,
            vendor="openai",
            model=model,
            kind=kind,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            images=images,
        )
        what = "1 image" if images else f"{input_tokens:,} in / {output_tokens:,} out tokens"
        store.add_event(run_id, job_id, "openai", f"OpenAI {kind} · {model} · {what}")

    return sink


def split_models(values: list[str] | None) -> list[str]:
    """--allow values: repeated and/or comma-separated."""
    return [m.strip() for v in values or [] for m in v.split(",") if m.strip()]


def serve(model: str | None = None, image_model: str | None = None, allow: list[str] | None = None) -> None:
    from mcp.server.mcpserver import MCPServer

    key = os.environ.get(API_KEY_VAR)
    tools = OpenAITools(
        root=Path.cwd(),
        request=http_request(key) if key else None,
        model=model,
        image_model=image_model,
        allowed=split_models(allow),
        on_usage=hadley_usage_sink(),
    )
    mcp = MCPServer("openai")
    allowed_note = f" Allowed models: {', '.join(tools.allowed)}." if tools.allowed else ""

    def model_note(preset: str | None) -> str:
        return f"(default {preset})" if preset else "(required: see list_models)"

    @mcp.tool(
        description=(
            "Ask an OpenAI model and get its text answer: a second opinion, a review, writing, "
            "analysis, anything. The model sees only what you send, so include all context. "
            f"`model`: an OpenAI model id {model_note(tools.model)}.{allowed_note} "
            "`instructions`: an optional system prompt. "
            "`images`: optional image paths in your working folder for the model to look at. "
            "`effort`: optional reasoning effort for reasoning models (minimal, low, medium, high). "
            "`previous_response_id`: continue an earlier conversation (the id is in each answer). "
            "Each call costs money."
        )
    )
    async def ask(
        prompt: str,
        model: str | None = None,
        instructions: str | None = None,
        images: list[str] | None = None,
        effort: str | None = None,
        previous_response_id: str | None = None,
    ) -> str:
        return await asyncio.to_thread(tools.ask, prompt, model, instructions, images, effort, previous_response_id)

    @mcp.tool(
        description=(
            "Generate an image with OpenAI and save it to `path`, relative to your working folder "
            "(the extension picks the format: .png, .jpg or .webp). Describe the subject, style, "
            "composition and colours in `prompt`. "
            "`references`: optional image paths in your working folder to edit or build on (keep a "
            "logo, match a style, combine items); the prompt says what to change. "
            "`size`: 1024x1024, 1536x1024 (landscape), 1024x1536 (portrait) or auto. "
            "`quality`: low, medium, high or auto. "
            "`background`: transparent (png/webp only), opaque or auto. "
            f"`model`: an OpenAI image model {model_note(tools.image_model)}.{allowed_note} "
            "Each call costs money: do not generate variations nobody asked for."
        )
    )
    async def generate_image(
        prompt: str,
        path: str,
        size: str = "auto",
        quality: str = "auto",
        background: str = "auto",
        model: str | None = None,
        references: list[str] | None = None,
    ) -> str:
        return await asyncio.to_thread(tools.generate_image, prompt, path, size, quality, background, model, references)

    @mcp.tool(description="List the OpenAI models you can pass as `model`.")
    async def list_models() -> str:
        return await asyncio.to_thread(tools.list_models)

    mcp.run("stdio")
