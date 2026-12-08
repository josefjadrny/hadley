"""OpenAI as a tool for agents (`hadley openai-mcp`).

A stdio MCP server that calls OpenAI with OPENAI_API_KEY. The agent itself
still runs on Claude (your subscription or API key); only these calls are
billed by OpenAI. Tools:

- `ask`: ask any OpenAI model anything, optionally with images; follow up with
  `previous_response_id`.
- `generate_image`: make an image, or edit existing ones, and save it.
- `speak`: text to speech, saved as an audio file.
- `transcribe`: audio or video to text.
- `call_api`: any other OpenAI API endpoint, for what OpenAI offers next.
- `list_models`: the model ids the key can use, newest first.

OpenAI's models and endpoints change every few months, so nothing here names a
model: each call names one (from `list_models`), or the project file sets one
per kind of call (`--model`, `--image-model`, `--speech-model`,
`--transcribe-model`). Files are read and written only inside the agent's
working folder. Each call is recorded in Hadley's database against the agent's
job (`hadley status RUN` and the TUI show it).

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
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

API_KEY_VAR = "OPENAI_API_KEY"
API = "https://api.openai.com/v1"
DOCS = "https://developers.openai.com/api/reference"
TIMEOUT_SECONDS = 600  # reasoning models, big images and long audio can take minutes
IMAGE_FORMATS = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp", ".gif": "gif", ".svg": "svg"}
# Fixed, because mimetypes reads the OS's table: macOS calls .m4a audio/mp4a-latm, for one.
UPLOAD_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp3": "audio/mpeg",
    ".mp4": "video/mp4",
    ".mpeg": "audio/mpeg",
    ".mpga": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".wav": "audio/wav",
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
}
AUDIO_FORMATS = {".mp3": "mp3", ".opus": "opus", ".aac": "aac", ".flac": "flac", ".wav": "wav", ".pcm": "pcm"}
MAX_INPUT_IMAGE_BYTES = 20 * 1024 * 1024
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # OpenAI sets its own, lower limits per endpoint
MAX_REFERENCES = 16
MAX_ANSWER_CHARS = 20_000  # longer text goes to a file (save_to), not into the agent's context
LONG_STRING = 2_000  # in a JSON answer, longer strings (base64 data) are left out
CALL_METHODS = ("GET", "POST")  # call_api never deletes anything
CALL_DENIED = ("/organization",)  # account administration is not an agent's business
# Said to the agent mid-run: the user is asked things only while Mother puts the team together.
NO_KEY = (
    f"ERROR: {API_KEY_VAR} is not set for the OpenAI MCP server. Do not retry and do not ask the user: "
    "carry on without OpenAI and mention it in your report."
)


@dataclass
class Raw:
    """A response that is not JSON: audio, video, text formats such as srt."""

    data: bytes
    content_type: str


# A file to upload: (form field, file name, bytes, mime type).
Upload = tuple[str, str, bytes, str]
# (method, path, body or None, files) -> parsed JSON or Raw. With files, the body is sent as form
# fields. Raises RuntimeError with a message for the agent.
Request = Callable[[str, str, "dict | None", "list[Upload] | None"], "dict | Raw"]
# (kind, model, input tokens, output tokens, images): called after each successful call.
UsageSink = Callable[[str, str, int, int, int], None]


def _multipart(fields: dict, files: list[Upload]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = bytearray()
    for name, value in fields.items():
        values = value if isinstance(value, list) else [value]
        for v in values:
            v = json.dumps(v) if isinstance(v, dict) else v
            out += f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{v}\r\n'.encode()
    for name, filename, data, mime in files:
        out += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode()
        out += data + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def http_request(api_key: str) -> Request:
    def request(method: str, path: str, body: dict | None, files: list[Upload] | None = None) -> dict | Raw:
        headers = {"Authorization": f"Bearer {api_key}"}
        data = None
        if files:
            data, headers["Content-Type"] = _multipart(body or {}, files)
        elif body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
        req = urllib.request.Request(API + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
                content_type = resp.headers.get("Content-Type", "")
                payload = resp.read()
        except urllib.error.HTTPError as e:
            try:
                message = json.loads(e.read()).get("error", {}).get("message") or str(e)
            except Exception:
                message = str(e)
            raise RuntimeError(f"OpenAI returned {e.code}: {message}") from None
        except urllib.error.URLError as e:
            raise RuntimeError(f"could not reach OpenAI: {e.reason}") from None
        if "json" in content_type:
            return json.loads(payload)
        return Raw(payload, content_type.split(";")[0].strip())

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


def _read_file(root: Path, path: str, limit: int = MAX_UPLOAD_BYTES) -> tuple[Path, bytes, str] | str:
    """An input file from the working folder: (path, bytes, mime), or an error message."""
    target = _inside(root, path)
    if isinstance(target, str):
        return f"ERROR: {target}."
    if not target.is_file():
        return f"ERROR: {path} does not exist."
    if target.stat().st_size > limit:
        return f"ERROR: {path} is larger than {limit // (1024 * 1024)} MB."
    mime = UPLOAD_MIME.get(target.suffix.lower()) or mimetypes.guess_type(target.name)[0]
    return target, target.read_bytes(), mime or "application/octet-stream"


def _tokens(resp: dict | Raw) -> tuple[int, int]:
    usage = (resp.get("usage") if isinstance(resp, dict) else None) or {}
    return int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)


def _elide(value):
    """The JSON with long strings (base64 data) replaced by a note, for the agent to read."""
    if isinstance(value, dict):
        return {k: _elide(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_elide(v) for v in value]
    if isinstance(value, str) and len(value) > LONG_STRING:
        return f"<{len(value):,} characters left out: pass save_to to keep the full response>"
    return value


def _clip(text: str) -> str:
    if len(text) <= MAX_ANSWER_CHARS:
        return text
    return text[:MAX_ANSWER_CHARS] + f"\n[cut at {MAX_ANSWER_CHARS:,} of {len(text):,} characters: pass save_to]"


@dataclass
class OpenAITools:
    root: Path  # the agent's working folder: files are read from and saved inside it
    request: Request | None  # None: no API key
    model: str | None = None  # used when an `ask` call names no model (--model)
    image_model: str | None = None  # the same for images (--image-model)
    speech_model: str | None = None  # ... for speak (--speech-model)
    transcribe_model: str | None = None  # ... for transcribe (--transcribe-model)
    allowed: list[str] = field(default_factory=list)  # models a call may pick; empty: any
    on_usage: UsageSink | None = None

    def _check(self, model: str | None, flag: str | None) -> str | None:
        if not model and flag:
            return (
                f"ERROR: no model given. Pass `model` (see list_models), or set {flag} for this "
                "server in the project file."
            )
        if self.request is None:
            return NO_KEY
        if model and self.allowed and model not in self.allowed:
            return f"ERROR: model {model} is not allowed here. Allowed: {', '.join(self.allowed)}."
        return None

    def _record(self, kind: str, model: str, resp: dict | Raw, images: int = 0) -> None:
        if self.on_usage:
            with contextlib.suppress(Exception):  # bookkeeping must never fail a call OpenAI already billed
                self.on_usage(kind, model, *_tokens(resp), images)

    def _save(self, path: str, data: bytes) -> str:
        target = _inside(self.root, path)
        if isinstance(target, str):
            return f"ERROR: {target}."
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return f"Saved {target.relative_to(self.root.resolve())} ({max(1, len(data) // 1024)} KB)."

    # ---- tools -------------------------------------------------------------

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
            found = _read_file(self.root, path, MAX_INPUT_IMAGE_BYTES)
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
        if not isinstance(resp, dict):
            return "ERROR: OpenAI's answer was not JSON."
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
        return f"{_clip(answer)}\n\n[model {used} · response id {resp.get('id')} for a follow-up]"

    def generate_image(
        self,
        prompt: str,
        path: str,
        size: str = "auto",
        quality: str = "auto",
        background: str = "auto",
        model: str | None = None,
        references: list[str] | None = None,
        compression: int | None = None,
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
            return f"ERROR: `path` must end in one of: {', '.join(IMAGE_FORMATS)}."
        if len(references or []) > MAX_REFERENCES:
            return f"ERROR: at most {MAX_REFERENCES} reference images."
        uploads: list[Upload] = []
        for ref in references or []:
            found = _read_file(self.root, ref, MAX_INPUT_IMAGE_BYTES)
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
        if compression is not None:
            if body["output_format"] not in ("webp", "jpeg"):
                return "ERROR: `compression` works only for .webp and .jpg; save as .webp to keep transparency."
            body["output_compression"] = max(0, min(100, int(compression)))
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
        note = self._save(path, base64.b64decode(data["b64_json"]))
        note = note.replace(").", f", model {model}).", 1)
        if data.get("revised_prompt"):
            note += f"\nOpenAI used this prompt: {data['revised_prompt']}"
        return note

    def speak(
        self,
        text: str,
        path: str,
        voice: str,
        model: str | None = None,
        instructions: str | None = None,
        speed: float | None = None,
    ) -> str:
        model = model or self.speech_model
        if problem := self._check(model, "--speech-model"):
            return problem
        if not text.strip():
            return "ERROR: `text` is empty."
        target = _inside(self.root, path)
        if isinstance(target, str):
            return f"ERROR: {target}. Give a file path such as audio/intro.mp3."
        if target.suffix.lower() not in AUDIO_FORMATS:
            return f"ERROR: `path` must end in one of: {', '.join(AUDIO_FORMATS)}."
        body: dict = {
            "model": model,
            "input": text,
            "voice": voice,
            "response_format": AUDIO_FORMATS[target.suffix.lower()],
        }
        if instructions:
            body["instructions"] = instructions
        if speed:
            body["speed"] = speed
        try:
            resp = self.request("POST", "/audio/speech", body, None)
        except RuntimeError as e:
            return f"ERROR: {e}"
        if not isinstance(resp, Raw) or not resp.data:
            return "ERROR: OpenAI's answer held no audio."
        self._record("speech", model, resp)
        return self._save(path, resp.data).replace(").", f", model {model}, voice {voice}).", 1)

    def transcribe(
        self,
        path: str,
        model: str | None = None,
        language: str | None = None,
        prompt: str | None = None,
        response_format: str | None = None,
        save_to: str | None = None,
    ) -> str:
        model = model or self.transcribe_model
        if problem := self._check(model, "--transcribe-model"):
            return problem
        found = _read_file(self.root, path)
        if isinstance(found, str):
            return found
        source, data, mime = found
        fields: dict = {"model": model}
        if language:
            fields["language"] = language
        if prompt:
            fields["prompt"] = prompt
        if response_format:
            fields["response_format"] = response_format
        try:
            resp = self.request("POST", "/audio/transcriptions", fields, [("file", source.name, data, mime)])
        except RuntimeError as e:
            return f"ERROR: {e}"
        self._record("transcribe", model, resp)
        text = resp.data.decode(errors="replace") if isinstance(resp, Raw) else resp.get("text")
        if text is None:  # e.g. verbose_json: keep all of it
            text = json.dumps(resp, indent=2)
        note = ""
        if save_to:
            note = self._save(save_to, text.encode()) + "\n\n"
            if note.startswith("ERROR"):
                return note.strip()
        return f"{note}{_clip(text)}"

    def call_api(
        self,
        method: str,
        endpoint: str,
        body: dict | None = None,
        files: dict[str, str | list[str]] | None = None,
        save_to: str | None = None,
    ) -> str:
        method = method.upper()
        if method not in CALL_METHODS:
            return f"ERROR: `method` must be one of: {', '.join(CALL_METHODS)}."
        endpoint = "/" + endpoint.strip().removeprefix(API).removeprefix("/v1").lstrip("/")
        if ".." in endpoint or "://" in endpoint:
            return "ERROR: `endpoint` must be an API path such as /audio/speech."
        if endpoint.startswith(CALL_DENIED):
            return "ERROR: account administration endpoints are not available."
        model = (body or {}).get("model")
        if problem := self._check(model, None):
            return problem
        uploads: list[Upload] = []
        for name, paths in (files or {}).items():
            for p in [paths] if isinstance(paths, str) else paths:
                found = _read_file(self.root, p)
                if isinstance(found, str):
                    return found
                source, data, mime = found
                uploads.append((name, source.name, data, mime))
        if save_to and isinstance(_inside(self.root, save_to), str):
            return f"ERROR: {_inside(self.root, save_to)}."
        try:
            if method == "GET" and uploads:
                return "ERROR: files need method POST."
            resp = self.request(method, endpoint, body if method == "POST" else None, uploads or None)
        except RuntimeError as e:
            return f"ERROR: {e}"
        self._record(f"api {endpoint}", model or "-", resp)
        if isinstance(resp, Raw):
            if not save_to:
                ext = mimetypes.guess_extension(resp.content_type) or ".bin"
                save_to = f"openai-output/{endpoint.strip('/').replace('/', '-')}-{int(time.time())}{ext}"
            return f"{self._save(save_to, resp.data)} ({resp.content_type or 'binary'})"
        note = ""
        if save_to:
            note = self._save(save_to, json.dumps(resp, indent=2).encode()) + "\n\n"
        return note + _clip(json.dumps(_elide(resp), indent=2))

    def list_models(self) -> str:
        if self.request is None:
            return NO_KEY
        if self.allowed:
            return "Models you may use: " + ", ".join(self.allowed)
        try:
            resp = self.request("GET", "/models", None, None)
        except RuntimeError as e:
            return f"ERROR: {e}"
        models = resp.get("data", []) if isinstance(resp, dict) else []
        models = sorted(models, key=lambda m: (-(m.get("created") or 0), m.get("id", "")))
        ids = [
            f"{m['id']}  ({time.strftime('%Y-%m-%d', time.gmtime(m['created']))})" if m.get("created") else m["id"]
            for m in models
            if m.get("id")
        ]
        presets = {
            "ask": self.model,
            "images": self.image_model,
            "speech": self.speech_model,
            "transcription": self.transcribe_model,
        }
        preset = [f"{m} ({k})" for k, m in presets.items() if m]
        head = f"Set for this project: {', '.join(preset)}.\n" if preset else ""
        return f"{head}Available, newest first:\n" + "\n".join(ids)


def hadley_usage_sink() -> UsageSink | None:
    """Records usage in Hadley's database when the server runs for a Hadley job, else None."""
    try:
        run_id, job_id = int(os.environ["HADLEY_RUN_ID"]), int(os.environ["HADLEY_JOB_ID"])
    except (KeyError, ValueError):
        return None
    from .store import Store

    def sink(kind: str, model: str, input_tokens: int, output_tokens: int, images: int) -> None:
        if images:
            what = f"{images} image{'s' if images != 1 else ''}"
        elif input_tokens or output_tokens:
            what = f"{input_tokens:,} in / {output_tokens:,} out tokens"
        else:
            what = "1 call"
        store = Store()  # here, not once: tools run in worker threads, and SQLite ties a connection to one
        try:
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
            store.add_event(run_id, job_id, "openai", f"OpenAI {kind} · {model} · {what}")
        finally:
            store.close()

    return sink


def split_models(values: list[str] | None) -> list[str]:
    """--allow values: repeated and/or comma-separated."""
    return [m.strip() for v in values or [] for m in v.split(",") if m.strip()]


def serve(
    model: str | None = None,
    image_model: str | None = None,
    allow: list[str] | None = None,
    speech_model: str | None = None,
    transcribe_model: str | None = None,
) -> None:
    from mcp.server.mcpserver import MCPServer

    key = os.environ.get(API_KEY_VAR)
    tools = OpenAITools(
        root=Path.cwd(),
        request=http_request(key) if key else None,
        model=model,
        image_model=image_model,
        speech_model=speech_model,
        transcribe_model=transcribe_model,
        allowed=split_models(allow),
        on_usage=hadley_usage_sink(),
    )
    mcp = MCPServer("openai")
    allowed_note = f" Allowed models: {', '.join(tools.allowed)}." if tools.allowed else ""

    def model_note(preset: str | None) -> str:
        if preset:
            return f"(default {preset})"
        return (
            "(required: call list_models first and pick the newest model that fits the job; model "
            "names you remember are likely outdated)"
        )

    @mcp.tool(
        description=(
            "Ask an OpenAI model and get its text answer: a second opinion, a review, writing, "
            "analysis, anything. The model sees only what you send, so include all context. "
            f"`model`: an OpenAI model id {model_note(tools.model)}.{allowed_note} "
            "`instructions`: an optional system prompt. "
            "`images`: optional image paths in your working folder for the model to look at. "
            "`effort`: optional reasoning effort for reasoning models (e.g. low, medium, high). "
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
            f"(the extension picks the format: {', '.join(IMAGE_FORMATS)}). Describe the subject, "
            "style, composition and colours in `prompt`. "
            "`references`: optional image paths in your working folder to edit or build on (keep a "
            "logo, match a style, combine items); the prompt says what to change. "
            "`size`: e.g. 1024x1024, 1536x1024 (landscape), 1024x1536 (portrait) or auto. "
            "`quality`: e.g. low, medium, high or auto. "
            "`background`: transparent, opaque or auto. Newer models may accept more values. "
            "Keep files small: a .png comes back at full size (about 1 MB at 1024x1024), so for "
            "sprites, icons and web pages save as .webp (it keeps transparency) with `compression` "
            "(0-100, lower is smaller; around 80 looks the same and is many times smaller). "
            "Ask for the smallest `size` that fits and low `quality` for drafts and small sprites. "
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
        compression: int | None = None,
    ) -> str:
        return await asyncio.to_thread(
            tools.generate_image, prompt, path, size, quality, background, model, references, compression
        )

    @mcp.tool(
        description=(
            "Turn text into speech with OpenAI (voice-overs, narration, announcements) and save it to "
            f"`path` in your working folder (the extension picks the format: {', '.join(AUDIO_FORMATS)}). "
            "`voice`: a voice name from OpenAI's text-to-speech docs. "
            "`instructions`: optional, how to speak (tone, accent, pace); newer models only. "
            "`speed`: optional, 0.25 to 4. "
            f"`model`: an OpenAI speech model {model_note(tools.speech_model)}.{allowed_note} "
            "Each call costs money."
        )
    )
    async def speak(
        text: str,
        path: str,
        voice: str,
        model: str | None = None,
        instructions: str | None = None,
        speed: float | None = None,
    ) -> str:
        return await asyncio.to_thread(tools.speak, text, path, voice, model, instructions, speed)

    @mcp.tool(
        description=(
            "Transcribe an audio or video file in your working folder to text with OpenAI. "
            "`language`: optional language code, e.g. en. `prompt`: optional hints (names, terms). "
            "`response_format`: optional, e.g. json (plain text), srt or vtt (subtitles); not every "
            "model supports every format. `save_to`: optional path to save the transcript; use it "
            "for long recordings. OpenAI limits the file size (25 MB at the time of writing): split "
            "longer recordings first. "
            f"`model`: an OpenAI transcription model {model_note(tools.transcribe_model)}.{allowed_note} "
            "Each call costs money."
        )
    )
    async def transcribe(
        path: str,
        model: str | None = None,
        language: str | None = None,
        prompt: str | None = None,
        response_format: str | None = None,
        save_to: str | None = None,
    ) -> str:
        return await asyncio.to_thread(tools.transcribe, path, model, language, prompt, response_format, save_to)

    @mcp.tool(
        description=(
            "Call any other OpenAI API endpoint, for what the tools above do not cover (new kinds of "
            f"generation, files, moderation, ...). Check the endpoint in OpenAI's current docs ({DOCS}) "
            "first: what you remember may be outdated. "
            "`method`: GET or POST. `endpoint`: the path after /v1, e.g. /moderations. "
            "`body`: the JSON body (or the form fields when there are files). "
            "`files`: optional {form field: path or [paths]} from your working folder; the call is "
            "then sent as multipart form data. "
            "`save_to`: optional path for the response. Binary responses (audio, video) are always "
            "saved: to save_to, or to openai-output/. Long strings in JSON answers (base64 data) "
            "are left out of what you see. "
            f"A `model` in the body must be a current one (see list_models).{allowed_note} "
            "Calls cost money: avoid polling loops faster than every few seconds."
        )
    )
    async def call_api(
        method: str,
        endpoint: str,
        body: dict | None = None,
        files: dict[str, str | list[str]] | None = None,
        save_to: str | None = None,
    ) -> str:
        return await asyncio.to_thread(tools.call_api, method, endpoint, body, files, save_to)

    @mcp.tool(description="List the OpenAI models you can pass as `model`, newest first, with release dates.")
    async def list_models() -> str:
        return await asyncio.to_thread(tools.list_models)

    mcp.run("stdio")
