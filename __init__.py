"""no-vision-for-free — disables vision on free-tier model ids (ids ending in "free").

Applies to every model whose id ends in "free" (for example
``deepseek/deepseek-v4.1-flash-1214-free``).  Three layers, all keyed on the
model id of the running session:

1. A system prompt section, rendered only for such sessions, telling the model
   that vision is off and to ask the user for help viewing images.
2. A ``pre_tool_call`` hook that blocks ``vision_analyze`` / ``video_analyze``
   with a message telling the model to ask the user instead.
3. An ``llm_request`` middleware that replaces every image part in the outbound
   provider request with a short text placeholder, so pasted/attached images,
   browser/computer-use screenshots and MCP images never reach the model.

Escape hatch ("unless explicitly instructed"): when the user's latest message
explicitly asks for vision (e.g. "use vision on photo.png", "look at this
screenshot", "посмотри на картинку"), the tool block and the image strip are
skipped for that turn.
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any, Mapping

logger = logging.getLogger(__name__)

VISION_TOOLS = frozenset({"vision_analyze", "video_analyze"})
IMAGE_PART_TYPES = frozenset({"image", "image_url", "input_image"})
SECTION_ID = "no-vision-for-free.rule"
MAX_TRACKED_SESSIONS = 512

_lock = threading.Lock()
_session_model: dict[str, str] = {}
_explicit_vision: dict[str, bool] = {}


# --------------------------------------------------------------------------- #
# Model-id matching
# --------------------------------------------------------------------------- #
def is_free_model(model: Any) -> bool:
    """True when the model id ends in 'free' (case-insensitive)."""
    m = str(model or "").strip().lower()
    return m.endswith("free")


# --------------------------------------------------------------------------- #
# "Explicitly instructed" detection
# --------------------------------------------------------------------------- #
_NEGATION_RE = re.compile(
    r"(?:"
    r"\b(?:don'?t|do\s+not|never|not|without|no)\b[^.!?\n]{0,32}\b(?:vision|vision_analyze|video_analyze)\b"
    r"|\bno[- ]vision\b"
    r"|не\s+(?:используй|используйте|использовать|применяй|применять|включай|включать)\w*[^.!?\n]{0,24}\b(?:vision|зрени\w*|вижн\w*)"
    r"|без\s+(?:vision|зрени\w*|вижн\w*)"
    r")",
    re.IGNORECASE,
)

_EXPLICIT_RE = re.compile(
    r"(?:"
    # English
    r"\b(?:use|using|with|via|through|turn\s+on|enable)\s+(?:your\s+|the\s+)?(?:vision|vision_analyze)\b"
    r"|\bvision_analyze\b"
    r"|\bvideo_analyze\b"
    r"|\b(?:look|take\s+a\s+look|have\s+a\s+look|glance)\s+at\s+(?:this|the|that|my|these|those)?\s*"
    r"(?:image|images|picture|photo|photograph|screenshot|screen\s?shot|attachment|graph|chart|figure|frame|drawing|diagram|file)\b"
    r"|\b(?:analy[sz]e|describe|inspect|examine|view|read|check|interpret|transcribe)\s+"
    r"(?:this|the|that|my|these|those)?\s*"
    r"(?:image|images|picture|photo|photograph|screenshot|screen\s?shot|attachment|graph|chart|figure|frame|drawing|diagram)\b"
    r"|\bwhat(?:'s|\s+is|\s+are)\s+(?:in|on)\s+(?:this|the|that)\s+"
    r"(?:image|picture|photo|photograph|screenshot|screen\s?shot|chart|graph|figure|diagram)\b"
    r"|\bcan\s+you\s+(?:see|read|look\s+at)\s+(?:this|the|that|my)?\s*"
    r"(?:image|picture|photo|screenshot|chart|graph)\b"
    # Russian
    r"|\b(?:используй|используйте|использовать|примени|применить|включи|включить)\s+"
    r"(?:свой\s+|своё\s+|свое\s+|инструмент\s+)?(?:vision|вижн\w*|зрени\w*)\b"
    r"|\b(?:посмотри|посмотрите|взгляни|взгляните|глянь|погляди)\s+(?:на\s+)?"
    r"(?:эту\s+|это\s+|этот\s+|данную\s+|данное\s+|данный\s+|мою\s+|мой\s+)?"
    r"(?:картинк\w*|изображени\w*|фото|скриншот\w*|снимок|снимк\w*|график\w*|рисун\w*|схем\w*|файл\w*)"
    r"|\b(?:опиши|опишите|проанализируй|проанализируйте|разбери|рассмотри|рассмотрите|прочитай|прочитайте|распознай|проверь)\s+"
    r"(?:эту\s+|это\s+|этот\s+|данную\s+|данное\s+|данный\s+)?"
    r"(?:картинк\w*|изображени\w*|фото|скриншот\w*|снимок|снимк\w*|график\w*|рисун\w*|схем\w*)"
    r"|\bчто\s+(?:на|изображено\s+на)\s+(?:этой\s+|этом\s+)?"
    r"(?:картинке|изображении|фото|скриншоте|снимке)\b"
    r")",
    re.IGNORECASE,
)


def _as_text(value: Any) -> str:
    """Flatten a user message (str, or a list/dict of content parts) to plain text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        for key in ("text", "content", "value"):
            if key in value:
                return _as_text(value[key])
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(_as_text(v) for v in value)
    return str(value)


def is_explicit_vision_request(message: Any) -> bool:
    """True when the user's message explicitly asks the agent to use vision."""
    text = _as_text(message)
    if not text.strip():
        return False
    if _NEGATION_RE.search(text):
        return False
    return bool(_EXPLICIT_RE.search(text))


# --------------------------------------------------------------------------- #
# Prompt / messages helpers
# --------------------------------------------------------------------------- #
def _block_message(model: str) -> str:
    return (
        "BLOCKED by the no-vision-for-free plugin: the active model "
        f"`{model}` ends in 'free', so vision is disabled for it. Do not call "
        "vision_analyze or video_analyze again. Reply to the user instead: give them the "
        "image's file path or reference, say in one line that vision is switched off for "
        "this model, and ask them to describe the image, paste the text it contains, or "
        "answer your specific questions about it. If the user explicitly asked you to look "
        "at it, tell them to repeat the request with an explicit phrase such as "
        "'use vision on <file>' in their next message."
    )


def _placeholder(model: str) -> str:
    return (
        f"[image omitted: vision is disabled for free-tier model '{model}'. "
        "Do not inspect the image - ask the user to describe it or paste its text.]"
    )


def _prompt_section(session_info: Mapping[str, Any]) -> str:
    """System prompt section, rendered only when the session model ends in 'free'."""
    model = str(session_info.get("model") or "")
    session_id = str(session_info.get("session_id") or "")
    if session_id and model:
        _remember_model(session_id, model)
    if not is_free_model(model):
        return ""
    return (
        "## Vision is disabled for this model\n\n"
        f"The active model id ends in `free` (`{model}`), and the operator's standing rule for "
        "free-tier model ids is that they do not use vision. Do not call `vision_analyze` or "
        "`video_analyze`, and do not rely on image content: any image sent with a request "
        "(pasted, attached, a browser or computer-use screenshot, an MCP image) is replaced by "
        "a short text placeholder before the request reaches you, and a vision tool call is "
        "refused.\n\n"
        "When the user asks about an image, screenshot, photo, chart, diagram or video, do not "
        "try to inspect it. Reply briefly: give the file path or reference, say that vision is "
        "switched off for free-tier models, and ask the user to help view it - describe what it "
        "shows, paste the text it contains, or answer your specific questions about it (for "
        "example \"what does the title bar say?\"). Ask targeted questions to get exactly the "
        "detail you need.\n\n"
        "Exception: if the user explicitly instructs you to use vision for this turn (for "
        "example \"use vision on <file>\" or \"look at this screenshot\"), the block is lifted "
        "for that turn and you may call `vision_analyze`."
    )


def _strip_images_from_parts(content: list, placeholder: str) -> tuple[list, bool]:
    changed = False
    out: list = []
    for part in content:
        if isinstance(part, dict) and (
            part.get("type") in IMAGE_PART_TYPES or "image_url" in part
        ):
            out.append({"type": "text", "text": placeholder})
            changed = True
        else:
            out.append(part)
    return out, changed


def strip_images_from_request(request: dict, placeholder: str) -> bool:
    """Replace image parts in request['messages'] / request['input'] with a text placeholder."""
    changed = False
    for key in ("messages", "input"):
        seq = request.get(key)
        if not isinstance(seq, list):
            continue
        for item in seq:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if isinstance(content, list):
                new_content, ch = _strip_images_from_parts(content, placeholder)
                if ch:
                    item["content"] = new_content
                    changed = True
            # Nested list-of-parts under other keys (defensive; same part contract).
            for sub_key in ("output", "parts"):
                sub = item.get(sub_key)
                if isinstance(sub, list):
                    new_sub, ch = _strip_images_from_parts(sub, placeholder)
                    if ch:
                        item[sub_key] = new_sub
                        changed = True
    return changed


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
def _remember_model(session_id: str, model: str) -> None:
    with _lock:
        _session_model[session_id] = model
        if len(_session_model) > MAX_TRACKED_SESSIONS:
            for old in list(_session_model)[: len(_session_model) - MAX_TRACKED_SESSIONS]:
                _session_model.pop(old, None)
                _explicit_vision.pop(old, None)


def _remember_explicit(session_id: str, explicit: bool) -> None:
    with _lock:
        _explicit_vision[session_id] = bool(explicit)
        if len(_explicit_vision) > MAX_TRACKED_SESSIONS:
            for old in list(_explicit_vision)[: len(_explicit_vision) - MAX_TRACKED_SESSIONS]:
                _explicit_vision.pop(old, None)


# --------------------------------------------------------------------------- #
# Hook callbacks
# --------------------------------------------------------------------------- #
def _on_pre_llm_call(session_id: str = "", model: str = "", user_message: Any = None, **kwargs: Any):
    """Once per turn, before the loop: remember the session's model and whether this turn
    explicitly asks for vision."""
    sid = str(session_id or "")
    m = str(model or "")
    if sid and m:
        _remember_model(sid, m)
        _remember_explicit(sid, is_free_model(m) and is_explicit_vision_request(user_message))
    return None


def _on_pre_tool_call(tool_name: str = "", args: Any = None, session_id: str = "", **kwargs: Any):
    """Refuse vision tools on free-tier model ids (unless the user asked explicitly)."""
    if tool_name not in VISION_TOOLS:
        return None
    sid = str(session_id or "")
    model = str(kwargs.get("model") or "")
    with _lock:
        if not model:
            model = _session_model.get(sid, "")
        explicit = bool(_explicit_vision.get(sid, False))
    if not is_free_model(model) or explicit:
        return None
    logger.info("no-vision-for-free: blocked %s for model %s (session %s)", tool_name, model, sid)
    return {"action": "block", "message": _block_message(model)}


def _on_llm_request(request: Any = None, model: str = "", session_id: str = "", **kwargs: Any):
    """Strip image parts from outbound requests for free-tier model ids."""
    if not isinstance(request, dict):
        return None
    m = str(model or "")
    if not is_free_model(m):
        return None
    sid = str(session_id or "")
    with _lock:
        explicit = bool(_explicit_vision.get(sid, False))
    if explicit:
        return None
    if not strip_images_from_request(request, _placeholder(m)):
        return None
    return {
        "request": request,
        "source": "no-vision-for-free",
        "reason": f"image parts replaced with a placeholder: vision disabled for free-tier model {m}",
    }


def register(ctx: Any) -> None:
    ctx.register_hook("pre_llm_call", _on_pre_llm_call)
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_middleware("llm_request", _on_llm_request)
    try:
        ctx.register_system_prompt_section(
            SECTION_ID, _prompt_section, position="after_memory", max_chars=2000
        )
    except Exception:
        logger.warning("no-vision-for-free: could not register the system prompt section", exc_info=True)
