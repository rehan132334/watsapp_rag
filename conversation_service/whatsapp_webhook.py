from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
from collections import deque
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import parse_qs
from xml.sax.saxutils import escape as xml_escape

import httpx
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel

from .config import MODELS, PROJECT_ROOT
from .pipeline import ALSConversationService

load_dotenv(PROJECT_ROOT / ".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("whatsapp_webhook")

WHATSAPP_API_VERSION = os.getenv("WHATSAPP_API_VERSION", "v21.0")
WHATSAPP_VERIFY_TOKEN = os.getenv("WHATSAPP_VERIFY_TOKEN", "")
WHATSAPP_ACCESS_TOKEN = os.getenv("WHATSAPP_ACCESS_TOKEN", "")
WHATSAPP_PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "")
WHATSAPP_APP_SECRET = os.getenv("WHATSAPP_APP_SECRET", "")
WHATSAPP_INCLUDE_SOURCES = os.getenv("WHATSAPP_INCLUDE_SOURCES", "false").lower() == "true"
MAX_WHATSAPP_CHARS = 4096

TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")
TWILIO_WHATSAPP_NUMBER = os.getenv("TWILIO_WHATSAPP_NUMBER", "whatsapp:+14155238886")
TWILIO_CONTENT_SID = os.getenv("TWILIO_CONTENT_SID", "")
MAX_TWILIO_CHARS = 1600

GREENAPI_API_URL = os.getenv("GREENAPI_API_URL", "https://api.green-api.com").rstrip("/")
GREENAPI_ID_INSTANCE = os.getenv("GREENAPI_ID_INSTANCE", "")
GREENAPI_API_TOKEN_INSTANCE = os.getenv("GREENAPI_API_TOKEN_INSTANCE", "")

_service: ALSConversationService | None = None
_seen_message_ids: deque[str] = deque(maxlen=500)


class ChatRequest(BaseModel):
    session_id: str = "demo"
    query: str


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _service
    selected_model = os.getenv("GROQ_MODEL", MODELS.primary)
    logger.info("Initializing ALSConversationService (model=%s)...", selected_model)
    _service = ALSConversationService(selected_model=selected_model)
    # Warm up the local embedding model once at startup so the first message is fast.
    _service.embeddings.embed_query("warmup")
    logger.info("ALSConversationService is ready.")
    yield


app = FastAPI(title="ALS/MND WhatsApp RAG Agent", lifespan=lifespan)


def _get_service() -> ALSConversationService:
    if _service is None:
        raise HTTPException(status_code=503, detail="Service is still initializing.")
    return _service


def _verify_signature(body: bytes, signature_header: str | None) -> bool:
    if not WHATSAPP_APP_SECRET:
        return True
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = hmac.new(
        WHATSAPP_APP_SECRET.encode("utf-8"),
        body,
        hashlib.sha256,
    ).hexdigest()
    received = signature_header.split("=", 1)[1]
    return hmac.compare_digest(expected, received)


def _format_for_whatsapp(answer: str, sources: list[str]) -> str:
    # Convert standard Markdown bold (**text**) to WhatsApp bold (*text*).
    text = answer.replace("**", "*").strip()
    if WHATSAPP_INCLUDE_SOURCES and sources:
        sources_block = "\n\n*Sources:*\n" + "\n".join(sources)
        text = f"{text}{sources_block}"
    if len(text) > MAX_WHATSAPP_CHARS:
        text = text[: MAX_WHATSAPP_CHARS - 3].rstrip() + "..."
    return text


def _send_whatsapp_message(to_number: str, text: str) -> None:
    if not WHATSAPP_ACCESS_TOKEN or not WHATSAPP_PHONE_NUMBER_ID:
        logger.error("Missing WHATSAPP_ACCESS_TOKEN or WHATSAPP_PHONE_NUMBER_ID; cannot send reply.")
        return

    url = f"https://graph.facebook.com/{WHATSAPP_API_VERSION}/{WHATSAPP_PHONE_NUMBER_ID}/messages"
    headers = {
        "Authorization": f"Bearer {WHATSAPP_ACCESS_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "messaging_product": "whatsapp",
        "to": to_number,
        "type": "text",
        "text": {"body": text},
    }

    with httpx.Client(timeout=20.0) as client:
        response = client.post(url, headers=headers, json=payload)
        if response.status_code >= 400:
            logger.error("WhatsApp API error %s: %s", response.status_code, response.text)
        else:
            logger.info("Sent WhatsApp reply to %s", to_number)


def _process_and_reply(sender_phone: str, text: str) -> None:
    try:
        service = _get_service()
        result = service.ask(session_id=sender_phone, user_input=text)
        reply_text = _format_for_whatsapp(result.answer, result.sources)
        _send_whatsapp_message(sender_phone, reply_text)
    except Exception:
        logger.exception("Failed to process WhatsApp message from %s", sender_phone)
        _send_whatsapp_message(
            sender_phone,
            "Sorry, I ran into an error processing your question. Please try again shortly.",
        )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    """Local HTTP endpoint for testing the agent without WhatsApp."""
    service = _get_service()
    result = service.ask(session_id=request.session_id, user_input=request.query)
    return {
        "answer": result.answer,
        "sources": result.sources,
        "model": result.model,
        "cache_hit": result.cache_hit,
    }


@app.get("/webhook")
def verify_webhook(
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
) -> Response:
    if (
        hub_mode == "subscribe"
        and WHATSAPP_VERIFY_TOKEN
        and hub_verify_token == WHATSAPP_VERIFY_TOKEN
        and hub_challenge is not None
    ):
        return Response(content=hub_challenge, media_type="text/plain")
    raise HTTPException(status_code=403, detail="Webhook verification failed.")


@app.post("/webhook")
async def receive_webhook(request: Request, background_tasks: BackgroundTasks) -> dict[str, str]:
    raw_body = await request.body()
    if not _verify_signature(raw_body, request.headers.get("X-Hub-Signature-256")):
        raise HTTPException(status_code=403, detail="Invalid webhook signature.")

    payload = await request.json()
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for message in value.get("messages", []):
                message_id = message.get("id")
                if message_id:
                    if message_id in _seen_message_ids:
                        continue
                    _seen_message_ids.append(message_id)

                sender_phone = message.get("from")
                if not sender_phone:
                    continue

                if message.get("type") != "text":
                    background_tasks.add_task(
                        _send_whatsapp_message,
                        sender_phone,
                        "Please send a text question about ALS or motor neuron disease.",
                    )
                    continue

                text = (message.get("text") or {}).get("body", "").strip()
                if text:
                    background_tasks.add_task(_process_and_reply, sender_phone, text)

    return {"status": "received"}


def _split_text(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    remaining = text
    while len(remaining) > max_chars:
        split_at = remaining.rfind("\n", 0, max_chars)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, max_chars)
        if split_at <= 0:
            split_at = max_chars
        chunks.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def _send_twilio_message(to_whatsapp: str, text: str) -> None:
    if not TWILIO_ACCOUNT_SID or not TWILIO_AUTH_TOKEN:
        logger.error("Missing TWILIO_ACCOUNT_SID or TWILIO_AUTH_TOKEN; cannot send reply.")
        return

    url = f"https://api.twilio.com/2010-04-01/Accounts/{TWILIO_ACCOUNT_SID}/Messages.json"
    with httpx.Client(timeout=20.0, auth=(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)) as client:
        for chunk in _split_text(text, MAX_TWILIO_CHARS):
            data: dict[str, str] = {
                "From": TWILIO_WHATSAPP_NUMBER,
                "To": to_whatsapp,
            }
            if TWILIO_CONTENT_SID:
                data["ContentSid"] = TWILIO_CONTENT_SID
                data["ContentVariables"] = json.dumps({"1": chunk})
            else:
                data["Body"] = chunk

            response = client.post(url, data=data)
            if response.status_code >= 400:
                logger.error("Twilio API error %s: %s", response.status_code, response.text)
                break
            logger.info("Sent Twilio WhatsApp reply to %s", to_whatsapp)


def _process_and_reply_twilio(sender_whatsapp: str, text: str) -> None:
    session_id = sender_whatsapp.replace("whatsapp:", "") or "twilio-user"
    try:
        service = _get_service()
        result = service.ask(session_id=session_id, user_input=text)
        reply_text = _format_for_whatsapp(result.answer, result.sources)
        _send_twilio_message(sender_whatsapp, reply_text)
    except Exception:
        logger.exception("Failed to process Twilio WhatsApp message from %s", sender_whatsapp)
        _send_twilio_message(
            sender_whatsapp,
            "Sorry, I ran into an error processing your question. Please try again shortly.",
        )


@app.post("/twilio/webhook")
async def receive_twilio_webhook(request: Request, background_tasks: BackgroundTasks) -> Response:
    raw_body = (await request.body()).decode("utf-8")
    form = parse_qs(raw_body)
    sender_whatsapp = (form.get("From") or [""])[0].strip()
    body_text = (form.get("Body") or [""])[0].strip()

    if sender_whatsapp:
        if body_text:
            background_tasks.add_task(_process_and_reply_twilio, sender_whatsapp, body_text)
        else:
            background_tasks.add_task(
                _send_twilio_message,
                sender_whatsapp,
                "Please send a text question about ALS or motor neuron disease.",
            )

    return Response(content="<Response></Response>", media_type="application/xml")


def _send_greenapi_message(chat_id: str, text: str) -> None:
    if not GREENAPI_ID_INSTANCE or not GREENAPI_API_TOKEN_INSTANCE:
        logger.error("Missing GREENAPI_ID_INSTANCE or GREENAPI_API_TOKEN_INSTANCE; cannot send reply.")
        return

    url = f"{GREENAPI_API_URL}/waInstance{GREENAPI_ID_INSTANCE}/sendMessage/{GREENAPI_API_TOKEN_INSTANCE}"
    with httpx.Client(timeout=20.0) as client:
        response = client.post(url, json={"chatId": chat_id, "message": text})
        if response.status_code >= 400:
            logger.error("Green-API error %s: %s", response.status_code, response.text)
        else:
            logger.info("Sent Green-API WhatsApp reply to %s", chat_id)


def _process_and_reply_greenapi(chat_id: str, text: str) -> None:
    session_id = chat_id.split("@", 1)[0] or "greenapi-user"
    try:
        service = _get_service()
        result = service.ask(session_id=session_id, user_input=text)
        reply_text = _format_for_whatsapp(result.answer, result.sources)
        _send_greenapi_message(chat_id, reply_text)
    except Exception:
        logger.exception("Failed to process Green-API message from %s", chat_id)
        _send_greenapi_message(
            chat_id,
            "Sorry, I ran into an error processing your question. Please try again shortly.",
        )


@app.post("/greenapi/webhook")
async def receive_greenapi_webhook(request: Request, background_tasks: BackgroundTasks) -> dict[str, str]:
    payload = await request.json()
    if payload.get("typeWebhook") != "incomingMessageReceived":
        return {"status": "ignored"}

    message_id = payload.get("idMessage")
    if message_id:
        if message_id in _seen_message_ids:
            return {"status": "duplicate"}
        _seen_message_ids.append(message_id)

    sender_data = payload.get("senderData") or {}
    chat_id = str(sender_data.get("chatId", "")).strip()
    if not chat_id.endswith("@c.us"):
        return {"status": "ignored_non_private"}

    message_data = payload.get("messageData") or {}
    msg_type = message_data.get("typeMessage")
    text = ""
    if msg_type == "textMessage":
        text = str((message_data.get("textMessageData") or {}).get("textMessage", "")).strip()
    elif msg_type == "extendedTextMessage":
        text = str((message_data.get("extendedTextMessageData") or {}).get("text", "")).strip()

    if text:
        background_tasks.add_task(_process_and_reply_greenapi, chat_id, text)
    else:
        background_tasks.add_task(
            _send_greenapi_message,
            chat_id,
            "Please send a text question about ALS or motor neuron disease.",
        )

    return {"status": "received"}
