"""Cookie-authenticated public conversations without registration or shared IDs.

Only this boundary converts an opaque visitor credential into a trusted user
principal. Existing chat/history services keep their owner, key, and coordinator
checks. A numeric conversation ID or a model-provided identity grants no access.
"""

import asyncio
import json
import logging
import re
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterator
from contextlib import aclosing, contextmanager
from datetime import timedelta
from time import perf_counter
from typing import Annotated, Any, Literal, TypedDict, cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db
from app.api.deps.private_response import PrivateAPIRoute
from app.api.v1 import chat as chat_api
from app.api.v1 import feedback as feedback_api
from app.api.v1.openapi import make_error_responses
from app.config.settings import settings
from app.core.exceptions import ConflictError, NotFoundError, ValidationError
from app.models.database.message import Message
from app.models.enums.message import MessageRole
from app.models.schemas.commerce import (
    CatalogBlock,
    CommerceView,
    PaymentBlock,
    ReturnRequest,
    SupplyScope,
)
from app.models.schemas.feedback import FeedbackCreate, FeedbackResponse
from app.models.schemas.session_key import SessionKey
from app.services.chat.chat_service import ChatService
from app.services.chat.coordination import (
    ConversationAccessError,
    ConversationBusyError,
    CoordinationUnavailableError,
    HumanHandlingError,
    SessionCoordinator,
    get_session_coordinator,
)
from app.services.chat.persistence import ChatMessagePersister
from app.services.chat.session_identity import ConversationChangedError, require_session_key
from app.services.commerce import create_commerce_port
from app.services.commerce.conversation import (
    CommerceConversation,
    CommerceReply,
    CommerceRouteDecision,
)
from app.services.commerce.external_port import ExternalCommercePort
from app.services.commerce.order_actions import OrderAssistanceAction, blocked_approval_view
from app.services.commerce.policy_applicability import require_supported_cart
from app.services.commerce.port import ProviderRejected, ProviderUnknown
from app.services.commerce.service import PurchaseService
from app.services.commerce.supply import supply_scope
from app.services.commerce.turn_plan import TurnPlan, split_order_read
from app.services.dialogue.tools import valid_order_id_token
from app.services.guest_identity import (
    GuestAuthenticationError,
    GuestIdentityService,
    GuestIdentityUnavailableError,
    GuestPrincipal,
)
from app.services.intent.guest_funnel import get_guest_intent_funnel
from app.services.observability.trace_events import TraceEvent, TraceSequence
from app.services.session_service import SessionService

COOKIE_NAME = "rag_guest_session"
logger = logging.getLogger(__name__)


def _pipeline_trace(started: float, status: str, detail: dict[str, object]) -> str:
    return chat_api._sse_trace_frame(
        TraceEvent(
            stage="cs.pipeline",
            status=status,
            ms=(perf_counter() - started) * 1000,
            detail=detail,
        )
    )


def _shopping_stage_timeline(events: list[TraceEvent]) -> str:
    """JSON-safe duration summary for a timed-out shopping turn.

    Router reasons and model prose stay out of server logs; only stable stage
    ids, timing, and bounded technical detail (step/tool/error type) remain.
    """
    timeline: list[dict[str, object]] = []
    for event in events:
        if event.ms is None:
            continue
        item: dict[str, object] = {
            "stage": event.stage,
            "status": event.status,
            "ms": round(event.ms, 1),
        }
        for key in ("step", "tool", "error_type"):
            if key in event.detail:
                item[key] = event.detail[key]
        timeline.append(item)
    return json.dumps(timeline, ensure_ascii=False, separators=(",", ":"))


router = APIRouter(prefix="/guest", tags=["public visitor"], route_class=PrivateAPIRoute)


_error_responses = make_error_responses(
    {
        401: "Visitor cookie missing or expired — bootstrap a new session",
        403: "Same-origin browser check failed (missing visitor header or disallowed Origin)",
        404: "Conversation or purchase not found for this visitor",
        409: "Conversation or purchase state changed — explicitly refresh before continuing",
        422: "Malformed input",
        423: "Human support is handling this conversation",
        429: "Chat budget exhausted — retry after the window",
        503: "Identity, coordination, or commerce provider temporarily unavailable",
    }
)


class GuestBootstrapRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{}]})


class Impressions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku_ids: list[Annotated[str, Field(min_length=1, max_length=64)]] = Field(
        min_length=1, max_length=5
    )


class SearchImpressions(Impressions):
    message_id: int = Field(gt=0, strict=True)


class GuestApprovalAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["confirm_order", "confirm_payment"]
    purchase_id: SessionKey
    purchase_version: int = Field(ge=0, strict=True)
    generation: int = Field(ge=0, strict=True)
    quote_hash: str = Field(min_length=1, max_length=128)
    total_minor: int = Field(ge=0, strict=True)
    currency: Literal["CNY"]


class GuestShoppingAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["preview_single"]
    purchase_id: SessionKey
    version: int = Field(ge=0, strict=True)
    message_id: int = Field(gt=0, strict=True)
    sku_id: str = Field(min_length=1, max_length=64)
    quantity: int = Field(ge=1, le=50, strict=True)


class GuestRestoreCandidatesAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["restore_candidates"]
    purchase_id: SessionKey
    version: int = Field(ge=0, strict=True)
    message_id: int = Field(gt=0, strict=True)


class GuestCompareAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["compare_items"]
    purchase_id: SessionKey
    version: int = Field(ge=0, strict=True)
    message_id: int = Field(gt=0, strict=True)
    sku_ids: list[Annotated[str, Field(min_length=1, max_length=64)]] = Field(
        min_length=2, max_length=3
    )

    @model_validator(mode="after")
    def unique_skus(self) -> "GuestCompareAction":
        if len(set(self.sku_ids)) != len(self.sku_ids):
            raise ValueError("Choose different products")
        return self


class GuestReplacementPreviewAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["preview_replacement"]
    purchase_id: SessionKey
    version: int = Field(ge=0, strict=True)
    message_id: int = Field(gt=0, strict=True)
    old_sku_id: str = Field(min_length=1, max_length=64)
    new_sku_id: str = Field(min_length=1, max_length=64)
    quantity: int = Field(ge=1, le=50, strict=True)


class GuestReplacementApplyAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["apply_replacement"]
    purchase_id: SessionKey
    version: int = Field(ge=0, strict=True)
    message_id: int = Field(gt=0, strict=True)


class GuestBundleReplacementAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["preview_bundle_replacement"]
    purchase_id: SessionKey
    version: int = Field(ge=0, strict=True)
    message_id: int = Field(gt=0, strict=True)
    old_sku_id: str = Field(min_length=1, max_length=64)
    new_sku_id: str = Field(min_length=1, max_length=64)
    quantity: int = Field(ge=1, le=50, strict=True)
    bundle_index: int = Field(ge=0, le=2, strict=True)


class GuestClearCartAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["clear_cart"]
    purchase_id: SessionKey
    version: int = Field(ge=0, strict=True)


class GuestCartLineAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["edit_cart_line"]
    purchase_id: SessionKey
    version: int = Field(ge=0, strict=True)
    sku_id: str = Field(min_length=1, max_length=64)
    quantity: int = Field(ge=0, le=50, strict=True)


class GuestBundleAddAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["add_bundle"]
    purchase_id: SessionKey
    version: int = Field(ge=0, strict=True)
    message_id: int = Field(gt=0, strict=True)
    bundle_index: int = Field(ge=0, le=2, strict=True)


class AdviceChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku_id: str = Field(min_length=1, max_length=64)
    quantity: int = Field(ge=1, le=50, strict=True)


class GuestAdvicePreviewAction(BaseModel):
    """A visitor requests an estimate. Only the saved advice supplies prices and scope."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["preview_advice"]
    message_id: int = Field(gt=0, strict=True)
    bundle_index: int = Field(ge=0, le=2, strict=True)
    lines: list[AdviceChoice] = Field(min_length=1, max_length=4)


class GuestChatRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "message": "Where is my order? Timeline and current status.",
                    "session_id": 317,
                    "expected_session_key": "11111111-1111-4111-8111-111111111111",
                    "include_citations": True,
                }
            ]
        },
    )

    message: str = Field(min_length=1, max_length=8000)
    supply_scope: SupplyScope = "mixed"
    session_id: int = Field(gt=0, le=2_147_483_647, strict=True)
    expected_session_key: SessionKey
    max_tokens: int | None = Field(None, gt=0, le=4096)
    include_citations: bool = False
    include_completion: bool = False
    approval_action: GuestApprovalAction | None = None
    shopping_action: (
        GuestShoppingAction
        | GuestRestoreCandidatesAction
        | GuestCompareAction
        | GuestReplacementPreviewAction
        | GuestReplacementApplyAction
        | GuestBundleReplacementAction
        | GuestBundleAddAction
        | GuestAdvicePreviewAction
        | GuestCartLineAction
        | GuestClearCartAction
        | None
    ) = None
    order_action: OrderAssistanceAction | None = None

    @model_validator(mode="after")
    def one_structured_action(self) -> "GuestChatRequest":
        if (
            sum(
                item is not None
                for item in (self.approval_action, self.shopping_action, self.order_action)
            )
            > 1
        ):
            raise ValueError("Only one action may be submitted")
        return self

    def chat_request(self) -> chat_api.ChatRequest:
        return chat_api.ChatRequest(
            **self.model_dump(
                exclude={"approval_action", "shopping_action", "order_action", "supply_scope"}
            )
        )


class _CommerceOptions(TypedDict, total=False):
    turn_plan: TurnPlan
    refund_scope: str
    price_watch_only: bool
    capability_overview_only: bool
    order_list_only: bool
    policy_topic: str
    policy_topics: tuple[str, ...]
    guidance: str
    approval_action: dict[str, Any]
    shopping_action: dict[str, Any]
    order_action: OrderAssistanceAction
    policy_question: str | None
    policy_requirement: str | None
    policy_answer: Callable[[str], Awaitable[tuple[str, list[dict[str, Any]]]]]
    policy_relation: str


async def _plan_turn(
    body: GuestChatRequest,
    commerce: CommerceConversation,
    owner: int,
    pending: Callable[[], Awaitable[bool]],
) -> TurnPlan:
    if body.approval_action or body.shopping_action or body.order_action:
        return TurnPlan(
            CommerceRouteDecision(route="shopping", confidence=1.0, reason="explicit card action"),
            body.message,
        )
    primary, order_read = split_order_read(body.message)
    decision = await commerce.route(
        owner, primary, session_id=body.session_id, support_task_pending=pending
    )
    # A pending support task still owns the full message. A subtask cannot
    # preempt it or turn the support lane into a transaction.
    if decision.route == "support":
        return TurnPlan(decision, body.message)
    return TurnPlan(decision, primary, order_read)


def _commerce_options(
    body: GuestChatRequest,
    plan: TurnPlan,
    answer_policy: Callable[[str], Awaitable[tuple[str, list[dict[str, Any]]]]],
) -> _CommerceOptions:
    """Forward identical action and policy inputs on HTTP and SSE."""
    options: _CommerceOptions = {}
    decision = plan.decision
    if plan.order_read or decision.catalog is not None or decision.purpose_advice:
        options["turn_plan"] = plan
    if decision.refund_scope:
        options["refund_scope"] = decision.refund_scope
    if decision.price_watch_only:
        options["price_watch_only"] = True
    if decision.capability_overview_only:
        options["capability_overview_only"] = True
    if decision.order_list_only:
        options["order_list_only"] = True
    if decision.guidance:
        options["guidance"] = decision.guidance
    if decision.policy_topic:
        options["policy_topic"] = decision.policy_topic
    if decision.policy_topics:
        options["policy_topics"] = decision.policy_topics
    if body.approval_action:
        options["approval_action"] = body.approval_action.model_dump()
    if body.shopping_action:
        options["shopping_action"] = body.shopping_action.model_dump()
    if body.order_action:
        options["order_action"] = body.order_action
        options["policy_answer"] = answer_policy
    if decision.route == "mixed":
        options["policy_question"] = decision.policy_question
        if decision.policy_requirement:
            options["policy_requirement"] = decision.policy_requirement
        options["policy_relation"] = decision.policy_relation
        options["policy_answer"] = answer_policy
    return options


def get_guest_chat_service(
    coordinator: Annotated[SessionCoordinator, Depends(get_session_coordinator)],
) -> ChatService:
    try:
        return chat_api.get_chat_service()
    except HTTPException as exc:
        if exc.status_code != 503:
            raise
    # Ordinary guest history remains readable while the chat graph is unavailable.
    # Shopping deliberately does not fall back: without a tool-calling LLM it
    # must report unavailable rather than route or parse user semantics mechanically.
    return ChatService(
        graph=None,
        coordinator=coordinator,
        persister=ChatMessagePersister(coordinator.sessions),
    )


def get_guest_purchase_service() -> PurchaseService:
    from app.api.database import async_session_maker

    # Explicit composition from settings: mock stays local, external is the
    # HTTP provider. An unreachable external provider surfaces as an explicit
    # error (ProviderUnknown) — never as a silent local commerce fallback.
    return PurchaseService(async_session_maker, create_commerce_port(async_session_maker))


def get_guest_commerce_conversation(
    purchases: Annotated[PurchaseService, Depends(get_guest_purchase_service)],
    coordinator: Annotated[SessionCoordinator, Depends(get_session_coordinator)],
    chat_service: Annotated[ChatService, Depends(get_guest_chat_service)],
) -> CommerceConversation:
    from app.api.database import async_session_maker
    from app.services.commerce.coverage import SqlCommerceCoverageRecorder
    from app.services.commerce.taxonomy import CommerceTaxonomyRegistry

    taxonomy_registry = CommerceTaxonomyRegistry(async_session_maker)
    return CommerceConversation(
        purchases,
        coordinator,
        chat_service.persister or ChatMessagePersister(coordinator.sessions),
        provider=chat_service.llm_service,
        intent_funnel=get_guest_intent_funnel(),
        commerce_graph_service=getattr(chat_service, "commerce_graph_service", None),
        coverage_recorder=SqlCommerceCoverageRecorder(taxonomy_registry),
    )


@contextmanager
def commerce_errors() -> Iterator[None]:
    try:
        yield
    except (NotFoundError, ConversationAccessError) as exc:
        raise HTTPException(404, "Purchase or conversation not found") from exc
    except (
        ConflictError,
        ConversationBusyError,
        ConversationChangedError,
        ProviderRejected,
    ) as exc:
        raise HTTPException(
            409, "Purchase conditions changed; explicitly refresh before continuing"
        ) from exc
    except HumanHandlingError as exc:
        raise HTTPException(423, "Human support is handling this conversation") from exc
    except CoordinationUnavailableError as exc:
        raise HTTPException(503, "Conversation coordination is unavailable") from exc
    except ValidationError as exc:
        raise HTTPException(422, "Invalid mock purchase input") from exc
    except ProviderUnknown as exc:
        # The provider may have committed the write; the result stays unconfirmed
        # and no local substitute answers for it.
        raise HTTPException(
            503, "Shopping provider did not confirm the result; retry the same request"
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(503, "Shopping agent is temporarily unavailable") from exc
    except SQLAlchemyError as exc:
        raise HTTPException(503, "Mock purchases are temporarily unavailable") from exc


def validate_guest_browser_request(request: Request) -> None:
    """Cookie writes require a same-origin/allowlisted fetch, not an HTML form."""
    if request.headers.get("x-rag-guest") != "1":
        raise HTTPException(403, "A public visitor request header is required")
    origin = request.headers.get("origin")
    own_origin = str(request.base_url).rstrip("/")
    allowed = {str(value).rstrip("/") for value in settings.CORS_ORIGINS}
    if origin is not None and origin.rstrip("/") not in allowed | {own_origin}:
        raise HTTPException(403, "Visitor request origin is not allowed")
    if request.method not in {"GET", "HEAD"} and origin is None:
        raise HTTPException(403, "Visitor writes require an Origin header")


def get_guest_identity_service() -> GuestIdentityService:
    from app.api.database import async_session_maker

    return GuestIdentityService(
        async_session_maker, ttl=timedelta(seconds=settings.GUEST_SESSION_TTL_SECONDS)
    )


async def get_guest_principal(
    request: Request,
    service: Annotated[GuestIdentityService, Depends(get_guest_identity_service)],
) -> GuestPrincipal:
    validate_guest_browser_request(request)
    try:
        return await service.authenticate(
            request.cookies.get(getattr(request.app.state, "guest_cookie", COOKIE_NAME))
        )
    except GuestAuthenticationError as exc:
        raise HTTPException(
            401, "Anonymous session expired; explicitly start a new session"
        ) from exc
    except (GuestIdentityUnavailableError, SQLAlchemyError) as exc:
        raise HTTPException(503, "Anonymous sessions are temporarily unavailable") from exc


async def require_guest_conversation(
    principal: GuestPrincipal,
    session_service: SessionService,
    session_id: int,
    expected_session_key: str,
) -> None:
    """The guest boundary never inherits the legacy shared-Demo exception."""
    try:
        row = await session_service.get_session_by_id(session_id, principal.user.id)
        if not row.is_private:
            raise NotFoundError("Session")
        require_session_key(row.session_key, expected_session_key, required=True)
    except NotFoundError as exc:
        raise HTTPException(404, "Session not found") from exc
    except ConversationChangedError as exc:
        raise HTTPException(409, "Conversation changed; explicitly reopen it") from exc


# Words that resolve a staged irreversible action. Only these claim the
# turn while a confirmation waits; anything else routes freely.
_CONFIRM_WORDS = frozenset(
    {"确认", "是", "是的", "好的", "确定", "继续", "yes", "y", "ok", "confirm", "continue"}
)
_CANCEL_WORDS = frozenset({"取消", "不退了", "不用了", "no", "n", "cancel"})
_SHOPPING_CUES = (
    "买",
    "购物",
    "下单",
    "想看",
    "有没有",
    "推荐",
    "找一款",
    "多少钱",
    "价格",
    "来一个",
    "看一下",
    "搜",
    "看看",
    "browse",
    "buy",
    "shop",
    "search",
    "looking for",
)
# A reason slot is a phrase, not a question and not smalltalk. These
# markers read as something other than "here is the reason you asked for".
_NOT_A_REASON = re.compile(
    r"(吗[?？]?$|[?？]$|什么|怎么|如何|为什么|哪个|哪些|几|多少|讲个|笑话|你好|您好|"
    r"再见|谢谢|为什么|可不可以|能不能|可不可以|有没有)"
)
_REASON_MAX_CHARS = 30


def text_is_confirmation_word(message: str) -> bool:
    text = (message or "").strip().lower()
    return text in _CONFIRM_WORDS or text in _CANCEL_WORDS


def _answers_slot(slot: str, message: str) -> bool:
    """True when the message has the shape of the slot being asked for.

    Slot-shape is the only reliable signal that a turn is answering the
    assistant's question: length is not (Chinese smalltalk and questions
    are short too), and shopping cues alone are not (a reason may name a
    product). Per slot: an order id is a token; a reason is a short
    declarative phrase with no question, smalltalk or shopping marker.
    """
    text = (message or "").strip()
    if not text:
        return False
    if slot in {"order_id", "order_number", "tracking_number", "shipment_id"}:
        return valid_order_id_token(text)
    if slot in {"reason", "category", "description"}:
        if len(text) > _REASON_MAX_CHARS:
            return False
        if _NOT_A_REASON.search(text):
            return False
        return not any(cue in text.lower() for cue in _SHOPPING_CUES)
    # Unknown slot: require the strictest shape, an id-like token.
    return valid_order_id_token(text)


def support_task_pending(
    chat_service: ChatService,
    coordinator: SessionCoordinator,
    session_id: int,
    message: str,
) -> Callable[[], Awaitable[bool]]:
    """Reader telling the commerce router whether this turn answers a
    pending support task.

    Two conditions, both required: the dialogue graph holds a task (slots
    being collected, an irreversible action staged for confirmation, a
    read-only status check proposed, or a task suspended on the switch
    stack), AND the message reads as an answer to the assistant's own
    question (``looks_like_support_answer``). A suspended frame alone does
    not pin the visitor to support: a shopping intent routes to shopping.
    Best-effort: a graph-less service or a checkpoint read failure reports
    False, leaving routing exactly as before.
    """

    async def _pending() -> bool:
        if chat_service.graph is None:
            return False
        state = await coordinator.state(session_id)
        snapshot = await chat_service.graph.aget_state(
            {"configurable": {"thread_id": state.thread_id(session_id)}}
        )
        values = snapshot.values if isinstance(snapshot.values, dict) else {}
        staged = (
            values.get("pending_confirmation") is not None
            or values.get("pending_admission_request") is not None
        )
        collecting = bool(values.get("pending_slots"))
        # A suspended frame on the switch stack deliberately does NOT
        # count: the assistant already told the visitor the task can be
        # resumed any time, so the next turn routes freely.
        if staged:
            # A staged irreversible action claims ONLY the words that
            # resolve it (confirm / cancel). Anything else routes freely:
            # "白色2个" may be the shopping agent's own question being
            # answered while the refund waits, and must not be pulled
            # into support.
            return text_is_confirmation_word(message)
        if collecting:
            # Slots are being asked for right now: the turn stays with
            # support only if it has the SHAPE of a slot being asked for
            # ("ORD1001" for order_id, "质量问题" for reason). Anything
            # else — smalltalk, a question, a shopping intent — routes.
            pending = list(values.get("pending_slots") or [])
            # Slots are asked for in order: only the first missing slot is
            # the open question. "物流到哪了" does not answer an order-id
            # prompt even though it has the shape of a reason.
            return bool(pending) and _answers_slot(pending[0], message)
        # Only a suspended frame: the assistant already said the task can
        # be resumed "any time"; the visitor is free to shop. Never pin.
        return False

    return _pending


@router.post(
    "/bootstrap",
    summary="Start an anonymous visitor session",
    responses=_error_responses(403, 503),
)
async def bootstrap(
    _body: GuestBootstrapRequest,
    request: Request,
    response: Response,
    service: Annotated[GuestIdentityService, Depends(get_guest_identity_service)],
) -> dict[str, object]:
    validate_guest_browser_request(request)
    try:
        issued = await service.bootstrap(
            request.cookies.get(getattr(request.app.state, "guest_cookie", COOKIE_NAME))
        )
    except (GuestIdentityUnavailableError, SQLAlchemyError) as exc:
        raise HTTPException(503, "Anonymous sessions are temporarily unavailable") from exc
    if issued.token_to_set is not None:
        # Deliberately a session cookie. Server expiry remains authoritative,
        # including when a browser restores cookies after a session restore.
        response.set_cookie(
            getattr(request.app.state, "guest_cookie", COOKIE_NAME),
            issued.token_to_set,
            httponly=True,
            secure=settings.GUEST_COOKIE_SECURE,
            samesite="lax",
            path="/",
        )
    return {
        "visitor_id": issued.principal.visitor_id,
        "expires_at": issued.principal.expires_at.isoformat(),
        "session": {"id": issued.session.id, "session_key": issued.session.session_key},
    }


@router.post(
    "/chat",
    response_model=chat_api.ChatResponse,
    summary="Send a visitor chat turn (support or shopping)",
    responses=_error_responses(401, 403, 404, 409, 422, 423, 429, 503),
)
async def chat(
    body: GuestChatRequest,
    request: Request,
    principal: Annotated[GuestPrincipal, Depends(get_guest_principal)],
    chat_service: Annotated[ChatService, Depends(get_guest_chat_service)],
    session_service: Annotated[SessionService, Depends(chat_api.get_session_service)],
    commerce: Annotated[CommerceConversation, Depends(get_guest_commerce_conversation)],
    coordinator: Annotated[SessionCoordinator, Depends(get_session_coordinator)],
) -> chat_api.ChatResponse:
    await require_guest_conversation(
        principal, session_service, body.session_id, body.expected_session_key
    )
    with commerce_errors():
        plan = await _plan_turn(
            body,
            commerce,
            principal.user.id,
            support_task_pending(chat_service, coordinator, body.session_id, body.message),
        )
        routing_decision = plan.decision
        if routing_decision.route in {"shopping", "mixed"}:
            await chat_api._enforce_chat_rate_limit(request)

            async def answer_policy(question: str) -> tuple[str, list[dict[str, Any]]]:
                return await chat_service.answer_policy_question(
                    question, body.session_id, principal.user.id
                )

            with supply_scope(body.supply_scope):
                reply = await commerce.respond(
                    principal.user.id,
                    body.session_id,
                    body.expected_session_key,
                    body.message,
                    **_commerce_options(body, plan, answer_policy),
                )
            return chat_api.ChatResponse(
                content=reply.content,
                session_id=body.session_id,
                session_key=body.expected_session_key,
                intent="shopping",
                metadata={"commerce_mode": "mock"},
                ui=reply.ui.model_dump(mode="json") if reply.ui else None,
                message_id=reply.receipt.message_id if reply.receipt else None,
                status=reply.receipt.status if reply.receipt else None,
                citations=reply.citations,
                recent_orders=chat_api.order_links(getattr(reply, "recent_orders", None)),
            )
    request.state.guest_support = True
    return await chat_api.chat(
        body.chat_request(),
        request,
        current_user=principal.user,
        chat_service=chat_service,
        session_service=session_service,
    )


@router.post(
    "/chat/stream",
    summary="Stream a visitor chat turn",
    responses=_error_responses(401, 403, 404, 409, 422, 423, 429, 503),
)
async def chat_stream(
    body: GuestChatRequest,
    request: Request,
    principal: Annotated[GuestPrincipal, Depends(get_guest_principal)],
    chat_service: Annotated[ChatService, Depends(get_guest_chat_service)],
    session_service: Annotated[SessionService, Depends(chat_api.get_session_service)],
    commerce: Annotated[CommerceConversation, Depends(get_guest_commerce_conversation)],
    coordinator: Annotated[SessionCoordinator, Depends(get_session_coordinator)],
) -> StreamingResponse:
    await require_guest_conversation(
        principal, session_service, body.session_id, body.expected_session_key
    )
    pending_reader = support_task_pending(chat_service, coordinator, body.session_id, body.message)

    async def generate() -> AsyncIterator[str]:
        pipeline_started = perf_counter()
        timeline: list[TraceEvent] = []
        yield chat_api._sse_trace_frame(
            TraceEvent(stage="cs.pipeline", status="start", detail={"path": "guest"})
        )

        router_started = perf_counter()
        router_source = (
            "approval_action"
            if body.approval_action
            else "shopping_action"
            if body.shopping_action
            else "order_action"
            if body.order_action
            else "provider"
        )
        yield chat_api._sse_trace_frame(
            TraceEvent(stage="cs.intent", status="start", detail={"router": router_source})
        )
        try:
            with commerce_errors():
                plan = await _plan_turn(body, commerce, principal.user.id, pending_reader)
                decision = plan.decision
        except HTTPException as exc:
            yield chat_api._sse_trace_frame(
                TraceEvent(
                    stage="cs.intent",
                    status="error",
                    ms=(perf_counter() - router_started) * 1000,
                    detail={"error_type": type(exc).__name__},
                )
            )
            yield chat_api._sse_trace_frame(
                TraceEvent(
                    stage="cs.pipeline",
                    status="error",
                    ms=(perf_counter() - pipeline_started) * 1000,
                    detail={"error_type": type(exc).__name__},
                )
            )
            yield "data: [STREAM_ERROR]\n\n"
            return
        except Exception as exc:
            logger.warning("Public stream router failed (%s)", type(exc).__name__, exc_info=True)
            yield chat_api._sse_trace_frame(
                TraceEvent(
                    stage="cs.intent",
                    status="error",
                    ms=(perf_counter() - router_started) * 1000,
                    detail={"error_type": type(exc).__name__},
                )
            )
            yield chat_api._sse_trace_frame(
                TraceEvent(
                    stage="cs.pipeline",
                    status="error",
                    ms=(perf_counter() - pipeline_started) * 1000,
                    detail={"error_type": type(exc).__name__},
                )
            )
            yield "data: [STREAM_ERROR]\n\n"
            return

        route = decision.route
        if decision.fallback:
            router_source = "rule_fallback"
        elif decision.layer:
            router_source = decision.layer
        yield chat_api._sse_trace_frame(
            TraceEvent(
                stage="cs.intent",
                status="detail",
                detail={
                    "intent": route,
                    "confidence": decision.confidence,
                    "router": router_source,
                    "reason": decision.reason,
                    "tasks": list(plan.steps),
                },
            )
        )
        yield chat_api._sse_trace_frame(
            TraceEvent(
                stage="cs.intent",
                status="end",
                ms=(perf_counter() - router_started) * 1000,
                detail={"intent": route, "router": router_source},
            )
        )
        timeline.append(
            TraceEvent(
                stage="cs.intent",
                status="end",
                ms=(perf_counter() - router_started) * 1000,
                detail={"intent": route, "router": router_source},
            )
        )

        shopping = route in {"shopping", "mixed"}

        if not shopping:
            try:
                request.state.guest_support = True
                support_response = await chat_api.chat_stream(
                    body.chat_request(),
                    request,
                    current_user=principal.user,
                    chat_service=chat_service,
                    session_service=session_service,
                )
            except Exception as exc:
                if not isinstance(exc, HTTPException):
                    logger.warning("Public support stream failed (%s)", type(exc).__name__)
                yield _pipeline_trace(pipeline_started, "error", {"error_type": type(exc).__name__})
                yield "data: [STREAM_ERROR]\n\ndata: [DONE]\n\n"
                return

            saw_done = False
            support_failed = False
            try:
                async with aclosing(
                    cast(AsyncGenerator[str, None], support_response.body_iterator)
                ) as support_stream:
                    async for raw_chunk in support_stream:
                        chunk = raw_chunk.decode() if isinstance(raw_chunk, bytes) else raw_chunk
                        if chunk in {"data: [STREAM_ERROR]\n\n", "data: [CONVERSATION_BUSY]\n\n"}:
                            support_failed = True
                            yield _pipeline_trace(
                                pipeline_started, "error", {"error_type": "StreamError"}
                            )
                            yield chunk
                            continue
                        if chunk == "data: [DONE]\n\n":
                            saw_done = True
                            if not support_failed:
                                yield _pipeline_trace(pipeline_started, "end", {"route": route})
                            yield chunk
                            return
                        yield chunk
            except Exception as exc:
                logger.warning("Public support stream failed (%s)", type(exc).__name__)
                yield _pipeline_trace(pipeline_started, "error", {"error_type": type(exc).__name__})
                yield "data: [STREAM_ERROR]\n\ndata: [DONE]\n\n"
                return
            if not saw_done:
                if not support_failed:
                    yield _pipeline_trace(pipeline_started, "end", {"route": route})
                yield "data: [DONE]\n\n"
            return

        events: asyncio.Queue[TraceEvent | None] = asyncio.Queue()
        sequence = TraceSequence()

        def record(event: TraceEvent) -> None:
            event = sequence.bind(event)
            timeline.append(event)
            events.put_nowait(event)

        async def execute() -> CommerceReply:
            try:

                async def answer_policy(question: str) -> tuple[str, list[dict[str, Any]]]:
                    return await chat_service.answer_policy_question(
                        question, body.session_id, principal.user.id
                    )

                with supply_scope(body.supply_scope):
                    return await commerce.respond(
                        principal.user.id,
                        body.session_id,
                        body.expected_session_key,
                        body.message,
                        on_trace=record,
                        **_commerce_options(body, plan, answer_policy),
                    )
            finally:
                events.put_nowait(None)

        task: asyncio.Task[CommerceReply] | None = None
        try:
            # The limiter precedes the session fence and billable Agent run.
            await chat_api._enforce_chat_rate_limit(request)
            task = asyncio.create_task(execute())

            async with asyncio.timeout(
                settings.CHAT_STREAM_MAX_SECONDS if settings.CHAT_STREAM_MAX_SECONDS > 0 else None
            ):
                while True:
                    event = await events.get()
                    if event is None:
                        break
                    yield chat_api._sse_trace_frame(event)
                reply = await task
            yield chat_api._sse_frame(reply.content)
            if body.include_citations and reply.citations:
                payload = json.dumps({"citations": reply.citations}, ensure_ascii=False)
                yield f"event: citations\ndata: {payload}\n\n"
            if body.include_completion and reply.receipt is not None:
                payload = json.dumps(
                    {
                        "message_id": reply.receipt.message_id,
                        "session_id": body.session_id,
                        "session_key": body.expected_session_key,
                        "status": reply.receipt.status,
                        # Same CommerceView channel the non-stream reply
                        # returns; the card's structured approval rides here.
                        "ui": reply.ui.model_dump(mode="json") if reply.ui else None,
                        **(
                            {"recent_orders": chat_api.order_links(reply.recent_orders)}
                            if getattr(reply, "recent_orders", None)
                            else {}
                        ),
                    }
                )
                yield f"event: completion\ndata: {payload}\n\n"
            yield chat_api._sse_trace_frame(
                TraceEvent(
                    stage="cs.pipeline",
                    status="end",
                    ms=(perf_counter() - pipeline_started) * 1000,
                    detail={"route": route},
                )
            )
        except Exception as exc:
            # Error text can contain provider diagnostics. Expose only the
            # protocol failure and never turn a failed planner into a reply.
            if not isinstance(exc, (HTTPException, TimeoutError)):
                logger.warning("Public shopping stream failed (%s)", type(exc).__name__)
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                while not events.empty():
                    event = events.get_nowait()
                    if event is not None:
                        yield chat_api._sse_trace_frame(event)
            if isinstance(exc, TimeoutError):
                logger.warning(
                    "Public shopping stream timed out after %.0fms; stage_timeline=%s",
                    (perf_counter() - pipeline_started) * 1000,
                    _shopping_stage_timeline(timeline),
                )
            yield chat_api._sse_trace_frame(
                TraceEvent(
                    stage="cs.pipeline",
                    status="error",
                    ms=(perf_counter() - pipeline_started) * 1000,
                    detail={"error_type": type(exc).__name__},
                )
            )
            yield (
                "data: [CONVERSATION_BUSY]\n\n"
                if isinstance(exc, ConversationBusyError)
                else "data: [STREAM_ERROR]\n\n"
            )
        finally:
            if task is not None and not task.done():
                task.cancel()
            if task is not None:
                await asyncio.gather(task, return_exceptions=True)
        yield "data: [DONE]\n\n"

    return chat_api._ClosingStreamingResponse(generate(), media_type="text/event-stream")


@router.get(
    "/history",
    response_model=chat_api.ChatHistoryResponse,
    summary="List a visitor conversation's history",
    responses=_error_responses(401, 403, 404, 409, 503),
)
async def history(
    principal: Annotated[GuestPrincipal, Depends(get_guest_principal)],
    chat_service: Annotated[ChatService, Depends(get_guest_chat_service)],
    session_service: Annotated[SessionService, Depends(chat_api.get_session_service)],
    session_id: int = Query(gt=0, le=2_147_483_647),
    expected_session_key: SessionKey = Query(),
    limit: int = Query(50, gt=0, le=100),
) -> chat_api.ChatHistoryResponse:
    await require_guest_conversation(principal, session_service, session_id, expected_session_key)
    response = await chat_api.get_chat_history(
        session_id=session_id,
        expected_session_key=expected_session_key,
        limit=limit,
        current_user=principal.user,
        session_service=session_service,
        chat_service=chat_service,
    )
    # Historical reminder cards are read-only records, not current offers.
    # Do not expose an actionable reminder via the public history projection.
    for message in response.messages:
        if message.ui and message.ui.get("watch") is not None:
            message.ui = {**message.ui, "watch": None}
    return response


@router.delete(
    "/history",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Clear a visitor conversation's history",
    responses=_error_responses(401, 403, 404, 409, 503),
)
async def clear_history(
    principal: Annotated[GuestPrincipal, Depends(get_guest_principal)],
    chat_service: Annotated[ChatService, Depends(get_guest_chat_service)],
    session_service: Annotated[SessionService, Depends(chat_api.get_session_service)],
    session_id: int = Query(gt=0, le=2_147_483_647),
    expected_session_key: SessionKey = Query(),
) -> None:
    await require_guest_conversation(principal, session_service, session_id, expected_session_key)
    await chat_api.clear_chat_history(
        session_id=session_id,
        expected_session_key=expected_session_key,
        current_user=principal.user,
        session_service=session_service,
        chat_service=chat_service,
    )


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    summary="Rate an assistant message as a visitor",
    responses=_error_responses(401, 403, 404, 422, 503),
)
async def feedback(
    body: FeedbackCreate,
    principal: Annotated[GuestPrincipal, Depends(get_guest_principal)],
    db: Annotated[AsyncSession, Depends(get_db)],
    coordinator: Annotated[SessionCoordinator, Depends(get_session_coordinator)],
) -> FeedbackResponse:
    return await feedback_api.submit_scoped_feedback(
        body,
        db,
        principal.user,
        coordinator,
        allow_shared=False,
    )


async def _guest_purchase_view(
    commerce: CommerceConversation, owner: int, session_id: int, view: CommerceView | None
) -> CommerceView | None:
    """Expose a live payment card for an owned order, or the active cart's approval."""
    if view is None or view.stage not in {"cart", "quoted", "awaiting_payment"}:
        return view
    if view.stage != "awaiting_payment" and not await commerce.purchases.is_active_purchase(
        owner, view.purchase_id
    ):
        return blocked_approval_view(view, "inactive_purchase")
    if view.stage in {"cart", "quoted"}:
        try:
            await require_supported_cart(commerce, owner, session_id, view)
        except Exception:
            return blocked_approval_view(view, "policy_unverified")
    return view


@router.post("/commerce/impressions")
async def product_impressions(
    body: SearchImpressions,
    principal: Annotated[GuestPrincipal, Depends(get_guest_principal)],
    commerce: Annotated[CommerceConversation, Depends(get_guest_commerce_conversation)],
    session_id: int = Query(gt=0, le=2_147_483_647),
    expected_session_key: SessionKey = Query(),
):
    """An exposure can name only products actually sent to this private conversation."""
    port = commerce.purchases.port
    if not isinstance(port, ExternalCommercePort) or not (
        port.isolated_demo
        or (settings.MERCHANT_ENABLED and not settings.COMMERCE_EXTERNAL_PROVIDER_URL)
    ):
        return {"recorded": False}
    owner = principal.user.id
    with commerce_errors():
        await commerce.validate(owner, session_id, expected_session_key, write=False)
        async with commerce.coordinator.sessions() as db:
            row = await db.get(Message, body.message_id)
            if not row or row.session_id != session_id or row.role != MessageRole.ASSISTANT:
                raise HTTPException(404, "Listing not found")
            try:
                view = CommerceView.model_validate((row.message_metadata or {}).get("commerce_ui"))
            except ValueError as exc:
                raise HTTPException(404, "Listing not found") from exc
        allowed = {
            i.sku_id
            for block in view.blocks
            if isinstance(block, CatalogBlock)
            for i in block.items
        }
        if not set(body.sku_ids) <= allowed:
            raise HTTPException(404, "Listing not found")
        await port.record_impressions(owner, body.sku_ids, "search")
    return {"recorded": True}


@router.get(
    "/commerce/purchases/active",
    summary="Show the visitor's active purchase",
    responses=_error_responses(401, 403, 404, 409, 422, 423, 503),
)
async def active_purchase(
    principal: Annotated[GuestPrincipal, Depends(get_guest_principal)],
    commerce: Annotated[CommerceConversation, Depends(get_guest_commerce_conversation)],
    session_id: int = Query(gt=0, le=2_147_483_647),
    expected_session_key: SessionKey = Query(),
) -> dict[str, object]:
    with commerce_errors():
        async with commerce.coordinator.hold(session_id):
            await commerce.validate(
                principal.user.id, session_id, expected_session_key, write=False
            )
            view = await commerce.purchases.active(principal.user.id)
            view = await _guest_purchase_view(commerce, principal.user.id, session_id, view)
    return {
        "session_id": session_id,
        "session_key": expected_session_key,
        "ui": view.model_dump(mode="json") if view else None,
    }


async def _seller_progress(commerce, owner, view):
    if view.stage not in ("paid", "refunded"):
        return {}
    port = commerce.purchases.port
    if not isinstance(port, ExternalCommercePort) or not (
        port.isolated_demo or settings.MERCHANT_ENABLED
    ):
        return {}
    payment = next((block for block in view.blocks if isinstance(block, PaymentBlock)), None)
    if not payment:
        return {}
    try:
        order = await port.get_order(owner, payment.order_id)
    except (ProviderUnknown, ProviderRejected):
        return {"seller_unavailable": True}
    if (
        order.order_id != payment.order_id
        or order.total_minor != payment.total_minor
        or order.status != view.stage
        or sum(s.total_minor for s in order.seller_orders) != order.total_minor
    ):
        return {"seller_unavailable": True}
    return {
        "seller_orders": [s.model_dump() for s in order.seller_orders],
        "returns_enabled": port.isolated_demo or settings.MERCHANT_WRITE_ENABLED,
    }


@router.post("/commerce/purchases/{purchase_id}/returns")
async def seller_return(
    purchase_id: SessionKey,
    body: ReturnRequest,
    principal: Annotated[GuestPrincipal, Depends(get_guest_principal)],
    commerce: Annotated[CommerceConversation, Depends(get_guest_commerce_conversation)],
    session_id: int = Query(gt=0, le=2_147_483_647),
    expected_session_key: SessionKey = Query(),
):
    owner = principal.user.id
    port = commerce.purchases.port
    if not isinstance(port, ExternalCommercePort) or not (
        port.isolated_demo or (settings.MERCHANT_ENABLED and settings.MERCHANT_WRITE_ENABLED)
    ):
        raise HTTPException(403, "RETURNS_DISABLED")
    with commerce_errors():
        async with commerce.coordinator.hold(session_id):
            await commerce.validate(owner, session_id, expected_session_key, write=True)
            purchase = await commerce.purchases.status(owner, purchase_id)
            payment = next(
                (block for block in purchase.blocks if isinstance(block, PaymentBlock)), None
            )
            if purchase.stage != "paid" or not payment:
                raise HTTPException(409, "ORDER_CHANGED")
            result = await port.request_return(owner, payment.order_id, body)
            if result.order_id != payment.order_id or not any(
                s.sub_id == body.sub_id for s in result.seller_orders
            ):
                raise HTTPException(409, "ORDER_CHANGED")
    return {
        "session_id": session_id,
        "session_key": expected_session_key,
        "purchase_id": purchase_id,
    }


@router.get(
    "/commerce/purchases/{purchase_id}",
    summary="Show one visitor purchase by id",
    responses=_error_responses(401, 403, 404, 409, 422, 423, 503),
)
async def purchase_status(
    purchase_id: SessionKey,
    principal: Annotated[GuestPrincipal, Depends(get_guest_principal)],
    commerce: Annotated[CommerceConversation, Depends(get_guest_commerce_conversation)],
    session_id: int = Query(gt=0, le=2_147_483_647),
    expected_session_key: SessionKey = Query(),
) -> dict[str, object]:
    with commerce_errors():
        async with commerce.coordinator.hold(session_id):
            await commerce.validate(
                principal.user.id, session_id, expected_session_key, write=False
            )
            purchase = await commerce.purchases.status(principal.user.id, purchase_id)
            view = await _guest_purchase_view(commerce, principal.user.id, session_id, purchase)
            assert view is not None
    return {
        "session_id": session_id,
        "session_key": expected_session_key,
        "ui": view.model_dump(mode="json"),
        **await _seller_progress(commerce, principal.user.id, view),
    }
