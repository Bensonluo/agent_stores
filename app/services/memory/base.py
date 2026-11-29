"""
Base interface for memory management strategies.

Provides abstract classes for conversation memory management.
"""

import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.models.database.message import Message
from app.repositories.message_repository import MessageRepository

# Type alias for MessageContent - could be a Message object or dict
MessageContent = dict[str, Any]

# Tokens per CJK character, measured against the configured embedding
# provider (Chinese policy/conversation text ran at ~0.8 tok/char). The
# ingestion path sidesteps token estimation with UTF-8 byte budgets for the
# same reason; this is the memory path's equivalent correction.
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]")
_CJK_TOKENS_PER_CHAR = 0.8
_OTHER_CHARS_PER_TOKEN = 4.0


def estimate_text_tokens(text: str) -> int:
    """CJK-aware token estimate for one piece of text.

    CJK characters count at ~0.8 tokens each; everything else at the usual
    4 characters per token. Rounds up so the estimate errs toward
    truncating rather than overflowing the budget.
    """
    if not text:
        return 0
    cjk_chars = len(_CJK_RE.findall(text))
    other_chars = len(text) - cjk_chars
    return math.ceil(cjk_chars * _CJK_TOKENS_PER_CHAR + other_chars / _OTHER_CHARS_PER_TOKEN)


@dataclass
class MemoryContent:
    """
    Content stored in memory.

    Attributes:
        messages: List of messages in memory
        summary: Optional summary of the content
        metadata: Optional additional metadata
    """

    messages: list[Message] = field(default_factory=list)
    summary: str | None = None
    metadata: dict[str, Any] | None = None


class MemoryStrategy(ABC):
    """
    Abstract base class for memory management strategies.

    All memory strategy implementations must inherit from this class
    and implement the required methods.
    """

    def __init__(self, message_repo: MessageRepository) -> None:
        """
        Initialize the memory strategy.

        Args:
            message_repo: Message repository for database operations
        """
        self.message_repo = message_repo

    @abstractmethod
    async def get_context(
        self,
        session_id: int,
        max_tokens: int | None = None,
        current_query: str | None = None,
    ) -> list[MessageContent]:
        """
        Retrieve relevant context for the session.

        Args:
            session_id: Chat session ID
            max_tokens: Optional maximum tokens to include
            current_query: Optional current user query; relevance-aware
                strategies (e.g. optimized) filter older messages by it

        Returns:
            List[MessageContent]: List of messages for context

        Raises:
            NotImplementedError: Must be implemented by subclass
        """
        raise NotImplementedError("get_context() must be implemented by subclass")

    @abstractmethod
    async def add_message(
        self,
        session_id: int,
        message: MessageContent,
    ) -> None:
        """
        Add a message to the session memory.

        Args:
            session_id: Chat session ID
            message: Message to add

        Raises:
            NotImplementedError: Must be implemented by subclass
        """
        raise NotImplementedError("add_message() must be implemented by subclass")

    @abstractmethod
    async def clear_session(self, session_id: int) -> None:
        """
        Clear all messages for a session.

        Args:
            session_id: Chat session ID

        Raises:
            NotImplementedError: Must be implemented by subclass
        """
        raise NotImplementedError("clear_session() must be implemented by subclass")

    async def estimate_tokens(self, messages: list[MessageContent]) -> int:
        """
        Estimate the number of tokens in messages.

        CJK-aware: a plain chars/4 badly undercounts Chinese. Measured
        against the configured embedding provider, Chinese runs at roughly
        0.8 tokens per character, so chars/4 reported about a third of the
        real count and a "4096-token" history budget silently held ~12k
        tokens of Chinese. CJK characters are therefore counted at 0.8
        and everything else at the usual 1 token per 4 characters.

        Args:
            messages: List of messages

        Returns:
            int: Estimated token count
        """
        # MessageContent is a plain dict alias; access by key, not attribute.
        return sum(estimate_text_tokens(m["content"]) for m in messages)

    async def truncate_by_tokens(
        self,
        messages: list[MessageContent],
        max_tokens: int,
    ) -> list[MessageContent]:
        """
        Truncate messages to fit within token limit.

        Keeps most recent messages that fit within the limit.

        Args:
            messages: List of messages (newest last)
            max_tokens: Maximum tokens allowed

        Returns:
            List[MessageContent]: Truncated list of messages
        """
        if not messages:
            return []

        # Start with newest messages and add until we hit the limit
        result: list[MessageContent] = []
        total_tokens = 0

        for message in reversed(messages):
            message_tokens = await self.estimate_tokens([message])

            if total_tokens + message_tokens > max_tokens:
                break

            result.insert(0, message)
            total_tokens += message_tokens

        return result
