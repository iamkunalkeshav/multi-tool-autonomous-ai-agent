"""
Memory manager — token-aware summarization for long-running conversations.

Wraps LangChain's ConversationSummaryBufferMemory pattern with
detailed logging of raw message counts, summary updates, and
approximate token reduction statistics.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import tiktoken
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from rich.console import Console

console = Console()


def _count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Count tokens in a string using tiktoken."""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def _messages_to_text(messages: list[BaseMessage]) -> str:
    """Convert a list of messages to plain text for summarization."""
    parts = []
    for msg in messages:
        role = "Human" if isinstance(msg, HumanMessage) else "AI" if isinstance(msg, AIMessage) else "System"
        parts.append(f"{role}: {msg.content}")
    return "\n".join(parts)


class MemoryManager:
    """
    Token-aware conversation memory manager with summarization.

    Implements a buffer window approach: recent messages are kept verbatim,
    while older messages are progressively summarized to reduce token usage.

    Tracks and logs:
    - Raw message count before/after summarization
    - Approximate token counts
    - Summary update history
    - Token reduction ratios
    """

    def __init__(
        self,
        max_token_limit: int | None = None,
        summary_buffer_size: int | None = None,
        model_name: str | None = None,
    ) -> None:
        self.max_token_limit = max_token_limit or int(
            os.getenv("MEMORY_MAX_TOKEN_LIMIT", "2000")
        )
        self.summary_buffer_size = summary_buffer_size or int(
            os.getenv("MEMORY_SUMMARY_BUFFER_SIZE", "4000")
        )
        self.model_name = model_name or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

        # State
        self.current_summary: str = ""
        self.summary_history: list[dict[str, Any]] = []
        self.total_messages_processed: int = 0
        self.total_tokens_saved: int = 0

        # LLM for summarization
        from app.config import get_llm
        self._llm = get_llm(temperature=0.0, max_tokens=500)

    def get_stats(self) -> dict[str, Any]:
        """Return current memory statistics."""
        return {
            "total_messages_processed": self.total_messages_processed,
            "total_summaries_generated": len(self.summary_history),
            "total_tokens_saved": self.total_tokens_saved,
            "current_summary_tokens": _count_tokens(self.current_summary) if self.current_summary else 0,
            "max_token_limit": self.max_token_limit,
            "summary_buffer_size": self.summary_buffer_size,
        }

    def should_summarize(self, messages: list[BaseMessage]) -> bool:
        """Check if the message list exceeds the token budget."""
        total_text = _messages_to_text(messages)
        token_count = _count_tokens(total_text, self.model_name)
        return token_count > self.max_token_limit

    def summarize_messages(
        self, messages: list[BaseMessage], keep_recent: int = 4
    ) -> tuple[str, list[BaseMessage]]:
        """
        Summarize older messages while keeping recent ones verbatim.

        Returns:
            Tuple of (updated_summary, remaining_messages)
        """
        if len(messages) <= keep_recent:
            return self.current_summary, messages

        # Split: messages to summarize vs. messages to keep
        to_summarize = messages[:-keep_recent] if keep_recent > 0 else messages
        to_keep = messages[-keep_recent:] if keep_recent > 0 else []

        # Calculate pre-summarization tokens
        pre_text = _messages_to_text(to_summarize)
        pre_tokens = _count_tokens(pre_text, self.model_name)

        # Build summarization prompt
        existing_summary_clause = ""
        if self.current_summary:
            existing_summary_clause = (
                f"\n\nExisting summary of earlier conversation:\n{self.current_summary}"
            )

        conversation_text = _messages_to_text(to_summarize)

        summary_prompt = (
            f"Progressively summarize the conversation below, incorporating any existing "
            f"summary. Focus on key facts, decisions, tool results, and the user's intent. "
            f"Be concise but preserve important details needed for continuing the conversation."
            f"{existing_summary_clause}\n\n"
            f"New conversation to incorporate:\n{conversation_text}\n\n"
            f"Updated summary:"
        )

        try:
            response = self._llm.invoke([HumanMessage(content=summary_prompt)])
            new_summary = response.content.strip()
        except Exception as e:
            console.log(f"[yellow]⚠[/yellow] Summarization failed, using truncation: {e}")
            # Fallback: just keep the existing summary + truncated older messages
            new_summary = self.current_summary + f"\n[{len(to_summarize)} older messages truncated]"

        # Calculate post-summarization tokens
        post_tokens = _count_tokens(new_summary, self.model_name)
        tokens_saved = max(0, pre_tokens - post_tokens)

        # Update state
        self.current_summary = new_summary
        self.total_messages_processed += len(to_summarize)
        self.total_tokens_saved += tokens_saved

        summary_record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "messages_summarized": len(to_summarize),
            "pre_tokens": pre_tokens,
            "post_tokens": post_tokens,
            "tokens_saved": tokens_saved,
            "reduction_ratio": round(1 - (post_tokens / max(pre_tokens, 1)), 3),
        }
        self.summary_history.append(summary_record)

        console.log(
            f"[cyan]📝[/cyan] Memory summarized: {len(to_summarize)} messages → "
            f"{pre_tokens} tokens → {post_tokens} tokens "
            f"(saved {tokens_saved}, {summary_record['reduction_ratio']:.0%} reduction)"
        )

        return new_summary, to_keep

    def prepare_context(
        self, messages: list[BaseMessage], system_prompt: str = ""
    ) -> list[BaseMessage]:
        """
        Prepare the message context for the LLM, injecting summary if available.

        This returns a message list with:
        1. System prompt (if provided)
        2. Summary of older conversation (if exists)
        3. Recent messages (verbatim)
        """
        context: list[BaseMessage] = []

        if system_prompt:
            context.append(SystemMessage(content=system_prompt))

        if self.current_summary:
            context.append(
                SystemMessage(
                    content=(
                        f"Summary of earlier conversation:\n{self.current_summary}\n\n"
                        f"Continue the conversation using this context."
                    )
                )
            )

        context.extend(messages)
        return context

    def format_stats_display(self) -> str:
        """Format memory statistics for display in the UI."""
        stats = self.get_stats()
        lines = [
            "📊 **Memory Statistics**",
            f"  Total messages processed: {stats['total_messages_processed']}",
            f"  Summaries generated: {stats['total_summaries_generated']}",
            f"  Tokens saved: {stats['total_tokens_saved']:,}",
            f"  Current summary tokens: {stats['current_summary_tokens']:,}",
            f"  Token budget: {stats['max_token_limit']:,}",
        ]

        if self.summary_history:
            latest = self.summary_history[-1]
            lines.extend([
                "",
                "  **Latest summarization:**",
                f"    Messages: {latest['messages_summarized']}",
                f"    Reduction: {latest['reduction_ratio']:.0%}",
                f"    Tokens: {latest['pre_tokens']} → {latest['post_tokens']}",
            ])

        return "\n".join(lines)
