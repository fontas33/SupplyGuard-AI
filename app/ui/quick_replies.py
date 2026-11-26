"""Fixed replies for help requests, greetings, thanks, and empty messages."""

from __future__ import annotations

import re

GREETINGS = ("hi", "hello", "hey", "good morning", "good afternoon", "good evening")
THANKS = ("thanks", "thank you", "thanks a lot", "thank you very much")
HELP_REPLY = (
    "I investigate supply-chain disruptions. Describe what happened (supplier, component, "
    "expected delay and spending limit, if you know them) and I find the customer orders at "
    "risk, compare recovery options with their evidence, and propose a plan for approval. "
    "Nothing is ordered until every required role approves. Type /cases to see your cases."
)
EMPTY_REPLY = "Please enter a message describing a supply-chain disruption."

QUICK_REPLIES = {
    **{
        greeting: (
            f"{greeting.capitalize()}! How can I help you investigate a supply-chain disruption?"
        )
        for greeting in GREETINGS
    },
    **dict.fromkeys(
        THANKS,
        "You're welcome! Send another supply disruption whenever you're ready.",
    ),
    **dict.fromkeys(("help", "what can you do"), HELP_REPLY),
}


def quick_reply(text: str) -> str | None:
    """Return a fixed reply only for a standalone phrase or an empty message."""
    normalised = " ".join(re.sub(r"[^\w\s']", " ", text).casefold().split())
    if not normalised:
        return EMPTY_REPLY
    return QUICK_REPLIES.get(normalised)
