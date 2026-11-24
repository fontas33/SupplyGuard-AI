"""Fixed replies for help requests, greetings, thanks, and empty messages."""

from __future__ import annotations

import re

GREETINGS = ("hi", "hello", "hey", "good morning", "good afternoon", "good evening")
THANKS = ("thanks", "thank you", "thanks a lot", "thank you very much")
HELP_REPLY = (
    "I can help investigate supply-chain disruptions, explain potential business impact, "
    "and compare recovery options. The investigation workflow isn't connected yet, "
    "so I can't run an investigation right now."
)
EMPTY_REPLY = "Please enter a message describing a supply-chain disruption."

QUICK_REPLIES = {
    **{
        greeting: (
            f"{greeting.capitalize()}! How can I help you investigate a "
            "supply-chain disruption?"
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
