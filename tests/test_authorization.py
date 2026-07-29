from __future__ import annotations

from unittest import mock

import pytest

from bridge.authorization import (
    DiscordAuthorizationError,
    DiscordAuthorizer,
    parse_allowed_user_ids,
)
from bridge.bot import Bot


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("123", frozenset({123})),
        ("123,456", frozenset({123, 456})),
        ("123  456, 789", frozenset({123, 456, 789})),
    ],
)
def test_parse_allowlist(raw: str, expected: frozenset[int]) -> None:
    assert parse_allowed_user_ids(raw) == expected


@pytest.mark.parametrize("raw", [None, "", " ", "abc", "0", "1,-2"])
def test_missing_or_malformed_allowlist_fails_closed(
    raw: str | None,
) -> None:
    with pytest.raises(DiscordAuthorizationError):
        parse_allowed_user_ids(raw)


@pytest.mark.asyncio
async def test_bot_drops_non_allowlisted_message_and_reaction() -> None:
    messages: list[object] = []
    reactions: list[object] = []

    async def on_message(message: object) -> None:
        messages.append(message)

    async def on_reaction(payload: object) -> None:
        reactions.append(payload)

    bot = Bot(
        "token",
        1,
        on_message=on_message,  # type: ignore[arg-type]
        on_reaction=on_reaction,  # type: ignore[arg-type]
        authorizer=DiscordAuthorizer(frozenset({123})),
    )
    denied_message = mock.MagicMock()
    denied_message.author.id = 456
    allowed_message = mock.MagicMock()
    allowed_message.author.id = 123
    denied_reaction = mock.MagicMock()
    denied_reaction.user_id = 456
    allowed_reaction = mock.MagicMock()
    allowed_reaction.user_id = 123

    await bot.on_message(denied_message)
    await bot.on_message(allowed_message)
    await bot.on_raw_reaction_add(denied_reaction)
    await bot.on_raw_reaction_add(allowed_reaction)

    assert messages == [allowed_message]
    assert reactions == [allowed_reaction]
