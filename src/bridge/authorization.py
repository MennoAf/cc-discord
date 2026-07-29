"""Central Discord control-plane authorization."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

_SPLIT = re.compile(r"[\s,]+")
_ENV_NAME = "BRIDGE_ALLOWED_USER_IDS"


class DiscordAuthorizationError(RuntimeError):
    """The explicit Discord user allowlist is missing or malformed."""


@dataclass(frozen=True)
class DiscordAuthorizer:
    allowed_user_ids: frozenset[int]

    @classmethod
    def from_env(cls) -> "DiscordAuthorizer":
        return cls(parse_allowed_user_ids(os.environ.get(_ENV_NAME)))

    def allows(self, user_id: int) -> bool:
        return user_id in self.allowed_user_ids


def parse_allowed_user_ids(raw: str | None) -> frozenset[int]:
    """Parse a required comma/whitespace-separated Discord ID allowlist."""

    if raw is None or not raw.strip():
        raise DiscordAuthorizationError(
            f"{_ENV_NAME} is required and must list at least one Discord "
            "user ID"
        )
    values: set[int] = set()
    for token in _SPLIT.split(raw.strip()):
        if not token:
            continue
        if not token.isdigit() or int(token) <= 0:
            raise DiscordAuthorizationError(
                f"{_ENV_NAME} contains invalid Discord user ID {token!r}"
            )
        values.add(int(token))
    if not values:
        raise DiscordAuthorizationError(
            f"{_ENV_NAME} must list at least one Discord user ID"
        )
    return frozenset(values)
