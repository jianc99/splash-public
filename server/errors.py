from __future__ import annotations

import threading
import time
from contextlib import contextmanager

from . import protocol as wire

# Answers that invite a retry with Retry-After: 529 is /v1/systemone's, 503 every other API's.
RETRY_STATUSES = (503, 529)


class APIError(Exception):
    def __init__(self, status, message, code="invalid_request_error", retry_after=1):
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code
        self.retry_after = retry_after
        # Whether the backend already logged this failure, so that the HTTP handler does not.
        self.logged = False


class RequestValidationError(APIError):
    """Invalid request fields. /v1/systemone answers with all of them, the other APIs
    with the first one's message."""

    def __init__(self, details):
        super().__init__(400, details[0]["msg"])
        self.details = list(details)


class ImageCountError(APIError):
    """Too many images in a request, including rendered PDF pages."""

    def __init__(self):
        super().__init__(400, f"requests support at most {wire.MAX_IMAGE_SPANS} images")


@contextmanager
def oldest_image_named(paths):
    """Only on a count refusal, locate the oldest image the client can remove."""
    try:
        yield
    except ImageCountError as error:
        if path := next(paths, None):
            raise APIError(400, f"{path}: {error.message}") from error
        raise


@contextmanager
def held_on_disk(what, code):
    """Turn a failure to hold a request's `what` in a temporary file, as on a full disk,
    into a 503 that the client may retry."""
    try:
        yield
    except OSError as error:
        raise APIError(
            503, f"{what} could not be held on disk: {error.strerror or error}", code
        ) from None


def write_all(file, data):
    """Write all of `data` to an unbuffered `file`. A buffered one whose flush failed
    would fail again as it closes, outside held_on_disk."""
    view = memoryview(data)
    while view:
        view = view[file.write(view) :]


def remaining_request_time(deadline):
    """The seconds left before `deadline`; a 504 once it has passed."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise APIError(504, "request timed out", "request_timeout")
    # Waits reject a timeout above TIMEOUT_MAX, and no deadline means infinite time.
    return min(remaining, threading.TIMEOUT_MAX)


def field_error(loc, msg, error_type="value_error"):
    """What is wrong with the body field at path `loc`, or with the body where `loc` is empty."""
    return {"loc": ["body", *loc], "msg": msg, "type": error_type}


class ConstraintError(Exception):
    """The output grammar rejected a token or has no valid next token."""


class ContextLengthError(APIError):
    """A prompt longer than the context, with both counts, by which agents can trim history."""

    def __init__(self, input_tokens, maximum_input_tokens, *, image_tokens_only=False):
        super().__init__(
            400,
            f"prompt exceeds the context window: {input_tokens} tokens > "
            f"{maximum_input_tokens} maximum input tokens"
            + (
                " (image tokens alone; text not yet counted)"
                if image_tokens_only
                else ""
            ),
            "context_length_exceeded",
        )
        self.input_tokens = input_tokens
        self.maximum_input_tokens = maximum_input_tokens
        self.image_tokens_only = image_tokens_only

    def anthropic_message(self):
        """Anthropic's own wording, which Claude Code reads to compact a conversation."""
        return (
            f"prompt is too long: {self.input_tokens} tokens > "
            f"{self.maximum_input_tokens} maximum input tokens"
            + (
                " (image tokens alone; text not yet counted)"
                if self.image_tokens_only
                else ""
            )
        )


# What helps a request that does not fit even alone. Never --max-context: it sizes no such memory.
CAPACITY_REMEDIES = {
    wire.CapacityLimit.MEMORY: "shorten the conversation, or restart the server "
    "with a larger --max-memory if one was set below this Mac's memory",
    wire.CapacityLimit.IMAGE_MEMORY: "send a smaller image, or restart the server "
    "with a larger --max-memory or a smaller --max-image-pixels",
    wire.CapacityLimit.CLOSED_DISK: "shorten the conversation, or restart the "
    "server, which reopens the SSD cache that stopped taking writes",
    wire.CapacityLimit.DISK_QUOTA: "shorten the conversation, or restart the "
    "server with a larger --max-cache-disk",
    wire.CapacityLimit.DISK_SPACE: "its disk has too little free space at the "
    "moment: free some and retry, or shorten the conversation",
}


class CapacityError(ContextLengthError):
    """A request that does not fit even alone, answered like a prompt over the context,
    so that agents compact the conversation and retry."""

    def __init__(self, input_tokens, failure):
        limit = failure.capacity_limit
        # The counts explain only a prompt that does not fit, not output that outgrew its room.
        fits_tokens = (
            failure.fits_tokens if 0 < failure.fits_tokens < input_tokens else None
        )
        super().__init__(input_tokens, fits_tokens)
        self.fits_tokens = fits_tokens
        self.remedy = CAPACITY_REMEDIES[limit]
        self.engine_code = failure.code.decode("ascii", "replace")
        self.engine_reason = failure.message_bytes.decode("utf-8", "replace")
        self.where = (
            "the SSD cache"
            if limit in (wire.CapacityLimit.DISK_QUOTA, wire.CapacityLimit.DISK_SPACE)
            else "this server's memory"
        )
        where = self.where
        self.message = (
            f"prompt does not fit in {where}: {input_tokens} tokens > "
            f"{fits_tokens} tokens it holds for this request now; {self.remedy}"
            if fits_tokens is not None
            else f"prompt does not fit in {where}: {input_tokens} tokens; {self.remedy}"
        )
        self.args = (self.message,)

    def anthropic_message(self):
        if self.fits_tokens is None:
            return (
                f"prompt is too long: {self.input_tokens} tokens do not fit in "
                f"{self.where} now; {self.remedy}"
            )
        return (
            f"prompt is too long: {self.input_tokens} tokens > "
            f"{self.fits_tokens} maximum input tokens {self.where} holds for it "
            f"now; {self.remedy}"
        )


class ErrorDialect:
    """How an API answers errors; this one is OpenAI's, also used for paths of no other API."""

    def answer(self, error):
        """The response's status, the code the console logs, and the payload."""
        return error.status, error.code, self.payload(error)

    def payload(self, error):
        """`error` as a response or an event stream carries it."""
        error_type = "server_error" if error.status >= 500 else "invalid_request_error"
        return {
            "error": {"message": error.message, "type": error_type, "code": error.code}
        }


OPENAI_ERRORS = ErrorDialect()
