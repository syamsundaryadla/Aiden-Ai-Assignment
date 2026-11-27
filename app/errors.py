"""Domain exceptions and the user-facing messages they carry."""

EMPTY_INPUT_MESSAGE = "Please enter at least one symptom"
UNABLE_TO_PREDICT_MESSAGE = "Unable to predict conditions at this time"


class ValidationError(ValueError):
    """The user's input is invalid (empty, too long, wrong type...). HTTP 400."""


class PredictionError(RuntimeError):
    """The model could not produce predictions.

    `message` is always the generic user-facing text; `detail` optionally
    explains why (e.g. no recognised symptoms) without leaking internals.
    """

    def __init__(self, detail: str | None = None, status_code: int = 503):
        super().__init__(UNABLE_TO_PREDICT_MESSAGE)
        self.message = UNABLE_TO_PREDICT_MESSAGE
        self.detail = detail
        self.status_code = status_code
