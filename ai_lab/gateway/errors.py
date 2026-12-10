"""Gateway refusals translated into HTTP responses by the API layer."""


class NotConfiguredError(KeyError):
    """No entry serves that model name.

    A KeyError so the web layer answers 404 without being told, since that is
    already the rule for "no such thing".
    """

    def __str__(self) -> str:
        # KeyError renders its argument with repr(), which wraps the whole
        # sentence in quotes and escapes what is inside it. This message lists
        # the names that would have worked, and it is read by a person
        # debugging an agent, so it should arrive as a sentence.
        return self.args[0] if self.args else ""


class EngineGoneError(RuntimeError):
    """The model was on the card by the gateway's book, but its engine no longer listened.

    An engine can end on its own — vLLM shuts itself down after a fatal error,
    out of card memory for example, and systemd records a clean exit. Nothing
    told the gateway, so it kept the model as loaded and every request was
    refused at the engine's door. The gateway now forgets the model when its
    engine refuses the connection (`Gateway.engine_gone`), and the request is
    answered 503: retried, it loads the model again. Seen 2026-12-09 with
    qwen36-nvfp4.
    """

    http_status = 503
    kind = "engine_gone"

    def __init__(self, instance_id: str, words: str) -> None:
        super().__init__(f"{instance_id}'s engine had stopped ({words}); AI-Lab has taken it "
                         "off its book, and the next request loads it again")
        self.detail = {"ai_lab": {"reason": self.kind, "model": instance_id}}


class CouldNotLoadError(RuntimeError):
    """The entry exists but the card could not be made ready for it."""


class ShapeNotServedError(ValueError):
    """The entry exists, but its engine does not answer that kind of request.

    A request can arrive in more than one shape, and not every engine speaks
    every shape. Refused here, with the entries that would have worked, rather
    than forwarded to an engine that would answer 404 about a path the client
    never chose.
    """


class ModelNotLoadedError(RuntimeError):
    """A question only a loaded model can answer, asked of one that is not on the card.

    Counting tokens (`/tokenize`) takes no place on the card and never loads a
    model: the count comes from the running engine's tokenizer, so a model
    that is not running cannot count (owner's decision, 22 October 2026). The
    answer says so with a reason a program can read, and what is loaded.
    """

    kind = "model_not_loaded"

    def __init__(self, model: str, loaded: list[str]) -> None:
        super().__init__(f"{model} is not loaded, so it cannot count tokens now; "
                         "loaded: " + (", ".join(loaded) or "nothing"))
        self.detail = {"ai_lab": {"reason": self.kind, "model": model, "loaded": loaded}}


class CardBusyError(RuntimeError):
    """The card is serving a request, and the action asked for would cut it off.

    Raised at the request of the interface, not by the gateway's own work: the
    buttons on the page reach the engines directly, and this is how they find
    out that somebody is mid-answer. It carries `detail` so the page can offer
    to go ahead anyway rather than only printing a sentence.
    """

    def __init__(self, message: str, holder: dict) -> None:
        super().__init__(message)
        self.detail = {"busy": holder}


class WindowCallActiveError(RuntimeError):
    """A window call with this `request_id` is already waiting or running: a 409.

    The id is how its caller cancels it, so two calls may not share one.
    """


class WindowRequestError(ValueError):
    """A window call the front door cannot take as it is (no usable `request_id`): a 422."""
