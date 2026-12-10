"""Single-device prefill and decode runtime."""


class CapacityError(RuntimeError):
    """An active request or KV reservation would exceed the configured budget."""
