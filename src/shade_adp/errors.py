"""Exceptions raised by shade_adp (instead of the old CGI's printed HTML and sys.exit)."""


class ShadeError(Exception):
    """An input or processing problem the user can act on; the message says what."""
