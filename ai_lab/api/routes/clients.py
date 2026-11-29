"""Access: "is it up", the registered clients, the heartbeat, login, Security.

One call per route into `clients.access.Access`; nothing is decided here.
"""

from __future__ import annotations

from ..router import Reply


def register(router, access, journal=None) -> None:
    """The access routes, bound to `access` (`clients.access.Access`).

    `journal` is the operation log (`runtime.journal.OperationJournal`), read
    by the page.
    """
    router.add("GET", "/api/health", lambda **_: {"ok": True, "on": access.power.on})
    router.add("GET", "/api/power", lambda **_: access.power.view())
    router.add("POST", "/api/power", lambda body, **_: access.switch(bool(body.get("on"))))
    if journal is not None:
        router.add("GET", "/api/journal",
                   lambda query, **_: journal.since(int(query.get("after") or 0)))
    _clients(router, access)
    _web(router, access)
    if getattr(access, "mailbox", None) is not None:
        _mailbox(router, access)


def _mailbox(router, access) -> None:
    def read(headers, query, **_):
        """The caller's mailbox messages after `?after=`."""
        try:
            after = int(query.get("after") or 0)
        except ValueError:
            raise ValueError("'after' must be a message id") from None
        return access.mail_read(headers, after)

    def post(headers, body, **_):
        """Send one message to another party's mailbox."""
        return access.mail_post(headers, str(body.get("to", "")), body.get("text"))

    router.add("GET", "/api/mailbox", read)
    router.add("POST", "/api/mailbox", post)


def _clients(router, access) -> None:
    def heartbeat(headers, **_):
        """Note that the client is there; say whether AI-Lab is On."""
        return {"received_at": access.heartbeat(headers), "on": access.power.on}

    router.add("GET", "/api/clients", lambda **_: access.clients())
    def register(body, **_):
        """A new client; `lab: true` gives it the routes approved for experiments."""
        lab = body.get("lab", False)
        if not isinstance(lab, bool):
            raise ValueError("lab must be true or false")
        return access.register(str(body.get("name", "")), lab=lab)

    router.add("POST", "/api/clients", register)
    router.add("POST", "/api/clients/heartbeat", heartbeat)
    router.add("DELETE", "/api/clients/{name}",
               lambda name, **_: access.remove(name))
    router.add("PATCH", "/api/clients/{name}/caps",
               lambda name, body, **_: access.set_caps(name, dict(body)))


def _web(router, access) -> None:
    def login(body, **_):
        """Open a web session for the right password."""
        cookie = access.login(str(body.get("password", "")))
        return Reply({"ok": True}, {"Set-Cookie": cookie})

    def logout(headers, **_):
        """Close the caller's web session."""
        return Reply({"ok": True}, {"Set-Cookie": access.logout(headers)})

    def password(body, **_):
        """Change the page's password (the current one is needed when one is set)."""
        return access.set_password(str(body.get("new", "")), body.get("current"))

    router.add("GET", "/api/session", lambda headers, **_: access.session(headers))
    router.add("POST", "/api/login", login)
    router.add("POST", "/api/logout", logout)
    router.add("GET", "/api/security", lambda **_: access.security.view())
    router.add("PATCH", "/api/security",
               lambda body, **_: access.update_security(dict(body)))
    router.add("POST", "/api/security/password", password)
