"""Sending email (password reset links).

Configure an SMTP mailbox in .env to send real emails:

    SMTP_HOST=smtp.qq.com        # or smtp.163.com, smtp.gmail.com (not reachable from China), ...
    SMTP_PORT=465                # 465 = SSL, 587 = STARTTLS
    SMTP_USER=your.project@qq.com
    SMTP_PASSWORD=...            # the mailbox's SMTP authorization code / app password
    MAIL_FROM=your.project@qq.com

Without SMTP_HOST nothing is sent: every email is kept in the admin console
(System -> Email outbox) and printed in the web client's console, so the
admin can pass a reset link on by hand. Every email is recorded in the outbox
either way, with its delivery status.
"""
from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formataddr, make_msgid


def settings() -> dict:
    return {
        "host": os.getenv("SMTP_HOST", "").strip(),
        "port": int(os.getenv("SMTP_PORT", "465") or 465),
        "user": os.getenv("SMTP_USER", "").strip(),
        "password": os.getenv("SMTP_PASSWORD", ""),
        "sender": (os.getenv("MAIL_FROM") or os.getenv("SMTP_USER") or "").strip(),
        "name": os.getenv("MAIL_FROM_NAME", "BIT Admissions Assistant"),
    }


def configured() -> bool:
    s = settings()
    return bool(s["host"] and s["sender"])


def send(to: str, subject: str, text: str, html: str | None = None, timeout: float = 20.0) -> None:
    """Send one email; raises on any error. Call only when ``configured()``."""
    s = settings()
    msg = EmailMessage()
    msg["From"] = formataddr((s["name"], s["sender"]))
    msg["To"] = to
    msg["Subject"] = subject
    msg["Message-ID"] = make_msgid(domain=s["sender"].split("@")[-1] or None)
    msg.set_content(text)
    if html:
        msg.add_alternative(html, subtype="html")
    context = ssl.create_default_context()
    if s["port"] == 465:
        with smtplib.SMTP_SSL(s["host"], s["port"], context=context, timeout=timeout) as server:
            if s["user"]:
                server.login(s["user"], s["password"])
            server.send_message(msg)
    else:
        with smtplib.SMTP(s["host"], s["port"], timeout=timeout) as server:
            server.ehlo()
            if server.has_extn("starttls"):
                server.starttls(context=context)
                server.ehlo()
            if s["user"]:
                server.login(s["user"], s["password"])
            server.send_message(msg)


def reset_email(name: str, link: str, minutes: int) -> tuple[str, str, str]:
    """Subject, plain text and HTML of the password reset email."""
    subject = "Reset your password: BIT Admissions Assistant"
    text = (f"Hello {name},\n\n"
            f"someone (hopefully you) asked to reset the password of your BIT Admissions Assistant account.\n"
            f"Open this link to choose a new password. It works once and expires in {minutes} minutes:\n\n"
            f"{link}\n\n"
            "If you did not ask for this, you can ignore this email; your password stays the same.\n\n"
            "BIT Admissions Assistant (student project, not an official BIT service)")
    html = f"""<div style="font-family:Arial,sans-serif;max-width:520px;margin:auto;color:#18231e">
<div style="background:#046a38;color:#fff;padding:14px 18px;border-radius:10px 10px 0 0;font-weight:bold">BIT Admissions Assistant</div>
<div style="border:1px solid #dfe5e1;border-top:0;padding:18px;border-radius:0 0 10px 10px">
<p>Hello {name},</p><p>someone (hopefully you) asked to reset the password of your account.</p>
<p><a href="{link}" style="display:inline-block;background:#046a38;color:#fff;padding:10px 16px;border-radius:8px;text-decoration:none">Choose a new password</a></p>
<p style="font-size:13px;color:#5d6b64">The link works once and expires in {minutes} minutes. If you did not ask for this, ignore this email.</p>
</div></div>"""
    return subject, text, html
