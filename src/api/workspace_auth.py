import hashlib
import os
import secrets

from fastapi import HTTPException, Request, Response
from itsdangerous import BadData, URLSafeTimedSerializer
from pydantic import BaseModel, Field

SESSION_AGE = 7 * 24 * 3600
NONCE_AGE = 10 * 60
NONCE_COOKIE = "agentrag_google_nonce"
SESSION_COOKIE = "agentrag_workspace"
VERCEL_WORKSPACE_ORIGINS = {
    "https://tryagentrag.vercel.app",
    "https://agentrag-kappa.vercel.app",
}


class GoogleCredential(BaseModel):
    credential: str = Field(min_length=20, max_length=8192)


def storage_configured():
    return bool(os.getenv("BLOB_READ_WRITE_TOKEN") or os.getenv("BLOB_STORE_ID"))


def enabled():
    return bool(os.getenv("GOOGLE_CLIENT_ID") and os.getenv("WORKSPACE_SESSION_SECRET") and storage_configured())


def serializer(salt):
    return URLSafeTimedSerializer(os.environ["WORKSPACE_SESSION_SECRET"], salt=salt)


def signed_value(request, name, age):
    value = request.cookies.get(name)
    if value and os.getenv("WORKSPACE_SESSION_SECRET"):
        try:
            return serializer(name).loads(value, max_age=age)
        except BadData:
            return None
    return None


def set_signed(response, request, name, value, age):
    response.set_cookie(
        name, serializer(name).dumps(value), max_age=age,
        httponly=True, samesite="lax", secure=bool(os.getenv("VERCEL")) or request.url.scheme == "https",
    )


def workspace_user(request):
    return signed_value(request, SESSION_COOKIE, SESSION_AGE)


def require_user(request: Request):
    user = workspace_user(request) if enabled() else None
    if not user:
        raise HTTPException(401, "Sign in with Google to use your cloud workspace")
    return user


def require_origin(request: Request):
    configured_origin = os.getenv("WORKSPACE_PUBLIC_ORIGIN")
    if configured_origin:
        allowed = {configured_origin}
    elif os.getenv("VERCEL"):
        allowed = VERCEL_WORKSPACE_ORIGINS
    else:
        allowed = {str(request.base_url).rstrip("/")}
    if request.headers.get("origin") not in allowed:
        raise HTTPException(403, "Invalid request origin")


def google_claims(credential, client_id):
    from google.auth.exceptions import GoogleAuthError, TransportError
    from google.auth.transport.requests import Request as GoogleRequest
    from google.oauth2.id_token import verify_oauth2_token

    from functools import partial

    try:
        return verify_oauth2_token(credential, partial(GoogleRequest(), timeout=10), client_id)
    except TransportError:
        raise HTTPException(502, "Google sign-in is temporarily unavailable") from None
    except (GoogleAuthError, ValueError):
        raise HTTPException(401, "Google could not verify this sign-in") from None


def session_status(request: Request, response: Response):
    response.headers["Cache-Control"] = "private, no-store"
    if not enabled():
        return {"enabled": False, "user": None}

    user = workspace_user(request)
    if user:
        return {"enabled": True, "user": user}

    nonce = secrets.token_urlsafe(24)
    set_signed(response, request, NONCE_COOKIE, nonce, NONCE_AGE)
    return {"enabled": True, "user": None, "client_id": os.environ["GOOGLE_CLIENT_ID"], "nonce": nonce}


def sign_in(request: Request, response: Response, body: GoogleCredential):
    response.headers["Cache-Control"] = "private, no-store"
    require_origin(request)
    if not enabled():
        raise HTTPException(503, "Google sign-in is not configured")
    expected = signed_value(request, NONCE_COOKIE, NONCE_AGE)
    if not isinstance(expected, str):
        raise HTTPException(401, "Sign-in session expired. Refresh and try again.")
    claims = google_claims(body.credential, os.environ["GOOGLE_CLIENT_ID"])
    nonce, subject, email = claims.get("nonce"), claims.get("sub"), claims.get("email")
    if not isinstance(nonce, str) or not secrets.compare_digest(nonce.encode(), expected.encode()):
        raise HTTPException(401, "This sign-in session is no longer valid")
    if not isinstance(subject, str) or not subject or not isinstance(email, str) or claims.get("email_verified") is not True:
        raise HTTPException(401, "Google did not provide a verified account")

    user = {"id": hashlib.sha256(f"google:{subject}".encode()).hexdigest(), "email": email}
    set_signed(response, request, SESSION_COOKIE, user, SESSION_AGE)
    response.delete_cookie(NONCE_COOKIE)
    return {"enabled": True, "user": user}


def sign_out(request: Request, response: Response):
    require_origin(request)
    response.headers["Cache-Control"] = "private, no-store"
    response.delete_cookie(SESSION_COOKIE)
    response.delete_cookie(NONCE_COOKIE)
    return {"user": None}
