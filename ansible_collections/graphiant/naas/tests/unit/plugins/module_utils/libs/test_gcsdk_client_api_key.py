# -*- coding: utf-8 -*-
# Copyright (c) Graphiant, Inc. | GNU General Public License v3.0+ (see LICENSES/GPL-3.0-or-later.txt)
"""GraphiantPortalClient authentication order: access token, then API key, then username/password."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ansible_collections.graphiant.naas.plugins.module_utils.libs.gcsdk_client import (
    APIError,
    ApiException,
    ForbiddenException,
    GraphiantPortalClient,
    ServiceException,
    UnauthorizedException,
)

GOOD_TOKEN = "good-token"
GOOD_KEY = "gr-api.uuid.good"


class _FakeApiClient:
    """Stand-in for graphiant_sdk.ApiClient: only default_headers is used."""

    def __init__(self) -> None:
        self.default_headers = {"User-Agent": "ua"}


class _SdkWithSetApiKey(_FakeApiClient):
    """A graphiant-sdk that has ApiClient.set_api_key: the collection must not depend on it."""

    def set_api_key(self, api_key) -> None:
        raise AssertionError("set_api_key must not be called; the key is sent as a raw header")


def _api_key_header(client: GraphiantPortalClient):
    return [v for k, v in client.api_client.default_headers.items() if k.lower() == "x-api-key"]


def _make_client(access_token=None, api_key=None, username=None, password=None, api_client=None):
    with patch.object(GraphiantPortalClient, "__init__", return_value=None):
        client = GraphiantPortalClient()
    client.config = SimpleNamespace(username=username, password=password, host="https://h")
    client.api_client = api_client if api_client is not None else _FakeApiClient()
    client.api = MagicMock()
    client.bearer_token = None
    client.enterprise_info = None
    client.check_mode = False
    client._access_token = access_token  # pylint: disable=protected-access
    client._api_key = api_key  # pylint: disable=protected-access

    def fake_enterprise_info():
        """Accept only the good token (as bearer) or the good key (with an empty bearer)."""
        if client.bearer_token == f"Bearer {GOOD_TOKEN}":
            return {"enterprise_id": 1, "company_name": "via-token"}
        if client.bearer_token == "" and _api_key_header(client) == [GOOD_KEY]:
            return {"enterprise_id": 1, "company_name": "via-key"}
        return None

    client.get_enterprise_info = MagicMock(side_effect=fake_enterprise_info)

    def fake_password_login():
        if (client.config.username, client.config.password) != ("u", "p"):
            raise APIError("v1_auth_login_post: Got UnauthorizedException.")
        client.bearer_token = "Bearer from-password"
        client.enterprise_info = {"enterprise_id": 1, "company_name": "via-password"}

    client._login_with_password = MagicMock(side_effect=fake_password_login)  # pylint: disable=protected-access
    return client


def test_access_token_wins_and_api_key_not_sent() -> None:
    client = _make_client(access_token=GOOD_TOKEN, api_key=GOOD_KEY, username="u", password="p")
    client.set_bearer_token()
    assert client.enterprise_info["company_name"] == "via-token"
    assert client.bearer_token == f"Bearer {GOOD_TOKEN}"
    assert _api_key_header(client) == []
    client._login_with_password.assert_not_called()  # pylint: disable=protected-access


@pytest.mark.parametrize("api_client_cls", [_FakeApiClient, _SdkWithSetApiKey])
def test_api_key_used_when_no_access_token(api_client_cls) -> None:
    client = _make_client(api_key=f"  {GOOD_KEY}  ", api_client=api_client_cls())
    client.set_bearer_token()
    assert client.enterprise_info["company_name"] == "via-key"
    assert client.bearer_token == ""
    assert _api_key_header(client) == [GOOD_KEY]


def test_api_key_is_sent_as_raw_header_replacing_any_existing() -> None:
    api_client = _FakeApiClient()
    api_client.default_headers["x-api-key"] = "stale"
    client = _make_client(api_key=GOOD_KEY, api_client=api_client)
    client.set_bearer_token()
    assert client.api_client.default_headers == {"User-Agent": "ua", "X-API-Key": GOOD_KEY}


def test_rejected_access_token_falls_back_to_api_key() -> None:
    client = _make_client(access_token="expired", api_key=GOOD_KEY, username="u", password="p")
    client.set_bearer_token()
    assert client.enterprise_info["company_name"] == "via-key"
    assert client.bearer_token == ""
    client._login_with_password.assert_not_called()  # pylint: disable=protected-access


@pytest.mark.parametrize("api_client_cls", [_FakeApiClient, _SdkWithSetApiKey])
def test_rejected_api_key_is_cleared_before_password_login(api_client_cls) -> None:
    client = _make_client(api_key="revoked", username="u", password="p", api_client=api_client_cls())
    client.set_bearer_token()
    assert client.enterprise_info["company_name"] == "via-password"
    assert client.bearer_token == "Bearer from-password"
    assert _api_key_header(client) == []
    assert client.api_client.default_headers["User-Agent"] == "ua"


def test_access_token_only_rejected_without_password_keeps_message() -> None:
    client = _make_client(access_token="expired")
    with pytest.raises(APIError) as exc:
        client.set_bearer_token()
    assert str(exc.value) == (
        "Access token was invalid or expired, and username/password were not provided for fallback login."
    )


def test_token_and_key_rejected_without_password() -> None:
    client = _make_client(access_token="expired", api_key="revoked")
    with pytest.raises(APIError, match="^Access token and API key were invalid or expired"):
        client.set_bearer_token()


def test_api_key_rejected_then_password_fails() -> None:
    client = _make_client(api_key="revoked", username="u", password="wrong")
    with pytest.raises(APIError) as exc:
        client.set_bearer_token()
    assert str(exc.value).startswith(
        "API key (GRAPHIANT_API_KEY / api_key) was not accepted by the API, "
        "then username/password login also failed."
    )


def test_everything_rejected_names_both_credentials() -> None:
    client = _make_client(access_token="expired", api_key="revoked", username="u", password="wrong")
    with pytest.raises(APIError, match="Access token .* and API key .* were not accepted by the API"):
        client.set_bearer_token()


def test_no_credentials_message_mentions_api_key() -> None:
    client = _make_client()
    with pytest.raises(APIError, match="GRAPHIANT_API_KEY"):
        client.set_bearer_token()


# ---- get_enterprise_info: enterprise name lookup is best effort ----


def test_enterprise_name_lookup_failure_keeps_session() -> None:
    with patch.object(GraphiantPortalClient, "__init__", return_value=None):
        client = GraphiantPortalClient()
    client.api = MagicMock()
    client.bearer_token = ""
    client.api.v1_auth_user_get.return_value = SimpleNamespace(enterprise_id=42)
    client.api.v1_enterprises_get.side_effect = ApiException(status=403, reason="Forbidden")
    assert client.get_enterprise_info() == {"enterprise_id": 42, "company_name": None}


# ---- redirects ----


def test_api_key_is_not_sent_to_another_host_on_redirect() -> None:
    seen = {}

    class Portal(BaseHTTPRequestHandler):
        """Redirect 127.0.0.1 to localhost: the same server, but a different host to urllib3."""

        def do_GET(self) -> None:  # pylint: disable=invalid-name
            host = self.headers["Host"].split(":")[0]
            seen[host] = self.headers.get("X-API-Key")
            self.send_response(307 if host == "127.0.0.1" else 200)
            self.send_header("Location", f"http://localhost:{self.server.server_port}/")
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), Portal)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = GraphiantPortalClient(base_url=f"http://127.0.0.1:{server.server_port}")
        client._use_api_key(GOOD_KEY)  # pylint: disable=protected-access
        client.api.v1_edges_summary_get_without_preload_content(authorization="")
    finally:
        server.shutdown()
        server.server_close()
    assert seen == {"127.0.0.1": GOOD_KEY, "localhost": None}


# ---- only a rejected credential falls back; an outage does not ----


def _enterprise_info_when_api_raises(error):
    with patch.object(GraphiantPortalClient, "__init__", return_value=None):
        client = GraphiantPortalClient()
    client.api = MagicMock()
    client.api.v1_auth_user_get.side_effect = error
    client.bearer_token = "Bearer t"
    return client.get_enterprise_info()


@pytest.mark.parametrize("error", [UnauthorizedException(status=401), ForbiddenException(status=403)])
def test_enterprise_info_is_none_when_credential_rejected(error) -> None:
    assert _enterprise_info_when_api_raises(error) is None


@pytest.mark.parametrize(
    "error", [ServiceException(status=503), ApiException(status=429), ConnectionError("connection reset")]
)
def test_enterprise_info_raises_on_other_failures(error) -> None:
    with pytest.raises(APIError):
        _enterprise_info_when_api_raises(error)


@pytest.mark.parametrize("creds", [{"access_token": GOOD_TOKEN, "api_key": GOOD_KEY}, {"api_key": GOOD_KEY}])
def test_outage_does_not_try_the_next_credential(creds) -> None:
    client = _make_client(username="u", password="p", **creds)
    client.get_enterprise_info = MagicMock(side_effect=APIError("503 Service Unavailable"))
    with pytest.raises(APIError, match="no other credential was tried: 503"):
        client.set_bearer_token()
    client.get_enterprise_info.assert_called_once()
    client._login_with_password.assert_not_called()  # pylint: disable=protected-access


def test_password_login_survives_enterprise_info_failure() -> None:
    with patch.object(GraphiantPortalClient, "__init__", return_value=None):
        client = GraphiantPortalClient()
    client.config = SimpleNamespace(username="u", password="p", host="https://h")
    client.api = MagicMock()
    client.api.v1_auth_login_post.return_value = SimpleNamespace(token="from-login")
    client.enterprise_info = None
    client.get_enterprise_info = MagicMock(side_effect=APIError("503 Service Unavailable"))
    client._login_with_password()  # pylint: disable=protected-access
    assert client.bearer_token == "Bearer from-login"
