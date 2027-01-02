"""Unit tests for exchanging a JWT for a Timbr token (utils/timbr_auth.py). No real OAuth or Timbr calls."""
import inspect

import pytest
from unittest.mock import Mock, patch

import langchain_timbr
from langchain_timbr import TimbrSqlAgent, config, create_timbr_sql_agent
from langchain_timbr.langchain.execute_timbr_query_chain import ExecuteTimbrQueryChain
from langchain_timbr.timbr_llm_connector import TimbrLlmConnector
from langchain_timbr.utils import timbr_auth, timbr_utils
from langchain_timbr.utils.timbr_auth import exchange_jwt, resolve_jwt_settings, resolve_timbr_auth

URL = "https://timbr.example"
JWT = "eyJ.header.payload-signature"
TIMBR_TOKEN = "tk_exchanged"


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    exchange_jwt.cache_clear()
    timbr_auth._spn_timbr_token.cache_clear()
    for name in ("jwt_client_id", "jwt_client_secret", "jwt_scope", "jwt_tenant_id"):
        monkeypatch.setattr(config, name, None)
    monkeypatch.setattr(config, "is_jwt", False)
    yield
    exchange_jwt.cache_clear()
    timbr_auth._spn_timbr_token.cache_clear()


@pytest.fixture
def show_token():
    with patch.object(timbr_auth, "run_query", return_value=[{"token": TIMBR_TOKEN}]) as mock:
        yield mock


def _aad_response(status=200, body=None):
    response = Mock(status_code=status)
    response.json.return_value = body if body is not None else {"access_token": JWT}
    return response


class TestExchange:
    def test_timbr_token_is_not_exchanged(self, show_token):
        assert resolve_timbr_auth(URL, "tk_static", False) == ("tk_static", False)
        show_token.assert_not_called()

    def test_jwt_is_exchanged_for_timbr_token(self, show_token):
        assert resolve_timbr_auth(URL, JWT, True, "tenant-1") == (TIMBR_TOKEN, False)

        query, conn_params = show_token.call_args.args
        assert query == "SHOW TOKEN"
        assert conn_params["token"] == JWT
        assert conn_params["is_jwt"] is True
        assert conn_params["jwt_tenant_id"] == "tenant-1"

    def test_exchange_is_cached_per_jwt(self, show_token):
        resolve_timbr_auth(URL, JWT, True)
        resolve_timbr_auth(URL, JWT, True)
        assert show_token.call_count == 1

        resolve_timbr_auth(URL, JWT + "-other", True)
        assert show_token.call_count == 2

    def test_rejected_jwt_raises_clear_error(self):
        server_error = Exception("Error: Error running query: 401 Unauthorized: Error: Audience doesn't match")
        with patch.object(timbr_auth, "run_query", side_effect=server_error):
            with pytest.raises(ValueError) as exc_info:
                resolve_timbr_auth(URL, JWT, True)

        message = str(exc_info.value)
        assert "Timbr rejected the JWT token" in message
        assert "Audience doesn't match" in message
        assert JWT not in message

    def test_other_exchange_failure_raises(self):
        with patch.object(timbr_auth, "run_query", side_effect=Exception("Connection refused")):
            with pytest.raises(ValueError, match="Failed to exchange the JWT token.*Connection refused"):
                resolve_timbr_auth(URL, JWT, True)

    def test_failed_exchange_is_not_cached(self, show_token):
        show_token.side_effect = [Exception("timeout"), [{"token": TIMBR_TOKEN}]]
        with pytest.raises(ValueError):
            resolve_timbr_auth(URL, JWT, True)
        assert resolve_timbr_auth(URL, JWT, True) == (TIMBR_TOKEN, False)

    def test_empty_show_token_raises(self):
        with patch.object(timbr_auth, "run_query", return_value=[]):
            with pytest.raises(ValueError, match="SHOW TOKEN returned no token"):
                resolve_timbr_auth(URL, JWT, True)

    def test_no_url_returns_inputs_for_validation(self, show_token):
        assert resolve_timbr_auth(None, JWT, True) == (JWT, True)
        show_token.assert_not_called()


class TestServicePrincipalFromEnv:
    @pytest.fixture
    def spn_env(self, monkeypatch):
        monkeypatch.setattr(config, "jwt_tenant_id", "tenant-1")
        monkeypatch.setattr(config, "jwt_client_id", "client-1")
        monkeypatch.setattr(config, "jwt_client_secret", "s3cret")
        monkeypatch.setattr(config, "jwt_scope", "api://timbr-app/.default")

    def test_no_token_and_no_spn_env_is_left_to_validation(self, show_token):
        assert resolve_timbr_auth(URL, None, False) == (None, False)
        show_token.assert_not_called()

    def test_spn_env_gets_jwt_and_exchanges_it(self, spn_env, show_token):
        with patch.object(timbr_auth.requests, "post", return_value=_aad_response()) as post:
            assert resolve_timbr_auth(URL, None, False) == (TIMBR_TOKEN, False)

        assert post.call_args.args[0] == "https://login.microsoftonline.com/tenant-1/oauth2/v2.0/token"
        assert post.call_args.kwargs["data"] == {
            "client_id": "client-1",
            "client_secret": "s3cret",
            "scope": "api://timbr-app/.default",
            "grant_type": "client_credentials",
        }
        assert show_token.call_args.args[1]["token"] == JWT

    def test_spn_token_is_cached(self, spn_env, show_token):
        with patch.object(timbr_auth.requests, "post", return_value=_aad_response()) as post:
            resolve_timbr_auth(URL, None, False)
            resolve_timbr_auth(URL, None, False)
        assert post.call_count == 1
        assert show_token.call_count == 1

    def test_explicit_token_wins_over_spn_env(self, spn_env, show_token):
        with patch.object(timbr_auth.requests, "post") as post:
            assert resolve_timbr_auth(URL, "tk_static", False) == ("tk_static", False)
        post.assert_not_called()

    def test_partial_spn_env_lists_missing_vars(self, monkeypatch):
        monkeypatch.setattr(config, "jwt_client_secret", "s3cret")
        with pytest.raises(ValueError) as exc_info:
            resolve_timbr_auth(URL, None, False)
        message = str(exc_info.value)
        assert "JWT_TENANT_ID" in message and "JWT_CLIENT_ID" in message and "JWT_SCOPE" in message
        assert "JWT_CLIENT_SECRET" not in message
        assert "s3cret" not in message

    def test_spn_vars_without_secret_are_ignored(self, monkeypatch, show_token):
        # e.g. CI sets JWT_TENANT_ID / JWT_CLIENT_ID / JWT_SCOPE for another JWT flow
        monkeypatch.setattr(config, "jwt_tenant_id", "tenant-1")
        monkeypatch.setattr(config, "jwt_client_id", "client-1")
        monkeypatch.setattr(config, "jwt_scope", "api://timbr-app/.default")
        assert resolve_timbr_auth(URL, None, False) == (None, False)
        show_token.assert_not_called()

    def test_aad_failure_raises_without_secret(self, spn_env):
        body = {"error": "invalid_client", "error_description": "AADSTS7000215: Invalid client secret provided."}
        with patch.object(timbr_auth.requests, "post", return_value=_aad_response(401, body)):
            with pytest.raises(ValueError) as exc_info:
                resolve_timbr_auth(URL, None, False)
        message = str(exc_info.value)
        assert "invalid_client" in message and "HTTP 401" in message
        assert "s3cret" not in message


class TestChainsUseExchangedToken:
    def test_chain_sends_timbr_token_as_api_key(self, show_token):
        chain = ExecuteTimbrQueryChain(llm=Mock(), url=URL, token=JWT, is_jwt=True, jwt_tenant_id="tenant-1", ontology="ont")
        conn_params = chain._get_conn_params()
        assert conn_params["token"] == TIMBR_TOKEN
        assert conn_params["is_jwt"] is False

        session = Mock()
        with patch.object(timbr_utils, "_get_session", return_value=session), \
             patch.object(timbr_utils.timbr_http_connector, "_parse_response", return_value=[]):
            timbr_utils._run_query_pooled(query="SELECT 1", **{k: v for k, v in conn_params.items() if k != "additional_headers"})
        headers = session.post.call_args.kwargs["headers"]
        assert headers["x-api-key"] == TIMBR_TOKEN
        assert "x-jwt-token" not in headers

    def test_chain_with_timbr_token_is_unchanged(self, show_token):
        chain = ExecuteTimbrQueryChain(llm=Mock(), url=URL, token="tk_static", ontology="ont")
        assert chain._get_conn_params()["token"] == "tk_static"
        show_token.assert_not_called()

    def test_chain_without_token_still_raises_validation_error(self, monkeypatch, show_token):
        monkeypatch.setattr(config, "token", None)
        with pytest.raises(ValueError, match="Token must be provided"):
            ExecuteTimbrQueryChain(llm=Mock(), url=URL, ontology="ont")

    def test_jwt_inside_conn_params_is_exchanged(self, show_token):
        chain = ExecuteTimbrQueryChain(
            llm=Mock(), url=URL, token="tk_static", ontology="ont",
            conn_params={"token": JWT, "is_jwt": True},
        )
        conn_params = chain._get_conn_params()
        assert conn_params["token"] == TIMBR_TOKEN
        assert conn_params["is_jwt"] is False

    def test_llm_connector_exchanges_jwt(self, show_token):
        connector = TimbrLlmConnector(llm=Mock(), url=URL, token=JWT, is_jwt=True)
        conn_params = connector._get_conn_params()
        assert conn_params["token"] == TIMBR_TOKEN
        assert conn_params["is_jwt"] is False


# Everything a caller can construct with is_jwt / jwt_tenant_id.
JWT_ENTRY_POINTS = [
    getattr(langchain_timbr, name) for name in (
        "IdentifyTimbrConceptChain", "GenerateTimbrSqlChain", "ValidateTimbrSqlChain",
        "ExecuteTimbrQueryChain", "GenerateAnswerChain",
        "IdentifyConceptNode", "GenerateTimbrSqlNode", "ValidateSemanticSqlNode",
        "ExecuteSemanticQueryNode", "GenerateResponseNode",
        "TimbrSqlAgent", "create_timbr_sql_agent", "TimbrLlmConnector",
    )
]


def _conn_params_of(obj):
    """Connection parameters of a chain, or of the chain a node / agent wraps."""
    for attr in ("chain", "_chain"):
        obj = getattr(obj, attr, obj)
    return obj._get_conn_params()


class TestJwtSettingsFromEnv:
    """IS_JWT / JWT_TENANT_ID apply to whatever the caller did not pass."""

    @pytest.fixture
    def jwt_env(self, monkeypatch):
        monkeypatch.setattr(config, "is_jwt", True)
        monkeypatch.setattr(config, "jwt_tenant_id", "tenant-env")

    @pytest.mark.parametrize("entry_point", JWT_ENTRY_POINTS, ids=lambda e: e.__name__)
    def test_every_entry_point_reads_the_env(self, entry_point, jwt_env, show_token):
        built = entry_point(llm=Mock(), url=URL, token=JWT)

        # Exactly one exchange, of the JWT: a second would mean an inner chain read
        # IS_JWT again and tried to exchange the Timbr token it was handed.
        assert show_token.call_count == 1
        assert show_token.call_args.args[1]["token"] == JWT
        assert show_token.call_args.args[1]["jwt_tenant_id"] == "tenant-env"
        conn_params = _conn_params_of(built)
        assert conn_params["token"] == TIMBR_TOKEN
        assert conn_params["is_jwt"] is False
        # The tenant is part of the metadata cache identity, as when passed explicitly.
        assert conn_params["jwt_tenant_id"] == "tenant-env"

    @pytest.mark.parametrize("entry_point", JWT_ENTRY_POINTS, ids=lambda e: e.__name__)
    def test_explicit_false_wins_over_env(self, entry_point, jwt_env, show_token):
        built = entry_point(llm=Mock(), url=URL, token="tk_static", is_jwt=False)
        show_token.assert_not_called()
        assert _conn_params_of(built)["token"] == "tk_static"

    @pytest.mark.parametrize("entry_point", JWT_ENTRY_POINTS, ids=lambda e: e.__name__)
    def test_signature_can_tell_not_passed_from_false(self, entry_point):
        target = entry_point.__init__ if inspect.isclass(entry_point) else entry_point
        parameters = inspect.signature(target).parameters
        assert parameters["is_jwt"].default is None
        assert parameters["jwt_tenant_id"].default is None

    @pytest.mark.parametrize("make_agent", [TimbrSqlAgent, create_timbr_sql_agent], ids=lambda e: e.__name__)
    def test_answering_agent_exchanges_once(self, make_agent, jwt_env, show_token):
        # GenerateAnswerChain builds an ExecuteTimbrQueryChain from its exchanged token.
        agent = make_agent(llm=Mock(), url=URL, token=JWT, generate_answer=True)
        assert show_token.call_count == 1
        inner = agent._chain._execute_chain._get_conn_params()
        assert inner["token"] == TIMBR_TOKEN
        assert inner["is_jwt"] is False

    def test_connector_chains_do_not_exchange_again(self, jwt_env, show_token):
        connector = TimbrLlmConnector(llm=Mock(), url=URL, token=JWT)
        chain = ExecuteTimbrQueryChain(llm=Mock(), **connector._get_conn_params())
        assert show_token.call_count == 1
        assert chain._get_conn_params()["token"] == TIMBR_TOKEN

    def test_explicit_tenant_wins_over_env(self, jwt_env):
        assert resolve_jwt_settings(None, "tenant-1") == (True, "tenant-1")

    def test_env_tenant_applies_to_an_explicit_jwt(self, monkeypatch):
        monkeypatch.setattr(config, "jwt_tenant_id", "tenant-env")
        assert resolve_jwt_settings(True, None) == (True, "tenant-env")

    def test_env_tenant_is_not_applied_to_a_timbr_token(self, monkeypatch):
        # JWT_TENANT_ID is also set for service principals; a plain token has no tenant.
        monkeypatch.setattr(config, "jwt_tenant_id", "tenant-env")
        assert resolve_jwt_settings(None, None) == (False, None)
        assert resolve_jwt_settings(False, None) == (False, None)

    def test_empty_env_tenant_means_none(self, monkeypatch):
        monkeypatch.setattr(config, "jwt_tenant_id", "")
        assert resolve_jwt_settings(True, None) == (True, None)

    def test_string_flags_are_parsed(self, jwt_env):
        assert resolve_jwt_settings("false", None) == (False, None)
        assert resolve_jwt_settings("true", None) == (True, "tenant-env")

    def test_rejected_token_error_mentions_is_jwt(self, jwt_env):
        with patch.object(timbr_auth, "run_query", side_effect=Exception("Error: 401 Unauthorized")):
            with pytest.raises(ValueError, match="unset IS_JWT or pass is_jwt=False"):
                ExecuteTimbrQueryChain(llm=Mock(), url=URL, token="tk_static")
