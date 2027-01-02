import logging
from typing import Optional, Union, Dict, Any
from ..utils._base_chain import Chain
from langchain_core.language_models.llms import LLM

from langchain_timbr.utils.timbr_utils import get_timbr_agent_options, build_server_url

from ..utils.general import parse_list, to_boolean, to_integer, validate_timbr_connection_params, sanitize_results
from ..utils.timbr_auth import resolve_jwt_settings, resolve_timbr_auth, resolve_conn_params_auth
from ..utils.timbr_llm_utils import determine_concept
from ..llm_wrapper.llm_wrapper import LlmWrapper
from .. import config
from ..utils import run_control

logger = logging.getLogger(__name__)


class IdentifyTimbrConceptChain(Chain):
    """
    LangChain chain for identifying relevant concepts from user prompts using Timbr knowledge graphs.
    
    This chain analyzes natural language prompts to determine the most appropriate concept(s)
    within a Timbr ontology/knowledge graph that best matches the user's intent. It uses an LLM
    to process prompts and connects to Timbr via URL and token for concept identification.
    """

    _ontology: Optional[str] = None
    
    def __init__(
        self,
        llm: Optional[LLM] = None,
        url: Optional[str] = None,
        token: Optional[str] = None,
        ontology: Optional[str] = None,
        concepts_list: Optional[Union[list[str], str]] = None,
        views_list: Optional[Union[list[str], str]] = None,
        include_logic_concepts: Optional[bool] = False,
        include_tags: Optional[Union[list[str], str]] = None,
        should_validate: Optional[bool] = False,
        retries: Optional[int] = 3,
        note: Optional[str] = '',
        agent: Optional[str] = None,
        verify_ssl: Optional[bool] = True,
        is_jwt: Optional[bool] = None,
        jwt_tenant_id: Optional[str] = None,
        conn_params: Optional[dict] = None,
        debug: Optional[bool] = False,
        enable_trace: Optional[bool] = config.enable_trace,
        conversation_id: Optional[str] = None,
        enable_memory: Optional[bool] = config.enable_memory,
        memory_window_size: Optional[int] = config.memory_window_size,
        enable_ontology_questions: Optional[bool] = config.enable_ontology_questions,
        **kwargs,
    ):
        """
        :param llm: An LLM instance or a function that takes a prompt string and returns the LLM's response (optional, will use LlmWrapper with env variables if not provided)
        :param url: Timbr server url (optional, defaults to TIMBR_URL environment variable)
        :param token: Timbr password or token value (optional, defaults to TIMBR_TOKEN environment variable)
        :param ontology: The name of the ontology/knowledge graph (optional, defaults to ONTOLOGY/TIMBR_ONTOLOGY environment variable)
        :param concepts_list: Optional specific concept options to query
        :param views_list: Optional specific view options to query
        :param include_logic_concepts: Optional boolean to include logic concepts (concepts without unique properties which only inherits from an upper level concept with filter logic) in the query.
        :param include_tags: Optional specific concepts & properties tag options to use in the query (Disabled by default. Use '*' to enable all tags or a string represents a list of tags divided by commas (e.g. 'tag1,tag2')
        :param should_validate: Whether to validate the identified concept before returning it
        :param retries: Number of retry attempts if the identified concept is invalid
        :param note: Optional additional note to extend our llm prompt
        :param agent: Optional Timbr agent name for options setup.
        :param verify_ssl: Whether to verify SSL certificates (default is True).
        :param is_jwt: Whether the token is a JWT (optional, defaults to the IS_JWT environment variable). Pass False for a regular Timbr token when IS_JWT is set.
        :param jwt_tenant_id: Tenant ID of the JWT, for multi-tenant environments (optional, defaults to the JWT_TENANT_ID environment variable when the token is a JWT).
        :param conn_params: Extra Timbr connection parameters sent with every request (e.g., 'x-api-impersonate-user').
        :param enable_trace: Whether to enable trace logging for this chain's operations (default is False).
        :param conversation_id: Optional conversation ID to associate with this chain's execution for tracking and logging in multi-turn conversations.
        :param kwargs: Additional arguments to pass to the base
        
        ## Example
        ```
        # Using explicit parameters
        identify_timbr_concept_chain = IdentifyTimbrConceptChain(
            llm=<llm or timbr_llm_wrapper instance>,
            url=<url>,
            token=<token>,
            ontology=<ontology_name>,
            concepts_list=<concepts>,
            views_list=<views>,
            include_tags=<tags>,
            note=<note>,
        )

        # Using environment variables for timbr environment (TIMBR_URL, TIMBR_TOKEN, TIMBR_ONTOLOGY)
        identify_timbr_concept_chain = IdentifyTimbrConceptChain(
            llm=<llm or timbr_llm_wrapper instance>,
        )

        # Using environment variables for both timbr environment & llm (TIMBR_URL, TIMBR_TOKEN, TIMBR_ONTOLOGY, LLM_TYPE, LLM_API_KEY, etc.)
        identify_timbr_concept_chain = IdentifyTimbrConceptChain()

        return identify_timbr_concept_chain.invoke({ "prompt": question }).get("concept", None)
        ```
        """
        super().__init__(**kwargs)
        
        # Initialize LLM - use provided one or create with LlmWrapper from env variables
        if llm is not None:
            self._llm = llm
        else:
            try:
                self._llm = LlmWrapper()
            except Exception as e:
                raise ValueError(f"Failed to initialize LLM from environment variables. Either provide an llm parameter or ensure LLM_TYPE and LLM_API_KEY environment variables are set. Error: {e}")
        
        self._url = url if url is not None else config.url
        self._token = token if token is not None else config.token
        self._verify_ssl = to_boolean(verify_ssl)
        self._is_jwt, self._jwt_tenant_id = resolve_jwt_settings(is_jwt, jwt_tenant_id)
        # A JWT is exchanged for the caller's Timbr token, which is used from here on
        self._token, self._is_jwt = resolve_timbr_auth(self._url, self._token, self._is_jwt, self._jwt_tenant_id, self._verify_ssl)
        
        # Validate required parameters
        validate_timbr_connection_params(self._url, self._token)
        
        self._debug = to_boolean(debug)
        self._conn_params = resolve_conn_params_auth(conn_params or {}, self._url, self._jwt_tenant_id, self._verify_ssl)

        self._agent = agent
        if self._agent:
            agent_options = get_timbr_agent_options(self._agent, conn_params=self._get_conn_params())

            self._ontology = agent_options.get("ontology") if "ontology" in agent_options else None
            self._concepts_list = parse_list(agent_options.get("concepts_list")) if "concepts_list" in agent_options else None
            self._views_list = parse_list(agent_options.get("views_list")) if "views_list" in agent_options else None
            self._include_logic_concepts = to_boolean(agent_options.get("include_logic_concepts")) if "include_logic_concepts" in agent_options else False
            self._include_tags = parse_list(agent_options.get("include_tags")) if "include_tags" in agent_options else None
            self._should_validate = to_boolean(agent_options.get("should_validate")) if "should_validate" in agent_options else False
            self._retries = to_integer(agent_options.get("retries") if "retries" in agent_options else retries)
            self._note = agent_options.get("note") if "note" in agent_options else ''
            if note and note != self._note:
                self._note = ((self._note + '\n') if self._note else '') + note
            self._enable_trace = to_boolean(agent_options.get("enable_trace")) if "enable_trace" in agent_options else to_boolean(enable_trace)
            self._enable_memory = to_boolean(agent_options.get("enable_memory")) if "enable_memory" in agent_options else to_boolean(enable_memory)
            self._memory_window_size = to_integer(agent_options.get("memory_window_size")) if "memory_window_size" in agent_options else to_integer(memory_window_size)
            self._enable_ontology_questions = to_boolean(agent_options.get("enable_ontology_questions")) if "enable_ontology_questions" in agent_options else to_boolean(enable_ontology_questions)
        else:
            self._ontology = ontology if ontology is not None else config.ontology
            self._concepts_list = parse_list(concepts_list)
            self._views_list = parse_list(views_list)
            self._include_logic_concepts = to_boolean(include_logic_concepts)
            self._include_tags = parse_list(include_tags)
            self._should_validate = to_boolean(should_validate)
            self._retries = to_integer(retries)
            self._note = note
            self._enable_trace = to_boolean(enable_trace)
            self._enable_memory = to_boolean(enable_memory)
            self._memory_window_size = to_integer(memory_window_size)
            self._enable_ontology_questions = to_boolean(enable_ontology_questions)

        self._enable_logging = self._enable_trace
        self._conversation_id = conversation_id


    @property
    def usage_metadata_key(self) -> str:
        return "identify_concept_usage_metadata"


    @property
    def input_keys(self) -> list:
        return ["prompt", "conversation_id"]


    @property
    def output_keys(self) -> list:
        base = [
            "ontology",
            "schema",
            "concept",
            "concept_metadata",
            "identify_concept_reason",
            "error",
            self.usage_metadata_key,
            "conversation_id",
        ]
        return list(dict.fromkeys(self.input_keys + base))


    def _refresh_ontology_version(self) -> None:
        """Refresh the ontology version once per question."""
        self._refresh_version_for(self._get_conn_params())

    def _get_conn_params(self) -> dict:
        return {
            "url": self._url,
            "token": self._token,
            "ontology": self._ontology if self._ontology is not None else config.ontology,
            "verify_ssl": self._verify_ssl,
            "is_jwt": self._is_jwt,
            "jwt_tenant_id": self._jwt_tenant_id,
            **self._conn_params,
        }


    def _call(self, inputs: Dict[str, Any], run_manager=None) -> Dict[str, str]:
        from ..utils.chain_logger import (
            AgentLogContext, new_query_id, _now,
            log_agent_start, log_agent_step, log_chain_trace, _sum_token_field,
        )
        from ..utils.memory import resolve_memory, MemoryContext, MEMORY_DISABLED

        prompt = inputs["prompt"]
        conversation_id = inputs.get("conversation_id") or self._conversation_id

        # ---- memory resolution (once per top-level invocation) ----
        _chain_ctx = self._received_chain_context
        if _chain_ctx.get("memory") is None and (self._enable_memory or config.enable_knowledge_base):
            _chain_ctx["memory"] = resolve_memory(
                llm=self._llm,
                conn_params=self._get_conn_params(),
                conversation_id=conversation_id,
                prompt=prompt,
                enable_memory=self._enable_memory,
                memory_window_size=self._memory_window_size,
                concept_names=self._concepts_list,
                agent=self._agent,
                ontology=self._ontology,
            )
        memory_ctx = _chain_ctx.get("memory")
        memory_ctx = memory_ctx if isinstance(memory_ctx, MemoryContext) else None

        _log_ctx = self._received_log_ctx

        if _log_ctx is None and self._enable_logging:
            _query_id = new_query_id()
            _log_ctx = AgentLogContext(
                query_id=_query_id,
                agent_name=self._agent or "",
                ontology=self._ontology or "",
                url=build_server_url(self._url, config.thrift_host, config.thrift_port),
                token=self._token,
                chain_type="IdentifyTimbrConceptChain",
                start_time=_now(),
                prompt=prompt,
                enable_trace=self._enable_trace,
                is_delegated=False,
                conversation_id=conversation_id or _query_id,
                verify_ssl=self._verify_ssl,
            )
            log_agent_start(_log_ctx, self._ontology, None)
            self._owned_log_ctx = _log_ctx

        if _log_ctx:
            _log_ctx.current_step = "identifying_concept"
            log_agent_step(_log_ctx)

        _chain_start = _now()
        run_control.checkpoint("identify_concept")
        try:
            from ..kbclient import fetch_rules
            kb_rules = fetch_rules(
                self._get_conn_params(), agent=self._agent, ontology=self._ontology
            )
            res = determine_concept(
                question=prompt,
                llm=self._llm,
                conn_params=self._get_conn_params(),
                concepts_list=self._concepts_list,
                views_list=self._views_list,
                include_logic_concepts=self._include_logic_concepts,
                include_tags=self._include_tags,
                should_validate=self._should_validate,
                retries=self._retries,
                note=self._note,
                debug=self._debug,
                memory_context=memory_ctx,
                enable_ontology_questions=self._enable_ontology_questions,
                rules=kb_rules,
            )
        except Exception as exc:
            if run_control.is_cancelled():
                raise  # recorded as cancelled by the base Chain
            error = str(exc)
            logger.error("IdentifyTimbrConceptChain determine_concept failed: %s", error)
            if _log_ctx:
                log_chain_trace(
                    ctx=_log_ctx,
                    chain_type="IdentifyTimbrConceptChain",
                    start_time=_chain_start,
                    status="failed",
                    question=prompt,
                    ontology=self._ontology,
                    schema=None,
                    concept=None,
                    chain_output={"error": error},
                    error=error,
                    usage_metadata={},
                )
            return sanitize_results(
                self.output_keys,
                {
                    **inputs,
                    "ontology": self._ontology,
                    "schema": None,
                    "concept": None,
                    "concept_metadata": None,
                    "identify_concept_reason": None,
                    "error": error,
                    self.usage_metadata_key: {},
                    "conversation_id": conversation_id or (_log_ctx.query_id if _log_ctx else None),
                },
            )

        usage_metadata = res.pop("usage_metadata", {})
        _duration_ms = res.pop("duration_ms", 0)
        concept = res.get("concept")

        if _log_ctx:
            if concept:
                _log_ctx.concept = concept

        _chain_ctx = self._received_chain_context
        _chain_ctx["duration"]["IdentifyTimbrConceptChain"] = _duration_ms
        if res.get("identify_concept_reason"):
            _chain_ctx["reasoning"]["identify_concept_reason"] = res["identify_concept_reason"]
        _chain_ctx["tokens"]["IdentifyTimbrConceptChain"] = {
            "total_tokens": _sum_token_field(usage_metadata, "total_tokens", "approximate"),
            "input_tokens":  _sum_token_field(usage_metadata, "input_tokens"),
            "output_tokens": _sum_token_field(usage_metadata, "output_tokens"),
        }

        result = {
            **inputs,
            **res,
            self.usage_metadata_key: usage_metadata,
            "conversation_id": conversation_id or (_log_ctx.query_id if _log_ctx else None),
        }

        if _log_ctx:
            log_chain_trace(
                ctx=_log_ctx,
                chain_type="IdentifyTimbrConceptChain",
                start_time=_chain_start,
                status="completed",
                question=prompt,
                ontology=self._ontology,
                schema=res.get("schema"),
                concept=concept,
                chain_output={"concept": concept, "identify_concept_reason": result.get("identify_concept_reason")},
                usage_metadata=usage_metadata,
            )

        return sanitize_results(self.output_keys, result)
