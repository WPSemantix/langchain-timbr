from typing import Optional, Dict, Any, Union
from ..utils._base_chain import Chain
from langchain_core.language_models.llms import LLM

from langchain_timbr.utils.timbr_utils import get_timbr_agent_options, build_server_url

from ..utils.general import to_boolean, to_integer, parse_list, validate_timbr_connection_params, sanitize_results
from ..utils.timbr_auth import resolve_jwt_settings, resolve_timbr_auth, resolve_conn_params_auth
from ..utils.timbr_llm_utils import answer_question, _wrap_llm_usage
from ..llm_wrapper.llm_wrapper import LlmWrapper
from .. import config
from ..utils import run_control
from ..utils.run_details import history_sql_reason, merge_breakdown

from .execute_timbr_query_chain import ExecuteTimbrQueryChain

class GenerateAnswerChain(Chain):
    """
    Chain that generates an answer based on a given prompt and rows of data.
    It uses the LLM to build a human-readable answer.

    This chain connects to a Timbr server via the provided URL and token to generate contextual
    answers from query results using an LLM. When rows are not provided, it automatically
    executes a query against the specified ontology using the embedded ExecuteTimbrQueryChain.
    """

    _ontology: Optional[str] = None

    def __init__(
        self,
        llm: Optional[LLM] = None,
        url: Optional[str] = None,
        token: Optional[str] = None,
        ontology: Optional[str] = None,
        schema: Optional[str] = 'dtimbr',
        concept: Optional[str] = None,
        concepts_list: Optional[Union[list, str]] = None,
        views_list: Optional[Union[list, str]] = None,
        include_logic_concepts: Optional[bool] = False,
        include_tags: Optional[Union[list, str]] = None,
        exclude_properties: Optional[Union[list, str]] = None,
        should_validate_sql: Optional[bool] = config.should_validate_sql,
        retries: Optional[int] = 3,
        max_limit: Optional[int] = config.llm_default_limit,
        retry_if_no_results: Optional[bool] = config.retry_if_no_results,
        no_results_max_retries: Optional[int] = 2,
        db_is_case_sensitive: Optional[bool] = False,
        graph_depth: Optional[int] = 1,
        max_graph_depth: Optional[int] = config.max_graph_depth,
        enable_reasoning: Optional[bool] = None,
        reasoning_steps: Optional[int] = None,
        note: Optional[str] = '',
        agent: Optional[str] = None,
        verify_ssl: Optional[bool] = True,
        is_jwt: Optional[bool] = None,
        jwt_tenant_id: Optional[str] = None,
        conn_params: Optional[dict] = None,
        debug: Optional[bool] = False,
        enable_trace: Optional[bool] = config.enable_trace,
        enable_history: Optional[bool] = config.enable_history,
        save_results: Optional[bool] = config.history_save_results,
        conversation_id: Optional[str] = None,
        enable_memory: Optional[bool] = config.enable_memory,
        memory_window_size: Optional[int] = config.memory_window_size,        
        enable_technical_context: Optional[bool] = config.enable_technical_context,
        technical_context_mode: Optional[str] = config.technical_context_mode,
        technical_context_max_tokens: Optional[int] = config.technical_context_max_tokens,
        technical_context_properties: Optional[Union[list[str], str]] = None,
        metadata_context_mode: Optional[str] = config.metadata_context_mode,
        metadata_context_max_tokens: Optional[int] = config.metadata_context_max_tokens,
        enable_ontology_questions: Optional[bool] = config.enable_ontology_questions,
        answer_max_rows: Optional[int] = None,
        answer_max_chars: Optional[int] = None,
        answer_mode: Optional[str] = None,
        **kwargs,
    ):
        """
        :param llm: An LLM instance or a function that takes a prompt string and returns the LLM’s response (optional, will use LlmWrapper with env variables if not provided)
        :param url: Timbr server url (optional, defaults to TIMBR_URL environment variable)
        :param token: Timbr password or token value (optional, defaults to TIMBR_TOKEN environment variable)
        :param ontology: Name of the ontology/knowledge graph (optional). Required when rows are not provided so the chain can fall back to executing a query.
        :param schema: Optional specific schema name to query (default is ‘dtimbr’).
        :param concept: Optional specific concept name to query.
        :param concepts_list: Optional specific concept options to query.
        :param views_list: Optional specific view options to query.
        :param include_logic_concepts: Optional boolean to include logic concepts in the query.
        :param include_tags: Optional specific concepts & properties tag options to use in the query.
        :param exclude_properties: Optional specific properties to exclude from the query.
        :param should_validate_sql: Whether to validate the SQL before executing it.
        :param retries: Number of retry attempts if the generated SQL is invalid.
        :param max_limit: Maximum number of rows to return.
        :param retry_if_no_results: Whether to retry if the query returns no rows.
        :param no_results_max_retries: Number of retry attempts when query returns no rows.
        :param db_is_case_sensitive: Whether the database is case sensitive (default is False).
        :param graph_depth: Maximum number of relationship hops to traverse from the source concept (default is 1).
        :param max_graph_depth: Upper bound for the reachability graph used by dynamic metadata-context building (default from config.max_graph_depth).
        :param enable_reasoning: Whether to enable reasoning during SQL generation.
        :param reasoning_steps: Number of reasoning steps to perform if reasoning is enabled.
        :param note: Optional additional note to extend our llm prompt
        :param agent: Optional Timbr agent name for options setup.
        :param verify_ssl: Whether to verify SSL certificates (default is True).
        :param is_jwt: Whether the token is a JWT (optional, defaults to the IS_JWT environment variable). Pass False for a regular Timbr token when IS_JWT is set.
        :param jwt_tenant_id: Tenant ID of the JWT, for multi-tenant environments (optional, defaults to the JWT_TENANT_ID environment variable when the token is a JWT).
        :param conn_params: Extra Timbr connection parameters sent with every request (e.g., ‘x-api-impersonate-user’).
        :param enable_trace: Whether to enable trace (default is False).
        :param enable_history: Whether to enable history (default is True).
        :param save_results: Whether to save results in history when enable_history is True (default is False).
        :param conversation_id: Optional conversation ID to associate with this chain's execution for tracking and logging in multi-turn conversations.
        :param answer_max_rows: Rows of the query result the answer LLM reads (default ANSWER_PROMPT_MAX_ROWS). The caller still gets every row.
        :param answer_max_chars: Character budget for the query result in the answer prompt (default ANSWER_PROMPT_MAX_CHARS).
        :param answer_mode: 'full' (default, env TIMBR_ANSWER_MODE) or 'compact' (at most 3 sentences, no reprinting of the result table).
        

        ## Example
        ```
        # Using explicit parameters
        generate_answer_chain = GenerateAnswerChain(
            llm=<llm or timbr_llm_wrapper instance>,
            url=<url>,
            token=<token>
        )

        # Using environment variables for timbr environment (TIMBR_URL, TIMBR_TOKEN)
        generate_answer_chain = GenerateAnswerChain(
            llm=<llm or timbr_llm_wrapper instance>
        )
        
        # Using environment variables for both timbr environment & llm (TIMBR_URL, TIMBR_TOKEN, LLM_TYPE, LLM_API_KEY, etc.)
        generate_answer_chain = GenerateAnswerChain()

        return generate_answer_chain.invoke({ "prompt": prompt, "rows": rows }).get("answer", [])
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

            self._ontology = agent_options.get("ontology") if "ontology" in agent_options else ontology
            self._schema = agent_options.get("schema") if "schema" in agent_options else schema
            self._concept = agent_options.get("concept") if "concept" in agent_options else concept

            self._note = agent_options.get("note") if "note" in agent_options else ''
            if note and note != self._note:
                self._note = ((self._note + '\n') if self._note else '') + note
            self._enable_trace = to_boolean(agent_options.get("enable_trace")) if "enable_trace" in agent_options else to_boolean(enable_trace)
            self._enable_history = to_boolean(agent_options.get("enable_history")) if "enable_history" in agent_options else to_boolean(enable_history)
            self._save_results = to_boolean(agent_options.get("history_save_results")) if "history_save_results" in agent_options else to_boolean(save_results)
            self._enable_memory = to_boolean(agent_options.get("enable_memory")) if "enable_memory" in agent_options else to_boolean(enable_memory)
            self._memory_window_size = to_integer(agent_options.get("memory_window_size")) if "memory_window_size" in agent_options else to_integer(memory_window_size)
            self._enable_technical_context = to_boolean(agent_options.get("enable_technical_context")) if "enable_technical_context" in agent_options else to_boolean(enable_technical_context)
            self._technical_context_mode = agent_options.get("technical_context_mode") if "technical_context_mode" in agent_options else technical_context_mode
            self._technical_context_max_tokens = to_integer(agent_options.get("technical_context_max_tokens")) if "technical_context_max_tokens" in agent_options else to_integer(technical_context_max_tokens)
            self._technical_context_properties = parse_list(agent_options.get("technical_context_properties")) if "technical_context_properties" in agent_options else parse_list(technical_context_properties)
            self._metadata_context_mode = (
                agent_options.get("metadata_context_mode")
                if "metadata_context_mode" in agent_options
                else metadata_context_mode
            )
            self._metadata_context_max_tokens = (
                to_integer(agent_options.get("metadata_context_max_tokens"))
                if "metadata_context_max_tokens" in agent_options
                else to_integer(metadata_context_max_tokens)
            )
            self._enable_ontology_questions = to_boolean(agent_options.get("enable_ontology_questions")) if "enable_ontology_questions" in agent_options else to_boolean(enable_ontology_questions)
            self._answer_max_rows = to_integer(agent_options.get("answer_max_rows")) if "answer_max_rows" in agent_options else (to_integer(answer_max_rows) if answer_max_rows is not None else None)
            self._answer_max_chars = to_integer(agent_options.get("answer_max_chars")) if "answer_max_chars" in agent_options else (to_integer(answer_max_chars) if answer_max_chars is not None else None)
            self._answer_mode = agent_options.get("answer_mode") if "answer_mode" in agent_options else answer_mode
        else:
            self._note = note
            self._enable_trace = to_boolean(enable_trace)
            self._enable_history = to_boolean(enable_history)
            self._save_results = to_boolean(save_results)
            self._ontology = ontology
            self._schema = schema
            self._concept = concept
            self._enable_memory = to_boolean(enable_memory)
            self._memory_window_size = to_integer(memory_window_size)
            self._enable_technical_context = to_boolean(enable_technical_context)
            self._technical_context_mode = technical_context_mode
            self._technical_context_max_tokens = to_integer(technical_context_max_tokens)
            self._technical_context_properties = parse_list(technical_context_properties)
            self._metadata_context_mode = metadata_context_mode
            self._metadata_context_max_tokens = to_integer(metadata_context_max_tokens)
            self._enable_ontology_questions = to_boolean(enable_ontology_questions)
            self._answer_max_rows = to_integer(answer_max_rows) if answer_max_rows is not None else None
            self._answer_max_chars = to_integer(answer_max_chars) if answer_max_chars is not None else None
            self._answer_mode = answer_mode

        self._enable_logging = self._enable_trace or self._enable_history
        self._conversation_id = conversation_id

        _exclude_properties = parse_list(exclude_properties) if exclude_properties is not None else ['entity_id', 'entity_type', 'entity_label']
        self._execute_chain = ExecuteTimbrQueryChain(
            llm=self._llm,
            url=self._url,
            token=self._token,
            ontology=self._ontology,
            schema=self._schema,
            concept=self._concept,
            concepts_list=parse_list(concepts_list),
            views_list=parse_list(views_list),
            include_logic_concepts=to_boolean(include_logic_concepts),
            include_tags=parse_list(include_tags),
            exclude_properties=_exclude_properties,
            should_validate_sql=to_boolean(should_validate_sql),
            retries=to_integer(retries),
            max_limit=to_integer(max_limit),
            retry_if_no_results=to_boolean(retry_if_no_results),
            no_results_max_retries=to_integer(no_results_max_retries),
            # Pass the raw user note (not the agent+user merge) — the child re-reads the
            # agent note via agent=agent and would otherwise duplicate it.
            note=note,
            db_is_case_sensitive=to_boolean(db_is_case_sensitive),
            graph_depth=to_integer(graph_depth),
            max_graph_depth=to_integer(max_graph_depth),
            agent=agent,
            verify_ssl=self._verify_ssl,
            is_jwt=self._is_jwt,
            jwt_tenant_id=self._jwt_tenant_id,
            conn_params=self._get_conn_params(),
            enable_reasoning=to_boolean(enable_reasoning) if enable_reasoning is not None else None,
            reasoning_steps=to_integer(reasoning_steps) if reasoning_steps is not None else None,
            debug=self._debug,
            enable_trace=enable_trace,
            # This chain writes the history row; the execute step must not add a second one.
            enable_sql_history=False,
            conversation_id=conversation_id,
            enable_memory=self._enable_memory,
            memory_window_size=self._memory_window_size,
            enable_technical_context=self._enable_technical_context,
            technical_context_mode=self._technical_context_mode,
            technical_context_max_tokens=self._technical_context_max_tokens,
            technical_context_properties=self._technical_context_properties,
            metadata_context_mode=self._metadata_context_mode,
            metadata_context_max_tokens=self._metadata_context_max_tokens,
            enable_ontology_questions=self._enable_ontology_questions,
        )


    @property
    def usage_metadata_key(self) -> str:
        return "generate_answer_usage_metadata"


    @property
    def input_keys(self) -> list:
        return ["prompt", "conversation_id"]


    @property
    def output_keys(self) -> list:
        base = [
            "answer", self.usage_metadata_key, "conversation_id", "query_id",
            "rows", "sql", "ontology", "schema", "concept", "error",
            "reasoning_status", "identify_concept_reason", "generate_sql_reason",
            "execute_timbr_usage_metadata", "is_truncated", "row_limit",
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
    

    def _merge_usage_metadata(self, current: dict, new: dict) -> dict:
        keys_to_sum = ['approximate', 'input_tokens', 'output_tokens', 'total_tokens']
        for outer_key, outer_value in new.items():
            if isinstance(outer_value, dict):
                if outer_key not in current:
                    current[outer_key] = {}
                for inner_key, inner_value in outer_value.items():
                    if inner_key in keys_to_sum:
                        current_val = current[outer_key].get(inner_key, 0)
                        if isinstance(inner_value, (int, float)) and isinstance(current_val, (int, float)):
                            current[outer_key][inner_key] = current_val + inner_value
                        else:
                            current[outer_key][inner_key] = inner_value
                    else:
                        current[outer_key][inner_key] = inner_value
            else:
                current[outer_key] = outer_value
        return current

    def _call(self, inputs: Dict[str, Any], run_manager=None) -> Dict[str, str]:
        from ..utils.chain_logger import (
            AgentLogContext, new_query_id, _now,
            log_agent_start, log_agent_step, log_agent_history, log_chain_trace,
            determine_status, get_llm_type, get_llm_model, _sum_token_field,
            kb_examples_used,
        )
        from ..utils.memory import resolve_memory, MemoryContext, MEMORY_DISABLED

        prompt = inputs["prompt"]
        rows = inputs.get("rows")
        sql = inputs.get("sql")
        conversation_id = inputs.get("conversation_id") or self._conversation_id

        _log_ctx = self._received_log_ctx

        if _log_ctx is None and self._enable_logging:
            _query_id = new_query_id()
            _log_ctx = AgentLogContext(
                query_id=_query_id,
                agent_name=self._agent or "",
                url=build_server_url(self._url, config.thrift_host, config.thrift_port),
                token=self._token,
                chain_type="GenerateAnswerChain",
                start_time=_now(),
                prompt=prompt,
                enable_trace=self._enable_trace,
                is_delegated=False,
                conversation_id=conversation_id or _query_id,
                ontology=self._ontology,
                schema=self._schema,
                concept=self._concept,
                verify_ssl=self._verify_ssl,
            )
            log_agent_start(_log_ctx, _log_ctx.ontology, _log_ctx.schema)
            self._owned_log_ctx = _log_ctx

        # ---- memory resolution (once per top-level invocation) ----
        _memory_usage = {}
        _chain_ctx = self._received_chain_context
        if _chain_ctx.get("memory") is None and (self._enable_memory or config.enable_knowledge_base):
            import time as _mem_time
            _mem_start = _mem_time.monotonic()
            _memory_timings = {}
            _chain_ctx["memory"] = resolve_memory(
                llm=_wrap_llm_usage(self._llm, _memory_usage, "memory_context"),
                conn_params=self._get_conn_params(),
                conversation_id=conversation_id,
                prompt=prompt,
                enable_memory=self._enable_memory,
                memory_window_size=self._memory_window_size,
                concept_names=self._concepts_list if hasattr(self, '_concepts_list') else None,
                agent=self._agent,
                ontology=self._ontology,
                timings=_memory_timings,
            )
            _chain_ctx["duration"]["memory_context"] = int((_mem_time.monotonic() - _mem_start) * 1000)
            merge_breakdown(_chain_ctx.setdefault("duration_breakdown", {}), {"memory": _memory_timings})
        memory_ctx = _chain_ctx.get("memory")
        memory_ctx = memory_ctx if isinstance(memory_ctx, MemoryContext) else None

        execute_result = {}
        if rows is None:
            execute_result = self._execute_chain.invoke(
                {
                    "prompt": prompt,
                    "conversation_id": conversation_id,
                    "chain_context": _chain_ctx,
                },
                # The context in use, not only a received one: standalone, passing None
                # made the execute chain open a second running row nobody closed.
                log_ctx=_log_ctx,
            )
            # Sync chain_context updates made by the execute chain back into our context
            if execute_result.get("chain_context"):
                self._received_chain_context = execute_result["chain_context"]
            rows = execute_result.get("rows")
            sql = execute_result.get("sql") or sql
            conversation_id = execute_result.get("conversation_id") or conversation_id

        if _log_ctx:
            if not _log_ctx.ontology:
                _log_ctx.ontology = execute_result.get("ontology") or self._ontology or ""
            _log_ctx.current_step = "generating_answer"
            log_agent_step(_log_ctx)
            # Persist memory follow-up state
            if memory_ctx and memory_ctx.is_follow_up:
                _log_ctx.is_follow_up = True
                _log_ctx.parent_query_id = memory_ctx.parent_message_id
            if memory_ctx:
                _log_ctx.kb_examples = kb_examples_used(memory_ctx) or _log_ctx.kb_examples

        identify_concept_reason = _chain_ctx["reasoning"].get("identify_concept_reason") if _chain_ctx.get("reasoning") else None or inputs.get("identify_concept_reason") or execute_result.get("identify_concept_reason")
        generate_sql_reason = _chain_ctx["reasoning"].get("generate_sql_reason") if _chain_ctx.get("reasoning") else None or inputs.get("generate_sql_reason") or execute_result.get("generate_sql_reason")
        # For logging: primary = FIRST reason (never overwritten); answer still uses the final reason above.
        _generate_sql_reasons = (_chain_ctx["reasoning"].get("generate_sql_reasons") if _chain_ctx.get("reasoning") else None) or []
        _primary_generate_sql_reason = _generate_sql_reasons[0]["reason"] if _generate_sql_reasons else generate_sql_reason

        # Query limit (max_limit) vs answer limit: the answer is told when the query hit its limit.
        row_limit = execute_result.get("row_limit") or inputs.get("row_limit") or self._execute_chain._max_limit
        if "is_truncated" in execute_result:
            is_truncated = bool(execute_result.get("is_truncated"))
        elif inputs.get("is_truncated") is not None:
            is_truncated = bool(inputs.get("is_truncated"))
        else:
            is_truncated = bool(row_limit and rows and len(rows) >= row_limit)

        run_control.checkpoint("generate_answer")
        _chain_start = _now()
        _answer_start = _chain_start
        res = answer_question(
            question=prompt,
            llm=self._llm,
            conn_params=self._get_conn_params(),
            results=rows,
            sql=sql,
            note=self._note,
            debug=self._debug,
            memory_context=memory_ctx,
            identify_concept_reason=identify_concept_reason,
            generate_sql_reason=generate_sql_reason,
            is_truncated=is_truncated,
            row_limit=row_limit,
            answer_max_rows=self._answer_max_rows,
            answer_max_chars=self._answer_max_chars,
            answer_mode=self._answer_mode,
        )

        answer = res.get("answer", "")
        usage_metadata = res.get("usage_metadata", {})

        _answer_duration_ms = int((_now() - _answer_start).total_seconds() * 1000)
        _chain_ctx["duration"]["GenerateAnswerChain"] = _answer_duration_ms
        _chain_ctx["tokens"]["GenerateAnswerChain"] = {
            "total_tokens": _sum_token_field(usage_metadata, "total_tokens", "approximate"),
            "input_tokens":  _sum_token_field(usage_metadata, "input_tokens"),
            "output_tokens": _sum_token_field(usage_metadata, "output_tokens"),
        }

        if self._enable_history and _log_ctx:
            _has_results = bool(rows and any(
                (any(v is not None for v in r.values()) if isinstance(r, dict)
                 else any(v is not None for v in r) if isinstance(r, (list, tuple))
                 else r is not None)
                for r in rows
            ))

            _all_usage = {}
            # Include usage from the delegated execute chain (its metadata lives in
            # execute_result, not inputs) so history token totals match the trace.
            for _usage_src in (inputs, execute_result):
                for k, v in _usage_src.items():
                    if k.endswith("_usage_metadata") and isinstance(v, dict):
                        _all_usage = self._merge_usage_metadata(_all_usage, v)
            _all_usage = self._merge_usage_metadata(_all_usage, usage_metadata)
            if _memory_usage:
                _all_usage = self._merge_usage_metadata(_all_usage, _memory_usage)

            _error = inputs.get("error") or execute_result.get("error")
            log_agent_history(
                ctx=_log_ctx,
                ontology=execute_result.get("ontology") or _log_ctx.ontology,
                schema=execute_result.get("schema") or _log_ctx.schema,
                concept=execute_result.get("concept") or _log_ctx.concept,
                generated_sql=execute_result.get("sql") or inputs.get("sql") or sql,
                rows_returned=len(rows) if rows is not None else None,
                status=determine_status(rows, _error),
                failed_at_step=None,
                error=_error,
                reasoning_status=inputs.get("reasoning_status") or execute_result.get("reasoning_status"),
                usage_metadata=_all_usage,
                answer_generated=bool(answer),
                llm_type=get_llm_type(self._llm),
                llm_model=get_llm_model(self._llm),
                identify_concept_reason=identify_concept_reason,
                generate_sql_reason=history_sql_reason(_chain_ctx.get("reasoning")) or _primary_generate_sql_reason,
                generate_sql_reasons=_generate_sql_reasons or None,
                identify_concept_chain_duration=_chain_ctx["duration"].get("IdentifyTimbrConceptChain"),
                generate_sql_chain_duration=_chain_ctx["duration"].get("GenerateTimbrSqlChain"),
                answer_chain_duration=_chain_ctx["duration"].get("GenerateAnswerChain"),
                reasoning_duration=_chain_ctx["duration"].get("reasoning"),
                validate_sql_duration=_chain_ctx["duration"].get("validate_sql"),
                memory_context_duration=_chain_ctx["duration"].get("memory_context"),
                technical_context_duration=_chain_ctx["duration"].get("technical_context"),
                metadata_context_duration=_chain_ctx["duration"].get("metadata_context"),
                answer=answer or None,
                has_results=_has_results,
                results=rows,
            )

        result = {
            **execute_result,
            **inputs,
            "rows": rows,
            "sql": sql,
            "answer": answer,
            "is_truncated": is_truncated,
            "row_limit": row_limit,
            self.usage_metadata_key: res.get("usage_metadata", {}),
            "conversation_id": conversation_id or (_log_ctx.query_id if _log_ctx else None),
        }

        if _log_ctx:
            log_chain_trace(
                ctx=_log_ctx,
                chain_type="GenerateAnswerChain",
                start_time=_chain_start,
                status="completed",
                question=prompt,
                chain_output={"answer": answer},
                # Memory was resolved here, so its tokens are this row's (history counts them too).
                usage_metadata={**usage_metadata, **_memory_usage},
                ontology=execute_result.get("ontology") or _log_ctx.ontology,
                schema=execute_result.get("schema") or _log_ctx.schema,
                concept=execute_result.get("concept") or _log_ctx.concept,
            )

        if "query_id" not in result or result["query_id"] is None:
            result["query_id"] = _log_ctx.query_id if _log_ctx else None
            
        return sanitize_results(self.output_keys, result)
