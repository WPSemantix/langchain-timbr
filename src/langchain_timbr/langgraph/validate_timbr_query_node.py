from typing import Optional, Union
from langchain_core.language_models.llms import LLM
from langgraph.graph import StateGraph

from ..langchain.validate_timbr_sql_chain import ValidateTimbrSqlChain
from .. import config

class ValidateSemanticSqlNode:
    """
    Node that wraps ValidateTimbrSqlChain functionality.
    Expects an input payload with a "sql" or "prompt" key.
    Produces output with keys: "sql" and "is_sql_valid".
    """
    def __init__(
        self,
        llm: Optional[LLM] = None,
        url: Optional[str] = None,
        token: Optional[str] = None,
        ontology: Optional[str] = None,
        schema: Optional[str] = None,
        concept: Optional[str] = None,
        retries: Optional[int] = 3,
        concepts_list: Optional[Union[list[str], str]] = None,
        views_list: Optional[Union[list[str], str]] = None,
        include_logic_concepts: Optional[bool] = False,
        include_tags: Optional[Union[list[str], str]] = None,
        exclude_properties: Optional[Union[list[str], str]] = ['entity_id', 'entity_type', 'entity_label'],
        max_limit: Optional[int] = config.llm_default_limit,
        note: Optional[str] = None,
        db_is_case_sensitive: Optional[bool] = False,
        graph_depth: Optional[int] = 1,
        max_graph_depth: Optional[int] = config.max_graph_depth,
        agent: Optional[str] = None,
        verify_ssl: Optional[bool] = True,
        is_jwt: Optional[bool] = None,
        jwt_tenant_id: Optional[str] = None,
        conn_params: Optional[dict] = None,
        enable_reasoning: Optional[bool] = None,
        reasoning_steps: Optional[int] = None,
        debug: Optional[bool] = False,
        enable_trace: Optional[bool] = config.enable_trace,
        conversation_id: Optional[str] = None,
        enable_memory: Optional[bool] = config.enable_memory,
        memory_window_size: Optional[int] = config.memory_window_size,
        metadata_context_mode: Optional[str] = config.metadata_context_mode,
        metadata_context_max_tokens: Optional[int] = config.metadata_context_max_tokens,
        **kwargs,
    ):
        """
        :param llm: An LLM instance or a function that takes a prompt string and returns the LLM's response (optional, will use LlmWrapper with env variables if not provided)
        :param url: Timbr server url (optional, defaults to TIMBR_URL environment variable)
        :param token: Timbr password or token value (optional, defaults to TIMBR_TOKEN environment variable)
        :param ontology: The name of the ontology/knowledge graph (optional, defaults to ONTOLOGY/TIMBR_ONTOLOGY environment variable)
        :param schema: The name of the schema to query
        :param concept: The name of the concept to query
        :param retries: The maximum number of retries to attempt
        :param concepts_list: Optional specific concept options to query
        :param views_list: Optional specific view options to query
        :param include_logic_concepts: Optional boolean to include logic concepts (concepts without unique properties which only inherits from an upper level concept with filter logic) in the query.
        :param include_tags: Optional specific concepts & properties tag options to use in the query (Disabled by default. Use '*' to enable all tags or a string represents a list of tags divided by commas (e.g. 'tag1,tag2')
        :param exclude_properties: Optional specific properties to exclude from the query (entity_id, entity_type & entity_label by default).
        :param max_limit: Maximum number of rows to query
        :param note: Optional additional note to extend our llm prompt
        :param db_is_case_sensitive: Whether the database is case sensitive (default is False).
        :param graph_depth: Maximum number of relationship hops to traverse from the source concept during schema exploration (default is 1).
        :param agent: Optional Timbr agent name for options setup.
        :param verify_ssl: Whether to verify SSL certificates (default is True).
        :param is_jwt: Whether the token is a JWT (optional, defaults to the IS_JWT environment variable). Pass False for a regular Timbr token when IS_JWT is set.
        :param jwt_tenant_id: Tenant ID of the JWT, for multi-tenant environments (optional, defaults to the JWT_TENANT_ID environment variable when the token is a JWT).
        :param conn_params: Extra Timbr connection parameters sent with every request (e.g., 'x-api-impersonate-user').
        :param enable_reasoning: Whether to enable reasoning during SQL generation (default is False).
        :param reasoning_steps: Number of reasoning steps to perform if reasoning is enabled (default is 2).
        :param enable_trace: Whether to enable trace logging for this node's operations.
        :param conversation_id: Optional conversation ID for tracking across multi-turn conversations.
        :param enable_memory: Whether to enable conversation memory (default from TIMBR_ENABLE_MEMORY env var).
        :param memory_window_size: Number of past conversation turns to consider (default from TIMBR_MEMORY_WINDOW_SIZE env var).
        """
        self.chain = ValidateTimbrSqlChain(
            llm=llm,
            url=url,
            token=token,
            ontology=ontology,
            schema=schema,
            concept=concept,
            retries=retries,
            concepts_list=concepts_list,
            views_list=views_list,
            include_logic_concepts=include_logic_concepts,
            include_tags=include_tags,
            exclude_properties=exclude_properties,
            max_limit=max_limit,
            note=note,
            db_is_case_sensitive=db_is_case_sensitive,
            graph_depth=graph_depth,
            max_graph_depth=max_graph_depth,
            agent=agent,
            verify_ssl=verify_ssl,
            is_jwt=is_jwt,
            jwt_tenant_id=jwt_tenant_id,
            conn_params=conn_params,
            enable_reasoning=enable_reasoning,
            reasoning_steps=reasoning_steps,
            debug=debug,
            enable_trace=enable_trace,
            conversation_id=conversation_id,
            enable_memory=enable_memory,
            memory_window_size=memory_window_size,
            metadata_context_mode=metadata_context_mode,
            metadata_context_max_tokens=metadata_context_max_tokens,
            **kwargs,
        )


    def run(self, state: StateGraph) -> dict:
        try:
            sql = state.sql
            prompt = state.prompt
            conversation_id = state.conversation_id
        except Exception:
            sql = state.get('sql', None)
            prompt = state.get('prompt', None)
            conversation_id = state.get('conversation_id', None)
        
        chain_context = state.get('chain_context', None)
        return self.chain.invoke({"sql": sql, "prompt": prompt, "conversation_id": conversation_id, "chain_context": chain_context})


    def __call__(self, payload: dict) -> dict:
        return self.run(payload)
    
