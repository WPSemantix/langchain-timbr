![Timbr logo description](https://timbr.ai/wp-content/uploads/2025/01/logotimbrai230125.png)

[![FOSSA Status](https://app.fossa.com/api/projects/git%2Bgithub.com%2FWPSemantix%2Flangchain-timbr.svg?type=shield&issueType=security)](https://app.fossa.com/projects/git%2Bgithub.com%2FWPSemantix%2Flangchain-timbr?ref=badge_shield&issueType=security)
[![FOSSA Status](https://app.fossa.com/api/projects/git%2Bgithub.com%2FWPSemantix%2Flangchain-timbr.svg?type=shield&issueType=license)](https://app.fossa.com/projects/git%2Bgithub.com%2FWPSemantix%2Flangchain-timbr?ref=badge_shield&issueType=license)


[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-31017/)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-31112/)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3129/)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/release/python-3130/)
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/downloads/release/python-3140/)

# Timbr LangChain LLM SDK

Timbr LangChain LLM SDK is a Python SDK that extends LangChain and LangGraph with custom agents, chains, and nodes for seamless integration with the Timbr semantic layer. It enables converting natural language prompts into optimized semantic-SQL queries and executing them directly against your data.

![Timbr LangGraph pipeline](https://docs.timbr.ai/doc/assets/images/timbr-langgraph-fcf8e2eb7e26dc9dfa8b56b62937281e.png)

## Dependencies

- Access to a timbr-server
- Python 3.10 or newer (3.10 is deprecated, see below)

### Python 3.10 deprecation notice

> IMPORTANT for Python 3.10 users
>
> Python 3.10 reached its [end of life](https://peps.python.org/pep-0619/) in October 2026
> and no longer receives security patches. Support for it in `langchain-timbr` is deprecated.
>
> `langchain-timbr` will continue to support Python 3.10 until June 2027. Because security
> patches are no longer maintained for that Python version, you use it at your own risk, and
> Timbr takes no liability or responsibility for issues that result from running on it.
>
> **If you are on Python 3.10, please plan now and migrate to a later Python version before June 2027.**

### Python 3.13 note

> IMPORTANT for Databricks users on Python 3.13
>
> The `databricks` extra is not available on Python 3.13, because `databricks-connect`, one of
> the packages it needs, cannot be installed there. `langchain-timbr[databricks]` installs only
> the base package, and the `chat-databricks` LLM type does not work.
>
> Querying Databricks data through Timbr is not affected.
>
> To use a Databricks-hosted model as the LLM, either stay on Python 3.12 or connect through the
> `openai` extra, using your workspace's OpenAI-compatible endpoint:
>
> ```python
> from langchain_timbr import LlmWrapper
>
> llm = LlmWrapper(
>     llm_type="openai-chat",
>     api_key="<databricks-token>",
>     model="databricks-claude-sonnet-4",
>     base_url="https://<your-workspace-host>/serving-endpoints",
>     temperature=0,
> )
> ```

### Python 3.14 note

> IMPORTANT for Python 3.14 users
>
> Python 3.14 currently has partial support.
> Base package installation is supported, but some optional provider extras may
> still be unavailable on 3.14 due to upstream package constraints.
>
> If an extras install fails on 3.14, install the base package first:
>
> `python -m pip install langchain-timbr`

## Installation

### Using pip

```bash
python -m pip install langchain-timbr
```

### Install with selected LLM providers

#### One of: openai, anthropic, google, azure_openai, snowflake, databricks, vertex_ai, bedrock (or 'all')

```bash
python -m pip install 'langchain-timbr[<your selected providers, separated by comma w/o space>]'
```

### Using pip from github

```bash
pip install git+https://github.com/WPSemantix/langchain-timbr
```

## Documentation

For comprehensive documentation and usage examples, please visit:

- [Timbr LangChain Documentation](https://docs.timbr.ai/doc/docs/integration/langchain-sdk)
- [Timbr LangGraph Documentation](https://docs.timbr.ai/doc/docs/integration/langgraph-sdk)

## Configuration

The SDK uses environment variables for configuration. All configurations are optional - when set, they serve as default values for `langchain-timbr` provided tools. Below are all available configuration options:

### Configuration Options

#### Timbr Connection Settings

- **`TIMBR_URL`** - The URL of your Timbr server
- **`TIMBR_TOKEN`** - Authentication token for accessing the Timbr server
- **`TIMBR_ONTOLOGY`** - The ontology to use (also accepts `ONTOLOGY` as an alias)
- **`IS_JWT`** - Whether the token is a JWT token (true/false)
- **`JWT_TENANT_ID`** - Tenant ID for JWT authentication
- **`JWT_CLIENT_ID`** - Service principal client ID (used only when no token is provided)
- **`JWT_CLIENT_SECRET`** - Service principal client secret (used only when no token is provided)
- **`JWT_SCOPE`** - Service principal token scope, e.g. `api://<timbr-app-id>/.default`

#### Cache and Data Processing

- **`CACHE_TIMEOUT`** - Timeout for caching operations in seconds
- **`IGNORE_TAGS`** - Comma-separated list of tags to ignore during processing
- **`IGNORE_TAGS_PREFIX`** - Comma-separated list of tag prefixes to ignore during processing

#### LLM Configuration

- **`LLM_TYPE`** - The type of LLM provider to use
- **`LLM_MODEL`** - The specific model to use with the LLM provider
- **`LLM_API_KEY`** - API key or client secret for the LLM provider
- **`LLM_TEMPERATURE`** - Temperature setting for LLM responses (controls randomness)
- **`LLM_ADDITIONAL_PARAMS`** - Additional parameters to pass to the LLM
- **`LLM_TIMEOUT`** - Timeout for LLM requests in seconds
- **`LLM_TENANT_ID`** - LLM provider tenant/directory ID (Used for Service Principal authentication)
- **`LLM_CLIENT_ID`** - LLM provider client ID (Used for Service Principal authentication)
- **`LLM_CLIENT_SECRET`** - LLM provider client secret (Used for Service Principal authentication)
- **`LLM_ENDPOINT`** - LLM provider OpenAI endpoint URL
- **`LLM_API_VERSION`** - LLM provider API version
- **`LLM_SCOPE`** - LLM provider authentication scope


## Authentication & User Context

All chains, agents, and nodes accept the same authentication and user-context parameters: `token`, `is_jwt`, `jwt_tenant_id`, and `conn_params`.

### JWT authentication

To authenticate with a JWT access token (for example, one obtained from Azure AD / OAuth), pass the token as `token` and set `is_jwt=True`. In multi-tenant environments also pass `jwt_tenant_id` (these can also be set via the `IS_JWT` and `JWT_TENANT_ID` environment variables):

```python
from langchain_timbr import create_timbr_sql_agent

agent_executor = create_timbr_sql_agent(
    llm=llm,
    url="https://your-timbr-server",
    token="eyJhbGciOiJSUzI1NiIsInR5cCI6...",  # the JWT access token
    is_jwt=True,                              # treat the token as a JWT
    jwt_tenant_id="tenant-5",                 # optional: for multi-tenant environments
    ontology="your_ontology",
)

result = agent_executor.invoke("What are the total sales for last month?")
```

The JWT is exchanged once, when the chain is created, for the user's Timbr token, and that token is used for every request after that, so the JWT expiring later does not matter. If Timbr rejects the JWT (invalid, expired, wrong audience or tenant), creating the chain raises a `ValueError` that explains why.

### Service principal (Azure AD / Entra ID)

When no token is provided (no `token` parameter and no `TIMBR_TOKEN`), set `JWT_TENANT_ID`, `JWT_CLIENT_ID`, `JWT_CLIENT_SECRET` and `JWT_SCOPE` to authenticate as a service principal. A token is requested from Azure AD with the client-credentials flow and exchanged for the service principal's Timbr token. The service principal needs Timbr permissions (ontologies, agents) like any other user.

### Impersonating a user

To run queries on behalf of another Timbr user (using that user's permissions), pass the `x-api-impersonate-user` header through `conn_params`. The value is the username or email of the user to impersonate:

```python
from langchain_timbr import ExecuteTimbrQueryChain

chain = ExecuteTimbrQueryChain(
    llm=llm,
    url="https://your-timbr-server",
    token="your-token",
    ontology="your_ontology",
    conn_params={"x-api-impersonate-user": "user@example.com"},
)

result = chain.invoke({"prompt": "What are the total sales for last month?"})
```

`conn_params` accepts any extra Timbr connection headers and is supported on every chain, agent, and node. It can be combined with JWT authentication.


## Conversation Memory

- **`TIMBR_ENABLE_MEMORY`** - Enable conversation memory for follow-up question detection (true/false, default: false)
- **`TIMBR_MEMORY_WINDOW_SIZE`** - Number of past conversation turns to consider when detecting follow-ups (default: 3)

Enable memory (via `TIMBR_ENABLE_MEMORY=true` or by passing `enable_memory=True`) and call the agent with the **same** `conversation_id` across turns so follow-up questions are resolved against the prior context:

```python
from langchain_timbr import create_timbr_sql_agent

agent_executor = create_timbr_sql_agent(
    llm=llm,
    url="https://your-timbr-server",
    token="your-token",
    ontology="your_ontology",
    enable_memory=True,             # or set TIMBR_ENABLE_MEMORY=true
    conversation_id="conv-123",     # reuse the same id across turns
)

# First turn
agent_executor.invoke("What were the total sales last month?")

# Follow-up turn — resolved against the previous question using the same conversation_id
agent_executor.invoke("And how does that compare to the previous month?")
```

See the [`conversation_id` parameter](#monitoring--history) for grouping multiple agent calls under one conversation.


## Technical Context

Technical context enriches SQL generation prompts with per-column statistical annotations

- **`ENABLE_TECHNICAL_CONTEXT`** - Enable or disable technical context enrichment (true/false, default: `true`)
- **`TECHNICAL_CONTEXT_MODE`** - Controls which columns receive annotations:
  - `include_all` — annotate every column that has statistics
  - `filter_matched` — annotate only columns whose values match the user's question
  - `auto` (default) — choose automatically based on token budget
- **`TECHNICAL_CONTEXT_MAX_TOKENS`** - Maximum token budget allocated for technical context annotations (default: `3000`, hard cap: `20000`). The annotations are trimmed to the largest number of values per column that fits the budget, so raising it adds values. A value above the cap is clamped to it (logged as a warning) rather than rejected, and `0` or less disables technical context.
- **`TECHNICAL_CONTEXT_PROPERTIES`** - Comma-separated whitelist of property names to fetch statistics for. When set, **only** these properties will have statistics loaded from the ontology. Properties not in this list are skipped, reducing query cost and response size. Empty (default) means all properties are fetched.


- **`TIMBR_MATCH_MAX_PER_TOKEN`** - How many distinct values one prompt token may fuzzy-match within a column (integer, default: `5`).
- **`TIMBR_MATCH_MAX_PER_COLUMN`** - Ceiling on fuzzy-matched values contributed by one column across all tokens (integer, default: `20`). A backstop: matched columns are exempt from prompt trimming, so this is what bounds them.

These options can also be passed directly to chain/node constructors:

```python
from langchain_timbr import ExecuteTimbrQueryChain

chain = ExecuteTimbrQueryChain(
    llm=llm,
    url="https://your-timbr-server",
    token="your-token",
    ontology="your_ontology",
    concepts_list="organization",
    enable_technical_context=True,
    technical_context_mode="auto",
    technical_context_max_tokens=3000,
    # Only fetch stats for these properties (whitelist):
    technical_context_properties=["region", "status", "country_code"],
    # Exclude these properties from schema display AND stats fetching (blacklist):
    exclude_properties=["entity_id", "entity_type", "entity_label"],
)
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `enable_technical_context` | `Optional[bool]` | `True` | Enable/disable technical context enrichment |
| `technical_context_mode` | `Optional[str]` | `"auto"` | Column annotation strategy (`include_all`, `filter_matched`, `auto`) |
| `technical_context_max_tokens` | `Optional[int]` | `3000` | Maximum token budget for annotations. Hard cap `20000`; larger values are clamped to it, `0` or less disables the feature |
| `technical_context_properties` | `Optional[list\|str]` | `[]` (all) | Whitelist of property names to fetch statistics for. Empty = no restriction |
| `exclude_properties` | `Optional[list\|str]` | `['entity_id', 'entity_type', 'entity_label']` | Properties excluded from schema display and statistics fetching |

> **Note:** `technical_context_properties` (whitelist) and `exclude_properties` (blacklist) can be used together. The whitelist restricts which properties get statistics fetched; the blacklist further removes properties from the fetched set.



## Metadata Context

Metadata context is the sub-graph of your ontology (concepts, properties, measures, relationships) that gets put into the Data Agent context. Bigger sub-graph give the LLM more to work with but cost more tokens.

- **`METADATA_CONTEXT_MODE`**
  - `static` (default) - Send the pre-computed ontology sub-graph. Fast, predictable, but can be large.
  - `dynamic` -  Identify the relevant concepts and paths and rebuilds a leaner sub-graph. Smaller prompt, but adds more steps.
- **`METADATA_CONTEXT_MAX_TOKENS`** - Token budget for the metadata sub-graph. In `dynamic` mode it's a soft cap — the pipeline trims the rebuilt sub-graph to fit, but emits over-budget rather than failing.

### Graph Depth

How many relationship hops the Data Agent is allowed to traverse from the root concept (e.g. `customer → order → product` is 2 hops).

- **`MAX_GRAPH_DEPTH`** - The hard upper bound for the dynamic pipeline's reachability search (default: `3`). Sets the ceiling for max graph traversals.
- `graph_depth` - The default graph traversals level - starting point (default: `1`).

These options can also be passed directly to chain/node constructors:

```python
from langchain_timbr import ExecuteTimbrQueryChain

chain = ExecuteTimbrQueryChain(
    llm=llm,
    url="https://your-timbr-server",
    token="your-token",
    ontology="your_ontology",
    concepts_list="organization",
    metadata_context_mode="dynamic",
    metadata_context_max_tokens=12000,
    graph_depth=1,
    max_graph_depth=3,
)
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `metadata_context_mode` | `Optional[str]` | `"static"` | How the ontology sub-graph is chosen (`static`, `dynamic`) |
| `metadata_context_max_tokens` | `Optional[int]` | `12000` | Token budget for the metadata sub-graph (soft cap in `dynamic`) |
| `graph_depth` | `Optional[int]` | `1` | Default relationship hops to traverse per query |
| `max_graph_depth` | `Optional[int]` | `3` | Hard upper bound on hops the dynamic pipeline may explore |



## Monitoring & History

- **`TIMBR_ENABLE_TRACE`** - Enable detailed trace logging for agent/chain execution (true/false, default: `false`)
- **`TIMBR_ENABLE_HISTORY`** - Enable query history tracking (true/false, default: `false`)
- **`TIMBR_HISTORY_SAVE_RESULTS`** - Whether to save query result rows in history (true/false, default: `false`)

The SDK supports optional execution tracing and query history recording. These can be enabled via environment variables (see above) or set directly on `TimbrSqlAgent`:

```python
from langchain_timbr import TimbrSqlAgent

agent = TimbrSqlAgent(
    llm=llm,
    url="https://your-timbr-server",
    token="your-token",
    ontology="your_ontology",
    enable_trace=True,        # Enable chain-level trace logging
    enable_history=True,      # Enable query history storage
    save_results=True,        # Save result rows in history
    conversation_id="conv-123",  # Group calls into a multi-turn conversation
)
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `enable_trace` | `Optional[bool]` | `TIMBR_ENABLE_TRACE` | Enable detailed trace logging per chain step |
| `enable_history` | `Optional[bool]` | `TIMBR_ENABLE_HISTORY` | Store query execution history |
| `save_results` | `Optional[bool]` | `TIMBR_HISTORY_SAVE_RESULTS` | Include result rows in history entries |
| `conversation_id` | `Optional[str]` | `None` | Associate multiple agent calls under one conversation |

## Benchmarking

The SDK includes a benchmarking utility to evaluate LLM query accuracy against a named benchmark defined in your Timbr server.

```python
from langchain_timbr.utils.benchmark import run_benchmark

results = run_benchmark(
    benchmark_name="my_benchmark",
    url="https://your-timbr-server",
    token="your-token",
    ontology="your_ontology",
    execution="full",             # "full" or "generate_sql_only"
    number_of_iterations=1,
    llm_params={                  # Optional: override LLM at runtime
        "llm_type": "openai",
        "llm_model": "gpt-4o",
        "api_key": "sk-...",
    },
)
```

The `llm_params` dict accepts: `llm_type`, `llm_model` / `model`, `llm_api_key` / `api_key`. Temperature and timeout are managed automatically.

Results are returned as a dict keyed by question ID, with a `"_summary"` key containing aggregate statistics. Each result includes a `selected_entity` field identifying which ontology entity was used.

Every result is scored by an LLM judge in a fresh, stateless call. With `execution="full"` and a `correct_sql` on the question, the judge compares the agent's rows with the expected rows as two anonymous JSON result sets (in random order, without any SQL), so it doesn't know which set came from the agent. Without `correct_sql`, or with `execution="generate_sql_only"`, the judge evaluates the SQL against the question. If the question has an `expected_answer`, the judge sees it too and compares the agent's answer and rows with it (in `generate_sql_only` nothing is executed, so it only guides the SQL evaluation). The `use_deterministic` / `use_llm_judge` parameters are deprecated and ignored.
