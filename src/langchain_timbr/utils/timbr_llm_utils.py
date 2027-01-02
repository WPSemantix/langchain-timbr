from typing import Any, Optional
from langchain_core.language_models.llms import LLM
from datetime import datetime
import concurrent.futures
import contextvars
import hashlib
import json
import re
import time as _time_mod
from functools import wraps

try:
    from langsmith import traceable as ls_traceable
    _LANGSMITH_AVAILABLE = True
except ImportError:
    def ls_traceable(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        def decorator(func):
            return func
        return decorator
    _LANGSMITH_AVAILABLE = False

from .general import parse_list
from .answer_input import build_answer_input
from .error_classes import NON_RETRYABLE, classify_error
from .timbr_utils import get_datasources, get_tags, get_concepts, get_concept_properties, validate_sql, get_properties_description, get_relationships_description, encrypt_prompt, get_ontology_description, split_relationship_column
from .prompt_service import (
    get_determine_concept_prompt_template,
    get_generate_sql_prompt_template,
    get_generate_sql_reasoning_prompt_template,
    get_qa_prompt_template
)
from .memory import apply_memory_question_expansion
from .llm_executor import get_llm_executor
from . import run_control
from .run_details import add_breakdown, add_ms
from ..kbclient import RuleSet, render_object_rules
from .. import config
from .. import ontology_metadata
from .. import identify_concept_context

# Target types that share the concept/view/cube rule bucket. Rules are looked up
# by name across these types, so exact concept-vs-view discrimination isn't needed
# at each injection site.
_CVC_TYPES = ("concept", "view", "cube")


def _append_rules_subblock(text: str, rules_txt: str) -> str:
    """Append a rendered rules sub-block under an existing rendered line.

    No-op (returns ``text`` unchanged) when ``rules_txt`` is empty, which keeps
    prompts byte-identical when no rules apply.
    """
    if not rules_txt:
        return text
    indented = "\n".join("  " + line for line in rules_txt.split("\n"))
    return text + "\n" + indented

# Plan 11 B: appended (never replacing server text) when config.short_reasons is on.
# Soft targets: a hard "at most N" made models drop the deciding detail to fit.
SHORT_REASON_IDENTIFY = (
    "Keep 'reason' brief: ideally ≤12 words, longer only if needed to name what decided the choice."
)
SHORT_REASON_SQL = "Keep 'reason' to one sentence, ideally ≤25 words, longer only if needed to keep it complete."


def _append_short_reason(prompt: Any, line: str) -> None:
    """Append ``line`` to the first message that describes the 'reason' field.

    No-op when the flag is off or no message mentions 'reason' (e.g. a template
    variant without a reason field), so the prompt is then left untouched.
    """
    if not config.short_reasons:
        return
    for message in prompt:
        content = getattr(message, "content", None)
        if isinstance(content, str) and "'reason'" in content:
            message.content = content.rstrip("\n") + "\n" + line + "\n"
            return


def _clean_snowflake_prompt(prompt: Any) -> None:
    import re

    def clean_func(prompt_content: str) -> str:
        raw = prompt_content
        # 1. Normalize Windows/Mac line endings → '\n'
        raw = raw.replace('\r\n', '\n').replace('\r', '\n')

        # 2. Collapse any multiple blank lines → single '\n'
        raw = re.sub(r'\n{2,}', '\n', raw)

        # 3. Convert ALL real '\n' → literal backslash-n
        raw = raw.replace('\n', '\\n')

        # 4. Normalize curly quotes to straight ASCII
        raw = (raw
            .replace('’', "'")
            .replace('‘', "'")
            .replace('“', '"')
            .replace('”', '"'))

        # 5. Collapse any accidental double-backticks → single backtick
        raw = raw.replace('``', '`')

        # 6. Escape ALL backslashes so '\\n' survives as two chars
        raw = raw.replace('\\', '\\\\')

        # 7. Escape single-quotes for SQL string literal
        raw = raw.replace("'", "''")

        # 8. Escape double-quotes for SQL string literal
        raw = raw.replace('"', '\\"')

        return raw

    prompt[0].content = clean_func(prompt[0].content)  # System message
    prompt[1].content = clean_func(prompt[1].content)  # User message


def _invoke_llm(llm: Any, prompt: Any, *args, **kwargs) -> Any:
    """``llm.invoke``, but keeping the response message (and its token usage) for an
    ``LlmWrapper``, whose ``invoke`` returns bare text."""
    # Looked up on the class: a delegating proxy (``_UsageCollectingLLM``) must
    # keep going through its own ``invoke``, which records the usage.
    if callable(getattr(type(llm), "invoke_message", None)):
        return llm.invoke_message(prompt, *args, **kwargs)
    return llm.invoke(prompt, *args, **kwargs)


def _call_llm_with_timeout(llm: LLM, prompt: Any, timeout: int = 120) -> Any:
    """
    Call LLM with timeout to prevent hanging.

    Args:
        llm: The LLM instance
        prompt: The prompt to send
        timeout: Timeout in seconds (default: 120)

    Returns:
        LLM response

    Raises:
        TimeoutError: If the call takes longer than timeout seconds
        Exception: Any other exception from the LLM call
    """
    ctx = contextvars.copy_context()

    def _llm_call():
        return ctx.run(_invoke_llm, llm, prompt)

    future = get_llm_executor().submit(_llm_call)
    try:
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        # Abandon the future rather than joining it: the worker finishes on its
        # own and returns to the pool, and the caller is released now.
        raise TimeoutError(f"LLM call timed out after {timeout} seconds")
    except Exception as e:
        raise e


class LLMOutputError(ValueError):
    """The model answered, but the answer is unusable (invalid JSON, unknown concept, ...)."""


# Re-asks after an unusable answer, on top of the first call.
LLM_OUTPUT_RETRIES = 2


def _response_text(response: Any) -> str:
    """Plain text of an LLM response across provider shapes.

    Models with extended thinking return ``content`` as a list of parts
    (``thinking`` + ``text``); only the text parts are the answer.
    """
    content = getattr(response, "content", response)
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    if content is None:
        return ""
    return content if isinstance(content, str) else str(content)


def _add_usage(total: dict, usage: dict) -> None:
    for key, val in (usage or {}).items():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            total[key] = total.get(key, 0) + val
        else:
            total.setdefault(key, val)


def _with_output_feedback(llm: Any, prompt: Any, response: Any, error: Exception) -> list:
    """The original request, followed by the model's unusable answer and why it was rejected."""
    from langchain_core.messages import AIMessage, HumanMessage

    feedback = [
        AIMessage(content=_response_text(response).strip() or "(empty response)"),
        HumanMessage(content=(
            f"Your previous response could not be used: {error}\n"
            "Answer the original request again. Return only the corrected output, in exactly "
            "the format the original instructions require. If JSON was requested: a single "
            "valid JSON object, every string value in double quotes, no text before or after it."
        )),
    ]
    if "snowflake" in str(getattr(llm, "_llm_type", "")):
        _clean_snowflake_prompt(feedback)
    original = [HumanMessage(content=prompt)] if isinstance(prompt, str) else list(prompt)
    return original + feedback


def _call_llm_with_output_retry(
    llm: Any,
    prompt: Any,
    parse,
    timeout: int = 120,
    retries: int = LLM_OUTPUT_RETRIES,
    retry_call_errors: bool = False,
) -> tuple:
    """Call the LLM and parse its answer, re-asking when the answer is unusable.

    ``parse(response)`` returns the parsed value or raises ``LLMOutputError``. On that
    error the model is sent the original request again together with its own answer
    and the error, and asked for a corrected one — up to ``retries`` times, after which
    the last ``LLMOutputError`` propagates. Timeouts are never retried; other call
    failures only when ``retry_call_errors`` is set.

    Returns ``(parsed, response, usage_metadata)`` with usage summed over all attempts.
    """
    messages = prompt
    usage: dict = {}
    error = None
    for attempt in range(retries + 1):
        try:
            response = _call_llm_with_timeout(llm, messages, timeout=timeout)
        except TimeoutError:
            raise
        except Exception:
            if not retry_call_errors or attempt == retries:
                raise
            continue
        try:
            _add_usage(usage, _extract_usage_metadata(response))
        except Exception:
            pass  # usage accounting must never fail the call
        try:
            return parse(response), response, usage
        except LLMOutputError as exc:
            error = exc
            messages = _with_output_feedback(llm, prompt, response, exc)
    raise error


MEASURES_DESCRIPTION ="The following columns are calculated measures and can only be aggregated with an aggregate function: COUNT/SUM/AVG/MIN/MAX (count distinct is not allowed)"
TRANSITIVE_RELATIONSHIP_DESCRIPTION = "Transitive relationship columns match pattern \"<relationship>[<concept>*N].<column>\". The *N is a PLACEHOLDER you must rewrite: if the question specifies a depth set N to that number; otherwise keep the schema's N. Use the SAME N across the query. Example: if schema shows `<rel>[<concept>*2].<col>` and the question asks for 3 levels, write `<rel>[<concept>*3].<col>`. Do NOT add `<relationship>_transitivity_level BETWEEN 1 AND N` — *N already bounds traversal. Only filter `<relationship>_transitivity_level` to exclude levels: =1 for direct only, >1 for indirect only."

def _prompt_to_string(prompt: Any) -> str:
    prompt_text = ''
    if isinstance(prompt, str):
        prompt_text = prompt
    elif isinstance(prompt, list):
        for message in prompt:
            if hasattr(message, "content"):
                prompt_text += message.type + ": " + message.content + "\n"
            else:
                prompt_text += str(message)
    else:
        prompt_text = str(prompt)
    return prompt_text.strip()


def _calculate_token_count(llm: LLM, prompt: str | list[Any]) -> int:
    """
    Calculate the token count for a given prompt text using the specified LLM.
    Falls back to basic if the LLM doesn't support token counting.
    """
    import tiktoken
    token_count = 0

    encoding = None
    try:
        if hasattr(llm, 'client') and hasattr(llm.client, 'model_name') and llm.client.model_name:
            encoding = tiktoken.encoding_for_model(llm.client.model_name)
    except Exception as e:
        #print(f"Error with primary token counting: {e}")
        pass

    try:
        if encoding is None:
            encoding = tiktoken.get_encoding("cl100k_base")
        if isinstance(prompt, str):
            token_count = len(encoding.encode(prompt))
        else:
            prompt_text = _prompt_to_string(prompt)
            token_count = len(encoding.encode(prompt_text))
    except Exception as e2:
        #print(f"Error calculating token count with fallback method: {e2}")
        pass

    return token_count
    

def _get_response_text(response: Any) -> str:
    if hasattr(response, "content"):
        response_text = response.content

        # Handle Databricks gpt-oss type of responses (having list of dicts with type + summary for reasoning or type + text for result)
        if isinstance(response_text, list):
            response_text = next(filter(lambda x: x.get('type') == 'text', response.content), None)
        if isinstance(response_text, dict):
            response_text = response_text.get('text', '')
    elif isinstance(response, str):
        response_text = response
    else:
        raise ValueError("Unexpected response format from LLM.")

    # Some provider response shapes (e.g. a list of content parts with no
    # `type == 'text'` item, or a null content) leave no usable text. Return an
    # empty string so callers can treat it as "no answer" instead of crashing on
    # a None membership check / .strip().
    if response_text is None:
        return ''

    if "QUESTION VALIDATION ERROR:" in response_text:
        err = response_text.split("QUESTION VALIDATION ERROR:", 1)[1].strip()
        raise ValueError(err)

    return response_text


def _extract_usage_metadata(response: Any) -> dict:
    """
    Extract usage metadata from LLM response across different providers.
    
    Different providers return usage data in different formats:
    - OpenAI/AzureOpenAI: response.response_metadata['token_usage'] or response.usage_metadata
    - Anthropic: response.response_metadata['usage'] or response.usage_metadata
    - Google/VertexAI: response.usage_metadata
    - Bedrock: response.response_metadata['usage'] or response.response_metadata (direct ResponseMetadata)
    - Snowflake: response.response_metadata['usage']
    - Databricks: response.usage_metadata or response.response_metadata
    """
    usage_metadata = {}
    
    # Try to get response_metadata first (most common)
    if hasattr(response, 'response_metadata') and response.response_metadata:
        resp_meta = response.response_metadata
        
        # Check for 'usage' key (Anthropic, Bedrock, Snowflake)
        if 'usage' in resp_meta:
            usage_metadata = resp_meta['usage']
        # Check for 'token_usage' key (OpenAI/AzureOpenAI)
        elif 'token_usage' in resp_meta:
            usage_metadata = resp_meta['token_usage']
        # Check for direct token fields in response_metadata (some Bedrock responses)
        elif any(key in resp_meta for key in ['input_tokens', 'output_tokens', 'total_tokens', 
                                                'prompt_tokens', 'completion_tokens']):
            usage_metadata = {
                k: v for k, v in resp_meta.items() 
                if k in ['input_tokens', 'output_tokens', 'total_tokens', 
                        'prompt_tokens', 'completion_tokens']
            }
    
    # Try usage_metadata attribute (Google, VertexAI, some others)
    if not usage_metadata and hasattr(response, 'usage_metadata') and response.usage_metadata:
        usage_meta = response.usage_metadata
        if isinstance(usage_meta, dict):
            # If it has a nested 'usage' key
            if 'usage' in usage_meta:
                usage_metadata = usage_meta['usage']
            else:
                usage_metadata = usage_meta
        else:
            # Handle case where usage_metadata is an object with attributes
            usage_metadata = {
                k: getattr(usage_meta, k) 
                for k in dir(usage_meta) 
                if not k.startswith('_') and not callable(getattr(usage_meta, k))
            }
    
    # Try direct usage attribute (fallback)
    if not usage_metadata and hasattr(response, 'usage') and response.usage:
        usage = response.usage
        if isinstance(usage, dict):
            if 'usage' in usage:
                usage_metadata = usage['usage']
            else:
                usage_metadata = usage
        else:
            # Handle case where usage is an object with attributes
            usage_metadata = {
                k: getattr(usage, k) 
                for k in dir(usage) 
                if not k.startswith('_') and not callable(getattr(usage, k))
            }
    
    # Normalize token field names to standard format
    # Different providers use different names: input_tokens vs prompt_tokens, etc.
    if usage_metadata:
        normalized = {}
        
        # Map various input token field names
        if 'input_tokens' in usage_metadata:
            normalized['input_tokens'] = usage_metadata['input_tokens']
        elif 'prompt_tokens' in usage_metadata:
            normalized['input_tokens'] = usage_metadata['prompt_tokens']
        
        # Map various output token field names
        if 'output_tokens' in usage_metadata:
            normalized['output_tokens'] = usage_metadata['output_tokens']
        elif 'completion_tokens' in usage_metadata:
            normalized['output_tokens'] = usage_metadata['completion_tokens']
        
        # Map total tokens
        if 'total_tokens' in usage_metadata:
            normalized['total_tokens'] = usage_metadata['total_tokens']
        elif 'input_tokens' in normalized and 'output_tokens' in normalized:
            # Calculate total if not provided
            normalized['total_tokens'] = normalized['input_tokens'] + normalized['output_tokens']
        
        # Keep any other metadata fields that don't conflict
        for key, value in usage_metadata.items():
            if key not in ['input_tokens', 'prompt_tokens', 'output_tokens', 
                          'completion_tokens', 'total_tokens']:
                normalized[key] = value
        
        return normalized if normalized else usage_metadata
    
    return usage_metadata

class _UsageCollectingLLM:
    """Transparent proxy over an LLM that records per-call token usage.

    Wraps an inner LLM and intercepts ``.invoke`` to accumulate token usage
    (via :func:`_extract_usage_metadata`) into a shared ``sink`` dict under a
    fixed ``key``. Every other attribute is delegated to the wrapped instance,
    so builders that only call ``.invoke`` see an ordinary LLM. Instrumentation
    failures are swallowed — they must never break the underlying LLM call.

    Only used to observe token usage of context-builder LLM calls; it is never
    persisted or compared by identity beyond the caller's own ``id(llm)`` caches.
    """

    def __init__(self, inner: Any, sink: dict, key: str):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_sink", sink)
        object.__setattr__(self, "_key", key)

    def invoke(self, *args, **kwargs):
        inner = object.__getattribute__(self, "_inner")
        response = _invoke_llm(inner, *args, **kwargs)
        try:
            usage = _extract_usage_metadata(response)
            if usage:
                sink = object.__getattribute__(self, "_sink")
                key = object.__getattribute__(self, "_key")
                bucket = sink.get(key)
                if not isinstance(bucket, dict):
                    bucket = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
                    sink[key] = bucket
                for field in ("input_tokens", "output_tokens", "total_tokens"):
                    val = usage.get(field)
                    if isinstance(val, (int, float)):
                        bucket[field] = bucket.get(field, 0) + val
        except Exception:
            pass
        return response

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_inner"), name)


def _wrap_llm_usage(llm: Any, sink: Optional[dict], key: str) -> Any:
    """Return ``llm`` wrapped so its ``.invoke`` token usage accrues into
    ``sink[key]``. When ``sink`` is None or ``llm`` is None, returns ``llm``
    unchanged (backward-compatible no-op)."""
    if llm is None or sink is None:
        return llm
    return _UsageCollectingLLM(llm, sink, key)


def filter_list_by_ontology(concepts_list, ontology) -> list:
    ontology_specific_concepts = concepts_list
    
    if concepts_list is not None and isinstance(concepts_list, list):
        ontology_specific_concepts = []
        for concept in concepts_list:
            if "." not in concept:
                ontology_specific_concepts.append(concept)
            elif concept.startswith(f"{ontology}."):
                ontology_specific_concepts.append(concept.split(".", 1)[1])
    
    return ontology_specific_concepts

@ls_traceable(name="identify_concept")
def determine_concept(
    question: str,
    llm: LLM,
    conn_params: dict,
    concepts_list: Optional[list] = None,
    views_list: Optional[list] = None,
    include_logic_concepts: Optional[bool] = False,
    include_tags: Optional[str] = None,
    should_validate: Optional[bool] = False,
    retries: Optional[int] = 3,
    note: Optional[str] = '',
    debug: Optional[bool] = False,
    timeout: Optional[int] = None,
    memory_context=None,
    enable_ontology_questions: Optional[bool] = False,
    rules: Optional[RuleSet] = None,
) -> dict[str, Any]:
    _determine_concept_start = datetime.now()
    usage_metadata = {}
    determined_concept_name = None
    identify_concept_reason = None
    schema = 'dtimbr'
    
    # Use config default timeout if none provided
    if timeout is None:
        timeout = config.llm_timeout

    # Inject memory context into note
    if memory_context is not None:
        from .memory import format_memory_note_for_sql
        memory_note = format_memory_note_for_sql(memory_context)
        if memory_note:
            note = (memory_note + '\n' + note) if note else memory_note
    
    # Fix for multiple ontologies - load the prompt template using a specific ontology connection
    determine_concept_prompt = None

    ontologies_conn_params = {}
    #ontologies = [o.strip().lower() for o in conn_params.get("ontology").split(",")]
    ontologies = parse_list(conn_params.get("ontology"))

    for ontology in ontologies:
        ontology_conn_param =  conn_params.copy()
        ontology_conn_param["ontology"] = ontology
        ontologies_conn_params[ontology] = ontology_conn_param
        
        # Fix for multiple ontologies
        if not determine_concept_prompt:
            determine_concept_prompt = get_determine_concept_prompt_template(ontology_conn_param)

    concepts_desc_arr = []
    ontologies_concepts_and_views = {}
    candidates = []

    for ontology in ontologies_conn_params.keys():
        tags = get_tags(conn_params=ontologies_conn_params[ontology], include_tags=include_tags)
        ontology_description, domain_description = get_ontology_description(ontologies_conn_params[ontology])

        ontology_specific_concepts = filter_list_by_ontology(concepts_list, ontology)
        ontology_specific_views = filter_list_by_ontology(views_list, ontology)

        concepts_and_views = get_concepts(
            conn_params=ontologies_conn_params[ontology],
            concepts_list=ontology_specific_concepts,
            views_list=ontology_specific_views,
            include_logic_concepts=include_logic_concepts,
        )

        if concepts_and_views:
            ontologies_concepts_and_views[ontology] = concepts_and_views

            formatted_ontology_desc = f"-- Schema `{ontology}`" 
            
            if ontology_description != "":
                cleaned_ontology_desc = ontology_description.replace("\r\n", " ").replace("\n", " ")
                formatted_ontology_desc += f" description: {cleaned_ontology_desc}"

            if domain_description != "":
                cleaned_domain_desc = domain_description.replace("\r\n", " ").replace("\n", " ")
                formatted_ontology_desc += f". Related Domains description: {cleaned_domain_desc}"
            concepts_desc_arr.append(formatted_ontology_desc + "\n")

            # Rules of sub-types that are not candidates, by candidate ancestor.
            subtype_rules = {}
            if rules is not None and not rules.is_empty():
                try:
                    subtype_rules = identify_concept_context.subtype_selection_rules(
                        identify_concept_context._load_catalog(ontologies_conn_params[ontology]),
                        set(concepts_and_views), rules,
                    )
                except Exception:
                    pass

            legacy_item_lines = []
            for item in concepts_and_views.values():
                item_name = item.get('concept')
                item_desc = item.get('description')
                item_tags = tags.get('concept_tags').get(item_name) if item.get('is_view') == 'false' else tags.get('view_tags').get(item_name)

                if item_tags:
                    item_tags = str(item_tags).replace('{', '').replace('}', '').replace("'", '')

                clean_prefix = ""
                prefix = ""

                if len(ontologies_conn_params) > 1:
                    clean_prefix = f"{ontology}."
                    prefix = f"`{ontology}`."

                candidates.append(clean_prefix + item_name)
                concept_verbose = prefix + f"`{item_name}`"
                if item_desc:
                    concept_verbose += f" (description: {item_desc})"
                if item_tags:
                    concept_verbose += f" [tags: {item_tags}]"
                    concepts_and_views[item_name]['tags'] = f"- Annotations and constraints: {item_tags}\n"

                # KB rules: concept/view/cube SELECTION_RULE, inline under the line.
                if rules is not None:
                    concept_verbose = _append_rules_subblock(
                        concept_verbose,
                        render_object_rules(rules.rules_for(item_name, _CVC_TYPES, {"selection"})),
                    )
                    for child, child_rules in subtype_rules.get(item_name, []):
                        concept_verbose = _append_rules_subblock(
                            concept_verbose, f"sub-type `{child}` {child_rules}",
                        )

                legacy_item_lines.append(concept_verbose)


            if enable_ontology_questions:
                if len(ontologies_conn_params) > 1:
                    concepts_desc_arr.append(ontology_metadata.prompt_lines({"enable_ontology_questions": True}, ontology))
                else:
                    concepts_desc_arr.append(ontology_metadata.prompt_lines({"enable_ontology_questions": True}))

            # Identify-concept context builder: render a hierarchical, signal-rich
            # catalog of the (already-filtered, candidate-registered) concepts/views.
            # Candidate registration + the `tags` side-effect above are untouched, so
            # the never-drop invariant holds no matter which render path runs. Any
            # failure falls back to the legacy flat lines for this ontology.
            builder_prefix = f"`{ontology}`." if len(ontologies_conn_params) > 1 else ""
            if config.enable_identify_concept_context:
                try:
                    concepts_desc_arr.extend(
                        identify_concept_context.build_catalog_lines(
                            question=question,
                            conn_params=ontologies_conn_params[ontology],
                            concepts_and_views=concepts_and_views,
                            tags=tags,
                            prefix=builder_prefix,
                            rules=rules,
                        )
                    )
                except Exception:
                    concepts_desc_arr.extend(legacy_item_lines)
            else:
                concepts_desc_arr.extend(legacy_item_lines)

            concepts_desc_arr.append('\n')

    if len(ontologies_concepts_and_views) == 0:
        raise Exception("No relevant concepts found for the query.")

    # Offer the virtual `ontology_metadata` concept as a first-class selectable option.
    if enable_ontology_questions:
        _multi_ontology = len(ontologies_conn_params) > 1
        for _ont in ontologies_concepts_and_views.keys():
            candidates.append((f"{_ont}." if _multi_ontology else "") + ontology_metadata.META)

    is_metadata_question = False

    if not enable_ontology_questions and len(ontologies_concepts_and_views) == 1 and len(list(ontologies_concepts_and_views.values())[0]) == 1:
        # If only one concept is provided, return it directly
        determined_concept_name = list(list(ontologies_concepts_and_views.values())[0].keys())[0]
    else:
        # Use LLM to determine the concept based on the question
        prompt = determine_concept_prompt.format_messages(
            question=apply_memory_question_expansion(question.strip(), memory_context, preserve_previous_anchor=True),
            concepts="\n".join(concepts_desc_arr),
            note=note or '',
        )

        # temporary fix to old prompts: "no quotes" makes some models (Claude Sonnet) drop
        # the JSON string quotes as well and return `"result": customer`.
        for message in prompt:
            if isinstance(getattr(message, "content", None), str):
                message.content = message.content.replace("no quotes", "a JSON string, no backtick quotes")
        _append_short_reason(prompt, SHORT_REASON_IDENTIFY)

        apx_token_count = _calculate_token_count(llm, prompt)
        if "snowflake" in llm._llm_type:
            _clean_snowflake_prompt(prompt)

        def _parse_concept(response: Any) -> str:
            nonlocal identify_concept_reason, is_metadata_question
            response_text = _get_response_text(response)
            if "{" in response_text:
                parsed_response = _extract_json(response_text)
                if not isinstance(parsed_response, dict) or 'result' not in parsed_response:
                    raise LLMOutputError("the JSON object must have a 'result' field holding the selected table name.")
                raw_candidate = parsed_response.get('result')
                identify_concept_reason = parsed_response.get('reason', None)
                is_metadata_question = parsed_response.get('is_metadata_question', False)
            else:
                # Not JSON: treat as plain text (backwards compatibility)
                raw_candidate = response_text

            # The model returns null/empty result when no concept matches the question, and
            # some provider response shapes yield no text at all. Both mean "no concept
            # identified".
            if not isinstance(raw_candidate, str) or not raw_candidate.strip():
                reason_txt = f" Reason: {identify_concept_reason}" if identify_concept_reason else ""
                raise LLMOutputError(f"The model could not identify a relevant concept for the question.{reason_txt}")

            candidate = raw_candidate.strip().replace("`", "").replace('"', "").lower()

            if candidate not in candidates and len(ontologies_conn_params) > 1:
                for existing in candidates:
                    if existing.endswith("." + candidate):
                        candidate = existing

            if candidate not in candidates:
                raise LLMOutputError(f"Concept '{candidate}' not found in the list of concepts. 'result' must be exactly one of the listed table names.")

            return candidate

        try:
            determined_concept_name, response, llm_usage = _call_llm_with_output_retry(
                llm, prompt, _parse_concept,
                timeout=timeout,
                # `retries` counts attempts; the first call is not a retry.
                retries=max(0, (retries or 1) - 1),
                retry_call_errors=True,
            )
        except TimeoutError as e:
            raise Exception(f"LLM call timed out: {str(e)}")
        except LLMOutputError as e:
            raise Exception(f"Failed to determine concept: {e}")
        except Exception as e:
            raise Exception(f"Failed to determine concept: LLM call failed: {str(e)}")

        usage_metadata['determine_concept'] = {
            "approximate": apx_token_count,
            **llm_usage,
        }
        if debug:
            usage_metadata['determine_concept']["p_hash"] = encrypt_prompt(prompt)

    if enable_ontology_questions and not ontology_metadata.is_metadata_concept(determined_concept_name) and is_metadata_question:
        if "." in determined_concept_name:
            determined_concept_ontology = determined_concept_name.split(".")[0]
            determined_concept_name = determined_concept_ontology + "." + ontology_metadata.META
        else:
            determined_concept_name = ontology_metadata.META
        
    # Short-circuit for the virtual metadata concept: it has no concept_metadata row,
    # so return early before the concept/view schema lookup below would dereference it.
    if ontology_metadata.is_metadata_concept(determined_concept_name):
        _meta_ontology = ontology_metadata.parse_ontology(
            determined_concept_name,
            default=list(ontologies_concepts_and_views.keys())[0],
        )
        return {
            "concept_metadata": None,
            "concept": ontology_metadata.META,
            "identify_concept_reason": identify_concept_reason,
            "schema": schema,
            "usage_metadata": usage_metadata,
            "ontology": _meta_ontology,
            "conn_params": ontologies_conn_params.get(
                _meta_ontology, list(ontologies_conn_params.values())[0]
            ),
            "duration_ms": int((datetime.now() - _determine_concept_start).total_seconds() * 1000),
        }

    ontology = list(ontologies_concepts_and_views.keys())[0]
    concepts_and_views = list(ontologies_concepts_and_views.values())[0]
    
    if "." in determined_concept_name:
        ontology = determined_concept_name.split(".")[0]
        determined_concept_name = determined_concept_name.split(".")[1]
        concepts_and_views = ontologies_concepts_and_views.get(ontology)    

    schema = 'vtimbr' if concepts_and_views.get(determined_concept_name).get('is_view') == 'true' else 'dtimbr'

    return {
        "concept_metadata": concepts_and_views.get(determined_concept_name) if determined_concept_name else None,
        "concept": determined_concept_name,
        "identify_concept_reason": identify_concept_reason,
        "schema": schema,
        "usage_metadata": usage_metadata,
        "ontology": ontology,
        "conn_params": ontologies_conn_params.get(ontology),
        "duration_ms": int((datetime.now() - _determine_concept_start).total_seconds() * 1000),
    }


def _segments_from_prefix(
    prefix: str, anchor: str,
) -> list[tuple[str, str, str]]:
    """Parse a column-name prefix like ``rel1[t1].rel2[t2*4]`` into a
    walked chain of ``(from_concept, rel_name, target_concept)`` triples
    starting from ``anchor``.

    Returns ``[]`` when the prefix is empty or malformed — caller falls
    back to leaving description unchanged. The transitivity marker
    (``*N``) on the target is stripped so the returned target_concept is
    just the concept name.
    """
    if not prefix:
        return []
    out: list[tuple[str, str, str]] = []
    current_from = anchor
    for segment in prefix.split('.'):
        # Each segment is ``rel_name[target]`` or ``rel_name[target*N]``.
        if '[' not in segment or not segment.endswith(']'):
            return []   # malformed — bail out
        rel_name, rest = segment.split('[', 1)
        target = rest[:-1]   # strip trailing ']'
        if '*' in target:
            target = target.split('*', 1)[0]
        if not rel_name or not target:
            return []
        out.append((current_from, rel_name, target))
        current_from = target
    return out


def _partition_static_relationships_by_prefix(
    top_level_dict: dict, *, ontology, anchor: str,
) -> dict:
    """Re-key the static ``relationships`` dict by FULL per-hop prefix.

    Where the input today looks like ``{'of_customer': {columns: [...all
    50 across hops...], measures: [...]}}``, the output is keyed by every
    distinct prefix the items reference:

        {'of_customer[customer]':
           {description: '<of_customer desc> (cardinality: 1:N)',
            columns: [<customer's direct cols>],
            measures: [<customer's native measures>],
            is_transitive: False},
         'of_customer[customer].received_shipment[shipment]':
           {description: '<received_shipment desc> (cardinality: 1:N)',
            columns: [<shipment cols>], measures: [<shipment measures>],
            is_transitive: False}}

    The renderer (`_build_rel_columns_str`) iterates dict.items() and
    emits one column block + one measure block per key. Measures get
    their ``measure.`` prefix stripped before the ``rsplit('.', 1)``
    grouping step so a column and a measure of the same hop land in
    the same bucket.

    Description + cardinality come from the LAST segment of each prefix
    (the hop owning that bucket's columns/measures), via the existing
    ``_lookup_relationship_description`` and ``_safe_cardinality_of``
    helpers shared with the dynamic rebuild — no logic duplication.
    """
    from ..ontology_context.context_builder.rebuild import (
        compose_rel_description_with_cardinality,
        _lookup_relationship_description,
        path_cardinality_text,
    )

    new_dict: dict = {}
    transitivity_map: dict = {}   # prefix -> is_transitive

    def _bucket(prefix: str) -> dict:
        if prefix not in new_dict:
            new_dict[prefix] = {
                "description": "",
                "columns": [],
                "measures": [],
                "is_transitive": "*" in prefix,
            }
        return new_dict[prefix]

    for _top_rel, top_bucket in top_level_dict.items():
        for col in top_bucket.get("columns", []) or []:
            name = col.get("name") or col.get("col_name", "")
            # ``rel[c].prop`` and the relationship's own ``rel[c]_prop`` share a bucket.
            prefix = split_relationship_column(name)[0]
            if not prefix:
                continue
            _bucket(prefix)["columns"].append(col)
        for meas in top_bucket.get("measures", []) or []:
            name = meas.get("name") or meas.get("col_name", "")
            # Strip leading ``measure.`` so the prefix-by-rsplit matches
            # the column-side prefix for the same hop.
            if name.startswith("measure."):
                name = name[len("measure."):]
            if "." not in name:
                continue
            prefix = name.rsplit(".", 1)[0]
            if not prefix:
                continue
            _bucket(prefix)["measures"].append(meas)

    # Resolve description + cardinality per prefix via the last hop's
    # (from_concept, rel_name) — same helpers the dynamic rebuild uses.
    for prefix, bucket in new_dict.items():
        chain = _segments_from_prefix(prefix, anchor)
        if not chain:
            continue
        from_concept, rel_name, _target = chain[-1]
        raw_desc = _lookup_relationship_description(
            ontology, from_concept, rel_name,
        )
        card = path_cardinality_text(ontology, chain, prefix)
        bucket["description"] = compose_rel_description_with_cardinality(
            raw_desc, card,
        )

    return new_dict


_RULE_META_LABELS = (
    ("selection", "selection_rules"),
    ("instruction", "instructions"),
    ("validation", "validation_rules"),
)


def _rule_meta_items(rules, name, target_types, kinds) -> list:
    """Return ``label: text`` meta items for one object's rules (inline style).

    Empty when ``rules`` is None or no rule matches — so the surrounding
    rendering is byte-identical when no rules apply.
    """
    if rules is None:
        return []
    got = rules.rules_for(name, target_types, kinds)
    return [
        f"{label}: {'; '.join(got[kind])}"
        for kind, label in _RULE_META_LABELS
        if got.get(kind)
    ]


_ALL_RULE_KINDS = ("selection", "instruction", "validation")
# How a rule is to be used, stated next to the rules in the SQL-generation
# prompt and in the reasoning evaluator's appendix.
KB_RULES_DIRECTIVE = (
    "The selection_rules / instructions / validation_rules in this context are binding "
    "knowledge-base rules. When a rule gives another name for something (a synonym, alias "
    "or abbreviation), the question may be using that other name: the SQL must use the "
    "name, value or sub-type the rule maps it to, never only the wording of the question "
    "(when it is unclear which of two names the data holds, match either)."
)
_TYPE_FLAG_PREFIX = "_type_of_"
# One hop of a relationship path: `rel[concept]` / `rel[concept*3]`
_REL_HOP_RE = re.compile(r"[^.\[\]]+\[([^\]\*]+)(?:\*\d+)?\]")


def _subtype_rule_targets(rules, concept: Optional[str], ontology) -> list:
    """Concept rule targets that are sub-types of ``concept`` (sorted).

    A rule is matched on its exact target name, so a rule on a logic sub-type
    (``provider``) is invisible to a query that runs on the parent (``party``)
    — which is every query when logic concepts are not selectable. Only the
    rule targets are checked, so the hierarchy is never walked.
    """
    if rules is None or rules.is_empty() or not concept or ontology is None:
        return []
    parent = concept.strip().lower()
    out = []
    for target_type, target_name in rules.by_target:
        if target_type not in _CVC_TYPES or target_name == parent:
            continue
        # The chain may hold only the direct parent(s), so walk it upward.
        frontier, seen = [target_name], {target_name}
        while frontier:
            try:
                parents = {str(c).lower() for c in ontology.inheritance_chain_of(frontier.pop()) or ()}
            except Exception:
                break
            if parent in parents:
                out.append(target_name)
                break
            frontier.extend(parents - seen)
            seen |= parents
    return sorted(set(out))


def _concept_rule_items(rules, concept, ontology=None, flag_prefix: str = "") -> list:
    """All-kind rule items for ``concept`` plus those of its sub-types.

    A sub-type's rules are listed with the ``_type_of_<name>`` flag that selects
    it, because a query on ``concept`` can only reach the sub-type through it.
    """
    items = _rule_meta_items(rules, concept, _CVC_TYPES, _ALL_RULE_KINDS)
    for child in _subtype_rule_targets(rules, concept, ontology):
        child_items = _rule_meta_items(rules, child, _CVC_TYPES, _ALL_RULE_KINDS)
        if child_items:
            items.append(
                f"sub-type `{child}` (rows where `{flag_prefix}{_TYPE_FLAG_PREFIX}{child}` = 1) "
                + "; ".join(child_items)
            )
    return items


def _concepts_in_relationships(relationships: Optional[dict]) -> dict:
    """``{concept: path}`` for every concept reached through ``relationships``
    (first path wins), e.g. ``{'party': 'of_contract[contract].has_party[party]'}``."""
    out: dict = {}
    for rel_name, rel in (relationships or {}).items():
        names = [rel_name]
        if isinstance(rel, dict):
            for field in ("columns", "measures"):
                names.extend(c.get("name") or "" for c in rel.get(field) or [] if isinstance(c, dict))
        for name in names:
            name = (name or "").removeprefix("measure.")
            for hop in _REL_HOP_RE.finditer(name):
                concept = hop.group(1).strip().lower()
                if concept and concept not in out:
                    out[concept] = name[:hop.end()]
    return out


def _context_rule_lines(rules, anchor, joined: Optional[dict], ontology=None) -> list:
    """Concept-rule lines for the SQL-generation prompt: the anchor's own, then
    one line per concept it joins to. Without the latter the generator never
    sees a rule attached to a concept the query only reaches through a join."""
    lines = _concept_rule_items(rules, anchor, ontology)
    for concept, path in (joined or {}).items():
        if concept == (anchor or "").strip().lower():
            continue
        items = _concept_rule_items(rules, concept, ontology, flag_prefix=f"{path}.")
        if items:
            lines.append(f"Rules for `{concept}` (reached through `{path}`): {'; '.join(items)}")
    return lines


def _rule_concepts_in_context(rules, anchor, joined: Optional[dict], ontology=None) -> list:
    """Every concept whose rules the SQL-generation prompt carries: the anchor,
    each concept reached through a relationship, and their sub-types that are
    rule targets. The reasoning evaluator is handed exactly this list, so it
    never judges the SQL against a rule the generator was not shown."""
    if rules is None or rules.is_empty():
        return []
    out: list = []
    for concept in [(anchor or "").strip().lower()] + list(joined or {}):
        for name in [concept] + _subtype_rule_targets(rules, concept, ontology):
            if name and name not in out:
                out.append(name)
    return out


def _build_columns_str(
    columns: list[dict],
    columns_tags: Optional[dict] = {},
    exclude: Optional[list] = None,
    rules=None,
    target_type: Optional[str] = None,
) -> str:
    columns_desc_arr = []
    for col in columns:
        full_name = col.get('name') or col.get('col_name') # When rel column, it can be `relationship_name[column_name]`
        col_name = col.get('col_name', '')

        if col_name.startswith("measure."):
            col_name = col_name.replace("measure.", "")

        if exclude and (col_name in exclude or any(col_name.endswith('.' + exc) for exc in exclude)):
            continue

        col_tags = str(columns_tags.get(col_name)) if columns_tags.get(col_name) else None
        if col_tags:
            col_tags = col_tags.replace('{', '').replace('}', '').replace("'", '').replace(": ", " - ").replace(",", ". ").strip()
        
        description = col.get('description') or  col.get('comment', '')

        data_type = col.get('data_type', 'string').lower() or 'string'

        col_meta = []
        if data_type:
            col_meta.append(f"type: {data_type}")
        if description:
            col_meta.append(f"description: {description}")
        if col_tags:
            col_meta.append(f"annotations and constraints: {col_tags}")

        statistics = col.get('technical_context')
        if statistics:
            col_meta.append(f"statistics: {statistics}")

        # KB rules (property/measure): SELECTION_RULE + INSTRUCTION + VALIDATION,
        # inline per-object. No-op when rules is None or target_type unset.
        if rules is not None and target_type:
            col_meta.extend(
                _rule_meta_items(
                    rules, col_name, (target_type,),
                    ("selection", "instruction", "validation"),
                )
            )

        col_meta_str = ', '.join(col_meta) if col_meta else ''
        if col_meta_str:
            col_meta_str = f" ({col_meta_str})"

        columns_desc_arr.append(f"`{full_name}`{col_meta_str}")

    return ", ".join(columns_desc_arr) if columns_desc_arr else ''


def _build_rel_columns_str(
    relationships: list[dict],
    columns_tags: Optional[dict] = {},
    exclude_properties: Optional[list] = None,
    rules=None,
) -> str:
    if not relationships:
        return ''
    rel_str_arr = []
    for rel_name in relationships:
        rel = relationships[rel_name]
        rel_description = rel.get('description', '')
        rel_description = f" which described as \"{rel_description}\"" if rel_description else ""
        rel_columns = rel.get('columns', [])
        rel_measures = rel.get('measures', [])

        if rel_columns:
            joined_columns_str = _build_columns_str(rel_columns, columns_tags=columns_tags, exclude=exclude_properties, rules=rules, target_type="property")
            rel_str_arr.append(f"- The following columns are part of {rel_name} relationship{rel_description}, and must be used as is wrapped with quotes: {joined_columns_str}")
        if rel_measures:
            joined_measures_str = _build_columns_str(rel_measures, columns_tags=columns_tags, exclude=exclude_properties, rules=rules, target_type="measure")
            rel_str_arr.append(f"- {MEASURES_DESCRIPTION}, are part of {rel_name} relationship{rel_description}: {joined_measures_str}")

        # KB rules (relationship): SELECTION_RULE + INSTRUCTION + VALIDATION,
        # inline per relationship. No-op when the relationship has no rules.
        # The block is keyed by its path (`a[b].rel[c]`); the rule by `rel`.
        rel_rule_items = _rule_meta_items(
            rules, rel_name.rsplit('.', 1)[-1].split('[', 1)[0], ("relationship",),
            ("selection", "instruction", "validation"),
        )
        if rel_rule_items:
            rel_str_arr.append(f"- Rules for {rel_name} relationship: {'; '.join(rel_rule_items)}")

    return '.\n'.join(rel_str_arr) if rel_str_arr else ''


def _parse_sql_and_reason_from_llm_response(response: Any) -> dict:
    """
    Parse SQL, reason, and (optionally) decisions from LLM response.
    Handles plain SQL strings, 2-field JSON (legacy: result+reason),
    and 3-field JSON (new: reason+decisions+result).

    Returns:
        dict with keys:
            'sql'       — always present
            'reason'    — None if not provided
            'decisions' — None if not provided (legacy API or LLM omitted it);
                          also None if present but malformed (non-list)
    """
    # Try to parse as JSON first
    try:
        parsed_json = _parse_json_from_llm_response(response)

        if isinstance(parsed_json, dict) and 'result' in parsed_json:
            sql = parsed_json.get('result', '')
            if not isinstance(sql, str) or not sql.strip():
                raise LLMOutputError("'result' must hold the SQL query as a non-empty JSON string.")
            reason = parsed_json.get('reason', None)
            decisions = parsed_json.get('decisions', None)

            # Drop malformed decisions rather than failing the whole parse —
            # SQL is still valid output and shouldn't be discarded over a bad trace.
            if decisions is not None and not isinstance(decisions, list):
                decisions = None

            # Clean the SQL
            sql = (sql
                   .replace("```sql", "")
                   .replace("```", "")
                   .replace('SELECT \n', 'SELECT ')
                   .replace(';', '')
                   .strip())

            return {'sql': sql, 'reason': reason, 'decisions': decisions}
    except LLMOutputError:
        # A JSON answer that does not parse is a broken answer, not SQL: running
        # the raw `{"reason": ..., "result": ...}` text as a query can only fail.
        if '"result"' in _get_response_text(response):
            raise
    except (json.JSONDecodeError, ValueError):
        # If not JSON, treat as plain SQL string (backwards compatibility)
        pass

    # Fallback to plain text parsing
    response_text = _get_response_text(response)
    if not response_text.strip():
        raise LLMOutputError("the response is empty.")
    sql = (response_text
           .replace("```sql", "")
           .replace("```", "")
           .replace('SELECT \n', 'SELECT ')
           .replace(';', '')
           .strip())

    return {'sql': sql, 'reason': None, 'decisions': None}


def _get_active_datasource(conn_params: dict) -> dict:
    datasources = get_datasources(conn_params, filter_active=True)
    return datasources[0] if datasources else None


def _parse_json_from_llm_response(response: Any) -> dict:
    """
    Parse JSON from LLM response. Handles markdown code blocks and extracts valid JSON.
    
    Args:
        response: LLM response object
        
    Returns:
        dict containing parsed JSON
        
    Raises:
        LLMOutputError: If response cannot be parsed as JSON
        ValueError: If response format is unexpected
    """
    return _extract_json(_get_response_text(response))


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
# `"result": customer_cube` — a bare identifier where a JSON string belongs.
_UNQUOTED_VALUE_RE = re.compile(r'("\w+"\s*:\s*)([A-Za-z_][\w.\-]*)(\s*[,}])')


def _loads_lenient(text: str) -> Any:
    """json.loads that tolerates raw newlines inside strings and unquoted identifier values."""
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        repaired = _UNQUOTED_VALUE_RE.sub(
            lambda m: m.group(0) if m.group(2) in ("true", "false", "null")
            else f'{m.group(1)}"{m.group(2)}"{m.group(3)}',
            text,
        )
        if repaired == text:
            raise
        return json.loads(repaired, strict=False)


def _extract_json(text: str) -> Any:
    """Parse the JSON value out of an LLM answer.

    Handles markdown fences and surrounding prose. When the answer holds several
    fenced blocks the last one wins: a model that catches its own mistake appends
    the corrected block after the broken one.

    Raises:
        LLMOutputError: If no candidate parses as JSON
    """
    content = (text or "").strip()
    candidates = [block.strip() for block in reversed(_JSON_FENCE_RE.findall(content))]
    candidates.append(content)
    start, end = content.find("{"), content.rfind("}")
    if start != -1 and end > start:
        candidates.append(content[start:end + 1])

    first_error = None
    for candidate in candidates:
        try:
            return _loads_lenient(candidate)
        except json.JSONDecodeError as exc:
            first_error = first_error or exc
    raise LLMOutputError(f"the response is not valid JSON ({first_error})")


def _collect_reasoning_rules(
    rules, concept: Optional[str], sql: Optional[str], context_concepts: Optional[list] = None,
) -> str:
    """Render the knowledge-base rules the reasoning evaluator needs to see.

    Two parts, because the evaluator fails in two different ways without them:

    * every concept rule the SQL generator was shown (``context_concepts`` — the
      anchor, the concepts it joins to, and their sub-types; just the anchor when
      not given), all kinds, **unconditionally** — an evaluator that cannot see
      what was mandated reads a rule-compliant query as arbitrary and returns
      'partial', which is what creates the regeneration in the first place.
      Gating this on SQL presence would re-open exactly that hole, since the SQL
      at risk is the one that dropped the mandated object;
    * every other rule target named in the SQL under evaluation, all kinds — the
      long tail of property/relationship rules, kept in budget by only carrying
      the ones actually in play.

    Matching uses lookaround boundaries rather than a substring test so a rule
    on ``load`` does not fire for ``download_count``. Returns ``""`` when no
    rule applies, which keeps the appendix (and the prompt) byte-identical.
    """
    if rules is None or rules.is_empty():
        return ""

    blocks: list[str] = []

    def _emit(label: str, rendered: str) -> None:
        if rendered:
            blocks.append(f"{label}:\n" + "\n".join(f"  {line}" for line in rendered.splitlines()))

    anchor = (concept or "").strip().lower()
    emitted = [anchor] + [c for c in (context_concepts or []) if c != anchor]
    for name in emitted:
        _emit(
            f"concept `{name}`",
            render_object_rules(rules.rules_for(name, _CVC_TYPES, _ALL_RULE_KINDS)),
        )

    sql_text = (sql or "").lower()
    for target_type, target_name in sorted(rules.by_target):
        if target_type in _CVC_TYPES and target_name in emitted:
            continue  # already emitted above, unconditionally
        # A sub-type is named in SQL through its `_type_of_<name>` flag.
        if not re.search(rf"(?<!\w)(?:{_TYPE_FLAG_PREFIX})?{re.escape(target_name)}(?!\w)", sql_text):
            continue
        _emit(
            f"{target_type} `{target_name}`",
            render_object_rules(
                rules.rules_for(
                    target_name, (target_type,), ("selection", "instruction", "validation")
                )
            ),
        )

    return "\n".join(blocks)


def _append_reasoning_context_blocks(
    prompt: Any,
    note: Optional[str] = None,
    generate_sql_reason: Optional[str] = None,
    decisions: Optional[list] = None,
    kb_rules: Optional[str] = None,
) -> None:
    """
    Append context blocks (note, generator reasoning, decision trace) to the
    trailing HumanMessage of a rendered reasoning prompt, in place.

    Conversation memory is intentionally NOT a separate block here — by the
    time we reach the reasoning step, ``note`` already carries the memory
    block (merged in at the top of ``generate_sql`` via
    ``format_memory_note_for_sql``). Adding it again would duplicate it.

    Performed AFTER the template substitutes its own placeholders so it
    works against any version of the reasoning template — no new
    placeholders required server-side.
    """
    blocks: list[str] = []

    if note and note.strip():
        blocks.append(f"**Additional Notes:**\n{note.strip()}")

    if generate_sql_reason:
        blocks.append(f"**Generated SQL Reasoning:**\n{generate_sql_reason}")

    if decisions:
        # decisions is a list (parser already validated shape)
        decisions_str = json.dumps(decisions, indent=2)
        blocks.append(f"**Generated SQL Decision Trace:**\n{decisions_str}")

    if kb_rules and kb_rules.strip():
        blocks.append(f"**Knowledge Base Rules:**\n{KB_RULES_DIRECTIVE}\n{kb_rules.strip()}")

    if not blocks:
        return

    if not isinstance(prompt, list) or not prompt:
        return

    # Find trailing HumanMessage and append
    human_msg = None
    for msg in reversed(prompt):
        if getattr(msg, "type", None) == "human":
            human_msg = msg
            break
    if human_msg is None:
        human_msg = prompt[-1]

    appendix = "\n\n" + "\n\n".join(blocks)
    if hasattr(human_msg, "content"):
        human_msg.content = (human_msg.content or "") + appendix


def _evaluate_sql_enable_reasoning(
    question: str,
    sql_query: str,
    llm: LLM,
    conn_params: dict,
    timeout: int,
    note: Optional[str] = None,
    generate_sql_reason: Optional[str] = None,
    decisions: Optional[list] = None,
    memory_context=None,
    rules=None,
    concept: Optional[str] = None,
    context_concepts: Optional[list] = None,
) -> dict:
    """
    Evaluate if the generated SQL correctly answers the business question.

    The reasoning human message is rendered from the API-hosted template,
    then context blocks (note, generator reasoning, decision trace) are
    appended on the client side before sending to the LLM. This decouples
    the client from the reasoning template's structure — no server-side
    placeholders are needed.

    Returns:
        dict with 'assessment' ('correct'|'partial'|'incorrect') and 'reasoning'
    """
    generate_sql_reasoning_template = get_generate_sql_reasoning_prompt_template(conn_params)
    prompt = generate_sql_reasoning_template.format_messages(
        question=apply_memory_question_expansion(question.strip(), memory_context),
        sql_query=sql_query.strip(),
    )

    _append_reasoning_context_blocks(
        prompt,
        note=note,
        generate_sql_reason=generate_sql_reason,
        decisions=decisions,
        kb_rules=_collect_reasoning_rules(rules, concept, sql_query, context_concepts),
    )

    apx_token_count = _calculate_token_count(llm, prompt)
    if hasattr(llm, "_llm_type") and "snowflake" in llm._llm_type:
        _clean_snowflake_prompt(prompt)

    def _parse_evaluation(response: Any) -> dict:
        evaluation = _parse_json_from_llm_response(response)
        if not isinstance(evaluation, dict):
            raise LLMOutputError("the response must be a JSON object with 'assessment' and 'reasoning'.")
        return evaluation

    evaluation, _, llm_usage = _call_llm_with_output_retry(llm, prompt, _parse_evaluation, timeout=timeout)

    return {
        "evaluation": evaluation,
        "apx_token_count": apx_token_count,
        "usage_metadata": llm_usage,
    }


# Matches the ``*N`` transitive-depth marker that ``build_relationships_from_paths``
# bakes into a rebuilt column name (e.g. ``has_acquired[company*3].name``). The
# marker is positional only — stats are keyed by terminal concept + final
# property and are identical across depths — so it must be stripped before
# matching a rebuilt name against a TC annotation key or feeding it to the
# statistics loader (whose ``parse_column_path`` would otherwise mis-read
# ``company*3`` as a concept name).
_TRANSITIVITY_MARKER_RE = re.compile(r"\*\d+(?=\])")


def _strip_transitivity_marker(name: Optional[str]) -> Optional[str]:
    """Drop the ``*N`` depth marker so a name matches regardless of transitive
    depth. ``rel[c*3].p`` and ``rel[c].p`` share one annotation (same concept,
    same property, same stats)."""
    if not name:
        return name
    return _TRANSITIVITY_MARKER_RE.sub("", name)


def _inject_tc_annotations_into_rebuild(
    filtered_relationships: dict,
    tc_annotations: dict,
) -> None:
    """Mutate ``filtered_relationships`` in place, copying TC annotation strings
    from ``tc_annotations`` onto each column/measure dict by name.

    The technical_context pipeline runs once upstream against the static
    column dicts (mutating them in place). The dynamic rebuild then discards
    those static relationship dicts and constructs fresh ones via
    ``build_relationships_from_paths`` — which means the rebuilt nested
    columns arrive at the SQL-gen prompt with no statistics block, even
    though stats were loaded and an annotation was computed. This pass
    re-keys the annotations onto the rebuilt dicts so they reach the prompt.

    Matching is transitivity-marker-insensitive: the constructor bakes a
    ``*N`` depth marker into rebuilt names (``has_acquired[company*3].name``)
    that the static TC keys don't carry (``has_acquired[company].name``). An
    exact match wins first; otherwise the marker is stripped from both sides.
    This is safe because two names that normalize together differ only in
    transitive depth — same concept, same property, same stats. Columns the
    TC pipeline never saw at all (a concept deeper than the static
    ``graph_depth``) are handled separately by the top-up pass in
    ``_apply_dynamic_metadata_context``.
    """
    normalized = {
        _strip_transitivity_marker(k): v for k, v in tc_annotations.items()
    }
    for rel_data in filtered_relationships.values():
        if not isinstance(rel_data, dict):
            continue
        for entries_field in ("columns", "measures"):
            entries = rel_data.get(entries_field)
            if not isinstance(entries, list):
                continue
            for col in entries:
                if not isinstance(col, dict):
                    continue
                name = col.get("name")
                if not name:
                    continue
                annotation = tc_annotations.get(name)
                if annotation is None:
                    annotation = normalized.get(_strip_transitivity_marker(name))
                if annotation is not None:
                    col["technical_context"] = annotation


def _inject_descriptions_into_flat(columns: list, properties_desc: dict | None) -> None:
    """Fill each flat column/measure dict's ``description`` from ``properties_desc``
    (the SYS_PROPERTIES source the static path uses), keyed by bare property name
    (``col_name``). Only overrides when properties_desc has a value, so any
    existing (ontology) description stays as a fallback. Used for the reanchored
    anchor block, whose columns were freshly built from ontology metadata."""
    if not properties_desc:
        return
    for col in columns or []:
        if not isinstance(col, dict):
            continue
        desc = properties_desc.get(col.get("col_name"))
        if desc:
            col["description"] = desc


def _inject_descriptions_into_rebuild(
    filtered_relationships: dict,
    properties_desc: dict | None,
) -> None:
    """Mutate ``filtered_relationships`` in place, filling each rebuilt
    relationship column/measure ``description`` from ``properties_desc``.

    ``build_relationships_from_paths`` seeds descriptions from the ontology's
    ``describe concept`` comments, which are often empty — the static path
    instead pulls richer descriptions from ``properties_desc`` (SYS_PROPERTIES)
    and bakes them onto both flat and relationship columns. This pass brings the
    rebuilt relationship columns to parity. Keyed by bare property name
    (``col_name``); no transitivity-marker handling is needed because markers
    only appear in ``name``, never ``col_name``."""
    if not properties_desc:
        return
    for rel_data in filtered_relationships.values():
        if not isinstance(rel_data, dict):
            continue
        for entries_field in ("columns", "measures"):
            entries = rel_data.get(entries_field)
            if not isinstance(entries, list):
                continue
            _inject_descriptions_into_flat(entries, properties_desc)


def _rules_fingerprint(rules) -> str:
    """Content hash of a RuleSet ("" when there are no rules). ``version`` is not
    enough: it is a MAX(changed_on), which a deleted rule does not move."""
    if rules is None or rules.is_empty():
        return ""
    return hashlib.sha1(repr(sorted(rules.by_target.items())).encode("utf-8")).hexdigest()


def _render_previous_plan(plan: Optional[dict]) -> str:
    """Planner note block describing the schema selection a previous pass used."""
    if not plan or not plan.get("anchor"):
        return ""
    paths = ", ".join(f"`{p}`" for p in plan.get("relationships") or []) or "none (anchor columns only)"
    return (
        "\n\n**Previous schema selection (re-validate):**\n"
        f"The SQL under review was generated from anchor `{plan['anchor']}` with these "
        f"relationship paths: {paths}.\n"
        "Re-validate this selection against the assessment above. Keep it when it still "
        "covers everything the corrected query needs; add, drop or change paths (or "
        "re-anchor) only where the assessment requires it."
    )


def _planner_priority_columns(selected: Optional[list], column_names, anchor: str) -> set:
    """Map the planner's ``concept.property`` picks onto technical-context column
    names: a bare ``property`` on the anchor, or any ``...[concept].property``
    path column. Picks that match no column (unchecked LLM output) are dropped."""
    out: set = set()
    for pick in selected or []:
        concept, _, prop = str(pick).strip().rpartition(".")
        if not concept or not prop:
            continue
        suffix = f"[{concept}].{prop}"
        for name in column_names:
            if (concept == anchor and name == prop) or name.endswith(suffix):
                out.add(name)
    return out


def _render_anchor_reason(anchor: str, reason: Optional[str]) -> str:
    """Planner note block with the concept-identification step's reason for the anchor."""
    if not reason or not reason.strip():
        return ""
    return f"\n\n**Why the anchor concept `{anchor}` was selected:**\n{reason.strip()}"


def _apply_dynamic_metadata_context(
    *,
    mode: str,
    question: str,
    anchor: str,
    conn_params: dict,
    graph_depth: int,
    columns: list,
    measures: list,
    tags,
    exclude_properties,
    static_columns_str: str,
    static_measures_str: str,
    static_rel_prop_str: str,
    llm,
    config_overrides: dict,
    note: str = "",
    tc_annotations: dict | None = None,
    tc_topup=None,
    tc_seen_names: set | None = None,
    properties_desc: dict | None = None,
    memory_context=None,
    rules: Optional[RuleSet] = None,
    # Reports a degraded (relationship-free) build to the caller. Optional and
    # None by default, so existing call sites are unchanged.
    status_sink: Optional[dict] = None,
    # The plan a previous pass of this same request ended on (see ``plan_sink``).
    # Shown to the planner so a re-plan re-validates that choice against the
    # feedback in ``note`` instead of starting from nothing.
    previous_plan: Optional[dict] = None,
    # Why concept identification chose ``anchor``. Shown to the planner, which
    # otherwise sees only the anchor's name.
    identify_concept_reason: Optional[str] = None,
    # Receives the plan this call ended on: ``anchor``, ``relationships`` (the
    # path prefixes kept) and ``rule_concepts`` (concepts whose KB rules the
    # rendered strings carry).
    plan_sink: Optional[dict] = None,
    # Receives the metadata builder's sub-step timings (``breakdown.metadata``).
    duration_sink: Optional[dict] = None,
) -> tuple[str, str, str, str | None]:
    """Decide static vs dynamic and return possibly-rebuilt context strings.

    Returns ``(columns_str, measures_str, rel_prop_str, effective_anchor)``.
    ``effective_anchor`` is non-None only when Tier 2 anchor re-evaluation
    swapped the anchor and the caller MUST use it in the SQL FROM clause.
    On any failure or when the dynamic pipeline is not triggered, returns the
    static strings unchanged and ``effective_anchor=None`` (backward-compat).
    """
    from ..ontology_context import (
        MetadataContextConfig,
        build_filtered_metadata,
        config_from_module,
        get_shared_ontology,
    )
    from ..ontology_context.context_builder.rebuild import (
        apply_transitivity_overrides,
        build_relationships_from_paths,
        filter_columns_for_concepts,
    )

    cfg: MetadataContextConfig = config_from_module(
        mode=mode, **{k: v for k, v in config_overrides.items() if v is not None}
    )

    # Trigger decision -----------------------------------------------------
    # Only 'dynamic' runs the pipeline; 'static' is a strict no-op that returns
    # the pre-computed strings unchanged. cfg.mode is already normalized by
    # config_from_module (the retired 'auto' value is coerced to 'dynamic').
    if cfg.mode != "dynamic":
        return static_columns_str, static_measures_str, static_rel_prop_str, None

    # Memoize the entire pipeline result for one set of planner inputs within
    # the lifetime of the shared Ontology, so an identical repeat costs no LLM
    # call. The cache is automatically invalidated by Ontology when version_id
    # changes.
    ontology = get_shared_ontology(conn_params)
    planner_note = (
        (note or "")
        + _render_anchor_reason(anchor, identify_concept_reason)
        + _render_previous_plan(previous_plan)
    )
    # The identify reason is free LLM text, reworded on every call; hashing it
    # made the cache miss on every repeat. The anchor it explains is already
    # in the key.
    cache_note = (note or "") + _render_previous_plan(previous_plan)
    cache_key = (
        "dynamic_rebuild_v2",
        question,
        anchor,
        graph_depth,
        cfg.mode,
        # Everything else the planner reads, except the identify reason (see
        # above). Without the note, a reasoning regeneration (whose note
        # carries the evaluator's feedback) and a follow-up with different
        # conversation memory were both served the first plan; without the
        # rules, a KB edit was ignored until the ontology version moved.
        hashlib.sha1(cache_note.encode("utf-8")).hexdigest(),
        _rules_fingerprint(rules),
        # Bind the cache to the static strings so a different pre-state never
        # serves a stale rebuilt output. Hashing the lengths is enough — the
        # static strings are deterministic for a given (ontology_version,
        # concept, graph_depth) tuple.
        len(static_columns_str or ""),
        len(static_measures_str or ""),
        len(static_rel_prop_str or ""),
    )
    cached = ontology.get_filtered_cache(cache_key)
    if cached is not None:
        if len(cached) == 5:
            if plan_sink is not None:
                plan_sink.update(cached[4])
            if status_sink is not None:
                status_sink["build_path_reason"] = cached[4].get("build_path_reason")
            add_breakdown(duration_sink, "metadata", {"resolved_by": "cache"})
            return cached[:4]  # type: ignore[return-value]
        # Cache entry shape evolved (Part 3): older entries are 3-tuples;
        # newer ones are 4-tuples that include effective_anchor.
        if len(cached) == 4:
            return cached  # type: ignore[return-value]
        cached_cols, cached_meas, cached_rels = cached
        return cached_cols, cached_meas, cached_rels, None

    # Run the dynamic pipeline -------------------------------------------
    result = build_filtered_metadata(
        question=question,
        anchor=anchor,
        ontology=ontology,
        llm=llm,
        config=cfg,
        graph_depth=graph_depth,
        note=planner_note,
        memory_context=memory_context,
        rules=rules,
    )
    # Helper to apply overrides to whichever strings we end up returning. The
    # override is question-driven (depth requested by user) and should ALWAYS
    # apply when the LLM emitted valid overrides.
    def _with_overrides(cols: str, meas: str, rels: str):
        if result.accepted_overrides:
            cols = apply_transitivity_overrides(cols, result.accepted_overrides)
            meas = apply_transitivity_overrides(meas, result.accepted_overrides)
            rels = apply_transitivity_overrides(rels, result.accepted_overrides)
        return cols, meas, rels

    import logging as _logging
    _log = _logging.getLogger(__name__)

    # In dynamic mode the pipeline NEVER reverts to the static (full,
    # unfiltered) strings. Every no-validated-paths outcome — anchor-only,
    # depth-capped, disconnected anchor ('empty'), or a handled pipeline error
    # — flows through the rebuild below, which emits the anchor's
    # columns/measures with a relationships block that is either empty (the
    # prompt was NOT cascade-trimmed, so we trust the planner's "no joins")
    # or a token-gated 1-hop safety net (the prompt WAS trimmed — see the
    # depth-1 gate near the end). The only static path left is the call-site
    # crash guard for an unexpected Python exception.
    resolved_by = (result.stats or {}).get("resolved_by")
    if status_sink is not None:
        status_sink["build_path_reason"] = (result.stats or {}).get("build_path_reason") or None
    _mstats = result.stats or {}
    add_breakdown(duration_sink, "metadata", {
        "prefilter": _mstats.get("prefilter_latency_ms"),
        "planner": _mstats.get("planner_ms"),
        "planner_rounds": _mstats.get("planner_rounds"),
        "resolved_by": resolved_by,
    })
    if result.error:
        _log.warning(
            "Dynamic metadata-context pipeline error (%r); emitting lean "
            "anchor-only output (no relationships), NOT static.",
            result.error,
        )
        if status_sink is not None:
            status_sink["metadata_context_degraded"] = True
            status_sink["metadata_context_error"] = str(result.error)

    # Rebuild filtered strings ----------------------------------------------
    # ALL direct properties + measures for the anchor (flat columns/measures
    # list). Non-anchor concept properties are emitted by the constructor
    # below, which walks ONLY the validated paths — off-path chains can't
    # appear in the output by construction (so the over-expansion bug that
    # the upstream `relationships` dict carries is sidestepped entirely).
    # Anchor for normalization: Tier 2 may have swapped it, in which case the
    # walk must be rooted at the new anchor so the rebuilt prefixes match the
    # SQL FROM clause downstream.
    effective_anchor_for_rebuild = result.effective_anchor or anchor
    # Reanchor refresh: the flat columns/measures passed in were loaded for the
    # ORIGINAL anchor. When Tier 2 swapped the anchor, re-source the NEW
    # anchor's DIRECT props/measures from the ontology so the flat block matches
    # the SQL FROM root (stats are topped up below). Without this the SQL-gen
    # prompt shows the pre-reanchor anchor's columns under the new FROM table.
    reanchored = bool(result.effective_anchor and result.effective_anchor != anchor)
    if reanchored:
        from ..ontology_context.context_builder.rebuild import build_anchor_columns
        columns, measures = build_anchor_columns(ontology, effective_anchor_for_rebuild)
    # Always keep the anchor's columns/measures. On a hard pipeline error
    # filtered_concepts is empty; fall back to the anchor so its flat columns
    # survive (an empty set would otherwise rely on filter_columns_for_concepts'
    # pass-through behavior — make the intent explicit and future-proof).
    concepts_for_filter = result.filtered_concepts or {effective_anchor_for_rebuild}
    filtered_columns = filter_columns_for_concepts(columns, concepts_for_filter)
    filtered_measures = filter_columns_for_concepts(measures, concepts_for_filter)
    filtered_relationships = build_relationships_from_paths(
        result.validated_paths, ontology, anchor=effective_anchor_for_rebuild,
    )

    # Top-up TC for columns the upstream (static-depth) pipeline never saw.
    # The static pass only loaded stats for columns within the configured
    # graph_depth; a validated path that reaches a concept deeper than that
    # has rebuilt columns the static pass never processed (and the
    # marker-insensitive inject below can't recover what was never computed).
    # Gather those columns, strip transitivity markers so the statistics
    # loader can resolve them, and run a targeted second TC pass.
    #
    # ``tc_seen_names`` (normalized names the static pass actually processed)
    # is the right "already covered" set — NOT the annotation keys. A column
    # the static pass saw but that had no stats produces no annotation key,
    # yet must not be re-topped-up (that would fire a needless LLM call every
    # rebuild). Genuinely-new deeper columns are absent from tc_seen_names.
    if tc_topup is not None:
        seen = set(tc_seen_names or ())
        missing: dict[str, str] = {}  # normalized name -> data_type
        for rel_data in filtered_relationships.values():
            if not isinstance(rel_data, dict):
                continue
            for entries_field in ("columns", "measures"):
                for col in rel_data.get(entries_field, []) or []:
                    if not isinstance(col, dict):
                        continue
                    name = col.get("name")
                    norm = _strip_transitivity_marker(name)
                    if norm and norm not in seen and norm not in missing:
                        missing[norm] = col.get("data_type", "")
        # Flat anchor columns are gathered ALWAYS, not only after a reanchor.
        # When TC is deferred (Plan 05) the upfront pass never ran, so the
        # anchor's own columns are as new to TC as the rebuilt ones; after a
        # reanchor they are new for a second reason — the upfront pass, if it
        # ran at all, processed the OLD anchor's columns. Statically-sourced
        # flat dicts key on ``col_name``; reanchor-rebuilt ones on ``name``.
        for col in list(filtered_columns) + list(filtered_measures):
            if not isinstance(col, dict):
                continue
            norm = _strip_transitivity_marker(col.get("name") or col.get("col_name"))
            if norm and norm not in seen and norm not in missing:
                missing[norm] = col.get("data_type", "")
        if missing:
            try:
                # The bare direct columns in this batch must resolve their
                # stats against the concept that is the SQL FROM root: the
                # effective anchor, which a reanchor may have swapped (it equals
                # ``anchor`` when it did not). Relationship columns in the same
                # batch resolve via their prefix regardless.
                priority = _planner_priority_columns(
                    (getattr(result, "stats", None) or {}).get("planner_selected_properties"),
                    missing, effective_anchor_for_rebuild,
                )
                extra = tc_topup(
                    [{"name": n, "type": t} for n, t in missing.items()],
                    bound_concept=effective_anchor_for_rebuild,
                    **({"priority_columns": priority} if priority else {}),
                )
                if extra:
                    tc_annotations = {**(tc_annotations or {}), **extra}
            except Exception:
                # TC must never break SQL generation.
                pass

    # Re-inject technical_context annotations onto the freshly-constructed
    # relationship column dicts. See _inject_tc_annotations_into_rebuild for
    # the why.
    if tc_annotations:
        _inject_tc_annotations_into_rebuild(filtered_relationships, tc_annotations)
        # Flat columns are injected ALWAYS, matching the gather above: with TC
        # deferred their annotations were computed here, and after a reanchor
        # the dicts themselves were built here. Re-writing an annotation the
        # upfront pass already baked on is a no-op. Flat names carry no
        # transitivity markers, so an exact name match is correct.
        for col in list(filtered_columns) + list(filtered_measures):
            if not isinstance(col, dict):
                continue
            name = col.get("name") or col.get("col_name")
            if name and name in tc_annotations:
                col["technical_context"] = tc_annotations[name]

    # Parity with the static path's descriptions (properties_desc / SYS_PROPERTIES);
    # the constructor only had the ontology's describe-concept comments, often
    # empty. Tags already apply at render via the bare-name columns_tags lookup.
    _inject_descriptions_into_rebuild(filtered_relationships, properties_desc)
    if reanchored:
        _inject_descriptions_into_flat(filtered_columns, properties_desc)
        _inject_descriptions_into_flat(filtered_measures, properties_desc)

    new_columns_str = _build_columns_str(
        filtered_columns, columns_tags=tags, exclude=exclude_properties,
        rules=rules, target_type="property",
    )
    new_measures_str = _build_columns_str(
        filtered_measures, tags, exclude=exclude_properties,
        rules=rules, target_type="measure",
    )
    new_rel_prop_str = _build_rel_columns_str(
        filtered_relationships,
        columns_tags=tags,
        exclude_properties=exclude_properties,
        rules=rules,
    )

    # Empty filtered_relationships is now an INTENDED output (anchor-only when
    # the planner chose no joins, or the degraded 1-hop safety net dropped by
    # the token gate below). It is NOT a failure — emit the anchor's
    # columns/measures with an empty relationships block; never revert to
    # static. (Previously a safety net reverted to static here.)

    # Apply LLM-chosen transitivity overrides to ALL three strings BEFORE the
    # hard-ceiling check. Bakes the requested depth into the SQL-gen prompt.
    new_columns_str, new_measures_str, new_rel_prop_str = _with_overrides(
        new_columns_str, new_measures_str, new_rel_prop_str
    )

    # ---- Waypoint filter: threshold-gated, precondition-protected ---------
    # Only applies when (1) the rendered columns/measures block exceeds the
    # soft budget, AND (2) the path-selection prompt was served with FULL
    # visibility (no cascade trimming on any concept). Both gates are
    # required — the LLM's is_intermediate flags are only meaningful when
    # it could see every concept's full props/measures/descriptions.
    from ..ontology_context.context_builder.rebuild import (
        compute_waypoint_strip_set,
        is_path_prompt_degraded,
        strip_waypoint_columns,
    )

    soft_size = _count_metadata_tokens(
        new_columns_str, new_measures_str, new_rel_prop_str
    )
    if soft_size > cfg.metadata_context_max_tokens:
        if is_path_prompt_degraded(result.compact_ddl or ""):
            _log.info(
                "waypoint filter skipped: degraded prompt (cascade markers "
                "present in DDL). size=%d threshold=%d",
                soft_size, cfg.metadata_context_max_tokens,
            )
        else:
            keep_set, strip_set = compute_waypoint_strip_set(
                result.validated_paths, effective_anchor_for_rebuild,
            )
            # Surface anchor/terminal-override conflicts the spec calls out.
            for path in result.validated_paths or []:
                segs = getattr(path, "segments", []) or []
                if not segs:
                    continue
                last_seg = segs[-1]
                if getattr(last_seg, "is_intermediate", False):
                    _log.warning(
                        "Path %s terminal %r marked is_intermediate=True; "
                        "override ignored (terminals are never stripped).",
                        getattr(path, "path_id", "?"), last_seg.to_concept,
                    )
            if strip_set:
                filtered_relationships = strip_waypoint_columns(
                    filtered_relationships, strip_set,
                )
                # Re-render the relationships block + re-apply overrides.
                new_rel_prop_str = _build_rel_columns_str(
                    filtered_relationships,
                    columns_tags=tags,
                    exclude_properties=exclude_properties,
                    rules=rules,
                )
                new_rel_prop_str = apply_transitivity_overrides(
                    new_rel_prop_str, result.accepted_overrides,
                )
                post_size = _count_metadata_tokens(
                    new_columns_str, new_measures_str, new_rel_prop_str
                )
                if post_size > cfg.metadata_context_max_tokens:
                    _log.warning(
                        "waypoint filter applied but output still over "
                        "threshold: %d > %d. Stripped %d concept(s): %s.",
                        post_size, cfg.metadata_context_max_tokens,
                        len(strip_set), sorted(strip_set),
                    )
            else:
                _log.warning(
                    "waypoint filter could not reduce: no intermediate-only "
                    "concepts marked (size=%d, threshold=%d).",
                    soft_size, cfg.metadata_context_max_tokens,
                )

    new_token_count = _count_metadata_tokens(
        new_columns_str, new_measures_str, new_rel_prop_str
    )
    if new_token_count > cfg.metadata_context_max_tokens:
        if resolved_by == "depth_capped_static":
            # Degraded no-paths safety net: the planner chose no joins from a
            # cascade-trimmed prompt, so we synthesized a 1-hop slice. It does
            # NOT fit the budget — drop the relationships entirely and keep
            # only the anchor's columns/measures. (Still never static.)
            _log.info(
                "Dynamic metadata-context: degraded 1-hop safety net over "
                "budget (%d > %d) — dropping relationships, keeping anchor "
                "columns/measures.",
                new_token_count, cfg.metadata_context_max_tokens,
            )
            new_rel_prop_str = ""
        else:
            # Principle: dynamic-over-budget is preferred over static-but-much-larger
            # (see .claude/plans/budget-knobs-cleanup.md). There is NO hard-revert
            # to static for the real-paths case when the rebuilt output is still
            # over the soft cap after cascade + waypoint filter. Log and emit the
            # rebuilt strings as-is — the SQL-gen prompt is still SMALLER than the
            # static alternative.
            _log.warning(
                "Dynamic metadata-context still over soft cap after cascade + "
                "waypoint filter (%d > %d). Emitting rebuilt strings as-is — "
                "no revert to static. resolved_by=%s, validated_paths=%d.",
                new_token_count,
                cfg.metadata_context_max_tokens,
                resolved_by,
                len(result.validated_paths or []),
            )

    # What the strings were built from; cached with them so a hit reports it too.
    kept_relationships = filtered_relationships if new_rel_prop_str else {}
    joined = _concepts_in_relationships(kept_relationships)
    plan = {
        "anchor": effective_anchor_for_rebuild,
        "relationships": list(kept_relationships),
        "joined": joined,
        "rule_concepts": _rule_concepts_in_context(
            rules, effective_anchor_for_rebuild, joined, ontology,
        ),
        "build_path_reason": (result.stats or {}).get("build_path_reason") or None,
    }

    # A pipeline failure is never cached. Its lean anchor-only strings are keyed
    # by (question, anchor, graph_depth, ...) in a cache that lives as long as
    # the ontology version, so storing them would pin a transient planner glitch
    # to that question for the life of the process: every later ask, in the same
    # worker, silently gets relationship-free context and never retries.
    # Re-planning next time costs one LLM call and lets the request heal.
    entry = (
        new_columns_str,
        new_measures_str,
        new_rel_prop_str,
        result.effective_anchor,
    )
    if not result.error:
        ontology.set_filtered_cache(cache_key, entry + (plan,))
    if plan_sink is not None:
        plan_sink.update(plan)
    return entry


def _count_metadata_tokens(*parts: str) -> int:
    """Count tiktoken-cl100k tokens for the concatenated metadata strings.

    Falls back to a coarse chars/4 estimate when tiktoken is unavailable.
    """
    text = "\n".join(p or "" for p in parts)
    try:
        import tiktoken
        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return max(1, len(text) // 4)


def _build_sql_generation_context(
    question: str,
    conn_params: dict,
    schema: str,
    concept: str,
    concept_metadata: dict,
    graph_depth: int,
    include_tags: Optional[str],
    exclude_properties: Optional[list],
    db_is_case_sensitive: bool,
    max_limit: int,
    llm=None,
    enable_technical_context: bool = True,
    technical_context_mode: str = "auto",
    technical_context_max_tokens: int = 3000,
    technical_context_properties: Optional[list] = None,
    # Plan 2 — dynamic metadata-context. Defaults preserve current behavior.
    # NOTE: The DDL prompt budget knobs (metadata_context_filter_max_tokens,
    # metadata_context_filter_max_tokens_hard_ceiling) and the planner retry
    # budget (metadata_context_dynamic_retry) are config-only — they're read
    # from langchain_timbr.config inside _apply_dynamic_metadata_context, not
    # plumbed through chain constructors. See .claude/plans/budget-knobs-cleanup.md.
    metadata_context_mode: Optional[str] = None,
    metadata_context_max_tokens: Optional[int] = None,
    max_graph_depth: Optional[int] = None,
    include_logic_concepts: Optional[bool] = None,
    # Conversation memory (follow-up context) + caller-supplied notes,
    # plumbed verbatim into the dynamic context_builder LLM prompts so the
    # filter / pre-filter / anchor-reeval / not_needed-verifier all see the
    # same prior-turn context the SQL-gen prompt sees.
    note: Optional[str] = None,
    # Conversation memory object — folds the expanded-intent summary into the
    # question for the dynamic pre-filter / filter prompts (parallel to note).
    memory_context=None,
    # KB rules threaded into the dynamic pre-filter / filter prompts and into the
    # per-object rendering below. None ⇒ no rules injected (backward-compat).
    rules: Optional[RuleSet] = None,
    # Instrumentation sinks (optional; None ⇒ no-op). ``usage_sink`` accumulates
    # context-builder token usage under keys "technical_context"/"metadata_context";
    # ``duration_sink`` accumulates their wall-clock ms under the same keys.
    usage_sink: Optional[dict] = None,
    duration_sink: Optional[dict] = None,
    # Set to a dict to be told when an optional enrichment degraded instead of running:
    # "<feature>_degraded" / "<feature>_error" for metadata_context (relationship-free
    # rebuild) and technical_context (skipped entirely). None ⇒ nobody is asking.
    status_sink: Optional[dict] = None,
    # The ``metadata_plan`` of the context a previous pass of this request was
    # generated from. A regeneration hands it back so the dynamic planner
    # re-validates that selection instead of re-planning blind.
    previous_plan: Optional[dict] = None,
    # Concept identification's reason for ``concept``; passed to the dynamic planner.
    identify_concept_reason: Optional[str] = None,
) -> dict:
    """
    Prepare the complete SQL generation context by gathering all necessary metadata.
    
    This includes:
    - Datasource information
    - Concept properties (columns, measures, relationships)
    - Property tags
    - Building column/measure/relationship descriptions
    - Assembling the final context dictionary
    
    Returns:
        dict containing all context needed for SQL generation prompts
    """
    datasource_type = _get_active_datasource(conn_params).get('target_type')

    # Usage-collecting proxies for context-builder LLM calls (no-op when
    # usage_sink is None). Token usage accrues under discrete sink keys.
    _tc_llm = _wrap_llm_usage(llm, usage_sink, "technical_context")
    _mc_llm = _wrap_llm_usage(llm, usage_sink, "metadata_context")

    properties_desc = get_properties_description(conn_params=conn_params)
    relationships_desc = get_relationships_description(conn_params=conn_params)
  
    concept_properties_metadata = get_concept_properties(
        schema=schema,
        concept_name=concept,
        conn_params=conn_params,
        properties_desc=properties_desc,
        relationships_desc=relationships_desc,
        graph_depth=graph_depth
    )
    columns = concept_properties_metadata.get('columns', [])
    measures = concept_properties_metadata.get('measures', [])
    relationships = concept_properties_metadata.get('relationships', {})
    tags = get_tags(conn_params=conn_params, include_tags=include_tags).get('property_tags')

    # Per-hop relationship partition. The static ``get_concept_properties``
    # returns a single bucket per top-level rel — every column from every
    # nested concept on the chain piles into the same bucket. We re-key
    # by FULL prefix (``of_customer[customer]`` / ``of_customer[customer]
    # .received_shipment[shipment]`` / ...) so the SQL-gen prompt emits
    # one block per hop, each carrying its OWN description + cardinality.
    # Defensive: failures here must NOT break SQL gen.
    if relationships:
        try:
            from ..ontology_context.ontology.shared import get_shared_ontology
            _shared_ont = get_shared_ontology(conn_params)
            relationships = _partition_static_relationships_by_prefix(
                relationships, ontology=_shared_ont, anchor=concept,
            )
        except Exception:
            # Never abort SQL gen over a partition failure — fall back to
            # the original top-level-keyed dict shape.
            pass

    # Dynamic metadata-context gate (Plan 2). Schema gate: dtimbr only — non-dtimbr
    # schemas (vtimbr views/cubes) skip the pipeline. Mode gate: 'static' is a
    # strict no-op. Resolved here, above the technical-context block, because the
    # deferral decision below depends on whether the dynamic pipeline will run.
    from ..ontology_context import normalize_mode
    _dynamic_mode = normalize_mode(metadata_context_mode or config.metadata_context_mode)
    _dynamic_enabled = schema == 'dtimbr' and _dynamic_mode == 'dynamic'

    # Enrich column dicts with technical context annotations (stats + question matching)
    tc_annotations: dict[str, str] = {}
    # Closure the dynamic rebuild uses to top-up TC for columns the static-depth
    # pass never saw (concepts deeper than graph_depth). None when TC is off.
    tc_topup = None
    tc_seen_names: set | None = None
    # The planner never reads annotations (its Compact DDL is rendered from the
    # ontology graph), so building them here loads statistics for every concept
    # within graph_depth and throws away all but the 3-4 the planner keeps.
    # When the dynamic pipeline will run, hand it an EMPTY ``tc_seen_names``
    # instead: its top-up then gathers every surviving column — relationship
    # AND flat — and builds TC over exactly that set. That top-up is the ONLY
    # TC build on this path. TIMBR_DEFER_TECHNICAL_CONTEXT=false restores the
    # upfront pass.
    _defer_tc = _dynamic_enabled and config.defer_technical_context
    # Runs the upfront pass on demand. The dynamic-failure fallback below calls it
    # to annotate the static strings TC was deferred away from. None when TC is off.
    _run_static_tc = None
    # A non-positive budget is an explicit "off", not a broken setting. Gate it here, with a
    # log line, so the intent is visible and the config constructor never sees a value it
    # would reject into the swallow below.
    if enable_technical_context and (technical_context_max_tokens or 0) <= 0:
        import logging
        logging.getLogger(__name__).info(
            "Technical context disabled: technical_context_max_tokens=%s is not a positive "
            "token budget.",
            technical_context_max_tokens,
        )
        enable_technical_context = False
    if enable_technical_context:
        try:
            import copy
            from ..technical_context import build_technical_context
            from ..technical_context.config import TechnicalContextConfig
            columns = copy.deepcopy(columns)
            measures = copy.deepcopy(measures)
            relationships = copy.deepcopy(relationships)

            tc_config = TechnicalContextConfig(
                mode=technical_context_mode,
                max_tokens=technical_context_max_tokens,
                technical_context_properties=technical_context_properties or [],
                exclude_properties=exclude_properties or [],
            )

            def tc_topup(topup_columns, bound_concept=None, priority_columns=None):
                """Run a targeted TC pass for newly-revealed columns and return
                their annotations. Reuses the configured mode (so matched-value
                ranking is preserved), at the cost of a second candidate
                extraction when the mode is LLM-backed.

                BARE direct columns of the anchor must resolve their stats against
                the concept that is the SQL FROM root, which a Tier 2 reanchor may
                have swapped — so the caller passes the effective anchor as
                ``bound_concept``. Relationship columns resolve via their prefix
                regardless of the bound concept, so a mixed batch is safe."""
                import time as _time
                _topup_start = _time.monotonic()
                _topup_timings: dict = {}
                r = build_technical_context(
                    question=question,
                    columns=topup_columns,
                    schema=schema,
                    concept=bound_concept or concept,
                    conn_params=conn_params,
                    config=tc_config,
                    llm=_tc_llm,
                    priority_columns=priority_columns,
                    timings=_topup_timings,
                )
                _topup_ms = int((_time.monotonic() - _topup_start) * 1000)
                if duration_sink is not None:
                    duration_sink["technical_context"] = duration_sink.get("technical_context", 0) + _topup_ms
                    # Runs inside the metadata builder: "topup" lets the trace count it once.
                    add_breakdown(duration_sink, "technical", {**_topup_timings, "topup": _topup_ms})
                return dict(r.column_annotations or {})

            def _run_static_tc():
                """Annotate every column within graph_depth, in place — the
                pre-Plan-05 behaviour. Runs when the dynamic pipeline will not,
                and from its failure fallback."""
                nonlocal tc_annotations, tc_seen_names
                all_col_dicts = columns + measures
                for rel in relationships.values():
                    all_col_dicts += rel.get('columns', []) + rel.get('measures', [])
                tc_columns = [{"name": c.get("name") or c.get("col_name", ""), "type": c.get("data_type", "")} for c in all_col_dicts]
                # Normalized names the static pass processes — the "already covered"
                # set the dynamic top-up uses to detect genuinely-new deeper columns.
                tc_seen_names = {
                    _strip_transitivity_marker(c["name"]) for c in tc_columns if c["name"]
                }
                import time as _time
                _tc_start = _time.monotonic()
                _tc_timings: dict = {}
                tc_result = build_technical_context(
                    question=question,
                    columns=tc_columns,
                    schema=schema,
                    concept=concept,
                    conn_params=conn_params,
                    config=tc_config,
                    llm=_tc_llm,
                    timings=_tc_timings,
                )
                if duration_sink is not None:
                    duration_sink["technical_context"] = duration_sink.get("technical_context", 0) + int(
                        (_time.monotonic() - _tc_start) * 1000
                    )
                    add_breakdown(duration_sink, "technical", _tc_timings)
                tc_annotations = dict(tc_result.column_annotations or {})
                for c in all_col_dicts:
                    name = c.get('name') or c.get('col_name', '')
                    if name and name in tc_annotations:
                        c['technical_context'] = tc_annotations[name]

            if _defer_tc:
                # Empty seen-set: the top-up gathers the whole surviving set.
                tc_seen_names = set()
            else:
                _run_static_tc()
        except Exception as _tc_exc:
            # Technical context failure must not break SQL generation — but it must not be
            # invisible either: silently skipping it looks exactly like an ontology with no
            # statistics. Same status_sink convention as the metadata-context fallback.
            import logging
            logging.getLogger(__name__).warning(
                "Technical context skipped (%s); the prompt keeps its columns but carries no "
                "statistics.",
                _tc_exc,
                exc_info=True,
            )
            if status_sink is not None:
                status_sink["technical_context_degraded"] = True
                status_sink.setdefault(
                    "technical_context_error", f"{type(_tc_exc).__name__}: {_tc_exc}"[:500]
                )

    # Sub-type lookups for KB rules attached to a logic child of a concept in
    # play. Only needed when there are rules; never allowed to break SQL gen.
    _rules_ontology = None
    if rules is not None and not rules.is_empty():
        try:
            from ..ontology_context.ontology.shared import get_shared_ontology
            _rules_ontology = get_shared_ontology(conn_params)
        except Exception:
            pass
    # What the prompt ends up carrying; the dynamic pipeline overwrites it.
    _joined = _concepts_in_relationships(relationships)
    _metadata_plan: dict = {
        "joined": _joined,
        "rule_concepts": _rule_concepts_in_context(rules, concept, _joined, _rules_ontology),
    }

    columns_str = _build_columns_str(columns, columns_tags=tags, exclude=exclude_properties, rules=rules, target_type="property")
    measures_str = _build_columns_str(measures, tags, exclude=exclude_properties, rules=rules, target_type="measure")
    rel_prop_str = _build_rel_columns_str(relationships, columns_tags=tags, exclude_properties=exclude_properties, rules=rules)

    # --- Plan 2 — dynamic metadata-context (safe, opt-in) -----------------
    # Gated by _dynamic_enabled above. Errors anywhere inside this block fall
    # back to the static strings above.
    if _dynamic_enabled:
        try:
            import time as _time
            _mc_start = _time.monotonic()
            (
                _new_columns_str,
                _new_measures_str,
                _new_rel_prop_str,
                _effective_anchor,
            ) = _apply_dynamic_metadata_context(
                mode=_dynamic_mode,
                question=question,
                anchor=concept,
                conn_params=conn_params,
                graph_depth=graph_depth,
                columns=columns,
                measures=measures,
                tags=tags,
                exclude_properties=exclude_properties,
                static_columns_str=columns_str,
                static_measures_str=measures_str,
                static_rel_prop_str=rel_prop_str,
                memory_context=memory_context,
                llm=_mc_llm,
                note=note or '',
                tc_annotations=tc_annotations,
                tc_topup=tc_topup,
                tc_seen_names=tc_seen_names,
                properties_desc=properties_desc,
                rules=rules,
                config_overrides=dict(
                    metadata_context_max_tokens=metadata_context_max_tokens,
                    max_graph_depth=max_graph_depth,
                    include_logic_concepts=include_logic_concepts,
                ),
                status_sink=status_sink,
                previous_plan=previous_plan,
                identify_concept_reason=identify_concept_reason,
                plan_sink=_metadata_plan,
                duration_sink=duration_sink,
            )
            if duration_sink is not None:
                duration_sink["metadata_context"] = duration_sink.get("metadata_context", 0) + int(
                    (_time.monotonic() - _mc_start) * 1000
                )
            columns_str = _new_columns_str
            measures_str = _new_measures_str
            rel_prop_str = _new_rel_prop_str
            # Tier 2 anchor re-evaluation may have swapped the anchor — propagate
            # it downstream so the SQL FROM clause references the new concept.
            if _effective_anchor and _effective_anchor != concept:
                concept = _effective_anchor
                # Refresh the anchor-derived description/tags for the new FROM
                # root — concept_metadata was loaded for the pre-reanchor
                # concept, so leaving it stale shows the OLD concept's
                # description under the new table.
                try:
                    from ..ontology_context.ontology.shared import get_shared_ontology
                    _new_meta = get_shared_ontology(conn_params).get_concept_metadata(concept)
                    concept_metadata = {
                        **(concept_metadata or {}),
                        "description": getattr(_new_meta, "description", None),
                        "tags": getattr(_new_meta, "tags", None),
                    }
                except Exception:
                    pass
        except Exception as _dyn_exc:  # noqa: BLE001 — backward-compat fallback
            import logging
            logging.getLogger(__name__).warning(
                "Dynamic metadata-context failed (%s); falling back to static.",
                _dyn_exc,
            )
            if status_sink is not None:
                status_sink["metadata_context_degraded"] = True
                status_sink["metadata_context_error"] = str(_dyn_exc)
            # Plan 05 — TC was deferred to the dynamic pipeline that just
            # failed, so the static strings above carry no annotations. Run the
            # upfront pass here and re-render them, or this path reaches the
            # prompt with no technical context at all.
            if _defer_tc and _run_static_tc is not None:
                try:
                    _run_static_tc()
                    columns_str = _build_columns_str(columns, columns_tags=tags, exclude=exclude_properties, rules=rules, target_type="property")
                    measures_str = _build_columns_str(measures, tags, exclude=exclude_properties, rules=rules, target_type="measure")
                    rel_prop_str = _build_rel_columns_str(relationships, columns_tags=tags, exclude_properties=exclude_properties, rules=rules)
                except Exception:
                    pass  # Technical context failure must not break SQL generation

    if rel_prop_str:
        measures_str += f"\n{rel_prop_str}"

    # Determine if relationships have transitive properties
    has_transitive_relationships = any(
        rel.get('is_transitive')
        for rel in relationships.values()
    ) if relationships else False
    
    concept_description = f"- Description: {concept_metadata.get('description')}\n" if concept_metadata and concept_metadata.get('description') else ""
    # KB rules (concept/view/cube), all kinds, inline under the concept. A
    # SELECTION_RULE already steered identify/prefilter, but it is often a
    # synonym ("guest means provider") that the SQL needs as well. Rules of its
    # sub-types are listed with it, each naming its `_type_of_*` flag, followed
    # by the rules of every concept the context joins to.
    for _item in _context_rule_lines(rules, concept, _metadata_plan.get("joined"), _rules_ontology):
        concept_description += f"- {_item}\n"
    # Said once, and only when the prompt carries a rule. Shown a rule such as
    # "X is also called Y" and nothing else, the model repeats it in its reason
    # and still filters on the question's wording.
    if rules is not None and not rules.is_empty() and any(
        f"{_label}: " in _text
        for _, _label in _RULE_META_LABELS
        for _text in (concept_description, columns_str, measures_str)
    ):
        concept_description += f"- {KB_RULES_DIRECTIVE}\n"
    # Plan 03 B: the table's own key, said once and only when a fan-out path
    # is shown, so COUNT(DISTINCT <key>) at the table's grain needs no guess.
    if config.fanout_tags and "; key: `" in measures_str:
        try:
            from ..ontology_context.ontology.shared import get_shared_ontology
            _pks = sorted(get_shared_ontology(conn_params).pks_of(concept))
            if _pks:
                concept_description += f"- Key: {', '.join(f'`{_pk}`' for _pk in _pks)}\n"
        except Exception:
            pass
    concept_tags =concept_metadata.get('tags') if concept_metadata and concept_metadata.get('tags') else ""
    
    cur_date = datetime.now().strftime("%Y-%m-%d")
    
    # Build context descriptions
    sensitivity_txt = "- Ensure value comparisons are case-insensitive, e.g., use LOWER(column) = 'value'.\n" if db_is_case_sensitive else ""
    measures_context = f"\n- {MEASURES_DESCRIPTION}: {measures_str}\n" if measures_str else ""
    transitive_context = f"\n- {TRANSITIVE_RELATIONSHIP_DESCRIPTION}\n" if has_transitive_relationships else ""
    
    return {
        'cur_date': cur_date,
        'datasource_type': datasource_type or 'standard sql',
        'schema': schema,
        'concept': concept,
        'concept_description': concept_description or "",
        'concept_tags': concept_tags or "",
        'columns_str': columns_str,
        'measures_context': measures_context,
        'transitive_context': transitive_context,
        'sensitivity_txt': sensitivity_txt,
        'max_limit': max_limit,
        # Not a template input: what this context was built from, for the
        # reasoning pass (its evaluator's rules and its re-plan).
        'metadata_plan': _metadata_plan,
    }


def _generate_sql_with_llm(
    question: str,
    llm: LLM,
    generate_sql_prompt: Any,
    current_context: dict,
    note: str,
    timeout: int,
    debug: bool = False,
    memory_context=None,
) -> dict:
    """
    Generate SQL using LLM based on the provided context and note.
    This function is used for both initial SQL generation and regeneration with feedback.
    
    Args:
        current_context: dict containing datasource_type, schema, concept, concept_description,
                        concept_tags, columns_str, measures_context, transitive_context,
                        sensitivity_txt, max_limit, cur_date
        note: Additional instructions/feedback to include in the prompt
    
    Returns:
        dict with 'sql', 'is_valid', 'error', 'apx_token_count', 'usage_metadata', 'p_hash' (if debug)
    """
    prompt = generate_sql_prompt.format_messages(
        current_date=current_context['cur_date'],
        datasource_type=current_context['datasource_type'],
        schema=current_context['schema'],
        concept=f"`{current_context['concept']}`",
        description=current_context['concept_description'],
        tags=current_context['concept_tags'],
        question=apply_memory_question_expansion(question, memory_context),
        columns=current_context['columns_str'],
        measures_context=current_context['measures_context'],
        transitive_context=current_context['transitive_context'],
        sensitivity_context=current_context['sensitivity_txt'],
        max_limit=current_context['max_limit'],
        note=note,
    )
    _append_short_reason(prompt, SHORT_REASON_SQL)

    apx_token_count = _calculate_token_count(llm, prompt)
    if hasattr(llm, "_llm_type") and "snowflake" in llm._llm_type:
        _clean_snowflake_prompt(prompt)
    
    # Parse response which now includes both SQL and reason
    parsed_response, _, llm_usage = _call_llm_with_output_retry(
        llm, prompt, _parse_sql_and_reason_from_llm_response, timeout=timeout,
    )
    
    result = {
        "sql": parsed_response['sql'],
        "generate_sql_reason": parsed_response['reason'],
        "decisions": parsed_response['decisions'],
        "apx_token_count": apx_token_count,
        "usage_metadata": llm_usage,
        "is_valid": True,
        "error": None,
    }
    
    if debug:
        result["p_hash"] = encrypt_prompt(prompt)
    
    
    return result

def handle_generate_sql_reasoning(
    sql_query: str,
    question: str,
    llm: LLM,
    conn_params: dict,
    schema: str,
    concept: str,
    concept_metadata: dict,
    include_tags: bool,
    exclude_properties: list,
    db_is_case_sensitive: bool,
    max_limit: int,
    reasoning_steps: int,
    note: str,
    graph_depth: int,
    usage_metadata: dict,
    timeout: int,
    debug: bool,
    enable_technical_context: bool = True,
    technical_context_mode: str = "auto",
    technical_context_max_tokens: int = 3000,
    technical_context_properties: Optional[list] = None,
    generate_sql_reason: Optional[str] = None,
    decisions: Optional[list] = None,
    generate_sql_reasons: Optional[list] = None,
    usage_sink: Optional[dict] = None,
    duration_sink: Optional[dict] = None,
    status_sink: Optional[dict] = None,
    # Set to a dict to receive the context the LAST regeneration was built from,
    # under "current_context". The validation retry reuses it so it regenerates
    # against the same schema view this pass ended on, not the first pass's.
    context_sink: Optional[dict] = None,
    # Plan 2 — dynamic metadata-context propagation (None ⇒ inherit from config)
    metadata_context_mode: Optional[str] = None,
    metadata_context_max_tokens: Optional[int] = None,
    max_graph_depth: Optional[int] = None,
    include_logic_concepts: Optional[bool] = None,
    memory_context=None,
    rules=None,
    # The context ``sql_query`` was generated from. Gives the evaluator the same
    # KB rules the generator saw, and the re-plan the selection to re-validate.
    current_context: Optional[dict] = None,
    identify_concept_reason: Optional[str] = None,
) -> tuple[str, str, int, str]:
    """Evaluate the generated SQL and regenerate it while the evaluator objects.

    Each regeneration rebuilds the context at the SAME ``graph_depth`` the first
    pass used.

    Returns ``(sql, reason, duration_ms, status)``. ``reason`` always describes
    the returned ``sql``. ``status`` is 'correct' | 'partial' | 'incorrect':
    the evaluator's verdict when the returned ``sql`` is the one it judged, and
    'correct' when that SQL is a rewrite made from its feedback or when no
    evaluation completed.
    """
    import time as _time
    generate_sql_prompt = get_generate_sql_prompt_template(conn_params, True)
    reasoned_sql = sql_query
    # The generator's own reason for ``reasoned_sql``. The evaluator's text
    # replaces it only when it confirms that same SQL: its critique of a query
    # describes a fix the returned SQL may not contain.
    sql_reason = generate_sql_reason
    evaluator_reasoning = None
    confirmed = False
    reasoning_status = "correct"
    _reasoning_start = _time.monotonic()
    for step in range(reasoning_steps):
        # Outside the try: the loop swallows step failures, a cancel must not be.
        run_control.checkpoint(f"reasoning_step_{step + 1}", _event_detail(generate_sql_reason=sql_reason))
        try:
            # Step 1: Evaluate the current SQL.
            # `note` already carries the conversation-memory block (merged in
            # by generate_sql via format_memory_note_for_sql), so memory flows
            # into the reasoning appendix through the note channel.
            eval_result = _evaluate_sql_enable_reasoning(
                question=question,
                sql_query=reasoned_sql,
                llm=llm,
                conn_params=conn_params,
                timeout=timeout,
                note=note,
                generate_sql_reason=generate_sql_reason,
                decisions=decisions,
                memory_context=memory_context,
                rules=rules,
                concept=concept,
                context_concepts=((current_context or {}).get('metadata_plan') or {}).get('rule_concepts'),
            )

            usage_metadata[f'sql_reasoning_step_{step + 1}'] = {
                "approximate": eval_result['apx_token_count'],
                **eval_result['usage_metadata'],
            }

            evaluation = eval_result['evaluation']
            reasoning_status = evaluation.get("assessment", "partial").lower()
            evaluator_reasoning = evaluation.get("reasoning", "")
            confirmed = reasoning_status == "correct"

            if confirmed:
                # Why the SQL stands as is: kept for explainability (history "Self-review").
                if generate_sql_reasons is not None and evaluator_reasoning:
                    generate_sql_reasons.append({"step": f"generate_sql_reasoning_step_{step + 1}", "reason": evaluator_reasoning})
                break

            # Step 2: Regenerate SQL with feedback
            # No output-shape instruction here: the response contract belongs to
            # the template, which asks for a 'reason' + 'result' JSON object.
            # Telling the model to return bare SQL contradicted it.
            evaluation_note = note + f"\n\nThe previously generated SQL: `{reasoned_sql}` was assessed as '{evaluation.get('assessment')}' because: {evaluator_reasoning or '*could not determine cause*'}. Please provide a corrected SQL query that better answers the question: '{question}'."

            # Build the regeneration context first so a degraded build can be
            # detected BEFORE spending a second SQL-generation call on it.
            _context_status: dict = {}
            regen_context = _build_sql_generation_context(
                question=question,
                conn_params=conn_params,
                schema=schema,
                concept=concept,
                concept_metadata=concept_metadata,
                graph_depth=graph_depth,
                include_tags=include_tags,
                exclude_properties=exclude_properties,
                db_is_case_sensitive=db_is_case_sensitive,
                max_limit=max_limit,
                llm=llm,
                enable_technical_context=enable_technical_context,
                technical_context_mode=technical_context_mode,
                technical_context_max_tokens=technical_context_max_tokens,
                technical_context_properties=technical_context_properties,
                metadata_context_mode=metadata_context_mode,
                metadata_context_max_tokens=metadata_context_max_tokens,
                max_graph_depth=max_graph_depth,
                include_logic_concepts=include_logic_concepts,
                note=evaluation_note,
                memory_context=memory_context,
                rules=rules,
                usage_sink=usage_sink,
                duration_sink=duration_sink,
                status_sink=_context_status,
                previous_plan=(current_context or {}).get('metadata_plan'),
                identify_concept_reason=identify_concept_reason,
            )
            # The per-step dict drives the control flow below; the caller's sink collects
            # what happened, first occurrence winning.
            if status_sink is not None:
                for _status_key, _status_val in _context_status.items():
                    status_sink.setdefault(_status_key, _status_val)
            if _context_status.get("metadata_context_degraded"):
                # The rebuild lost its relationship context (most often the
                # planner answered with something unparseable). Regenerating
                # from it would replace a first-pass answer that had the full
                # schema with one written against a thinner view of it — so
                # keep the SQL we already have and stop reasoning.
                import logging as _rlog
                _rlog.getLogger(__name__).warning(
                    "Reasoning step %d: metadata context came back degraded (%s); "
                    "keeping the SQL from the previous pass instead of regenerating.",
                    step + 1, _context_status.get("metadata_context_error"),
                )
                break

            regen_result = _generate_sql_with_llm(
                question=question,
                llm=llm,
                generate_sql_prompt=generate_sql_prompt,
                current_context=regen_context,
                note=evaluation_note,
                timeout=timeout,
                debug=debug,
                memory_context=memory_context,
            )
            current_context = regen_context
            if context_sink is not None:
                context_sink["current_context"] = regen_context
                # The validation retry corrects THIS pass's SQL, so it needs the
                # feedback that produced it — not just the original note.
                context_sink["note"] = evaluation_note

            reasoned_sql = regen_result['sql']
            sql_reason = regen_result['generate_sql_reason']
            # Rewritten after the evaluator objected; only a further evaluation step
            # (the next iteration) can confirm it.
            reasoning_status = "revised"
            error = regen_result['error']

            if generate_sql_reasons is not None and sql_reason:
                generate_sql_reasons.append({"step": f"generate_sql_reasoning_step_{step + 1}", "reason": sql_reason})

            # Refresh generator reason + decision trace so the next iteration's
            # evaluator sees the freshest plan + trace for the SQL it evaluates.
            generate_sql_reason = regen_result.get('generate_sql_reason')
            decisions = regen_result.get('decisions')

            step_key = f'generate_sql_reasoning_step_{step + 1}'
            usage_metadata[step_key] = {
                "approximate": regen_result['apx_token_count'],
                **regen_result['usage_metadata'],
            }

            if debug and 'p_hash' in regen_result:
                usage_metadata[step_key]['p_hash'] = regen_result['p_hash']

            if error:
                raise Exception(error)
            
        except TimeoutError as e:
            raise Exception(f"LLM call timed out: {str(e)}")
        except Exception as e:
            print(f"Warning: LLM reasoning failed: {e}")
            break
    
    _reasoning_duration_ms = int((_time.monotonic() - _reasoning_start) * 1000)
    reason = evaluator_reasoning if confirmed else sql_reason
    return reasoned_sql, reason, _reasoning_duration_ms, reasoning_status

def handle_validate_generate_sql(
    sql_query: str,
    question: str,
    llm: LLM,
    conn_params: dict,
    current_context: dict,
    retries: int,
    timeout: int,
    debug: bool,
    usage_metadata: dict,
    # Conversation memory + caller notes — carried into the retry prompt so it
    # sees the same prior-turn context and KB examples the original
    # generate_sql call did.
    note: Optional[str] = None,
    memory_context=None,
    generate_sql_reasons: Optional[list] = None,
    duration_sink: Optional[dict] = None,
    # Collects the error behind each regeneration. The retry template returns
    # no reason of its own, so the caller uses these to say the reported reason
    # was written for the SQL before the retry.
    validation_errors: Optional[list] = None,
) -> tuple[bool, str, str]:
    """Validate the SQL and, while it is invalid, regenerate from the SAME context.

    The retry deliberately does NOT rebuild the generation context. The SQL came
    back syntactically invalid — the context was not the problem, so rebuilding
    it re-ran the planner and the technical-context pass for an identical
    result. Worse, the rebuild had to be handed every context input again, and
    one that was missed (``rules``) silently produced a thinner prompt than the
    pass being corrected: a concept instruction honored by the first pass simply
    stopped existing on the retry. Reusing ``current_context`` makes that class
    of drift unrepresentable.

    ``current_context`` is the context the SQL under validation was generated
    from — the first pass's, or the reasoning pass's when reasoning regenerated.
    """
    import time as _vtime
    _v_start = _vtime.monotonic()
    is_sql_valid, error, sql_query = validate_sql(sql_query, conn_params)
    if duration_sink is not None:
        duration_sink["validate_sql"] = duration_sink.get("validate_sql", 0) + int((_vtime.monotonic() - _v_start) * 1000)
    validation_attempt = 0
    # The post-validation template variant drops the 'reason' field: the first
    # pass already explained the approach, and re-deriving it costs a slow
    # generation on the retry path. Fetched lazily so a run that never retries
    # does not pay for the template round-trip.
    validate_regen_prompt = None

    # A permission denial or unreachable server fails whatever SQL is written: no regeneration.
    while validation_attempt < retries and not is_sql_valid and classify_error(error) not in NON_RETRYABLE:
        run_control.checkpoint()
        validation_attempt += 1
        if validation_errors is not None:
            validation_errors.append(error)
        validation_err_txt =f"\nThe generated SQL (`{sql_query}`) was invalid with error: {error}. Please generate a corrected query that achieves the intended result." if error and "snowflake" not in llm._llm_type else ""

        if validate_regen_prompt is None:
            validate_regen_prompt = get_generate_sql_prompt_template(
                conn_params, after_validate=True
            )

        _regen_start = _time_mod.monotonic()
        regen_result = _generate_sql_with_llm(
            question=question,
            llm=llm,
            generate_sql_prompt=validate_regen_prompt,
            current_context=current_context,
            note=(note if note is not None else "") + validation_err_txt,
            timeout=timeout,
            debug=debug,
            memory_context=memory_context,
        )
        add_ms(duration_sink, "sql_llm", (_time_mod.monotonic() - _regen_start) * 1000)

        regen_error = regen_result['error']
        sql_query = regen_result['sql']

        _regen_reason = regen_result.get('generate_sql_reason')
        if generate_sql_reasons is not None and _regen_reason:
            generate_sql_reasons.append({"step": f"generate_sql_validation_regen_{validation_attempt}", "reason": _regen_reason})

        validation_key = f'generate_sql_validation_regen_{validation_attempt}'
        usage_metadata[validation_key] = {
            "approximate": regen_result['apx_token_count'],
            **regen_result['usage_metadata'],
        }
        if debug and 'p_hash' in regen_result:
            usage_metadata[validation_key]['p_hash'] = regen_result['p_hash']

        if regen_error:
            raise Exception(regen_error)
        
        _v_start = _vtime.monotonic()
        is_sql_valid, error, sql_query = validate_sql(sql_query, conn_params)
        if duration_sink is not None:
            duration_sink["validate_sql"] = duration_sink.get("validate_sql", 0) + int((_vtime.monotonic() - _v_start) * 1000)

    return is_sql_valid, error, sql_query


# What a retry returns when no SQL change can fix the error it was shown.
CANNOT_FIX = "CANNOT_FIX"
_QUERY_ADJUSTED_NOTE = "Adjusted query after validation"


def repair_sql(
    question: str,
    llm: LLM,
    conn_params: dict,
    current_context: dict,
    note: str,
    retry_note: str,
    validate: bool,
    validate_retries: int,
    timeout: Optional[int] = None,
    debug: bool = False,
    memory_context=None,
) -> dict:
    """Fix SQL that ran empty or failed, with ONE generation from the saved context.

    ``current_context`` / ``note`` are what the failing SQL was generated from
    (``generate_sql`` returns them as ``generation_context`` / ``generation_note``),
    so nothing is rebuilt: no concept identification, planner, technical context
    or reasoning pass. ``retry_note`` says what went wrong.

    Returns ``sql``, ``is_sql_valid``, ``error``, ``error_class``, ``cannot_fix``
    (the model answered CANNOT_FIX; ``sql`` is None) and ``usage_metadata``.
    """
    if timeout is None:
        timeout = config.llm_timeout
    usage_metadata: dict = {}
    durations: dict = {}
    full_note = (note or "") + retry_note
    _repair_start = _time_mod.monotonic()
    result = _generate_sql_with_llm(
        question=question,
        llm=llm,
        generate_sql_prompt=get_generate_sql_prompt_template(conn_params, after_validate=True),
        current_context=current_context,
        note=full_note,
        timeout=timeout,
        debug=debug,
        memory_context=memory_context,
    )
    add_ms(durations, "sql_llm", (_time_mod.monotonic() - _repair_start) * 1000)
    usage_metadata["generate_sql_retry"] = {
        "approximate": result['apx_token_count'],
        **result['usage_metadata'],
    }
    sql_query = result['sql']
    if sql_query.strip().rstrip(";").strip().upper() == CANNOT_FIX:
        return {"sql": None, "is_sql_valid": False, "error": None, "error_class": None,
                "cannot_fix": True, "usage_metadata": usage_metadata, "durations": durations}

    is_sql_valid, error = True, None
    _validation_errors: list = []
    if validate:
        is_sql_valid, error, sql_query = handle_validate_generate_sql(
            sql_query=sql_query,
            question=question,
            llm=llm,
            conn_params=conn_params,
            current_context=current_context,
            retries=validate_retries,
            timeout=timeout,
            debug=debug,
            usage_metadata=usage_metadata,
            note=full_note,
            memory_context=memory_context,
            validation_errors=_validation_errors,
            duration_sink=durations,
        )
    return {
        "sql": sql_query,
        "is_sql_valid": is_sql_valid,
        "error": error if not is_sql_valid else None,
        "error_class": classify_error(error) if not is_sql_valid else None,
        "cannot_fix": False,
        "usage_metadata": usage_metadata,
        "validation_retry_count": len(_validation_errors),
        # ``sql_llm`` / ``validate_sql`` ms spent by this repair, for the chain's timings.
        "durations": durations,
    }


def _with_technical_context_scope(func):
    """Open a technical-context memo scope for one SQL-generation call.

    The pipeline builds the technical context two or three times per call — the
    dynamic metadata top-up re-enters it, and so does the reasoning pass — with
    identical inputs each time. The scope makes the repeats free while keeping
    the memo from outliving the call (a later invoke re-reads statistics).
    Imported lazily so importing this module does not pull in the technical
    context package, matching how the builder itself is imported below.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            from ..technical_context import technical_context_scope
        except Exception:
            return func(*args, **kwargs)
        with technical_context_scope():
            return func(*args, **kwargs)
    return wrapper


def _utc_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc)


def _event_detail(**values) -> Optional[dict]:
    """Status-event detail with the empty values left out (None when nothing is left)."""
    detail = {k: v for k, v in values.items() if v}
    return detail or None


@ls_traceable(name="generate_sql")
@_with_technical_context_scope
def generate_sql(
        question: str,
        llm: LLM,
        conn_params: dict,
        concept: str,
        schema: Optional[str] = None,
        concepts_list: Optional[list] = None,
        views_list: Optional[list] = None,
        include_logic_concepts: Optional[bool] = False,
        include_tags: Optional[str] = None,
        exclude_properties: Optional[list] = None,
        should_validate_sql: Optional[bool] = config.should_validate_sql,
        retries: Optional[int] = 3,
        max_limit: Optional[int] = config.llm_default_limit,
        note: Optional[str] = '',
        db_is_case_sensitive: Optional[bool] = False,
        graph_depth: Optional[int] = 1,
        enable_reasoning: Optional[bool] = False,
        reasoning_steps: Optional[int] = 2,
        debug: Optional[bool] = False,
        timeout: Optional[int] = None,
        memory_context=None,
        enable_technical_context: Optional[bool] = None,
        technical_context_mode: Optional[str] = None,
        technical_context_max_tokens: Optional[int] = None,
        technical_context_properties: Optional[list] = None,
        # Plan 2 — dynamic metadata-context (None ⇒ inherit from config)
        metadata_context_mode: Optional[str] = None,
        metadata_context_max_tokens: Optional[int] = None,
        max_graph_depth: Optional[int] = None,
        enable_ontology_questions: Optional[bool] = False,
        rules: Optional[RuleSet] = None,
    ) -> dict[str, str]:
    usage_metadata = {}
    concept_metadata = None
    # Only the reasoning pass sets a status; without it nothing assessed the SQL.
    reasoning_status = None
    reasoning_duration = 0

    # Use config default timeout if none provided
    if timeout is None:
        timeout = config.llm_timeout

    # Short-circuit when the metadata concept was already identified upstream: emit the
    # real best-effort snapshot query without running concept-based SQL generation.
    if ontology_metadata.is_metadata_concept(concept):
        return {
            "sql": ontology_metadata.BASE_SQL,
            "concept": ontology_metadata.META,
            "schema": schema or 'dtimbr',
            "error": None,
            "is_sql_valid": True if should_validate_sql else None,
            "identify_concept_reason": None,
            "generate_sql_reason": None,
            "reasoning_status": reasoning_status,
            "reasoning_duration": reasoning_duration,
            "identify_concept_chain_duration": 0,
            "usage_metadata": usage_metadata,
            "ontology": ontology_metadata.parse_ontology(concept, default=conn_params.get('ontology')),
            "conn_params": conn_params,
        }

    if concept and concept != "" and (schema is None or schema != "vtimbr"):
        concepts_list = [concept]
    elif concept and concept != "" and schema == "vtimbr":
        views_list = [concept]

    run_control.checkpoint("identify_concept")
    determine_concept_res = determine_concept(
        question=question,
        llm=llm,
        conn_params=conn_params,
        concepts_list=concepts_list,
        views_list=views_list,
        include_logic_concepts=include_logic_concepts,
        include_tags=include_tags,
        should_validate=should_validate_sql,
        retries=retries,
        note=note,
        debug=debug,
        timeout=timeout,
        memory_context=memory_context,
        enable_ontology_questions=enable_ontology_questions,
        rules=rules,
    )

    identify_concept_chain_duration = determine_concept_res.pop("duration_ms", 0)

    if (type(conn_params.get('ontology')) == list and len(conn_params.get('ontology')) > 1) or ',' in conn_params.get('ontology'):
        conn_params = determine_concept_res.get('conn_params')

    concept = determine_concept_res.get('concept')
    identify_concept_reason = determine_concept_res.get('identify_concept_reason', None)
    schema = determine_concept_res.get('schema')
    concept_metadata = determine_concept_res.get('concept_metadata')
    usage_metadata.update(determine_concept_res.get('usage_metadata', {}))

    if not concept:
        raise Exception("No relevant concept found for the query.")

    # Inject memory context into note
    if memory_context is not None:
        from .memory import format_memory_note_for_sql
        memory_note = format_memory_note_for_sql(memory_context)
        if memory_note:
            note = (memory_note + '\n' + note) if note else memory_note

    # Metadata concept identified during this call: emit the best-effort snapshot query.
    # execute() recognizes the concept and expands it to the full sys_* row set.
    if ontology_metadata.is_metadata_concept(concept):
        return {
            "sql": ontology_metadata.BASE_SQL,
            "concept": ontology_metadata.META,
            "schema": schema or 'dtimbr',
            "error": None,
            "is_sql_valid": True if should_validate_sql else None,
            "identify_concept_reason": identify_concept_reason,
            "generate_sql_reason": None,
            "reasoning_status": reasoning_status,
            "reasoning_duration": reasoning_duration,
            "identify_concept_chain_duration": identify_concept_chain_duration,
            "usage_metadata": usage_metadata,
            "ontology": determine_concept_res.get('ontology') or conn_params.get('ontology'),
            "conn_params": conn_params,
        }

    generate_sql_prompt = get_generate_sql_prompt_template(conn_params, enable_reasoning)
    sql_query = None
    generate_sql_reason = None
    generate_sql_reasons = []
    query_corrected = None
    _ctx_builder_durations = {}
    # Degradations the context builders swallow so SQL generation can proceed. Reported back
    # to the caller so the chain trace can show why a prompt came out thinner than expected.
    _ctx_builder_status = {}
    # Only None means "not set": a caller asking for 0 (or less) is turning technical context
    # off, which falsy-coalescing to the config default would silently override.
    _resolved_tc_max_tokens = (
        config.technical_context_max_tokens
        if technical_context_max_tokens is None
        else technical_context_max_tokens
    )
    is_sql_valid = True  # Assume valid by default; set to False only if validation fails
    # Errors behind each validation regeneration; their count is the run's retry_count.
    _validation_errors: list = []
    error = ''

    # When each step first started, so the trace rows show real start times.
    _step_started_at: dict = {}
    try:
        run_control.checkpoint("build_context", _event_detail(concept=concept, identify_concept_reason=identify_concept_reason))
        _step_started_at["context"] = _utc_now()
        # Kept in a local: the validation retry regenerates from this exact
        # context rather than rebuilding one, so every input reaching the first
        # pass reaches the retry by construction.
        sql_gen_context = _build_sql_generation_context(
            question=question,
            conn_params=conn_params,
            schema=schema,
            concept=concept,
            concept_metadata=concept_metadata,
            graph_depth=graph_depth,
            include_tags=include_tags,
            exclude_properties=exclude_properties,
            db_is_case_sensitive=db_is_case_sensitive,
            max_limit=max_limit,
            llm=llm,
            enable_technical_context=enable_technical_context if enable_technical_context is not None else config.enable_technical_context,
            technical_context_mode=technical_context_mode or config.technical_context_mode,
            technical_context_max_tokens=_resolved_tc_max_tokens,
            technical_context_properties=technical_context_properties,
            metadata_context_mode=metadata_context_mode,
            metadata_context_max_tokens=metadata_context_max_tokens,
            max_graph_depth=max_graph_depth,
            include_logic_concepts=include_logic_concepts,
            note=note,
            memory_context=memory_context,
            rules=rules,
            usage_sink=usage_metadata,
            duration_sink=_ctx_builder_durations,
            status_sink=_ctx_builder_status,
            identify_concept_reason=identify_concept_reason,
        )
        run_control.checkpoint("generate_sql", _event_detail(build_path_reason=_ctx_builder_status.get("build_path_reason")))
        _sql_llm_start = _time_mod.monotonic()
        result = _generate_sql_with_llm(
            question=question,
            llm=llm,
            generate_sql_prompt=generate_sql_prompt,
            current_context=sql_gen_context,
            note=note,
            timeout=timeout,
            debug=debug,
            memory_context=memory_context,
        )
        add_ms(_ctx_builder_durations, "sql_llm", (_time_mod.monotonic() - _sql_llm_start) * 1000)

        usage_metadata['generate_sql'] = {
            "approximate": result['apx_token_count'],
            **result['usage_metadata'],
        }
        if debug and 'p_hash' in result:
            usage_metadata['generate_sql']["p_hash"] = result['p_hash']
        
        sql_query = result['sql']
        generate_sql_reason = result.get('generate_sql_reason', None)
        decisions = result.get('decisions', None)
        error = result['error']

        if generate_sql_reason:
            generate_sql_reasons.append({"step": "generate_sql", "reason": generate_sql_reason})

        if error:
            raise Exception(error)

        # Receives the context of the last reasoning regeneration, if any, so the
        # validation retry below corrects against the schema view the reasoning
        # pass ended on rather than the first pass's.
        _reasoning_context: dict = {}

        if enable_reasoning and sql_query is not None:
            _step_started_at["reasoning"] = _utc_now()
            sql_query, generate_sql_reason, reasoning_duration, reasoning_status = handle_generate_sql_reasoning(
                sql_query=sql_query,
                question=question,
                llm=llm,
                conn_params=conn_params,
                schema=schema,
                concept=concept,
                concept_metadata=concept_metadata,
                include_tags=include_tags,
                exclude_properties=exclude_properties,
                db_is_case_sensitive=db_is_case_sensitive,
                max_limit=max_limit,
                reasoning_steps=reasoning_steps,
                note=note,
                graph_depth=graph_depth,
                usage_metadata=usage_metadata,
                timeout=timeout,
                debug=debug,
                enable_technical_context=enable_technical_context if enable_technical_context is not None else config.enable_technical_context,
                technical_context_mode=technical_context_mode or config.technical_context_mode,
                technical_context_max_tokens=_resolved_tc_max_tokens,
                technical_context_properties=technical_context_properties,
                generate_sql_reason=generate_sql_reason,
                decisions=decisions,
                generate_sql_reasons=generate_sql_reasons,
                usage_sink=usage_metadata,
                duration_sink=_ctx_builder_durations,
                status_sink=_ctx_builder_status,
                context_sink=_reasoning_context,
                metadata_context_mode=metadata_context_mode,
                metadata_context_max_tokens=metadata_context_max_tokens,
                max_graph_depth=max_graph_depth,
                include_logic_concepts=include_logic_concepts,
                memory_context=memory_context,
                rules=rules,
                current_context=sql_gen_context,
                identify_concept_reason=identify_concept_reason,
            )

        if should_validate_sql or enable_reasoning:
            run_control.checkpoint("validate_sql", _event_detail(generate_sql_reason=generate_sql_reason))
            _step_started_at["validate"] = _utc_now()
            # Validate & regenerate only once if reasoning enabled and validation is disabled
            validate_retries = 1 if not should_validate_sql else retries
            is_sql_valid, error, sql_query = handle_validate_generate_sql(
                sql_query=sql_query,
                question=question,
                llm=llm,
                conn_params=conn_params,
                current_context=_reasoning_context.get("current_context") or sql_gen_context,
                retries=validate_retries,
                timeout=timeout,
                debug=debug,
                usage_metadata=usage_metadata,
                note=_reasoning_context.get("note", note),
                memory_context=memory_context,
                generate_sql_reasons=generate_sql_reasons,
                duration_sink=_ctx_builder_durations,
                validation_errors=_validation_errors,
            )
            if _validation_errors:
                # The retry returns SQL only, so the reason on hand was written
                # for the query it replaced. Keep it and say that it changed; the
                # raw DB error stays out of the reason (it reaches the answer
                # prompt) and goes to the chain trace as ``query_corrected``.
                generate_sql_reason = f"{generate_sql_reason}\n\n{_QUERY_ADJUSTED_NOTE}" if generate_sql_reason else _QUERY_ADJUSTED_NOTE
                query_corrected = "; ".join(
                    dict.fromkeys(str(e)[:300] for e in _validation_errors if e)
                ) or None
    except TimeoutError as e:
        error = f"LLM call timed out: {str(e)}"
        raise Exception(error)
    except Exception as e:
        error = f"LLM call failed: {str(e)}"
        raise Exception(error)
    
    return {
        "sql": sql_query,
        "concept": concept,
        "schema": schema,
        "error": error if not is_sql_valid else None,
        "error_class": classify_error(error) if not is_sql_valid else None,
        "is_sql_valid": is_sql_valid if should_validate_sql else None,
        "identify_concept_reason": identify_concept_reason,
        "generate_sql_reason": generate_sql_reason,
        "generate_sql_reasons": generate_sql_reasons,
        "reasoning_status": reasoning_status,
        "reasoning_duration": reasoning_duration,
        "identify_concept_chain_duration": identify_concept_chain_duration,
        "technical_context_duration": _ctx_builder_durations.get("technical_context", 0),
        "technical_context_error": _ctx_builder_status.get("technical_context_error"),
        "build_path_reason": _ctx_builder_status.get("build_path_reason"),
        "metadata_context_duration": _ctx_builder_durations.get("metadata_context", 0),
        "validate_sql_duration": _ctx_builder_durations.get("validate_sql", 0),
        "sql_llm_duration": _ctx_builder_durations.get("sql_llm", 0),
        "duration_breakdown": _ctx_builder_durations.get("breakdown"),
        "step_started_at": _step_started_at,
        "usage_metadata": usage_metadata,
        "ontology": conn_params.get('ontology'),
        "conn_params": conn_params,
        # What the returned SQL was generated from, so a retry after execution
        # (repair_sql) can regenerate without rebuilding any of it.
        "generation_context": _reasoning_context.get("current_context") or sql_gen_context,
        "generation_note": _reasoning_context.get("note", note),
        "validation_retry_count": len(_validation_errors),
        # The validation errors the returned SQL was corrected for (trimmed), for the chain trace.
        "query_corrected": query_corrected,
    }


# Plan 11 C: answer_mode='compact' appends this to the answer system message.
COMPACT_ANSWER_INSTRUCTION = (
    "Answer in at most 3 short sentences. The full result rows are displayed to the user as a table "
    "separately: do NOT reprint the table and do NOT list every row. Quote only figures that appear in "
    "the results (row count, top item and its value); do not compute new sums or differences. Add any "
    "important caveat (empty result, missing data, assumptions)."
)
_ANSWER_MODES = ("full", "compact")


def _resolve_answer_mode(answer_mode: Optional[str]) -> str:
    mode = (answer_mode if answer_mode is not None else config.answer_mode) or "full"
    mode = str(mode).strip().lower()
    if mode not in _ANSWER_MODES:
        import logging
        logging.getLogger(__name__).warning("Unknown answer_mode %r; using 'full'.", mode)
        return "full"
    return mode


def _append_to_system_message(prompt: Any, line: str) -> None:
    """Append ``line`` to the system message (the last message when there is none)."""
    target = next((m for m in prompt if getattr(m, "type", None) == "system"), None)
    if target is None and prompt:
        target = prompt[-1]
    if target is not None and isinstance(getattr(target, "content", None), str):
        target.content = target.content.rstrip("\n") + "\n\n" + line + "\n"


@ls_traceable(name="generate_answer")
def answer_question(
    question: str,
    llm: LLM,
    conn_params: dict,
    results: str,
    sql: Optional[str] = None,
    timeout: Optional[int] = None,
    note: Optional[str] = '',
    debug: Optional[bool] = False,
    memory_context=None,
    identify_concept_reason: Optional[str] = None,
    generate_sql_reason: Optional[str] = None,
    is_truncated: bool = False,
    row_limit: Optional[int] = None,
    answer_max_rows: Optional[int] = None,
    answer_max_chars: Optional[int] = None,
    answer_mode: Optional[str] = None,
) -> dict[str, Any]:
    # Use config default timeout if none provided
    if timeout is None:
        timeout = config.llm_timeout

    qa_prompt = get_qa_prompt_template(conn_params)

    # Bounded answer input; limit/sample notes and statistics only when they apply.
    formatted_rows, result_statistics = build_answer_input(
        results,
        sql=sql,
        is_truncated=is_truncated,
        row_limit=row_limit,
        max_rows=answer_max_rows,
        max_chars=answer_max_chars,
    )

    # Build additional_context with optional memory
    additional_context = f"SQL QUERY:\n{sql}\n\n" if sql else ""
    
    if identify_concept_reason:
        additional_context += f"Concept selection reasoning:\n{identify_concept_reason}\n\n"
    
    if generate_sql_reason:
        additional_context += f"Generate SQL Reasoning:\n{generate_sql_reason}\n\n"

    if result_statistics:
        additional_context += f"{result_statistics}\n\n"

    if memory_context is not None:
        from .memory import format_memory_note_for_answer
        memory_note = format_memory_note_for_answer(memory_context)
        if memory_note:
            additional_context = memory_note + "\n\n" + additional_context

    prompt = qa_prompt.format_messages(
        question=apply_memory_question_expansion(question, memory_context),
        formatted_rows=formatted_rows,
        additional_context=additional_context,
        note=note,
    )
    if _resolve_answer_mode(answer_mode) == "compact":
        _append_to_system_message(prompt, COMPACT_ANSWER_INSTRUCTION)
    
    apx_token_count = _calculate_token_count(llm, prompt)

    if "snowflake" in llm._llm_type:
        _clean_snowflake_prompt(prompt)
    
    try:
        response = _call_llm_with_timeout(llm, prompt, timeout=timeout)
    except TimeoutError as e:
        raise TimeoutError(f"LLM call timed out while answering question: {str(e)}")
    except Exception as e:
        raise Exception(f"LLM call failed while answering question: {str(e)}")

    response_text = _response_text(response)
    
    usage_metadata = {
        "answer_question": {
            "approximate": apx_token_count,
            **_extract_usage_metadata(response),
        },
    }
    if debug:
        usage_metadata["answer_question"]["p_hash"] = encrypt_prompt(prompt)

    return {
        "answer": response_text,
        "usage_metadata": usage_metadata,
    }

