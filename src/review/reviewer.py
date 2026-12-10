import logging  # noqa: I001

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from src.agents.tools import build_review_tools
from src.github.client import GithubClient
from src.review.prompts import review_pr_prompt
from src.schema import PullRequest, ReviewDraft


log = logging.getLogger(__name__)


def build_llm(model: str = "gpt-5.4-mini-2026-03-17") -> ChatOpenAI:
    return ChatOllama(
        model="qwen3.5:4b",
        # base_url="http://localhost:11434",
        temperature=0,
    )
    # ChatOpenAI(model=model, timeout=120, max_retries=2)


def build_reviewer(model: str = "gpt-5.4-mini-2026-03-17"):
    llm = ChatOpenAI(model=model, timeout=120, max_retries=2)
    return llm.with_structured_output(ReviewDraft, method="json_schema", strict=True)


def _render_pull_request(pr: PullRequest) -> str:
    parts = [
        f"Pull request #{pr.number}: {pr.title}",
        "",
        "<pr_description>",
        pr.body or "(none)",
        "</pr_description>",
    ]

    for f in pr.files:
        parts += ["", f'<file path="{f.filename}">', f.patch, "</file>"]
    return "\n".join(parts)


def review_pull_request(
    llm: ChatOpenAI, gh: GithubClient, pr: PullRequest
) -> ReviewDraft:
    agent = create_agent(
        model=llm,
        tools=build_review_tools(gh, pr),
        system_prompt=review_pr_prompt(),
        response_format=ReviewDraft,
    )

    result = agent.invoke(
        {"messages": [{"role": "user", "content": _render_pull_request(pr)}]}
    )
    _log_tool_calls(result)

    return result["structured_response"]


def _log_tool_calls(result: dict) -> None:
    names: list[str] = []
    for message in result.get("messages") or []:
        if isinstance(message, dict):
            calls = message.get("tool_calls") or []
        else:
            calls = getattr(message, "tool_calls", None) or []
        for call in calls:
            if isinstance(call, dict):
                names.append(str(call.get("name", "?")))
            else:
                names.append(str(getattr(call, "name", "?")))
    log.info("review tool calls: %s", ", ".join(names) if names else "(none)")
