"""
Customer Support AI Agent — Starter Code
==========================================
Your task is to complete this file by implementing all sections marked
with # TODO comments.

Reference the project instructions and rubric for guidance.
Work through each section yourself.

Run locally (after filling in config values):
  uv run main.py '{"prompt": "Hello", "customer_id": "CUST-123", "session_id": "s1"}'

Deploy to AgentCore:
  agentcore deploy

Invoke deployed agent:
  agentcore invoke '{"prompt": "Hello", "customer_id": "CUST-123", "session_id": "s1"}'
"""

# ── Imports ───────────────────────────────────────────────────────────────────
# These imports are provided. Do not remove them.
from strands import Agent, tool
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from bedrock_agentcore.memory import MemoryClient
from strands.models import BedrockModel
from strands.tools.mcp.mcp_client import MCPClient
from mcp.client.streamable_http import streamable_http_client
import argparse, json
import os, asyncio, boto3
from strands.hooks import (
    HookProvider, AfterInvocationEvent, HookRegistry, MessageAddedEvent,
)
import logging
import uuid
from typing import Dict
from bedrock_agentcore.tools.code_interpreter_client import code_session
from strands_tools.browser import AgentCoreBrowser


logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("CSAI_Agent")

# ── TODO 1 — App Initialisation ───────────────────────────────────────────────
# Create a BedrockAgentCoreApp instance.
# This registers the ASGI server for AgentCore deployment.
# There must be exactly one instance per deployment.
#
# Hint: app = BedrockAgentCoreApp()

app = BedrockAgentCoreApp()


# Suppress interactive tool-consent prompts (required in headless deployments).
os.environ["BYPASS_TOOL_CONSENT"] = "true"


# ── TODO 2 — Configuration ────────────────────────────────────────────────────
# Replace the placeholder strings with your actual AWS resource values.
# You collected these in the infrastructure setup section of the project instructions.
#
# GATEWAY_URL format: https://<alias>.gateway.bedrock-agentcore.<region>.amazonaws.com/mcp
# This starter uses an unsigned MCP connection and therefore assumes the
# project Gateway is configured with the NONE authorizer.
# KB_ID       format: 10-character alphanumeric string from the KB console
# REGION:     your AWS region, e.g. "us-east-1"
# MEMORY_ID   format: shown in the AgentCore Memory console

GATEWAY_URL = "https://customersupportgateway-zyqjp4u9ug.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp"
KB_ID       = "XIRKAPSR1Z"
REGION      = "us-east-1"
MEMORY_ID   = "CustomerSupportMemory-8SxhkuBbTz"


# ── TODO 3 — Model and Clients ────────────────────────────────────────────────
# Create:
#   1. A BedrockModel using model_id "global.amazon.nova-2-lite-v1:0"
#   2. A MemoryClient with region_name=REGION
#   3. A boto3 client for the "bedrock-agent-runtime" service in REGION
#
# Hint: model = BedrockModel(model_id=model_id)

model_id = "global.amazon.nova-2-lite-v1:0"

model =BedrockModel(model_id=model_id)

memory_client = MemoryClient(region_name=REGION)

_bedrock_runtime = boto3.client("bedrock-agent-runtime", region_name=REGION)


# ── TODO 4 — Namespace Helper ─────────────────────────────────────────────────
# Implement get_namespaces() to return a dict mapping strategy type to
# namespace template string.
#
# Steps:
#   1. Call mem_client.get_memory_strategies(memory_id) to get strategy list
#   2. Read the namespace from strategy["namespaceTemplates"][0].
#      For compatibility with older AgentCore responses, fall back to
#      strategy["namespaces"][0] when namespaceTemplates is absent.
#
# Example output:
#   { "SEMANTIC": "cs_agent/{actorId}/facts",
#     "USER_PREFERENCE": "cs_agent/{actorId}/preferences" }

def get_namespaces(mem_client: MemoryClient, memory_id: str) -> Dict:
    """Return a dict mapping strategy type → namespace template string."""
    namespaces = {}
    for strategy in mem_client.get_memory_strategies(memory_id):
        strategy_type = strategy.get("type") or strategy.get("memoryStrategyType")
        # New responses use namespaceTemplates; older ones use namespaces.
        templates = strategy.get("namespaceTemplates") or strategy.get("namespaces") or []
        if strategy_type and templates:
            namespaces[strategy_type] = templates[0]
    return namespaces


# ── TODO 5 — Memory Hook ──────────────────────────────────────────────────────
# Implement MemoryHook, a HookProvider subclass that adds long-term memory.
#
# The class needs:
#   __init__(self, actor_id, session_id, memory_client, memory_id)
#     — store all four as instance attributes
#     — call get_namespaces() and store the result as self.namespaces
#
#   retrieve_customer_context(self, event: MessageAddedEvent)
#     — only runs for plain-text user messages (not tool results)
#     — for each strategy namespace, call memory_client.retrieve_memories(
#          memory_id, namespace (formatted with actorId), query, top_k=5)
#     — collect non-empty memory texts tagged with their strategy type
#     — if any memories found, prepend them to the user message as:
#          "Customer Context:\n<memories>\n\n<original_message>"
#
#   save_support_interaction(self, event: AfterInvocationEvent)
#     — walk the message list backwards to find the last plain-text user
#       query and the last assistant response
#     — call memory_client.create_event(memory_id, actor_id, session_id,
#          messages=[(customer_query, "USER"), (agent_response, "ASSISTANT")])
#
#   register_hooks(self, registry: HookRegistry)
#     — register retrieve_customer_context on MessageAddedEvent
#     — register save_support_interaction on AfterInvocationEvent

class MemoryHook(HookProvider):
    """Long-term memory hook for the customer support agent."""

    def __init__(
        self,
        actor_id: str,
        session_id: str,
        memory_client: MemoryClient,
        memory_id: str,
    ):
        self.actor_id = actor_id
        self.session_id = session_id
        self.memory_id = memory_id
        self.memory_client = memory_client
        self.namespaces = get_namespaces(memory_client, memory_id)
        # The customer's own words, before Customer Context is prepended.
        # save_support_interaction stores this, not the enriched text.
        self.original_query = None

    @staticmethod
    def _plain_user_text(message: dict):
        """Return the text of a user message, or None if it is a tool result."""
        if message.get("role") != "user":
            return None
        content = message.get("content", [])
        if any("toolResult" in block for block in content):
            return None
        for block in content:
            if block.get("text"):
                return block["text"]
        return None

    def retrieve_customer_context(self, event: MessageAddedEvent):
        """Retrieve relevant memories and prepend them to the user message."""
        messages = event.agent.messages
        if not messages:
            return
        last_message = messages[-1]
        user_query = self._plain_user_text(last_message)
        if not user_query:
            return
        self.original_query = user_query

        try:
            context_lines = []
            for strategy_type, template in self.namespaces.items():
                namespace = template.replace("{actorId}", self.actor_id)
                memories = self.memory_client.retrieve_memories(
                    memory_id=self.memory_id,
                    namespace=namespace,
                    query=user_query,
                    top_k=5,
                )
                for memory in memories:
                    text = memory.get("content", {}).get("text", "").strip()
                    if text:
                        context_lines.append(f"[{strategy_type}] {text}")

            if context_lines:
                context = "\n".join(context_lines)
                for block in last_message["content"]:
                    if block.get("text"):
                        block["text"] = f"Customer Context:\n{context}\n\n{user_query}"
                        break
        except Exception as e:
            # Memory is helpful but optional: never fail the customer's request over it.
            logger.warning(f"Memory retrieval failed: {e}")

    def save_support_interaction(self, event: AfterInvocationEvent):
        """Save the completed turn to memory after the agent responds."""
        messages = event.agent.messages
        customer_query = None
        agent_response = None

        for message in reversed(messages):
            if agent_response is None and message.get("role") == "assistant":
                texts = [b["text"] for b in message.get("content", []) if b.get("text")]
                if texts:
                    agent_response = "\n".join(texts)
            elif agent_response is not None and customer_query is None:
                customer_query = self._plain_user_text(message)
            if customer_query and agent_response:
                break

        if not (customer_query and agent_response):
            return
        if customer_query.startswith("Customer Context:") and self.original_query:
            customer_query = self.original_query

        try:
            self.memory_client.create_event(
                memory_id=self.memory_id,
                actor_id=self.actor_id,
                session_id=self.session_id,
                messages=[(customer_query, "USER"), (agent_response, "ASSISTANT")],
            )
        except Exception as e:
            logger.warning(f"Memory save failed: {e}")

    def register_hooks(self, registry: HookRegistry) -> None:  # type: ignore
        """Register both memory callbacks."""
        registry.add_callback(MessageAddedEvent, self.retrieve_customer_context)
        registry.add_callback(AfterInvocationEvent, self.save_support_interaction)


# ── TODO 6 — Knowledge Base Tool ─────────────────────────────────────────────
# Implement search_knowledge_base(query) using the @tool decorator.
#
# Steps:
#   1. Guard: if KB_ID is empty return "Knowledge base not configured."
#   2. Call _bedrock_runtime.retrieve(
#          knowledgeBaseId=KB_ID,
#          retrievalQuery={"text": query}
#      )
#   3. Extract resp["retrievalResults"]; return a message if empty
#   4. Join the text chunks with "\n---\n" and return the result
#
# The docstring is the tool description — the model uses it to decide when
# to call this tool, so keep it clear and accurate.

@tool
def search_knowledge_base(query: str) -> str:
    """
    Search the Amazon product catalog and support knowledge base.
    Use this for product specifications, return policies, warranty
    information, loyalty program details, and order status definitions.

    Args:
        query: The question or topic to search for

    Returns:
        Relevant information retrieved from the knowledge base
    """
    if not KB_ID or KB_ID.startswith("<"):
        return "Knowledge base not configured. Set KB_ID in main.py."

    try:
        resp = _bedrock_runtime.retrieve(
            knowledgeBaseId=KB_ID,
            retrievalQuery={"text": query},
        )
    except Exception as e:
        logger.warning(f"Knowledge base search failed: {e}")
        return f"Knowledge base search failed: {e}"

    results = resp.get("retrievalResults", [])
    if not results:
        return f"No information found in the knowledge base for: {query}"

    chunks = [r.get("content", {}).get("text", "") for r in results]
    return "\n---\n".join(chunk for chunk in chunks if chunk)


# ── TODO 7 — Loyalty Discount Tool (Code Interpreter) ────────────────────────
# Implement calculate_loyalty_discount() using the @tool decorator.
#
# The tool must:
#   1. Build a self-contained Python code string that:
#        • Defines earn_rates: {"standard": 1, "device": 2, "fresh": 5}
#        • Defines tier_rates: {"Silver": 0.00, "Gold": 0.10, "Platinum": 0.15}
#        • Calculates points_redeemed (floor to nearest 500, cap at 50% of order)
#        • Calculates tier_discount (applied to subtotal after points)
#        • Calculates final_total, total_savings, points_earned, remaining_points
#        • Prints a JSON result dict
#   2. Execute the code with code_session(REGION).invoke("executeCode", {...})
#      using language="python" and clearContext=True
#   3. Return the first result event as a JSON string
#   4. Include a fallback that computes only the tier discount if the
#      Code Interpreter is unavailable

@tool
def calculate_loyalty_discount(
    loyalty_points: int,
    tier: str,
    order_total: float,
    product_category: str = "standard",
) -> str:
    """
    Calculate the loyalty discount for a customer order using the
    AgentCore Code Interpreter. Runs exact arithmetic in a secure sandbox.

    Args:
        loyalty_points:   Customer's current points balance
        tier:             Customer tier — Silver, Gold, or Platinum
        order_total:      Order total in USD
        product_category: standard, device, or fresh

    Returns:
        Full discount breakdown and final price
    """
    # Normalise the model's arguments before they go into the code string.
    # Casting to int/float and using !r means the model cannot inject code.
    loyalty_points = int(loyalty_points)
    order_total = float(order_total)
    tier = str(tier).strip().capitalize()
    product_category = str(product_category).strip().lower()

    # Business rules (from product_catalog.txt, Loyalty Rewards Program):
    #   100 points = $1, minimum redemption 500 points, redeem in blocks of 500,
    #   points may cover at most 50% of the order, tier discount applies to
    #   the subtotal after points, points are earned on the amount paid.
    code = f"""
import json, math

earn_rates = {{"standard": 1, "device": 2, "fresh": 5}}
tier_rates = {{"Silver": 0.00, "Gold": 0.10, "Platinum": 0.15}}

loyalty_points   = {loyalty_points!r}
tier             = {tier!r}
order_total      = {order_total!r}
product_category = {product_category!r}

POINTS_PER_DOLLAR = 100
MIN_REDEMPTION    = 500
MAX_POINTS_SHARE  = 0.50

# Points: cap at 50% of the order, floor to the nearest 500.
max_points_by_cap = int(order_total * MAX_POINTS_SHARE * POINTS_PER_DOLLAR)
redeemable = min(loyalty_points, max_points_by_cap)
points_redeemed = (redeemable // MIN_REDEMPTION) * MIN_REDEMPTION
points_discount = round(points_redeemed / POINTS_PER_DOLLAR, 2)
subtotal_after_points = round(order_total - points_discount, 2)

# Tier discount on the subtotal after points.
tier_discount_pct = tier_rates.get(tier, 0.0)
tier_discount = round(subtotal_after_points * tier_discount_pct, 2)
final_total = round(subtotal_after_points - tier_discount, 2)

total_savings = round(order_total - final_total, 2)
points_earned = math.floor(final_total * earn_rates.get(product_category, 1))
remaining_points = loyalty_points - points_redeemed

print(json.dumps({{
    "tier": tier,
    "order_total": order_total,
    "points_redeemed": points_redeemed,
    "points_discount": points_discount,
    "subtotal_after_points": subtotal_after_points,
    "tier_discount_pct": int(tier_discount_pct * 100),
    "tier_discount": tier_discount,
    "final_total": final_total,
    "total_savings": total_savings,
    "points_earned": points_earned,
    "remaining_points": remaining_points,
    "new_points_balance": remaining_points + points_earned,
}}))
"""

    try:
        with code_session(REGION) as client:
            response = client.invoke("executeCode", {
                "code": code,
                "language": "python",
                "clearContext": True,
            })
            for event in response["stream"]:
                result = event.get("result")
                if not result:
                    continue
                if result.get("isError"):
                    raise RuntimeError(f"Sandbox error: {result}")
                stdout = (result.get("structuredContent") or {}).get("stdout")
                if not stdout:
                    stdout = "".join(c.get("text", "") for c in result.get("content", []))
                # Return the sandbox's JSON as-is, tagged with where it came from.
                breakdown = json.loads(stdout)
                breakdown["calculated_by"] = "AgentCore Code Interpreter"
                return json.dumps(breakdown)
        raise RuntimeError("Code Interpreter returned no result event")

    except Exception as e:
        # Fallback: tier discount only, no points redeemed. Clearly labelled so
        # the agent can tell the customer the points part was not applied.
        logger.warning(f"Code Interpreter unavailable, using fallback: {e}")
        tier_rates = {"Silver": 0.00, "Gold": 0.10, "Platinum": 0.15}
        tier_discount_pct = tier_rates.get(tier, 0.0)
        tier_discount = round(order_total * tier_discount_pct, 2)
        final_total = round(order_total - tier_discount, 2)
        return json.dumps({
            "tier": tier,
            "order_total": order_total,
            "points_redeemed": 0,
            "tier_discount_pct": int(tier_discount_pct * 100),
            "tier_discount": tier_discount,
            "final_total": final_total,
            "remaining_points": loyalty_points,
            "calculated_by": "fallback (tier discount only)",
            "note": "Code Interpreter was unavailable, so points were not redeemed.",
        })


# ── TODO 8 — Agent Entrypoint ─────────────────────────────────────────────────
# Implement the invoke() function decorated with @app.entrypoint.
#
# Steps:
#   1. Extract user_input, actor_id, and session_id from the payload
#      (generate a UUID if session_id is missing)
#   2. Instantiate MemoryHook for this actor/session
#   3. Instantiate AgentCoreBrowser(region=REGION)
#   4. Build the tools list: [search_knowledge_base, calculate_loyalty_discount,
#                              agent_core_browser.browser]
#   5. Connect to the Gateway via MCPClient, load gateway_tools, extend tools list
#   6. Create and invoke the Agent with all tools, hooks, and system_prompt
#   7. Return the text from the first content block of the response
#   8. Handle exceptions gracefully

SYSTEM_PROMPT = """You are a friendly, accurate customer support agent for an e-commerce store.
You are talking to the customer with customer ID: {customer_id}.

How to use your tools:
- Order status, tracking, customer profile, loyalty points and tier: use the Gateway
  tools whose names end in get_order, get_customer_orders and get_customer.
  Never guess order details.
- Refunds and returns take two tool calls, in this order:
    1. Call the tool ending in get_order for that order ID and read its "total".
    2. Call the tool ending in initiate_refund with order_id, reason, and
       amount = that total. Never call initiate_refund without amount.
  Report the refund ID, status, amount and timeline exactly as the tool returns them.
- Product details, return policies, warranties and loyalty tier benefits: call
  search_knowledge_base and answer only from what it returns.
- Any loyalty discount or price calculation: call calculate_loyalty_discount.
  Do not do the arithmetic yourself.
- Live web pages: use the browser only for URLs the customer gives you, and only to
  read public information. Never enter credentials or personal data into a website.

If a message starts with "Customer Context:", that is what you remember about this
customer from earlier sessions. Use it naturally (their name, their preferences) and
follow any stated communication preference, such as being concise.
If a tool fails or returns nothing, say so plainly instead of inventing an answer."""


def _list_all_gateway_tools(mcp_client: MCPClient) -> list:
    """Load every tool from the Gateway, following pagination if there is any."""
    tools, token = [], None
    while True:
        page = mcp_client.list_tools_sync(pagination_token=token)
        tools.extend(page)
        token = getattr(page, "pagination_token", None)
        if not token:
            return tools


@app.entrypoint
async def invoke(payload, context=None):
    """
    Main handler called by AgentCore for every incoming request.

    Expected payload keys:
      prompt      (str, required) — the customer's message
      customer_id (str, optional) — unique customer identifier
      session_id  (str, optional) — session identifier; generated if absent
    """
    user_input = payload.get("prompt", "")
    actor_id = payload.get("customer_id") or "anonymous"
    session_id = payload.get("session_id") or str(uuid.uuid4())

    if not user_input:
        return "Please include a 'prompt' in your request."

    try:
        memory_hook = MemoryHook(
            actor_id=actor_id,
            session_id=session_id,
            memory_client=memory_client,
            memory_id=MEMORY_ID,
        )

        agent_core_browser = AgentCoreBrowser(region=REGION)

        tools = [
            search_knowledge_base,
            calculate_loyalty_discount,
            agent_core_browser.browser,
        ]

        # The Gateway uses the NONE authorizer, so a plain streamable HTTP
        # connection is enough. The MCP session must stay open while the agent
        # runs, because the Gateway tools are called through it.
        mcp_client = MCPClient(lambda: streamable_http_client(GATEWAY_URL))
        with mcp_client:
            gateway_tools = _list_all_gateway_tools(mcp_client)
            tools.extend(gateway_tools)

            agent = Agent(
                model=model,
                tools=tools,
                hooks=[memory_hook],
                system_prompt=SYSTEM_PROMPT.format(customer_id=actor_id),
            )
            response = await agent.invoke_async(user_input)

        for block in response.message.get("content", []):
            if block.get("text"):
                return block["text"]
        return str(response)

    except Exception as e:
        logger.exception("Agent invocation failed")
        return f"Sorry, I could not complete your request right now. ({type(e).__name__}: {e})"


# ── CLI entry point (do not modify) ──────────────────────────────────────────
def main():
    """Run one invocation from the command line for local testing."""
    parser = argparse.ArgumentParser()
    parser.add_argument("payload", type=str)
    args = parser.parse_args()
    response = asyncio.run(invoke(json.loads(args.payload)))
    print(response)


if __name__ == "__main__":
    app.run()
    # Uncomment the line below and comment app.run() for local CLI testing:
    # main()
