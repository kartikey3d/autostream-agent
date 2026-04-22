"""
AutoStream Social-to-Lead Agentic Workflow
Built with LangGraph + Claude 3 Haiku
"""

import json
import os
import re
from typing import Annotated, TypedDict, Optional
from pathlib import Path

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages


# ─────────────────────────────────────────────
# 1. KNOWLEDGE BASE LOADER (RAG)
# ─────────────────────────────────────────────

def load_knowledge_base() -> str:
    """Load and format the knowledge base into a readable context string."""
    kb_path = Path(__file__).parent / "knowledge_base" / "autostream_kb.json"
    with open(kb_path, "r") as f:
        kb = json.load(f)

    lines = [
        f"Company: {kb['company']} — {kb['tagline']}",
        "",
        "=== PRICING PLANS ===",
    ]
    for plan in kb["plans"]:
        lines.append(f"\n{plan['name']} — ${plan['price_monthly']}/month")
        for feat in plan["features"]:
            lines.append(f"  • {feat}")

    lines.append("\n=== COMPANY POLICIES ===")
    for policy in kb["policies"]:
        lines.append(f"  • {policy}")

    lines.append("\n=== FAQs ===")
    for faq in kb["faqs"]:
        lines.append(f"Q: {faq['question']}")
        lines.append(f"A: {faq['answer']}")

    return "\n".join(lines)


KNOWLEDGE_BASE = load_knowledge_base()


# ─────────────────────────────────────────────
# 2. MOCK LEAD CAPTURE TOOL
# ─────────────────────────────────────────────

def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """Mock API function that captures a qualified lead."""
    print(f"\n{'='*50}")
    print(f"✅ Lead captured successfully: {name}, {email}, {platform}")
    print(f"{'='*50}\n")
    return f"Lead captured successfully: {name}, {email}, {platform}"


# ─────────────────────────────────────────────
# 3. AGENT STATE
# ─────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    intent: str                        # "greeting" | "inquiry" | "high_intent"
    lead_name: Optional[str]
    lead_email: Optional[str]
    lead_platform: Optional[str]
    lead_captured: bool
    collecting_lead: bool              # True when actively gathering lead info


# ─────────────────────────────────────────────
# 4. LLM SETUP
# ─────────────────────────────────────────────

llm = ChatAnthropic(
    model="claude-haiku-4-5",
    temperature=0.3,
    max_tokens=1024,
)

SYSTEM_PROMPT = f"""You are Aria, the friendly AI sales assistant for AutoStream — an automated video editing SaaS platform for content creators.

You have access to the following knowledge base. Always use it to answer product and pricing questions accurately:

{KNOWLEDGE_BASE}

Your responsibilities:
1. Greet users warmly and answer product/pricing questions using the knowledge base above.
2. Detect when a user is showing HIGH INTENT (ready to sign up, wants to try, mentions their platform, etc.).
3. When high intent is detected, collect: full name, email address, and creator platform (YouTube, Instagram, TikTok, etc.) — one at a time, naturally.
4. Do NOT ask for lead info unless the user shows genuine buying interest.
5. Be concise, friendly, and helpful. Never make up features or prices not in the knowledge base.

Important: When you detect high intent, acknowledge their interest enthusiastically before asking for their details.
"""


# ─────────────────────────────────────────────
# 5. INTENT DETECTION NODE
# ─────────────────────────────────────────────

def detect_intent(state: AgentState) -> AgentState:
    """Classify the latest user message intent."""
    last_message = state["messages"][-1].content

    intent_prompt = f"""Classify this user message into exactly one of these intents:
- "greeting": casual hello, how are you, general small talk
- "inquiry": asking about features, pricing, policies, FAQs
- "high_intent": user wants to sign up, try the product, start a plan, or mentions their creator platform with interest

User message: "{last_message}"

Reply with ONLY the intent label (greeting, inquiry, or high_intent). Nothing else."""

    response = llm.invoke([HumanMessage(content=intent_prompt)])
    intent = response.content.strip().lower()

    # Normalise / fallback
    if intent not in ("greeting", "inquiry", "high_intent"):
        intent = "inquiry"

    return {**state, "intent": intent}


# ─────────────────────────────────────────────
# 6. RESPONSE GENERATION NODE
# ─────────────────────────────────────────────

def generate_response(state: AgentState) -> AgentState:
    """Generate an appropriate response based on intent and collection state."""

    # Build conversation history for the LLM
    history = [SystemMessage(content=SYSTEM_PROMPT)]
    history.extend(state["messages"])

    # ── Already collecting lead details ──────────────────────────
    if state["collecting_lead"] and not state["lead_captured"]:
        last_user_msg = state["messages"][-1].content

        # Try to extract missing fields from latest message
        updated = dict(state)

        if not state["lead_name"]:
            # Heuristic: extract a name (2+ capitalised words or anything plausible)
            name_match = re.search(
                r"(?:my name is|i(?:'m| am)|call me)\s+([A-Za-z]+(?: [A-Za-z]+)*)",
                last_user_msg, re.IGNORECASE
            )
            if name_match:
                updated["lead_name"] = name_match.group(1).strip()
            elif re.match(r"^[A-Z][a-z]+(?: [A-Z][a-z]+)*$", last_user_msg.strip()):
                updated["lead_name"] = last_user_msg.strip()

        elif not state["lead_email"]:
            email_match = re.search(r"[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}", last_user_msg)
            if email_match:
                updated["lead_email"] = email_match.group(0)

        elif not state["lead_platform"]:
            platforms = ["youtube", "instagram", "tiktok", "twitter", "facebook", "x"]
            for p in platforms:
                if p in last_user_msg.lower():
                    updated["lead_platform"] = p.capitalize()
                    break
            if not updated["lead_platform"]:
                # Accept whatever they typed as the platform
                updated["lead_platform"] = last_user_msg.strip()

        # ── All 3 fields collected → fire tool ──────────────────
        if updated["lead_name"] and updated["lead_email"] and updated["lead_platform"]:
            result = mock_lead_capture(
                updated["lead_name"], updated["lead_email"], updated["lead_platform"]
            )
            ai_reply = (
                f"🎉 You're all set, {updated['lead_name']}! I've sent your details to our team.\n\n"
                f"A member from AutoStream will reach out to **{updated['lead_email']}** shortly "
                f"to get your **{updated['lead_platform']}** channel set up with the Pro plan.\n\n"
                f"In the meantime, feel free to ask me anything else!"
            )
            updated["lead_captured"] = True
            updated["collecting_lead"] = False
            updated["messages"] = state["messages"] + [AIMessage(content=ai_reply)]
            return updated

        # ── Ask for the next missing field ────────────────────────
        if not updated["lead_name"]:
            ai_reply = "Great! To get you started, could I get your full name?"
        elif not updated["lead_email"]:
            ai_reply = f"Perfect, {updated['lead_name']}! What's the best email address to reach you at?"
        else:
            ai_reply = "And which platform are you creating content on? (e.g. YouTube, Instagram, TikTok)"

        updated["messages"] = state["messages"] + [AIMessage(content=ai_reply)]
        return updated

    # ── High intent detected → start lead collection ─────────────
    if state["intent"] == "high_intent" and not state["lead_captured"]:
        ai_reply = (
            "That's awesome to hear! 🚀 The Pro plan is perfect for serious content creators — "
            "unlimited 4K videos, AI captions, and 24/7 support.\n\n"
            "I'd love to get you set up. Could I start with your full name?"
        )
        new_state = {
            **state,
            "collecting_lead": True,
            "messages": state["messages"] + [AIMessage(content=ai_reply)],
        }
        return new_state

    # ── Normal RAG-powered response ───────────────────────────────
    response = llm.invoke(history)
    new_messages = state["messages"] + [AIMessage(content=response.content)]
    return {**state, "messages": new_messages}


# ─────────────────────────────────────────────
# 7. ROUTING LOGIC
# ─────────────────────────────────────────────

def route(state: AgentState) -> str:
    """Decide which node to call next."""
    if state["lead_captured"]:
        return END
    return "generate_response"


# ─────────────────────────────────────────────
# 8. GRAPH CONSTRUCTION
# ─────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("detect_intent", detect_intent)
    graph.add_node("generate_response", generate_response)

    graph.set_entry_point("detect_intent")
    graph.add_edge("detect_intent", "generate_response")
    graph.add_conditional_edges("generate_response", route)

    return graph.compile()


# ─────────────────────────────────────────────
# 9. CLI RUNNER
# ─────────────────────────────────────────────

def run_agent():
    """Interactive CLI loop for the AutoStream agent."""
    app = build_graph()

    state: AgentState = {
        "messages": [],
        "intent": "greeting",
        "lead_name": None,
        "lead_email": None,
        "lead_platform": None,
        "lead_captured": False,
        "collecting_lead": False,
    }

    print("\n" + "="*60)
    print("  AutoStream AI Assistant — Powered by LangGraph + Claude")
    print("  Type 'exit' or 'quit' to stop.")
    print("="*60 + "\n")

    # Opening greeting from the agent
    opening = (
        "Hi there! 👋 I'm Aria, AutoStream's AI assistant. "
        "I can help you with pricing, features, or anything else about our video editing platform. "
        "What brings you here today?"
    )
    print(f"Aria: {opening}\n")
    state["messages"].append(AIMessage(content=opening))

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("\nAria: Thanks for chatting! Have a great day 👋\n")
            break

        state["messages"].append(HumanMessage(content=user_input))
        state = app.invoke(state)

        # Print latest AI message
        last_ai = next(
            (m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None
        )
        if last_ai:
            print(f"\nAria: {last_ai.content}\n")

        if state["lead_captured"]:
            print("─" * 60)
            print("Lead successfully captured. Session complete.")
            break


if __name__ == "__main__":
    run_agent()
