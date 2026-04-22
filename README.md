# AutoStream Social-to-Lead Agentic Workflow

> **Built for ServiceHive / Inflx ML Intern Assignment**
> Conversational AI agent with intent detection, RAG, and lead capture — powered by **LangGraph + Claude 3 Haiku**.

---

## Quick Start

### 1. Clone & install dependencies

```bash
git clone https://github.com/your-username/autostream-agent.git
cd autostream-agent
pip install -r requirements.txt
```

### 2. Set your API key

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

Or create a `.env` file:

```
ANTHROPIC_API_KEY=sk-ant-...
```

### 3. Run the agent

```bash
python agent.py
```

---

## Project Structure

```
autostream-agent/
├── agent.py                        # Core agent logic (LangGraph graph)
├── knowledge_base/
│   └── autostream_kb.json          # RAG knowledge base (pricing, policies, FAQs)
├── requirements.txt
└── README.md
```

---

## Architecture Explanation (~200 words)

### Why LangGraph?

LangGraph was chosen over AutoGen because it provides **explicit, inspectable state machines** — every node in the graph has a clearly defined responsibility, and state transitions are deterministic. This is critical for a lead-capture workflow where premature tool calls (e.g. capturing a lead before collecting all 3 fields) must be prevented. LangGraph's conditional edges make this gate trivially enforceable.

AutoGen is better suited for multi-agent collaboration tasks; LangGraph is the right tool when you need **a single agent with structured, multi-step flows**.

### How State Is Managed

The agent uses a typed `AgentState` dictionary (a LangGraph `TypedDict`) that persists across all conversation turns. It tracks:

- `messages` — full conversation history (fed to the LLM on every turn for memory)
- `intent` — classified intent of the latest user message
- `collecting_lead` — flag that activates the lead-collection sub-flow
- `lead_name / lead_email / lead_platform` — incrementally filled as the user responds
- `lead_captured` — terminal flag; triggers `END` once the mock API is called

The graph has two nodes: **`detect_intent`** (classifies message) → **`generate_response`** (RAG answer, lead collection, or tool call). State is passed immutably between nodes, making the flow easy to debug and extend.

---

## WhatsApp Deployment via Webhooks

Integrating this agent with WhatsApp requires the **WhatsApp Cloud API** (Meta for Developers) and a webhook endpoint. Here's the approach:

### Step 1 — Set up a Webhook Server

Deploy a lightweight server (e.g. FastAPI) with a POST endpoint that WhatsApp can call:

```python
from fastapi import FastAPI, Request
app = FastAPI()

@app.post("/webhook")
async def handle_message(request: Request):
    data = await request.json()
    user_msg = data["entry"][0]["changes"][0]["value"]["messages"][0]["body"]
    wa_id    = data["entry"][0]["changes"][0]["value"]["messages"][0]["from"]

    # Retrieve or initialise per-user agent state from a store (Redis / DB)
    state = get_state(wa_id)
    state["messages"].append(HumanMessage(content=user_msg))
    state = app_graph.invoke(state)  # run LangGraph
    save_state(wa_id, state)

    # Send reply via WhatsApp Cloud API
    reply = get_last_ai_message(state)
    send_whatsapp_message(wa_id, reply)
    return {"status": "ok"}
```

### Step 2 — Register the Webhook with Meta

1. Create a Meta App at [developers.facebook.com](https://developers.facebook.com).
2. Add the **WhatsApp** product and configure a phone number.
3. Under **Webhooks**, point to your public URL (use ngrok for local dev) and verify with a token.

### Step 3 — Persist State Per User

Because WhatsApp is async and stateless, each `wa_id` (phone number) maps to its own `AgentState`. Use **Redis** or a lightweight database to store and retrieve state between webhook calls.

### Step 4 — Deploy

Host on any cloud (Railway, Render, AWS Lambda) with a public HTTPS URL. The full flow becomes:

```
User (WhatsApp) → Meta Cloud API → Webhook (FastAPI) → LangGraph Agent → Reply via REST
```

---

## Sample Conversation

```
Aria: Hi there! I'm Aria, AutoStream's AI assistant. What brings you here today?

You:  Hi, what are your pricing plans?

Aria: Great question! AutoStream offers two plans:

      Basic Plan — $29/month
        • 10 videos/month  • 720p resolution  • Email support

      Pro Plan — $79/month
        • Unlimited videos  • 4K resolution  • AI captions  • 24/7 support

      Would you like to know more about either plan?

You:  That sounds great, I want to try the Pro plan for my YouTube channel.

Aria: That's awesome! 🚀 The Pro plan is perfect for serious creators...
      Could I start with your full name?

You:  Alex Johnson

Aria: Perfect, Alex! What's the best email to reach you at?

You:  alex@gmail.com

Aria: And which platform are you creating content on?

You:  YouTube

==================================================
✅ Lead captured successfully: Alex Johnson, alex@gmail.com, YouTube
==================================================

Aria: 🎉 You're all set, Alex! Our team will reach out to alex@gmail.com shortly.
```

---

## Evaluation Checklist

| Criterion | Implementation |
|---|---|
| Intent detection | Dedicated `detect_intent` node using LLM classification |
| RAG | JSON knowledge base injected into system prompt |
| State management | `AgentState` TypedDict persisted across all turns |
| Tool calling | `mock_lead_capture()` called only after all 3 fields collected |
| Code clarity | Modular nodes, typed state, inline comments |
| Deployability | Webhook architecture documented above |
