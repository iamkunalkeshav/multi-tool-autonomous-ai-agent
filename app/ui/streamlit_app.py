"""
Streamlit application — polished UI for the Multi-Tool Autonomous AI Agent.

Features:
- 🎯 Goal input with chat interface
- 📊 Graph step trace visualization
- 🔧 Tool usage panel
- 🧠 Memory summary panel
- 📈 Benchmark results page

Run: streamlit run app/ui/streamlit_app.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from langchain_core.messages import AIMessage, HumanMessage

from app.graph.nodes import get_tool_registry, reset_shared_resources
from app.graph.workflow import build_agent_graph
from app.memory.manager import MemoryManager
from app.models.state import PlanStep, StepRecord

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Multi-Tool AI Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS for polished, recruiter-friendly design
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    /* Import Inter font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global styles */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }

    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }

    .main-header p {
        margin: 0.5rem 0 0;
        opacity: 0.9;
        font-size: 1rem;
        font-weight: 300;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease;
    }

    .metric-card:hover {
        transform: translateY(-2px);
    }

    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #667eea;
        margin: 0;
    }

    .metric-label {
        font-size: 0.85rem;
        color: #6c757d;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin: 0;
    }

    /* Step trace */
    .step-card {
        background: white;
        border-left: 4px solid #667eea;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
    }

    .step-card.tool-step {
        border-left-color: #28a745;
    }

    .step-card.error-step {
        border-left-color: #dc3545;
    }

    .step-number {
        display: inline-block;
        background: #667eea;
        color: white;
        width: 28px;
        height: 28px;
        border-radius: 50%;
        text-align: center;
        line-height: 28px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 8px;
    }

    /* Tool badge */
    .tool-badge {
        display: inline-block;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }

    /* Chat bubbles */
    .user-msg {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 18px 18px 4px 18px;
        margin: 0.5rem 0;
        max-width: 80%;
        margin-left: auto;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.25);
    }

    .ai-msg {
        background: #f8f9fa;
        color: #212529;
        padding: 1rem 1.5rem;
        border-radius: 18px 18px 18px 4px;
        margin: 0.5rem 0;
        max-width: 85%;
        border: 1px solid #e9ecef;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
    }

    /* Sidebar styling */
    .sidebar-section {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 1rem;
        margin: 0.5rem 0;
        border: 1px solid #e9ecef;
    }

    /* Status indicator */
    .status-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 6px;
    }

    .status-active { background: #28a745; }
    .status-idle { background: #6c757d; }
    .status-error { background: #dc3545; }

    /* Page nav buttons */
    div[data-testid="stHorizontalBlock"] > div {
        padding: 0 0.25rem;
    }

    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

def init_session_state():
    """Initialize session state with defaults."""
    defaults = {
        "messages": [],
        "chat_history": [],
        "step_trace": [],
        "tool_usage": [],
        "memory_stats": {},
        "agent_running": False,
        "current_page": "chat",
        "total_goals_processed": 0,
        "total_tools_used": 0,
        "total_steps_executed": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ---------------------------------------------------------------------------
# Agent execution
# ---------------------------------------------------------------------------

def run_agent(goal: str) -> dict:
    """Execute the agent graph and return results."""
    reset_shared_resources()
    graph = build_agent_graph()

    initial_state = {
        "messages": [HumanMessage(content=goal)],
        "user_goal": goal,
        "max_iterations": int(os.getenv("MAX_ITERATIONS", "15")),
    }

    with st.spinner("🤖 Agent is thinking..."):
        start_time = time.time()
        final_state = graph.invoke(initial_state)
        elapsed = time.time() - start_time

    return {
        "final_answer": final_state.get("final_answer", "No response generated."),
        "step_history": final_state.get("step_history", []),
        "current_plan": final_state.get("current_plan", []),
        "memory_stats": final_state.get("memory_stats", {}),
        "memory_summary": final_state.get("memory_summary", ""),
        "iteration_count": final_state.get("iteration_count", 0),
        "elapsed_seconds": round(elapsed, 2),
        "error": final_state.get("error"),
    }


# ---------------------------------------------------------------------------
# Page: Chat
# ---------------------------------------------------------------------------

def render_chat_page():
    """Render the main chat interface."""
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🤖 Multi-Tool Autonomous AI Agent</h1>
        <p>Powered by LangChain + LangGraph — Plan, Execute, Validate, and Respond</p>
    </div>
    """, unsafe_allow_html=True)

    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{st.session_state.total_goals_processed}</p>
            <p class="metric-label">Goals Processed</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{st.session_state.total_tools_used}</p>
            <p class="metric-label">Tools Used</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{st.session_state.total_steps_executed}</p>
            <p class="metric-label">Steps Executed</p>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{len(st.session_state.chat_history)}</p>
            <p class="metric-label">Conversations</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # Main layout: Chat + Panels
    chat_col, panel_col = st.columns([3, 2])

    with chat_col:
        st.subheader("💬 Chat")

        # Chat history
        chat_container = st.container(height=500)
        with chat_container:
            for entry in st.session_state.chat_history:
                if entry["role"] == "user":
                    st.markdown(
                        f'<div class="user-msg">🎯 {entry["content"]}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="ai-msg">{entry["content"]}</div>',
                        unsafe_allow_html=True,
                    )

        # Input
        goal = st.chat_input(
            "Enter your goal... (e.g., 'What is the total revenue across departments?')",
            key="goal_input",
        )

        if goal:
            # Add user message
            st.session_state.chat_history.append({"role": "user", "content": goal})

            # Run agent
            try:
                result = run_agent(goal)

                # Store results
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result["final_answer"],
                })
                st.session_state.step_trace = result.get("step_history", [])
                st.session_state.tool_usage = [
                    s for s in result.get("step_history", [])
                    if (s.tool_used if isinstance(s, StepRecord) else s.get("tool_used"))
                ]
                st.session_state.memory_stats = result.get("memory_stats", {})
                st.session_state.total_goals_processed += 1
                st.session_state.total_steps_executed += result.get("iteration_count", 0)
                st.session_state.total_tools_used += len(st.session_state.tool_usage)

                if result.get("error"):
                    st.error(f"⚠️ Agent encountered an error: {result['error']}")

            except Exception as e:
                st.error(f"❌ Agent execution failed: {e}")
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"Error: {e}",
                })

            st.rerun()

        # Sample prompts
        st.markdown("---")
        st.markdown("**💡 Try these sample goals:**")
        sample_cols = st.columns(2)
        samples = [
            "What is the total quarterly revenue across departments?",
            "Calculate compound interest: $10,000 at 5% for 3 years",
            "Find all Machine Learning products and their average price",
            "Which department has the highest growth rate?",
        ]
        for i, sample in enumerate(samples):
            with sample_cols[i % 2]:
                if st.button(f"📌 {sample[:50]}...", key=f"sample_{i}", use_container_width=True):
                    st.session_state.chat_history.append({"role": "user", "content": sample})
                    try:
                        result = run_agent(sample)
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": result["final_answer"],
                        })
                        st.session_state.step_trace = result.get("step_history", [])
                        st.session_state.tool_usage = [
                            s for s in result.get("step_history", [])
                            if (s.tool_used if isinstance(s, StepRecord) else s.get("tool_used"))
                        ]
                        st.session_state.memory_stats = result.get("memory_stats", {})
                        st.session_state.total_goals_processed += 1
                        st.session_state.total_steps_executed += result.get("iteration_count", 0)
                        st.session_state.total_tools_used += len(st.session_state.tool_usage)
                    except Exception as e:
                        st.error(f"❌ {e}")
                    st.rerun()

    with panel_col:
        # Tabbed panels
        tab1, tab2, tab3 = st.tabs(["📋 Step Trace", "🔧 Tools", "🧠 Memory"])

        with tab1:
            if st.session_state.step_trace:
                for step in st.session_state.step_trace:
                    if isinstance(step, StepRecord):
                        step_num = step.step_number
                        node = step.node_name
                        action = step.action
                        tool = step.tool_used
                        status = step.validation_status or "done"
                        output = step.tool_output
                    else:
                        step_num = step.get("step_number", "?")
                        node = step.get("node_name", "")
                        action = step.get("action", "")
                        tool = step.get("tool_used")
                        status = step.get("validation_status", "done")
                        output = step.get("tool_output")

                    css_class = "tool-step" if tool else "step-card"
                    if status == "invalid":
                        css_class = "error-step"

                    st.markdown(f"""
                    <div class="step-card {css_class}">
                        <span class="step-number">{step_num}</span>
                        <strong>{action[:60]}</strong>
                        {'<span class="tool-badge">' + tool + '</span>' if tool else ''}
                        <br><small style="color: #6c757d;">Status: {status}</small>
                    </div>
                    """, unsafe_allow_html=True)

                    if output:
                        with st.expander(f"Output (Step {step_num})", expanded=False):
                            st.text(str(output)[:500])
            else:
                st.info("Run a goal to see the execution trace.")

        with tab2:
            if st.session_state.tool_usage:
                # Tool usage summary
                tool_counts: dict[str, int] = {}
                for step in st.session_state.tool_usage:
                    name = step.tool_used if isinstance(step, StepRecord) else step.get("tool_used", "unknown")
                    tool_counts[name] = tool_counts.get(name, 0) + 1

                for tool_name, count in tool_counts.items():
                    st.markdown(f"""
                    <div class="sidebar-section">
                        <span class="tool-badge">{tool_name}</span>
                        <strong style="margin-left: 8px;">×{count}</strong>
                    </div>
                    """, unsafe_allow_html=True)

                # Available tools
                st.markdown("---")
                st.markdown("**Available Tools:**")
                try:
                    registry = get_tool_registry()
                    for tool_def in registry.list_tools():
                        with st.expander(f"🔧 {tool_def.name}"):
                            st.write(tool_def.description)
                            if tool_def.examples:
                                st.markdown("**Examples:**")
                                for ex in tool_def.examples:
                                    st.markdown(f"- {ex}")
                except Exception:
                    st.info("Tool registry not initialized yet.")
            else:
                st.info("No tools used yet. Run a goal that requires tools.")

        with tab3:
            stats = st.session_state.memory_stats
            if stats:
                mem_cols = st.columns(2)
                with mem_cols[0]:
                    st.metric("Messages Processed", stats.get("total_messages_processed", 0))
                    st.metric("Summaries Generated", stats.get("total_summaries_generated", 0))
                with mem_cols[1]:
                    st.metric("Tokens Saved", f"{stats.get('total_tokens_saved', 0):,}")
                    st.metric("Summary Tokens", f"{stats.get('current_summary_tokens', 0):,}")
            else:
                st.info("Memory statistics will appear after conversation summarization kicks in.")


# ---------------------------------------------------------------------------
# Page: Benchmarks
# ---------------------------------------------------------------------------

def render_benchmark_page():
    """Render the benchmark results page."""
    st.markdown("""
    <div class="main-header">
        <h1>📈 Benchmark Results</h1>
        <p>LangGraph Multi-Tool Agent vs. Baseline ReAct Agent</p>
    </div>
    """, unsafe_allow_html=True)

    # Check for existing results
    results_path = PROJECT_ROOT / "outputs" / "evaluation_results.csv"
    report_path = PROJECT_ROOT / "outputs" / "evaluation_report.md"

    if results_path.exists():
        import pandas as pd

        df = pd.read_csv(results_path)

        # Split by agent
        lg_df = df[df["agent"] == "langgraph"]
        bl_df = df[df["agent"] == "react_baseline"]

        # Aggregate metrics
        st.subheader("📊 Aggregate Comparison")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "LangGraph Avg Quality",
                f"{lg_df['quality_score'].mean():.0%}",
                delta=f"{(lg_df['quality_score'].mean() - bl_df['quality_score'].mean()):+.0%} vs baseline"
            )
        with col2:
            st.metric(
                "LangGraph Tool Accuracy",
                f"{lg_df['tool_accuracy'].mean():.0%}",
                delta=f"{(lg_df['tool_accuracy'].mean() - bl_df['tool_accuracy'].mean()):+.0%} vs baseline"
            )
        with col3:
            st.metric(
                "LangGraph Avg Latency",
                f"{lg_df['latency_seconds'].mean():.1f}s",
            )

        st.divider()

        # Detailed table
        st.subheader("📋 Per-Task Results")
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Charts
        st.subheader("📉 Quality Score Comparison")
        import plotly.express as px

        fig = px.bar(
            df,
            x="task_id",
            y="quality_score",
            color="agent",
            barmode="group",
            color_discrete_map={"langgraph": "#667eea", "react_baseline": "#f5a623"},
            labels={"quality_score": "Quality Score", "task_id": "Task"},
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter"),
        )
        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("No benchmark results found. Run the evaluation first:")
        st.code("python -m app.evals.run_eval", language="bash")
        st.markdown("Or for a quick smoke test:")
        st.code("python -m app.evals.run_eval --smoke", language="bash")

    # Show report if exists
    if report_path.exists():
        st.divider()
        st.subheader("📄 Full Evaluation Report")
        with open(report_path) as f:
            st.markdown(f.read())


# ---------------------------------------------------------------------------
# Page: Architecture
# ---------------------------------------------------------------------------

def render_architecture_page():
    """Render the architecture diagram page."""
    st.markdown("""
    <div class="main-header">
        <h1>🏗️ Architecture</h1>
        <p>LangGraph Workflow — Multi-Tool Autonomous Agent</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
```mermaid
graph TD
    A[🎯 Input Preprocessor] --> B[📋 Planner]
    B --> C{Tools Needed?}
    C -->|Yes| D[🔀 Tool Router]
    C -->|No| H[💬 Response Generator]

    D --> E1[🔍 Web Search]
    D --> E2[🧮 Calculator]
    D --> E3[📊 Structured Data]

    E1 --> F[✅ Tool Validator]
    E2 --> F
    E3 --> F

    F --> G{Valid?}
    G -->|Yes| I[🧠 Memory Summarizer]
    G -->|No, Retry| D
    G -->|No, Replan| B

    I --> J{Continue?}
    J -->|Yes| D
    J -->|No| H

    H --> K[🏁 END]

    style A fill:#667eea,color:#fff,stroke:none
    style B fill:#764ba2,color:#fff,stroke:none
    style D fill:#f5a623,color:#fff,stroke:none
    style E1 fill:#28a745,color:#fff,stroke:none
    style E2 fill:#28a745,color:#fff,stroke:none
    style E3 fill:#28a745,color:#fff,stroke:none
    style F fill:#17a2b8,color:#fff,stroke:none
    style H fill:#6f42c1,color:#fff,stroke:none
    style I fill:#20c997,color:#fff,stroke:none
    style K fill:#dc3545,color:#fff,stroke:none
```
    """)

    st.divider()

    st.subheader("🔧 Tool Registry")
    try:
        registry = get_tool_registry()
        for tool_def in registry.list_tools():
            with st.expander(f"🔧 {tool_def.name}", expanded=True):
                st.write(tool_def.description)
                st.json(tool_def.parameters_schema)
                if tool_def.examples:
                    st.markdown("**Example queries:**")
                    for ex in tool_def.examples:
                        st.markdown(f"- {ex}")
    except Exception:
        st.info("Tool registry will be shown after first agent run.")

    st.divider()

    st.subheader("📦 State Model")
    st.markdown("""
The `AgentState` carries all context through the graph:

| Field | Type | Description |
|-------|------|-------------|
| `user_goal` | `str` | The user's natural language goal |
| `messages` | `list[BaseMessage]` | Full conversation history |
| `current_plan` | `list[PlanStep]` | Decomposed execution plan |
| `current_step` | `int` | Current step index |
| `step_history` | `list[StepRecord]` | Executed step log |
| `selected_tool` | `str?` | Tool chosen by router |
| `tool_input/output` | `str?` | Tool I/O |
| `validation_status` | `str?` | `valid` / `invalid` / `retry` |
| `memory_summary` | `str` | Compressed older context |
| `final_answer` | `str?` | Generated response |
| `iteration_count` | `int` | Loop protection counter |
| `token_usage` | `TokenUsage` | Token tracking |
    """)


# ---------------------------------------------------------------------------
# Main navigation
# ---------------------------------------------------------------------------

# Sidebar navigation
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0;">
        <h2 style="margin: 0;">🤖</h2>
        <h3 style="margin: 0.25rem 0; font-weight: 600;">AI Agent</h3>
        <p style="margin: 0; font-size: 0.8rem; color: #6c757d;">v1.0.0</p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "Navigate",
        ["💬 Chat", "📈 Benchmarks", "🏗️ Architecture"],
        label_visibility="collapsed",
    )

    st.divider()

    # Status indicator — provider-aware
    from app.config import get_provider_info
    provider_info = get_provider_info()

    if provider_info["has_api_key"]:
        st.markdown(
            f'<p><span class="status-dot status-active"></span> {provider_info["display_name"]}</p>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<p><span class="status-dot status-error"></span> {provider_info["provider"].capitalize()} Not Configured</p>',
            unsafe_allow_html=True,
        )
        if provider_info["provider"] == "groq":
            st.warning("Set `GROQ_API_KEY` in `.env` to enable the agent.")
        else:
            st.warning("Set `OPENAI_API_KEY` in `.env` to enable the agent.")

    # Quick actions
    st.markdown("---")
    st.markdown("**Quick Actions**")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.step_trace = []
        st.session_state.tool_usage = []
        st.session_state.memory_stats = {}
        st.rerun()

    st.markdown("---")
    st.markdown(
        "<p style='font-size: 0.75rem; color: #6c757d; text-align: center;'>"
        "Built with LangChain + LangGraph<br>"
        "© 2026 Multi-Tool AI Agent</p>",
        unsafe_allow_html=True,
    )


# Render selected page
if "Chat" in page:
    render_chat_page()
elif "Benchmarks" in page:
    render_benchmark_page()
elif "Architecture" in page:
    render_architecture_page()
