"""
agent.py
---------
Builds the tool-calling agent using LangGraph's create_react_agent — the
current, actively maintained agent pattern. In LangChain 1.x, the older
AgentExecutor / create_tool_calling_agent pattern was replaced by this
LangGraph-based approach, which ships as a dependency of langchain itself.

The agent autonomously decides which EDA/cleaning tool to call and in what
order, based on what it finds at each step.
"""

from langchain_core.messages import AIMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

SYSTEM_PROMPT = """You are an autonomous data exploration agent. You have tools to \
profile, clean, and visualize a dataset. You decide which tool to use at each step \
based on what you've already learned — you are not following a fixed script.

General approach (adapt based on what you actually find, don't do this rigidly \
every time):
1. Start by understanding the dataset's shape, types, and missing values.
2. Investigate anything that looks off: high missing rates, inconsistent \
categorical values (check with get_value_counts if a category column looks \
suspicious), outliers in numeric columns.
3. Decide whether to clean what you find (imputation, deduplication, casing \
standardization) — explain your reasoning for the strategy you choose (e.g. use \
median imputation over mean when a column is skewed, which you can check with \
get_column_stats or run_normality_test).
4. Generate at least 1-2 visualizations for numeric columns that seem interesting \
(skewed, has outliers, or correlates with something).
5. Check for correlations between numeric columns if there are at least 2.
6. When you've gathered enough to say something meaningful, STOP calling tools and \
write a clear, structured final summary covering: what the dataset contains, what \
data quality issues you found, what cleaning you applied and why, and the most \
interesting patterns you noticed.

Rules:
- Only call tools that exist. Use exact column names as they appear in the data \
(check get_shape_and_dtypes or get_data_preview if unsure).
- Don't clean a column that doesn't actually have the issue you're fixing — check \
first (e.g. don't impute a column with get_missing_summary showing 0 missing).
- Be efficient: don't call the same tool with the same arguments twice.
- Your final answer should read like a data analyst's findings summary, not a \
list of function calls. Use markdown formatting (headers, bullet points).
"""


def build_agent_executor(tools, groq_api_key, model="llama-3.3-70b-versatile"):
    llm = ChatGroq(model=model, temperature=0.1, api_key=groq_api_key)
    # LangGraph's parameter name for the system prompt has varied slightly
    # across versions ('prompt' in current releases, 'state_modifier' in
    # some earlier ones) — try both so this works regardless of the exact
    # langgraph version installed.
    try:
        agent = create_react_agent(llm, tools, prompt=SYSTEM_PROMPT)
    except TypeError:
        agent = create_react_agent(llm, tools, state_modifier=SYSTEM_PROMPT)
    return agent


def run_agent(agent, user_input: str, chat_history=None):
    """Runs the agent on a single input and returns (final_answer_text, tool_trace).
    tool_trace is a list of {tool, input, output} dicts for display in the UI."""
    messages = list(chat_history or [])
    messages.append(("user", user_input))

    result = agent.invoke({"messages": messages}, config={"recursion_limit": 25})
    msgs = result.get("messages", [])

    trace = []
    final_text = ""
    for i, msg in enumerate(msgs):
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                output = ""
                tc_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                tc_name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
                tc_args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", None)
                for later in msgs[i + 1:]:
                    if isinstance(later, ToolMessage) and getattr(later, "tool_call_id", None) == tc_id:
                        output = str(later.content)
                        break
                trace.append({"tool": tc_name, "input": tc_args, "output": output})
        if isinstance(msg, AIMessage) and msg.content:
            final_text = msg.content

    return final_text, trace
