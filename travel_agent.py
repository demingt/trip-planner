from dotenv import load_dotenv
import os
import streamlit as st
import asyncio
from agents import Runner, Agent, WebSearchTool, trace, AsyncOpenAI, OpenAIChatCompletionsModel, function_tool
from tavily import TavilyClient

# run this script with `streamlit run simple_chat.py`

load_dotenv()
openRouter_api_key = os.environ.get("OPENROUTER_API_KEY")
gemini_api_key = os.environ.get("GEMINI_API_KEY")
tavily_api_key = os.environ.get("TAVILY_API_KEY")
tavily_client = TavilyClient(api_key=tavily_api_key) if tavily_api_key else None

if not openRouter_api_key:
    raise ValueError("OPENROUTER_API_KEY is not set in the environment variables")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not set in the environment variables")

st.title("Travel Planner ✈️")
st.write("Plan your perfect trip with our AI-powered travel agent! Provide your destination, number of days, budget, and any special preferences, and let our travel agent create a customized itinerary for you.")

client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)


# ---- Tavily Search Tool (limited usage) ----
@function_tool
def search_web(query: str) -> str:
    """Search the web for current travel information. Use sparingly - only for essential real-time info like current events, recent openings, or travel advisories."""
    if not tavily_client:
        return "Web search unavailable - TAVILY_API_KEY not set."
    try:
        response = tavily_client.search(query=query, max_results=3)
        results = []
        for r in response.get("results", []):
            results.append(f"- {r.get('title', 'No title')}: {r.get('content', '')[:200]}")
        return "\n".join(results) if results else "No results found."
    except Exception as e:
        return f"Search error: {str(e)}"

planner_agent = Agent(
    name="Planner Agent",
    model=OpenAIChatCompletionsModel(
        model="gemini-2.5-flash-lite",
        openai_client=client
    ),
    handoff_description="Tour planning specialist",
    instructions=("""
    Provide assistance to day-to-day itenery queries.
    Explain the main attraction for each day and the purpose of going to each attraction.
    """),
    tools=[search_web]
)
budget_agent = Agent(
    name="Budget Agent",
    model=OpenAIChatCompletionsModel(
        model="gemini-2.5-flash-lite",
        openai_client=client
    ),
    handoff_description="Budget planning specialist",
    instructions="Provide assistance to budget queries. Provide the cost to each item, such as entry price and estimate travel cost for the day.",
    tools=[search_web]
)
local_guide_agent = Agent(
    name="Local Guide Agent",
    model=OpenAIChatCompletionsModel(
        model="gemini-2.5-flash-lite",
        openai_client=client
    ),
    handoff_description="Local guide planning specialist",
    instructions=("""
    Provide assistance to recommendation queries.
    This should include tips and recommendations to allow foreigners ecperience local cultures.
    """),
    tools=[search_web]
)

travel_agent = Agent(
    name="Travel Agent",
    model=OpenAIChatCompletionsModel(
        model="gemini-2.5-flash-lite",
        openai_client=client
    ),
    instructions=("""
    Provide assistance to travel itenery queries.

    Do this in sequence:
     1. Use the planner_agent to come up with day to day itenery.
     2. If a budget or amount is given, use the budget_agent.
     3. If recommendations are required, use the local_guide_agent.

    After using the tools, You MUST always respond to the user with a final message.
    Never end the conversation with tool calls.

    If additional information is needed, do not request it from the user - make reasonable assumptions.

    The final response must include:
    1. Each day's attractions, accommodations, and costs
    2. Daily cost breakdown
    3. Food recommendations
    4. Overall trip cost
    """),
    tools=[
    planner_agent.as_tool(
        tool_name="planner_agent",
        tool_description=planner_agent.handoff_description,
    ),
    budget_agent.as_tool(
        tool_name="budget_agent",
        tool_description=budget_agent.handoff_description,
    ),
    local_guide_agent.as_tool(
        tool_name="local_guide_agent",
        tool_description=local_guide_agent.handoff_description,
    ),
    ]
)


if "reset_pressed" in st.session_state and st.session_state.reset_pressed:
    st.session_state.destination = ""
    st.session_state.dayCount = ""
    st.session_state.budget = ""
    st.session_state.special_preferences = ""
    st.session_state.historical = ""
    st.session_state.reset_pressed = False

with st.expander("Trip Details", expanded=True):
    with st.form(key="user_input", clear_on_submit=False, enter_to_submit=False):
        with st.container():
            with trace("Travel Agent Input"):
                destination = st.text_input("Destination:", key="destination")
                dayCount = st.text_input("Number of Days:", key="dayCount")
                budget = st.text_input("Budget:", key="budget")
                special_preferences = st.text_input("Special Preferences:", key="special_preferences")

        with st.container(horizontal=True, width="stretch"):
            submit_button = st.form_submit_button(label="Generate")
            reset_button = st.form_submit_button(label="New Chat")

if reset_button:
    st.session_state.reset_pressed = True
    st.rerun()

if submit_button and destination and dayCount and budget:

    with st.spinner("Baking an exciting plan..."):
        with trace("Travel Agent Run"):
            if special_preferences:
                result = Runner.run_sync(
                    travel_agent,
                    f"Plan a {dayCount}-day trip to {destination} under ${budget} with recommendations to: {special_preferences}"
                )
            else:
                result = Runner.run_sync(
                    travel_agent,
                    f"Plan a {dayCount}-day trip to {destination} under ${budget}"
                )
        st.markdown(result.final_output)

