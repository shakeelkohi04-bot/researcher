"""The AI research agent: one LLM, one search tool, one agent, one task."""

from datetime import date

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool
from ddgs import DDGS


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web with DuckDuckGo. Input is a short search query."""
    try:
        results = DDGS().text(query, max_results=5)
    except Exception as error:
        return f"Search failed: {error}. Try a different, shorter query."

    if not results:
        return "No results found. Try a different query."

    # Keep the text short so we stay within Groq's free token limit
    return "\n\n".join(
        f"Title: {r.get('title', '')}\n"
        f"Link: {r.get('href', '')}\n"
        f"Summary: {r.get('body', '')[:300]}"
        for r in results
    )


def run_research(topic: str, api_key: str) -> str:
    """Research a topic and return a report in Markdown."""
    llm = LLM(
        model="groq/openai/gpt-oss-120b",  # "groq/" tells CrewAI to use Groq
        api_key=api_key,
        temperature=0.3,
        max_tokens=3000,
        reasoning_effort="low",
        num_retries=3,  # retry if Groq says we are going too fast
    )

    researcher = Agent(
        role="Research Analyst",
        goal="Research a topic and write an accurate, easy-to-read report",
        backstory=(
            "You are a careful researcher. You rely on what you find in search "
            "results and never invent facts or links."
        ),
        tools=[web_search],
        llm=llm,
        max_iter=4,  # stops the agent from searching forever
        verbose=True,  # shows the agent's steps in the Streamlit logs
    )

    report_task = Task(
        description=(
            "Today's date is {today}. Research this topic: {topic}\n"
            "Use the web_search tool 2 or 3 times with different queries, "
            "then write the report."
        ),
        expected_output=(
            "A Markdown report of about 500 to 700 words with these headings: "
            "Title, Introduction, Key Findings, Challenges, Conclusion, Sources. "
            "Under Sources, list only links that appeared in the search results."
        ),
        agent=researcher,
    )

    crew = Crew(
        agents=[researcher],
        tasks=[report_task],
        process=Process.sequential,
        tracing=False,
    )

    result = crew.kickoff(inputs={"topic": topic, "today": date.today().isoformat()})
    return result.raw
