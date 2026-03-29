import os
from dataclasses import dataclass
from pathlib import Path
from typing import List
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.runnables import chain
from langchain_core.messages import ToolCall, AIMessage

import chromadb
import chromadb.utils.embedding_functions as embedding_functions
from dotenv import load_dotenv

load_dotenv()

MODEL = "gpt-4o-mini"

llm = ChatOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    model=MODEL,
)

DISTANCES = {
    "Earth": 1,
    "Mars": 1.5,
    "Jupiter": 5.2,
    "Pluto": 39.5
}

REVOLUTIONS = {
    "Earth": 1,
    "Mars": 1.88,
    "Jupiter": 11.86,
    "Pluto": 248
}

chroma_client = chromadb.Client()

collection = chroma_client.get_or_create_collection(
    name="planets",
    embedding_function=embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.getenv("OPENAI_API_KEY"),
        api_base=os.getenv("OPENAI_BASE_URL"),
        model_name="text-embedding-ada-002"
    )
)


@dataclass
class Doc:
    id: str
    content: str


def store_docs(path: str):
    docs: List[Doc] = []
    entries = os.scandir(path)
    for entry in entries:
        if entry.is_file():
            with open(file=entry.path, mode="r", encoding="utf-8") as f:
                docs.append(Doc(
                    id=Path(f.name).stem,
                    content=f.read()
                ))

    collection.add(
        ids=[d.id for d in docs],
        documents=[d.content for d in docs]
    )


def query_db(query: str) -> str:
    results = collection.query(
        query_texts=query,
        n_results=1
    )
    return results.get("documents")[0][0]


@tool("PlanetDistanceSun")
def planet_distance_sun(planet: str) -> str:
    """This tool returns the approximate distance from the Sun for a planet

    Args:
        planet (str): Name

    Returns:
        str: Distance from Sun in Astronomical Units (AU)
    """
    if planet in DISTANCES:
        return f"{planet} is approximately {DISTANCES[planet]} AU from the Sun.\n"
    return f"Information about the distance of {planet} from the Sun is not available in this tool.\n"


@tool("PlanetRevolutionPeriod")
def planet_revolution_period(planet: str) -> str:
    """This tool returns the approximate revolution period around the Sun for a planet

    Args:
        planet (str): Name

    Returns:
        str: Revolution period around the Sun in Earth years
    """
    if planet in REVOLUTIONS:
        return f"{planet} takes approximately {REVOLUTIONS[planet]} Earth year{'' if REVOLUTIONS[planet] == 1 else 's'} to revolve around the Sun.\n"
    return f"Information about the revolution period of {planet} is not available in this tool.\n"


@tool("PlanetGeneralInfo")
def planet_general_info(planet: str) -> str:
    """This tool handles general planet queries

    Args:
        planet (str): Name

    Returns:
        str: General information about planet
    """
    return query_db(planet)


TOOL_LIST = [planet_distance_sun, planet_revolution_period, planet_general_info]
TOOL_LOOKUP = {t.name: t for t in TOOL_LIST}


@chain
def execute_tool(ai_message: AIMessage):
    selected_tool = ai_message.tool_calls[0]
    tool_name = selected_tool.get("name")
    if tool_name in TOOL_LOOKUP:
        print(TOOL_LOOKUP[tool_name].invoke(selected_tool).content)
    else:
        print(f"Unknown tool call: {tool_name}")


def main():
    store_docs("planets")
    llm_with_tools = llm.bind_tools(TOOL_LIST)

    prompt = ChatPromptTemplate(["""
    Respond to the user's query, using the most appropriate tool.
    Query:
    {query}
    """])
    llm_chain = prompt | llm_with_tools | execute_tool

    try:
        llm_chain.invoke({"query": input().title()})
        print(llm_chain)
    except Exception as e:
        print(f"Failed to retrieve response from LLM: {e}")


if __name__ == "__main__":
    main()