"""Preference and Search Agent for the movie recommendation system."""

import os
from pathlib import Path
from typing import Optional

import chromadb
from fastembed import TextEmbedding
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from pydantic import BaseModel, Field
from openai import OpenAI

from dotenv import load_dotenv

load_dotenv()
# ---------------------------------------------------------------------------
# Structured preferences
# ---------------------------------------------------------------------------


class MoviePreference(BaseModel):
    genres: Optional[list[str]] = Field(
        default=None, description="List of preferred movie genres"
    )
    mood_keywords: Optional[list[str]] = Field(
        default=None, description="Mood or vibe keywords"
    )
    year_min: Optional[int] = Field(default=None, description="Minimum release year")
    year_max: Optional[int] = Field(default=None, description="Maximum release year")
    max_runtime: Optional[int] = Field(
        default=None, description="Maximum runtime in minutes"
    )
    director: Optional[str] = Field(default=None, description="Preferred director")
    cast: Optional[list[str]] = Field(
        default=None, description="Preferred cast members"
    )
    similar_to: Optional[list[str]] = Field(
        default=None, description="Reference movie titles"
    )
    exclude_sequels: Optional[bool] = Field(
        default=False, description="Whether to exclude sequels"
    )


# ---------------------------------------------------------------------------
# Clients and index
# ---------------------------------------------------------------------------

openai_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENAI_API_KEY"),
)

INDEX_DIR = Path(__file__).resolve().parents[2] / "data" / "chroma"
COLLECTION_NAME = "movies"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

embedder = TextEmbedding(EMBED_MODEL)
chroma_client = chromadb.PersistentClient(path=str(INDEX_DIR))
collection = chroma_client.get_collection(name=COLLECTION_NAME)

# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def extract_preferences(user_message: str) -> MoviePreference | None:
    """Extract structured movie preferences from a natural language request."""
    response = openai_client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You extract structured movie preferences from the user's message. "
                    "Return ONLY a valid JSON object matching the MoviePreference schema. "
                    "No markdown, no extra text.\n\n"
                    "Rules:\n"
                    "- genres: list any genres mentioned (sci-fi, thriller, comedy, etc.)\n"
                    "- mood_keywords: extract vibe/mood phrases (funny but smart, dark, exciting, etc.)\n"
                    "- year_min / year_max: convert relative time ('last ten years', '2010s', 'recent') into numbers. "
                    "For 'last ten years' use year_min = current_year - 10.\n"
                    "- max_runtime: convert 'under two hours' or 'under 100 minutes' into an integer (minutes).\n"
                    "- director: extract if a director is named.\n"
                    "- similar_to: extract movie titles the user wants something like.\n"
                    "- exclude_sequels: set to true if the user says 'not a sequel', 'no sequels', etc.\n"
                    "- Leave a field null only if it is truly not mentioned.\n"
                    "- Do not invent preferences that are not in the message."
                ),
            },
            {
                "role": "user",
                "content": user_message,
            },
        ],
        temperature=0.1,
        max_tokens=400,
    )

    raw = response.choices[0].message.content.strip()

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        return MoviePreference.model_validate_json(raw)
    except Exception as e:
        print(f"Error parsing JSON: {e}")
        print(f"Raw response was:\n{raw}")
        return None


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def embedding_search(query: str, k: int = 10) -> list[dict]:
    """Search the movie index and return top-k matches with metadata."""
    prefixed_query = QUERY_PREFIX + query

    query_embedding = list(embedder.embed([prefixed_query]))[0]

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=k,
    )

    movies = []
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        movies.append(
            {
                "id": results["ids"][0][i],
                "title": meta.get("title"),
                "year": meta.get("year"),
                "genres": meta.get("genres"),
                "runtime": meta.get("runtime"),
                "director": meta.get("director"),
                "overview": meta.get("overview", "")[:300],
                "weighted_rating": meta.get("weighted_rating"),
                "distance": (
                    results["distances"][0][i] if results.get("distances") else None
                ),
            }
        )
    return movies


@tool
def embedding_search_tool(query: str, k: int = 10) -> list[dict]:
    """Search the movie index using semantic similarity.
    Use this for vibe, mood, genre, or 'similar to X' requests."""
    return embedding_search(query, k=k)


@tool
def lookup_movie_by_title(title: str) -> dict | None:
    """Look up a specific movie by title and return its metadata.
    Use this when the user mentions a reference movie (e.g. 'like Knives Out')."""
    results = collection.get(
        where={"title": {"$eq": title}},
        limit=1,
    )

    if not results["ids"]:
        return None

    meta = results["metadatas"][0]
    return {
        "id": results["ids"][0],
        "title": meta.get("title"),
        "year": meta.get("year"),
        "genres": meta.get("genres"),
        "runtime": meta.get("runtime"),
        "director": meta.get("director"),
        "overview": meta.get("overview", ""),
        "weighted_rating": meta.get("weighted_rating"),
    }


@tool
def sql_hard_filters_tool(
    year_min: int | None = None,
    year_max: int | None = None,
    max_runtime: int | None = None,
    director: str | None = None,
    genres: list[str] | None = None,
) -> list[dict]:
    """Apply hard filters (year, runtime, director, genre).
    Currently a stub — returns empty list until the SQL layer is built."""
    return []


@tool
def cf_similar_tool(movie_ids: list[str], k: int = 10) -> list[dict]:
    """Return movies that are similar according to precomputed collaborative filtering
    (item-item similarity from MovieLens ratings).

    Currently a stub — returns an empty list until the CF matrix is built.
    Use this when you want popularity-aware or rating-based similarity
    in addition to embedding search.
    """
    return []


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


def build_preference_search_agent():
    llm = ChatOpenAI(
        model="openai/gpt-4o-mini",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0,
    )
    tools = [
        embedding_search_tool,
        lookup_movie_by_title,
        sql_hard_filters_tool,
        cf_similar_tool,
    ]
    system_prompt = """You are a movie preference and search agent.

Given a user request:
1. Extract the key preferences.
2. If the user mentions a reference movie ("like Knives Out"):
   - First call lookup_movie_by_title.
   - Then call embedding_search_tool using a query built from that movie's overview/genres plus the user's mood.
3. You may also call cf_similar_tool if you have movie IDs and want rating-based similarity (currently a stub).
4. If there are hard constraints, you may call sql_hard_filters_tool.
5. Always finish with embedding_search_tool.
6. Return the extracted preferences and the final candidate list.
"""
    return create_agent(llm, tools, system_prompt=system_prompt)


# ---------------------------------------------------------------------------
# Sequel filter + convenience runner
# ---------------------------------------------------------------------------


def filter_sequels(
    candidates: list[dict], prefs: MoviePreference, reference_title: str | None = None
) -> list[dict]:
    """Remove sequels or same-collection movies when the user requested it."""
    if not prefs.exclude_sequels:
        return candidates

    filtered = []
    ref_lower = (reference_title or "").lower()

    for movie in candidates:
        title = (movie.get("title") or "").lower()
        if ref_lower and (ref_lower in title or title in ref_lower):
            continue
        filtered.append(movie)

    return filtered


def run_preference_search(user_message: str) -> dict:
    """Convenience runner that extracts preferences, searches, and filters sequels."""
    prefs = extract_preferences(user_message)
    if prefs is None:
        return {"error": "Could not extract preferences", "candidates": []}

    query_parts = []
    if prefs.similar_to:
        query_parts.extend(prefs.similar_to)
    if prefs.mood_keywords:
        query_parts.extend(prefs.mood_keywords)
    if prefs.genres:
        query_parts.extend(prefs.genres)

    search_query = " ".join(query_parts) if query_parts else user_message
    candidates = embedding_search(search_query, k=15)

    reference = prefs.similar_to[0] if prefs.similar_to else None
    filtered = filter_sequels(candidates, prefs, reference)

    return {
        "preferences": prefs.model_dump(),
        "candidates": filtered[:10],
        "search_query": search_query,
    }
