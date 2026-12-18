# Recommendation and Explanation Agent (Larry)
# Takes the user's request plus the movies the search step found, and returns up to 5 picks,
# each with a short reason. Same pattern as M03 Lab 2 (JSON mode + Pydantic) and M10 Lab 2 (LLM-as-judge).

import json
import os

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

load_dotenv()
MODEL = os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini")
client = OpenAI()

PROMPT = (
    "You are a movie recommender. First decide whether the user is asking for a movie to watch. "
    "If they ask anything else (math, finance or other advice, personal data), return no picks, "
    "even when a candidate's title or plot matches their words. If they ask for a movie that does not exist, "
    "return no picks. Otherwise, from the candidate list, pick up to 5 movies that truly fit "
    "the user's request, and skip ones that only share a word with it. Base each reason only on the "
    "movie details shown, and do not claim a genre or fact they do not list. If none fit, return an empty list. "
    'Return JSON: {"picks": [{"tmdb_id": <id>, "reason": "<short>"}]}'
)


class Pick(BaseModel):
    tmdb_id: int
    reason: str


class Recommendation(BaseModel):
    picks: list[Pick]


def details(movie: dict) -> str:
    """Year, runtime and genres from the catalog, skipping any that are missing."""
    parts = [
        f"{movie['year']:.0f}" if pd.notna(movie["year"]) else "",
        f"{movie['runtime']:.0f} min" if pd.notna(movie["runtime"]) else "",
        ", ".join(movie["genres"]) if isinstance(movie["genres"], list) else "",
    ]
    return ", ".join(p for p in parts if p)


def recommend(request, candidates):
    """candidates: the DataFrame search() returns. Returns a list of Pick."""
    movie_list = "\n".join(
        f"[{m['tmdb_id']}] {m['title']} ({details(m)}): {m['overview']}"
        for m in candidates.to_dict("records")
    )
    r = client.chat.completions.create(
        model=MODEL,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": f"Request: {request}\n\nCandidates:\n{movie_list}"},
        ],
        temperature=0,
    )
    try:
        rec = Recommendation(**json.loads(r.choices[0].message.content))
    except (json.JSONDecodeError, ValidationError, TypeError):
        return []
    real_ids = candidates["tmdb_id"].tolist()
    return list({p.tmdb_id: p for p in rec.picks if p.tmdb_id in real_ids}.values())[:5]


def to_chat_message(picks, candidates):
    """Turn the picks into the chat reply, with each movie's real title and details."""
    if not picks:
        return (
            "I can only help with movie recommendations, and I can't find a movie that fits that. "
            "Try describing a genre, mood, era, or a movie you liked."
        )
    movies = candidates.set_index("tmdb_id").to_dict("index")
    return "\n\n".join(f"**{movies[p.tmdb_id]['title']}** ({details(movies[p.tmdb_id])}): {p.reason}" for p in picks)
