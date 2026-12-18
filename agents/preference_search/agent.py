"""Preference and Search Agent: turns a movie request into structured search preferences."""

import os
from datetime import date

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from db.movie_index import genre_names

load_dotenv()
MODEL = os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini")
client = OpenAI()

PROMPT = """You extract structured movie preferences from the user's message.

Rules:
- genres: use only names from this list: {genres}. Map the user's words onto it, for example sci-fi to Science Fiction, romantic to Romance, animated to Animation, psychological thriller to Thriller.
- year_min / year_max: convert relative time ("last ten years", "the 2010s", "recent") into years. Today is {today}.
- min_runtime / max_runtime: convert "over two hours", "under 100 minutes" or "between 90 and 120 minutes" into minutes.
- director: the director's full name, if one is named.
- cast: full names of actors the user names.
- similar_to: movie titles the user wants something like.
- Leave a field null when the message does not mention it. Do not invent preferences."""


class MoviePreference(BaseModel):
    genres: list[str] | None = Field(default=None, description="Preferred genres, from the catalog's genre list")
    year_min: int | None = Field(default=None, description="Minimum release year")
    year_max: int | None = Field(default=None, description="Maximum release year")
    min_runtime: int | None = Field(default=None, description="Minimum runtime in minutes")
    max_runtime: int | None = Field(default=None, description="Maximum runtime in minutes")
    director: str | None = Field(default=None, description="Preferred director")
    cast: list[str] | None = Field(default=None, description="Preferred cast members")
    similar_to: list[str] | None = Field(default=None, description="Reference movie titles")


def extract_preferences(user_message: str) -> MoviePreference | None:
    """Extract structured movie preferences from a natural language request. None if the reply does not validate."""
    system = PROMPT.format(genres=", ".join(sorted(genre_names().values())), today=date.today().isoformat())
    try:
        response = client.chat.completions.parse(
            model=MODEL,
            response_format=MoviePreference,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user_message}],
            temperature=0,
        )
    except ValidationError:
        return None
    return response.choices[0].message.parsed
