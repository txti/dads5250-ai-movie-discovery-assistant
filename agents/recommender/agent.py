import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import START, MessagesState, StateGraph

from agents.preference_search import MoviePreference, extract_preferences
from agents.recommender.recommend import recommend, to_chat_message
from db.movie_index import find_movie, genre_names, search

RELAXED_NOTE = "Nothing matched every filter, so these picks ignore some of them.\n\n"


class State(MessagesState):
    request: str
    prefs: MoviePreference | None
    candidates: pd.DataFrame
    note: str


def filters(prefs: MoviePreference | None) -> dict:
    if prefs is None:
        return {}
    names = genre_names()
    genres = [names[g.lower()] for g in prefs.genres or [] if g.lower() in names]
    found = {
        "genres": genres, "year_min": prefs.year_min, "year_max": prefs.year_max,
        "runtime_min": prefs.min_runtime, "runtime_max": prefs.max_runtime,
        "director": prefs.director, "cast": prefs.cast,
    }
    return {k: v for k, v in found.items() if v}


def understand(state: State) -> dict:
    # joins every user turn so follow-ups like "something shorter" keep earlier constraints
    request = " ".join(m.text for m in state["messages"] if m.type == "human")
    return {"request": request, "prefs": extract_preferences(request)}


def retrieve(state: State) -> dict:
    prefs = state["prefs"]
    like = [i for t in (prefs.similar_to if prefs else None) or [] if (i := find_movie(t)) is not None]
    hits = search(state["request"], like=like, **filters(prefs))
    if not hits.empty:
        return {"candidates": hits, "note": ""}
    return {"candidates": search(state["request"], like=like), "note": RELAXED_NOTE}


def respond(state: State) -> dict:
    picks = recommend(state["request"], state["candidates"])
    note = state["note"] if picks else ""
    return {"messages": [AIMessage(note + to_chat_message(picks, state["candidates"]))]}


graph = (
    StateGraph(State)
    .add_node(understand)
    .add_node(retrieve)
    .add_node(respond)
    .add_edge(START, "understand")
    .add_edge("understand", "retrieve")
    .add_edge("retrieve", "respond")
    .compile()
)


def ask(question: str, history: list[dict]) -> str:
    """`history` holds prior turns as {"role", "content"} dicts, so the caller owns the conversation."""
    state = graph.invoke({"messages": [*history, HumanMessage(question)]})
    return state["messages"][-1].content


if __name__ == "__main__":
    history = []
    while question := input("\nYou: ").strip():
        answer = ask(question, history)
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        print(f"\nAssistant: {answer}")
