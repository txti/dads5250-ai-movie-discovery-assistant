import gradio as gr

from agents.recommender.agent import ask

# 1. Custom cinematic theme
movie_theme = gr.themes.Soft(
    primary_hue="red",
    secondary_hue="slate",
    neutral_hue="slate",
    radius_size="lg",
    font=["Inter", "Arial", "sans-serif"]
).set(
    body_background_fill="#141414",
    body_text_color="#F5F5F5",
    block_background_fill="#1F1F1F",
    block_label_text_color="#FFFFFF",
    block_label_background_fill="#E50914",
    block_label_border_color="#E50914",
    background_fill_primary="#1F1F1F",
    background_fill_secondary="#292929",
    input_background_fill="#292929",
    border_color_primary="#404040"
)

# 2. Custom cinematic interface styling
movie_css = """
body, .gradio-container {
    background: #141414 !important;
    color: #F5F5F5 !important;
}

.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
}

h1 {
    font-size: 36px !important;
    font-weight: 800 !important;
    text-align: center !important;
    color: #E50914 !important;
}

#movie-chatbot {
    background: #1F1F1F !important;
    border: 1px solid #333333 !important;
    border-radius: 16px !important;
}

/* Example prompt cards */
#movie-chatbot .examples button {
    border: 1px solid #E50914 !important;
    border-radius: 12px !important;
    background: #1F1F1F !important;
    color: #FFFFFF !important;
    padding: 16px !important;
    transition: all 0.2s ease;
}

/* Hover effect */
#movie-chatbot .examples button:hover {
    background: #E50914 !important;
    color: #FFFFFF !important;
    cursor: pointer;
}

footer {
    display: none !important;
}

/* User message bubble */
#movie-chatbot .message.user {
    background: #E50914 !important;
    color: #FFFFFF !important;
    border: 1px solid #E50914 !important;
}

/* User message text */
#movie-chatbot .message.user * {
    color: #FFFFFF !important;
}
"""

# 3. Connect the interface to the recommendation agent
# Handle user input and conversation history
def chat(message: str, history: list[dict]) -> str:

    # Prevent empty or whitespace-only submissions
    if not message or not message.strip():
        return "Please enter a movie preference to get started."

    # Send valid user input to the recommendation agent
    try:
        return ask(
            message.strip(),
            [{"role": m["role"], "content": m["content"]} for m in history]
        )

    # Handle unexpected backend errors
    except Exception as e:
        print(f"Recommendation error: {e}")
        return (
            "Sorry, something went wrong while retrieving "
            "your movie recommendations. Please try again."
        )


# 4. Create the movie discovery chat interface
demo = gr.ChatInterface(
    fn=chat,

    chatbot=gr.Chatbot(
        height=500,
        elem_id="movie-chatbot",
        label="Movie Discovery Assistant"
    ),

    textbox=gr.Textbox(
        placeholder="Describe your ideal movie...",
        container=False
    ),

    title="🎬 AI Movie Discovery Assistant",

    description=(
        "Discover your next favorite movie through personalized "
        "AI-powered recommendations. Describe what you're looking "
        "for based on genre, mood, storyline, release year, "
        "or runtime."
    ),

    examples=[
        "Recommend 5 psychological thrillers released after 2010.",
        "Find a funny mystery movie similar to Knives Out.",
        "Recommend a romantic comedy under 100 minutes.",
        "Suggest a science fiction movie with a plot twist.",
        "Find a feel-good movie for a relaxing evening."
    ]
)
