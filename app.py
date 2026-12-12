
from ui.gradio_app import demo, movie_theme, movie_css

if __name__ == "__main__":
    demo.launch(
        theme=movie_theme,
        css=movie_css
    )
