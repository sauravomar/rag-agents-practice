from pathlib import Path

from setuptools import setup


ROOT = Path(__file__).parent

setup(
    name="building-agents-for-learning",
    version="0.1.0",
    description="Learning project for building agents with LangGraph and OpenAI.",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    python_requires=">=3.11",
    py_modules=["main", "config", "graph", "router_agent", "tool"],
    install_requires=["openai", "python-dotenv", "langgraph"],
    entry_points={
        "console_scripts": ["building-agents=main:main"],
    },
)
