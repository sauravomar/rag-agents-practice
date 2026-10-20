import getpass
import os
from pathlib import Path

from dotenv import load_dotenv, set_key


ENV_FILE = Path(__file__).with_name(".env")
CONFIGURABLE_KEYS = {
    "1": ("OPENAI_API_KEY", "OpenAI API key"),
    "2": ("LANGCHAIN_API_KEY", "LangSmith/LangChain API key"),
}


def configure_keys():
    while True:
        print("\nConfigure API keys")
        print("1. Create or replace OpenAI API key")
        print("2. Create or replace LangChain API key")
        print("0. Exit")

        choice = input("Choose a key to configure: ").strip()
        if choice == "0":
            return
        if choice not in CONFIGURABLE_KEYS:
            print("Invalid choice.")
            continue

        key_name, label = CONFIGURABLE_KEYS[choice]
        value = getpass.getpass(f"{label} (input hidden): ").strip()
        if not value:
            print("No value entered; the existing setting was not changed.")
            continue

        set_key(str(ENV_FILE), key_name, value)
        print(f"{key_name} saved to {ENV_FILE.name}.")


def get_openai_config():
    load_dotenv(ENV_FILE)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Run `python main.py --configure-keys` "
            "or add it to the local .env file."
        )
    return api_key, os.getenv("OPENAI_MODEL", "gpt-4o-mini")
