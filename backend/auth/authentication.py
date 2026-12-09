from dotenv import load_dotenv

load_dotenv()


import os
import secrets


def authenticate_api_key(api_key: str):
    """
    Identify the employee using their API key.
    """

    users = {
        "HR": {
            "key": os.getenv("HR_API_KEY", ""),
            "team": "HR",
            "allowed_teams": ["HR", "All"]
        },
        "FINANCE": {
            "key": os.getenv("FINANCE_API_KEY", ""),
            "team": "Finance",
            "allowed_teams": ["Finance", "All"]
        },
        "GENERAL": {
            "key": os.getenv("GENERAL_API_KEY", ""),
            "team": "General",
            "allowed_teams": ["All"]
        }
    }

    for user in users.values():
        stored_key = user["key"]

        if stored_key and secrets.compare_digest(api_key, stored_key):
            return {
                "team": user["team"],
                "allowed_teams": user["allowed_teams"]
            }

    return None
