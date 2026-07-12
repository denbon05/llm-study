import os

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# Constants from environment variables
GH_TOKEN = os.environ.get("GH_TOKEN")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")


# --- THE BODY (Your actual logic) ---
def real_fetch_gh_prs(repo_name: str):
    """Fetches real PR data from GitHub."""
    print(f"DEBUG: Fetching GitHub PRs for {repo_name}...")

    headers = {}
    if GH_TOKEN:
        headers["Authorization"] = f"Bearer {GH_TOKEN}"

    url = f"https://api.github.com/repos/{repo_name}/pulls"
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        prs = response.json()
        # Return a simplified list of titles
        return {"prs": [pr["title"] for pr in prs[:5]]}
    except Exception as e:
        return {"error": str(e)}


# --- THE ORCHESTRATION (AI Agent Loop) ---
def run_agent(user_query: str):
    client = genai.Client(api_key=GEMINI_API_KEY)

    # Define the tool (schema)
    fetch_tool = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="fetch_gh_prs",
                description="Function to get brief information about current PRs in a specified repo",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    required=["gh_repo_name"],
                    properties={
                        "gh_repo_name": types.Schema(type=types.Type.STRING),
                    },
                ),
            )
        ]
    )

    config = types.GenerateContentConfig(tools=[fetch_tool])

    # Initial Request to model
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=user_query,
        config=config,
    )

    # Check if the model wants to call the tool
    if response.function_calls:
        call = response.function_calls[0]
        if call.name == "fetch_gh_prs":
            repo = call.args["gh_repo_name"]

            # Execute the "Body" defined above
            tool_result = real_fetch_gh_prs(repo)

            # Send the result back to the model for a natural language summary
            final_response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=user_query)],
                    ),
                    response.candidates[0].content,
                    types.Content(
                        role="tool",
                        parts=[
                            types.Part.from_function_response(
                                name=call.name, response={"result": tool_result}
                            )
                        ],
                    ),
                ],
                config=config,
            )
            print(f"\nAI Response:\n{final_response.text}")
    else:
        print(response.text)


if __name__ == "__main__":
    run_agent("What are the current pull requests in the facebook/react repo?")
