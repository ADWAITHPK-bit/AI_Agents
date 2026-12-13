import os
import requests

from evaluation.gaia_api import BASE_URL

def submit_answers(username, answers):
    space_id = os.environ["SPACE_ID"].strip()
    # Construct the public source-code URL
    agent_code = (
        f"https://huggingface.co/spaces/"
        f"{space_id}/tree/main"
    )

    # Construct the submission payload
    payload = {
        "username": username.strip(),
        "agent_code": agent_code,
        "answers": answers
    }

    # Submission API endpoint
    url = f"{BASE_URL}/submit"

    # Send the answers to the scoring server
    response = requests.post(
        url,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    # Extract the evaluation results
    result = response.json()
    return result

def format_score(result):
    username = result.get("username", "Unknown")
    score = result.get("score", "N/A")
    correct = result.get("correct_count", 0)
    total = result.get("total_attempted", 0)
    message = result.get("message", "")

    output = (
        f"Submission Successful!\n"
        f"Username: {username}\n"
        f"Score: {score}%\n"
        f"Correct Answers: {correct}/{total}\n"
        f"Message: {message}"
    )
    return output
