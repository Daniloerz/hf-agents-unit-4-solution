import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv
from agent import BasicAgent # Import agent created at agent.py

# Load environment variables from .env
load_dotenv()

# Configuration
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"
HF_USERNAME = "daniloerz"
GITHUB_REPO_URL="https://github.com/Daniloerz/hf-agents-unit-4-solution.git"

def download_task_file(task_id: str, file_name: str) -> str | None:
    if not file_name:
        return None
    os.makedirs("downloads", exist_ok=True)
    file_path = os.path.join("downloads", file_name)
    if not os.path.exists(file_path):
        url = f"{DEFAULT_API_URL}/files/{task_id}"
        try:
            res = requests.get(url, timeout=20)
            if res.status_code == 200:
                with open(file_path, "wb") as f:
                    f.write(res.content)
            else:
                return None
        except Exception as e:
            print(f"Warning: could not download file {file_name}: {e}")
            return None
    return os.path.abspath(file_path)

def main():
    if not os.getenv("GEMINI_API_KEY"):
        print("Error: GEMINI_API_KEY not found.")
        return

    questions_url = f"{DEFAULT_API_URL}/questions"
    submit_url= f"{DEFAULT_API_URL}/submit"

    print("1. Agent initializing...")
    agent = BasicAgent()

    print(f"2. Downloading questions from {questions_url}...")
    response = requests.get(questions_url, timeout=15)
    response.raise_for_status()
    questions_data = response.json()
    print(f"Downloaded: {len(questions_data)} questions. \n")

    answers_payload = []
    results_log = []

    print(f"3. Resolving questions (this will take some minutes)...")
    for index, item in enumerate(questions_data, start=1):
        task_id = item.get("task_id")
        question_text = item.get("question")
        file_name = item.get("file_name", "")

        local_file = download_task_file(task_id,file_name)
        prompt_for_agent = question_text
        if local_file:
            prompt_for_agent += f"\n\n[ATTACHED FILE PATH]: {local_file}"
        print(f"--- Question {index}/{len(questions_data)} (ID: {task_id}) ---")

        if file_name:
            print(f"Attached file downlowad: {file_name}")
        print(f"Q: {question_text[:100]}...")

        # Agent execution
        submitted_answer = agent(question_text)
        print(f"A: {submitted_answer}\n")

        answers_payload.append({
            "task_id": task_id,
            "submitted_answer": submitted_answer
        })
        results_log.append({
            "Task ID": task_id,
            "Question": question_text,
            "Submitted answer": submitted_answer
        })

        time.sleep(3)

    # Store local backup in CSV for audit
    pd.DataFrame(results_log).to_csv("resultados_locals.csv", index=False)
    print("Responses have been stored locally as 'resultados_locals.csv'")

    # 4. Prepare and send official package to the server
    submission_data = {
        "username": HF_USERNAME,
        "agent_code": GITHUB_REPO_URL,
        "answers": answers_payload
    }

    print(f"\n4. Sending {len(answers_payload)} responses to the official server")
    try:
        sub_response = requests.post(submit_url, json=submission_data, timeout=60)
        sub_response.raise_for_status()
        result_data = sub_response.json()

        print("\n" + "="*40)
        print(f"Puntaje total: {result_data.get('score', 'N/A')}% "
              f"({result_data.get('correct_count', '?')}/{result_data.get('total_attempted', '?')} correct)")
        print(f"Server message: {result_data.get('message')}")
        print("="*40)
    except Exception as e:
        print(f"\n error sending responses: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"Server details: {e.response.text}")

if __name__ == "__main__":
    main()






