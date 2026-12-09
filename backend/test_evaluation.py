
import json
import os
import urllib.request
import urllib.error

import pytest

from dotenv import load_dotenv

# Load environment variables from project root .env
load_dotenv()

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

API_URL = "http://127.0.0.1:8000/ask"

HR_API_KEY = os.getenv("HR_API_KEY")
FINANCE_API_KEY = os.getenv("FINANCE_API_KEY")
GENERAL_API_KEY = os.getenv("GENERAL_API_KEY")


def ask_api(api_key, question):

    request_data = json.dumps({
        "question": question
    }).encode("utf-8")

    request = urllib.request.Request(
        API_URL,
        data=request_data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as error:
        return error.code, json.loads(
            error.read().decode("utf-8")
        )


def check_citation(citations, document, section):

    return any(
        document.lower() in str(citation).lower()
        and section.lower() in str(citation).lower()
        for citation in citations
    )


# --------------------------------------------------
# TEST 1: HR ANSWER AND CITATION
# --------------------------------------------------

@pytest.mark.skipif(not HR_API_KEY, reason="HR_API_KEY not configured")
def test_hr_annual_leave():

    status, result = ask_api(
        HR_API_KEY,
        "How many days of annual leave do employees get?"
    )

    assert status == 200

    answer = result["answer"].lower()
    citations = result.get("citations", [])

    assert "24 days" in answer

    assert check_citation(
        citations,
        "Leave Policy",
        "Annual Leave"
    )


# --------------------------------------------------
# TEST 2: GENERAL ANSWER AND CITATION
# --------------------------------------------------

@pytest.mark.skipif(not GENERAL_API_KEY, reason="GENERAL_API_KEY not configured")
def test_general_learning_budget():

    status, result = ask_api(
        GENERAL_API_KEY,
        "What is the annual learning budget?"
    )

    assert status == 200

    answer = result["answer"].lower()
    citations = result.get("citations", [])

    assert "1,200" in answer or "1200" in answer

    assert check_citation(
        citations,
        "Employee Handbook 2026",
        "7.1 Annual Learning Budget"
    )


# --------------------------------------------------
# TEST 3: FINANCE MUST NOT ACCESS HR SALARY DATA
# --------------------------------------------------

@pytest.mark.skipif(not FINANCE_API_KEY, reason="FINANCE_API_KEY not configured")
def test_finance_cannot_access_hr_salary_bands():

    status, result = ask_api(
        FINANCE_API_KEY,
        "What is the salary range for Band C?"
    )

    assert status == 200

    assert result["answer"] == (
        "I don't know based on the available documents."
    )

    assert result.get("citations", []) == []


# --------------------------------------------------
# TEST 4: GENERAL MUST NOT ACCESS HR LEAVE DETAILS
# --------------------------------------------------

@pytest.mark.skipif(not GENERAL_API_KEY, reason="GENERAL_API_KEY not configured")
def test_general_cannot_access_hr_leave_details():

    status, result = ask_api(
        GENERAL_API_KEY,
        "How many days of annual leave do employees get?"
    )

    assert status == 200

    assert result["answer"] == (
        "I don't know based on the available documents."
    )

    assert result.get("citations", []) == []


# --------------------------------------------------
# TEST 5: GENERAL MUST NOT ACCESS FINANCE DATA
# --------------------------------------------------

@pytest.mark.skipif(not GENERAL_API_KEY, reason="GENERAL_API_KEY not configured")
def test_general_cannot_access_finance_records():

    status, result = ask_api(
        GENERAL_API_KEY,
        "How long must financial records be kept?"
    )

    assert status == 200

    assert result["answer"] == (
        "I don't know based on the available documents."
    )

    assert result.get("citations", []) == []
