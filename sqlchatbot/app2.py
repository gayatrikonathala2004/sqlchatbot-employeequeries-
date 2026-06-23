from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import mysql.connector
import os
import re
import torch
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util 

app = Flask(__name__)
CORS(app)

import requests

OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1:8b-instruct-q4_K_M"

# ---------------- DATABASE ----------------
def get_db():
    try:
        return mysql.connector.connect(
        host="68.178.155.255",
        user="Anika12",
        password="Anika12",
        database="test_ems",
        autocommit=True,
        connection_timeout=30
        )
    except mysql.connector.Error as e:
        print(f"Database connection error: {e}")
        raise

def ensure_connection(conn):
    try:
        conn.ping(reconnect=True, attempts=3, delay=1)
        return conn
    except mysql.connector.Error:
        try:
            conn.close()
        except:
            pass
        return get_db()

def safe_close_connection(conn):
    try:
        if conn and conn.is_connected():
            conn.close()
    except Exception as e:
        print(f"Warning: Error closing connection: {e}")

# ---------------- SAFETY ----------------
def is_safe_sql(sql: str) -> bool:
    sql_l = sql.lower()
    forbidden = ["insert", "update", "delete", "drop", "alter", "truncate", "create"]
    return sql_l.strip().startswith("select") and not any(f in sql_l for f in forbidden)

# ---------------- SQL GENERATION ----------------
def generate_sql(question: str) -> str | None:
    prompt = f"""
You are an expert MySQL Text-to-SQL assistant.

Database:
- Single table name: emp
- Use ONLY the columns listed below.
- Generate ONLY valid MySQL SELECT queries.

TABLE: emp

COLUMNS & MEANING:
empno    : unique employee number (e.g. ASPL202211240019)
empdob   : employee date of birth (YYYY-MM-DD)
empname  : employee full name (uppercase text)
empemail : employee email
empph    : employee phone number
empgen   : employee gender ('M' = Male, 'F' = Female)
empdoj   : employee date of joining (YYYY-MM-DD)
desg     : employee designation (role/department)
empty    : employee type (permanent, intern)
salary   : employee salary (number)
pan      : PAN number
adn      : Aadhaar number
bn       : bank name (sbi, icici, etc)
ban      : bank account number
ifsc     : bank IFSC code
uan      : universal account number
epfn     : EPF number

SEMANTIC RULES:
- "how many employees" → SELECT COUNT(*)
- "male employees" → empgen = 'M'
- "female employees" → empgen = 'F'
- "department wise count" → GROUP BY desg
- Person name may be partial → use LIKE
- Always use correct column names
- Use WHERE when filtering
- Use GROUP BY only when required

STRICT RULES:
- Output ONLY ONE MySQL SELECT query
- NEVER explain anything
- NEVER use INSERT, UPDATE, DELETE, DROP, ALTER
- If the question cannot be answered, output exactly: NO_SQL

Question:
{question}

SQL:
"""

    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )
    except Exception as e:
        print("Ollama error:", e)
        return None

    if resp.status_code != 200:
        print("Ollama HTTP error:", resp.text)
        return None

    text = resp.json().get("response", "")
    for line in text.splitlines():
        if line.lower().startswith("select"):
            return line.strip()

    return None

# ---------------- FORMAT ANSWER ----------------
def format_answer(columns, rows):
    if not rows:
        return "No matching records found."

    if len(columns) == 1:
        return str(rows[0][0])

    answers = []
    for row in rows:
        item = ", ".join(f"{col}: {val}" for col, val in zip(columns, row))
        answers.append(item)

    return "\n".join(answers)

# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    question = request.json.get("question", "").strip()
    if not question:
        return jsonify({"answer": "Please ask a question.", "sql": "N/A"})

    sql = generate_sql(question)

    if not sql or sql == "NO_SQL":
        return jsonify({
            "answer": "I cannot answer this from the database.",
            "sql": "N/A"
        })

    if not is_safe_sql(sql):
        return jsonify({
            "answer": "Unsafe SQL generated.",
            "sql": sql
        })

    try:
        db = get_db()
        cursor = db.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        columns = [c[0] for c in cursor.description]
        cursor.close()
        db.close()

        answer = format_answer(columns, rows)

        return jsonify({
            "answer": answer,
            "sql": sql
        })

    except Exception as e:
        print("SQL ERROR:", e)
        return jsonify({
            "answer": "Server error while executing SQL.",
            "sql": sql
        })

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)