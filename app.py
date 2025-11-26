from dotenv import load_dotenv
import streamlit as st
import os
import pandas as pd
from groq import Groq

# Load env variables
load_dotenv()

# Initialize Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

default_sql_prompt = """
You are an expert SQL generator.
Convert user questions into correct SQL queries.

Rules:
- Return ONLY SQL query, nothing else.
- Do NOT include ``` or the word SQL.
- If no database schema is provided, assume reasonable table and column names.
- Use clean, standard SQL syntax.
"""

explain_prompt = """
You are an expert SQL instructor.
Explain the SQL query in simple, clear English.
Provide a small example table and expected output.
Do NOT change the query.
"""

def build_dataset_prompt(df):
    columns = ", ".join(df.columns.tolist())
    return f"""
You are an expert SQL generator.
Convert user questions into correct SQL queries.

The user has uploaded a dataset stored in a table named 'uploaded_table'
with the following columns: {columns}.

Rules:
- Return ONLY SQL query, nothing else.
- Do NOT include ``` or the word SQL.
- Use only the above columns.
- Use clean, standard SQL syntax.
"""

# ✅ Detect whether user query is SQL-related
def is_sql_related(question):
    keywords = [
        "sql", "table", "database", "records", "rows", "columns", "select",
        "insert", "delete", "update", "join", "group by", "order by",
        "where", "count", "sum", "average", "aggregate", "schema",
        "query", "data", "filter"
    ]
    question_lower = question.lower()
    return any(word in question_lower for word in keywords)

def generate_sql(question, prompt):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": question},
        ],
        temperature=0.15
    )
    return response.choices[0].message.content.strip()

def explain_sql(query):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": explain_prompt},
            {"role": "user", "content": query},
        ],
        temperature=0.25
    )
    return response.choices[0].message.content.strip()


# -------- Streamlit UI -------- #
st.set_page_config(page_title="AI SQL Generator", layout="centered")
st.title("🤖 AI SQL Query Generator")

uploaded_file = st.file_uploader("Upload CSV or Excel (Optional)", type=["csv", "xlsx"])
question = st.text_input("Enter your natural language question:")

if st.button("Generate SQL"):
    if not question.strip():
        st.warning("Please enter a question.")
        st.stop()

    # ✅ Check SQL relevance first
    if not is_sql_related(question):
        st.error("❌ Question not related to SQL.")
        st.stop()

    df = None
    if uploaded_file:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

    sql_prompt = build_dataset_prompt(df) if df is not None else default_sql_prompt

    sql_query = generate_sql(question, sql_prompt)

    st.subheader("✅ Generated SQL Query")
    st.code(sql_query, language="sql")

    explanation = explain_sql(sql_query)
    st.subheader("🧠 Explanation")
    st.write(explanation)
