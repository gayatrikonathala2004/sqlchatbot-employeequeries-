from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import mysql.connector
import torch
import os
import re
import fcntl
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util
import requests
from datetime import datetime
 
# ---------------- APP ----------------
app = Flask(__name__)
CORS(app)
DEBUG = True
# ---------------- CONFIGURATION ----------------
CACHE_FILE = "sql_cache.csv"
SIM_THRESHOLD = 0.90
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1:8b-instruct-q4_K_M"
# ------------- entity columns for type related queries ----------------
ENTITY_COLUMNS = {
    "dept",
    "desg",
    "empty",
    "empgen",
    "empms"
}
 
# ---------------- LOAD EMBEDDING MODEL ----------------
print("Loading sentence transformer model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
print("✅ Model loaded")
 
# ---------------- FILTER EXTRACTION ----------------
def extract_filters(question):
    q = question.lower()
    filters = []
 
    if "female" in q:
        filters.append("empgen=F")
    elif re.search(r'\bmale\b', q):
        filters.append("empgen=M")
 
    dept_pattern = r'\b(precision manufacturing|house keeping|pso armed|production|management|maintenance|logistics|security|facility|design|kitchen|medical|driver|store|sales|civil|iot|qc|it)\b'
    dept_matches = re.findall(dept_pattern, q, re.IGNORECASE)
    if dept_matches:
        unique_depts = list(dict.fromkeys([d.upper() for d in dept_matches]))
        filters.append(f"dept={'|'.join(unique_depts)}")
 
        # Remove 'IT' if it matched the pronoun "it" rather than the IT department
        pronoun_it_pattern = r'\b(show|list|get|fetch|give|tell|find|about|for|of|with|display)\s+it\s*$|\b(show|list|get|fetch|give|tell|find)\s+it\s*\b(?!\s*department|\s*dept)|\bit\s+(by|into|as|is|was|has|will)\b'
        if 'IT' in unique_depts and re.search(pronoun_it_pattern, q, re.IGNORECASE):
            unique_depts = [d for d in unique_depts if d != 'IT']
            if unique_depts:
                filters[-1] = f"dept={'|'.join(unique_depts)}"
            else:
                filters.pop()
 
    # Extract year
    year_match = re.search(r'20\d{2}', q)
    if year_match:
        filters.append(f"year={year_match.group()}")
 
    # Extract months — 'may' handled separately
    months_full = ['january', 'february', 'march', 'april', 'june',
                   'july', 'august', 'september', 'october', 'november', 'december']
    months_short = ['jan', 'feb', 'mar', 'apr', 'jun',
                    'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
 
    mentioned_months = []
    for i, month in enumerate(months_full):
        if month in q:
            month_num = f"{i+1:02d}"
            if month_num not in mentioned_months:
                mentioned_months.append(month_num)
 
    for i, month in enumerate(months_short):
        if month in q:
            month_num = f"{i+1:02d}"
            if month_num not in mentioned_months:
                mentioned_months.append(month_num)
 
    may_as_month_pattern = r'\b(in|during|for|of|joined|joining|born)\s+may\b|\bmay\s+(20\d{2})\b'
    if re.search(may_as_month_pattern, q, re.IGNORECASE):
        if '05' not in mentioned_months:
            mentioned_months.append('05')
 
    if len(mentioned_months) == 1:
        filters.append(f"month={mentioned_months[0]}")
    elif len(mentioned_months) > 1:
        filters.append(f"month_range={'-'.join(sorted(mentioned_months))}")
 
    # Extract specific names
    common_names = ['harsha', 'gowri', 'konathala', 'varshitha', 'joshitha',
                    'prasanna', 'abhilash', 'narada', 'susantha']
    for name in common_names:
        if name in q:
            filters.append(f"name={name}")
            break
 
    # Extract marital status
    if any(phrase in q for phrase in ['not married', 'unmarried', 'single', 'not wed']):
        filters.append("empms=Single")
    elif 'married' in q:
        filters.append("empms=Married")
 
    # Extract employee type
    emp_types = ['permanent', 'temporary', 'internship', 'part-time', 'full-time']
    for emp_type in emp_types:
        if emp_type in q:
            filters.append(f"emptype={emp_type}")
            break
 
    # Date range indicator
    if 'between' in q or ('from' in q and 'to' in q):
        filters.append("daterange=true")
 
    # Employee status
    status_vals = []
    active_phrases = ['currently working', 'still working', 'active employees', 'currently active']
    if any(phrase in q for phrase in active_phrases):
        status_vals.append("0")
    if any(word in q for word in ['resigned', 'resignation']):
        status_vals.append("1")
    if any(word in q for word in ['terminated', 'termination', 'fired', 'dismissed']):
        status_vals.append("2")
    if status_vals:
        filters.append(f"empstatus={'|'.join(status_vals)}")
 
    # Salary range extraction
    def normalize_amount(s, original_q):
        s = s.replace(',', '')
        if 'lakh' in original_q.lower() or 'lac' in original_q.lower():
            return str(int(s) * 100000)
        return s
 
    salary_between = re.search(
        r'(?:salary|earn|pay|ctc)\s*(?:between)\s*(?:rs\.?\s*)?(\d[\d,]*)\s*(?:and|to)\s*(?:rs\.?\s*)?(\d[\d,]*)',
        q, re.IGNORECASE
    )
    salary_above = re.search(
        r'(?:salary|earn|pay|ctc)\s*(?:above|more than|greater than|over)\s*(?:rs\.?\s*)?(\d[\d,]*)',
        q, re.IGNORECASE
    )
    salary_below = re.search(
        r'(?:salary|earn|pay|ctc)\s*(?:below|less than|under)\s*(?:rs\.?\s*)?(\d[\d,]*)',
        q, re.IGNORECASE
    )
 
    if salary_between:
        low = normalize_amount(salary_between.group(1), q)
        high = normalize_amount(salary_between.group(2), q)
        filters.append(f"salary_between={low}-{high}")
    elif salary_above:
        val = normalize_amount(salary_above.group(1), q)
        filters.append(f"salary_above={val}")
    elif salary_below:
        val = normalize_amount(salary_below.group(1), q)
        filters.append(f"salary_below={val}")
 
    return ";".join(sorted(filters))
 
# ---------------- DETECT MULTIPLE DEPARTMENTS ----------------
def detect_multiple_departments(question: str) -> list:
    q = question.lower()
    all_depts = {
        'it': 'IT', 'security': 'SECURITY', 'production': 'PRODUCTION',
        'facility': 'FACILITY', 'design': 'DESIGN', 'qc': 'QC',
        'management': 'MANAGEMENT', 'maintenance': 'MAINTENANCE', 'store': 'STORE',
        'house keeping': 'HOUSE KEEPING', 'kitchen': 'KITCHEN', 'sales': 'SALES',
        'civil': 'CIVIL', 'medical': 'MEDICAL', 'logistics': 'LOGISTICS',
        'iot': 'IOT', 'precision manufacturing': 'PRECISION MANUFACTURING',
        'pso armed': 'PSO ARMED', 'driver': 'DRIVER'
    }
    mentioned = []
    for dept_key, dept_upper in all_depts.items():
        if dept_key in q:
            if re.search(r'\b' + re.escape(dept_key) + r'\b', q):
                mentioned.append(dept_upper)
    if len(mentioned) >= 2 and (' and ' in q or 'including' in q):
        if any(word in q for word in ['how many', 'count', 'employees', 'employee', 'show', 'list']):
            return mentioned
    return []
 
# ---------------- DETECT CACHE-BYPASS QUERIES ----------------
def should_bypass_cache(question: str) -> tuple:
    q = question.lower()
 
    relative_dates = [
        'last month', 'this month', 'current month',
        'last year', 'this year', 'current year',
        'yesterday', 'today', 'this week', 'last week',
        'recent', 'recently', 'latest', 'newest',
        'past month', 'past year', 'past week',
        'in the last', 'within last'
    ]
    for phrase in relative_dates:
        if phrase in q:
            return True, f"relative_date:{phrase}"
 
    month_names = r'(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec|20\d{2})'
    date_range_patterns = [
        rf'between\s+{month_names}\s+and\s+{month_names}',
        rf'from\s+{month_names}\s+to\s+{month_names}',
        r'\d{1,2}[/\-]\d{1,2}[/\-]20\d{2}',
        r'20\d{2}[/\-]\d{1,2}[/\-]\d{1,2}',
    ]
    for pattern in date_range_patterns:
        if re.search(pattern, q):
            return True, "date_range"
 
    months = ['january', 'february', 'march', 'april', 'june',
              'july', 'august', 'september', 'october', 'november', 'december',
              'jan', 'feb', 'mar', 'apr', 'jun',
              'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
 
    # FIX: Define mentioned_months BEFORE using it
    mentioned_months = [month for month in months if month in q]
 
    # Handle 'may' only when used as month context
    if re.search(r'\b(in|during|for|of|joined|joining|born)\s+may\b|\bmay\s+(20\d{2})\b', q, re.IGNORECASE):
        if 'may' not in mentioned_months:
            mentioned_months.append('may')
 
    if mentioned_months:
        return True, f"month_specific:{','.join(mentioned_months)}"
 
    return False, ""
 
# ---------------- INIT CSV CACHE ----------------
def init_cache():
    if not os.path.exists(CACHE_FILE):
        df = pd.DataFrame(columns=[
            "user_question", "normalized_question", "embedding",
            "generated_sql", "requested_fields", "filter_signature",
            "success_count", "timestamp"
        ])
        df.to_csv(CACHE_FILE, index=False)
        print(f"✅ Created cache: {CACHE_FILE}")
    else:
        df = pd.read_csv(CACHE_FILE)
        if 'filter_signature' not in df.columns:
            df['filter_signature'] = ""
        if 'success_count' not in df.columns:
            df['success_count'] = 1
        if 'timestamp' not in df.columns:
            df['timestamp'] = datetime.now().isoformat()
        df.to_csv(CACHE_FILE, index=False)
        print(f"✅ Loaded cache: {CACHE_FILE} ({len(df)} entries)")
 
init_cache()
 
# ---------------- DATABASE CONNECTION ----------------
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
        print(f"❌ Database connection error: {e}")
        raise
 
# ---------------- DETECT ENTITY TYPE QUERIES ----------------
def is_entity_type_query(question: str) -> tuple:
    q = question.lower()
    if any(phrase in q for phrase in ['types of email', 'email types', 'email domains', 'kinds of email',
                                       'different types of email', 'different email']):
        return True, 'empemail', True
    if any(phrase in q for phrase in ['types of department', 'department types', 'kinds of department',
                                       'different departments', 'different types of department']):
        return True, 'dept', False
    if any(phrase in q for phrase in ['types of designation', 'designation types', 'kinds of designation',
                                       'different designations', 'different types of designation']):
        return True, 'desg', False
    if any(phrase in q for phrase in ['types of employee type', 'employee type categories',
                                       'employment types', 'different employee types']):
        return True, 'empty', False
    if 'how many' in q or 'count' in q or 'number of' in q:
        if any(phrase in q for phrase in ['departments', 'designations', 'employee types']):
            has_list_intent = any(phrase in q for phrase in ['what are those', 'what are they',
                                                               'show them', 'list them', 'and what are'])
            if 'department' in q:
                return has_list_intent, 'dept', False
            elif 'designation' in q:
                return has_list_intent, 'desg', False
            elif 'employee type' in q or 'employment type' in q:
                return has_list_intent, 'empty', False
    return False, None, False
 
# ---------------- MULTI-INTENT DETECTION ----------------
def detect_multi_intent(question):
    q = question.lower()
    count_indicators = [
        "count", "how many", "total", "number of", "headcount",
        "overall strength", "total number", "total count"
    ]
    detail_indicators = [
        "name", "names", "designation", "phone", "details", "joining",
        "pan", "aadhar", "adhaar", "email", "show", "display", "list",
        "who are", "what are", "which are"
    ]
    has_count = any(indicator in q for indicator in count_indicators)
    has_details = any(indicator in q for indicator in detail_indicators)
 
    # FIX: Only trigger multi-intent when BOTH count AND list intent exist together
    # "who are the employees in IT" should NOT trigger multi-intent (no count word)
    if has_count and has_details and ("what are" in q or "who are" in q or "which are" in q):
        return True
 
    return has_count and has_details
 
# ---------------- EXTRACT REQUESTED FIELDS ----------------
def extract_requested_fields(question: str) -> str:
    q = question.lower()
    fields = set()
    count_words = [
        'count', 'how many', 'headcount', 'total number',
        'number of', 'overall strength', 'total count', 'total'
    ]
    is_count = any(word in q for word in count_words)
    if any(phrase in q for phrase in ['all details', 'full details', 'complete details',
                                       'everything', 'complete information', 'full information']):
        return '*'
    if 'bank details' in q or 'bank information' in q:
        fields.update(['bn', 'ban', 'ifsc'])
    field_keywords = {
        'empname': ['name', 'names', 'employee name'],
        'empgen': ['gender', 'sex', 'male or female'],
        'empph': ['phone', 'mobile', 'contact', 'phone number', 'mobile number'],
        'empemail': ['email', 'mail', 'email address'],
        'pan': ['pan', 'pan number', 'pan card'],
        'adn': ['aadhar', 'aadhaar', 'adhar', 'aadhar number', 'adhaar'],
        'emp_no': ['employee number', 'emp number', 'employee id', 'employee code'],
        'dept': ['department', 'dept'],
        'desg': ['designation', 'position', 'role', 'job title'],
        'salary': ['salary', 'pay', 'ctc', 'compensation'],
        'empdob': ['date of birth', 'dob', 'birth date', 'birthday', 'born', 'birth'],
        'empdoj': ['date of joining', 'doj', 'joining date', 'joined', 'join date', 'when did', 'when joined'],
        'empms': ['marital status', 'married', 'martial status', 'marriage status', 'marrital'],
        'empty': ['employee type', 'emp type', 'employment type', 'type of employee', 'type of employment'],
        'bn': ['bank name'],
        'ban': ['bank account', 'account number'],
        'ifsc': ['ifsc', 'ifsc code'],
        'uan': ['uan', 'uan number'],
        'epfn': ['epf', 'epf number']
    }
    for field, keywords in field_keywords.items():
        if any(keyword in q for keyword in keywords):
            fields.add(field)
    if is_count:
        fields.add("COUNT")
    if not fields and any(word in q for word in ['employee', 'person', 'who', 'whose']):
        fields.add('empname')
    return ','.join(sorted(fields)) if fields else ''
 
# ---------------- NORMALIZE QUESTION ----------------
def normalize_question(q: str) -> str:
    q = q.lower()
    q = re.sub(r"[^\w\s]", "", q)
    q = " ".join(q.split())
    return q
 
def is_valid_question(q: str) -> tuple:
    q_lower = q.lower().strip()
    if len(q_lower) < 3:
        return False, "Please enter a complete question."
    words = q_lower.split()
    if len(words) == 1 and len(words[0]) < 3:
        return False, "Please ask a complete question."
    forbidden_intents = [
        "update", "change", "modify", "edit", "delete", "alter",
        "remove", "insert", "add new", "create new", "replace",
        "set", "correct", "fix"
    ]
    # AFTER — use word boundaries so 'fixed' doesn't match 'fix', 'alternate' doesn't match 'alter':
    if any(re.search(r'\b' + re.escape(word) + r'\b', q_lower) for word in forbidden_intents):
        return False, "This assistant supports only read-only employee data queries."
    return True, ""
 
# ---------------- SEARCH CACHE ----------------
def search_cache(norm_q, requested_fields, filter_signature):
    if not os.path.exists(CACHE_FILE):
        return None, None
    try:
        df = pd.read_csv(CACHE_FILE)
        CACHE_TTL_DAYS = 7
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            cutoff = pd.Timestamp.now() - pd.Timedelta(days=CACHE_TTL_DAYS)
            original_len = len(df)
            df = df[df['timestamp'] > cutoff].reset_index(drop=True)
            if len(df) < original_len:
                df.to_csv(CACHE_FILE, index=False)
                if DEBUG:
                    print(f"🗑️  Pruned {original_len - len(df)} expired cache entries")
 
        df_filtered = df[
            (df["requested_fields"] == requested_fields) &
            (df["filter_signature"] == filter_signature)
        ]
        if df_filtered.empty:
            return None, None
        exact = df_filtered[df_filtered["normalized_question"] == norm_q]
        if not exact.empty:
            return exact.iloc[0]["generated_sql"], "exact"
        has_temporal_filter = any(indicator in filter_signature for indicator in
                                  ['year=', 'month=', 'daterange=', 'relative_date='])
        if has_temporal_filter:
            if DEBUG:
                print(f"   🕐 Temporal query - exact match only")
            return None, None
        if DEBUG:
            print(f"   ℹ️  No exact match - generating fresh SQL")
        return None, None
    except Exception as e:
        if DEBUG:
            print(f"   ⚠️  Cache search error: {e}")
        return None, None
 
# ---------------- SAVE TO CACHE (with file locking for concurrent safety) ----------------
def save_to_cache(raw_q: str, norm_q: str, sql: str, requested_fields: str, filter_signature: str):
    try:
        lock_path = CACHE_FILE + ".lock"
        with open(lock_path, 'w') as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)  # exclusive lock — safe for concurrent requests
            df = pd.read_csv(CACHE_FILE)
            existing = df[df["generated_sql"] == sql]
            if not existing.empty:
                df.loc[df["generated_sql"] == sql, "success_count"] = \
                    df.loc[df["generated_sql"] == sql, "success_count"] + 1
            else:
                emb = embedder.encode(norm_q).tolist()
                new_row = pd.DataFrame([{
                    "user_question": raw_q,
                    "normalized_question": norm_q,
                    "embedding": emb,
                    "generated_sql": sql,
                    "requested_fields": requested_fields,
                    "filter_signature": filter_signature,
                    "success_count": 1,
                    "timestamp": datetime.now().isoformat()
                }])
                df = pd.concat([df, new_row], ignore_index=True)
            df.to_csv(CACHE_FILE, index=False)
        print(f"💾 Cached query: {requested_fields}")
    except Exception as e:
        print(f"⚠️  Cache save error: {e}")
 
# ---------------- SQL SAFETY CHECK ----------------
def is_safe_sql(sql: str) -> bool:
    if not sql:
        return False
    sql_lower = sql.lower().strip()
    if not sql_lower.startswith("select"):
        return False
    if " from emp" not in sql_lower:
        return False
    forbidden = ["insert", "update", "delete", "drop", "alter", "truncate", "create",
                 "grant", "revoke", "exec", "execute"]
    for word in forbidden:
        if word in sql_lower:
            return False
    return True
 
def validate_sql_columns(sql: str, question: str) -> tuple:
    if not sql:
        return True, ""
    sql_lower = sql.lower()
    q_lower = question.lower()
    select_match = re.search(r"select\s+(.*?)\s+from", sql_lower, re.IGNORECASE)
    if not select_match:
        return True, ""
    select_clause = select_match.group(1).strip()
    if any(keyword in select_clause for keyword in ['count(', 'avg(', 'sum(', 'max(', 'min(',
                                                      'distinct', '*', 'substring_index']):
        return True, ""
    selected_cols = [col.strip() for col in select_clause.split(',')]
    if len(selected_cols) >= 2:
        unwanted_combos = [
            (['empname', 'empemail', 'empty'], 'types of email'),
            (['empname', 'empemail'], 'email'),
            (['empname', 'empty'], 'employee type'),
            (['empname', 'dept'], 'department')
        ]
        for cols, topic in unwanted_combos:
            if all(col in select_clause for col in cols):
                if topic in q_lower and 'how many' in q_lower:
                    if not any(word in q_lower for word in ['name', 'names', 'details', 'list', 'show who']):
                        return False, f"Query selecting too many columns ({cols}) for a count question"
    return True, ""
 
# ---------------- SQL CONFIDENCE CHECK ----------------
def check_sql_confidence(sql: str, question: str) -> tuple:
    if not sql:
        return False, "No SQL generated"
    sql_upper = sql.upper()
    q_lower = question.lower()
    if 'OUT_OF_SCOPE' in sql_upper:
        return True, "Out of scope query"
 
    count_words = ['how many', 'count', 'total number', 'number of', 'overall strength']
    has_count_intent = any(word in q_lower for word in count_words)
    if has_count_intent:
        if 'COUNT(' not in sql_upper and 'DISTINCT' not in sql_upper:
            if 'GROUP BY' not in sql_upper:
                return False, "Question asks for count but SQL has no COUNT or DISTINCT"
 
    entity_keywords = ['how many departments', 'how many types of email', 'how many designations',
                       'types of department', 'types of email', 'types of designation']
    if any(keyword in q_lower for keyword in entity_keywords):
        employee_cols = ['empname', 'empph', 'pan', 'adn', 'empty', 'empms']
        select_match = re.search(r"SELECT\s+(.*?)\s+FROM", sql_upper)
        if select_match:
            select_clause = select_match.group(1)
            if any(col.upper() in select_clause for col in employee_cols):
                if not any(word in q_lower for word in ['names', 'their names', 'employee names', 'who are']):
                    return False, "Entity query selecting employee columns instead of entity columns"
 
    # FIX: Removed 'male' and 'female' from filter_keywords
    # Gender questions use GROUP BY empgen which has no WHERE — confidence check was wrongly failing them
    filter_keywords = {
        'it': 'dept',
        'security': 'dept',
        'production': 'dept',
        'married': 'empms',
        'single': 'empms',
        '2024': 'year',
        '2025': 'year',
        'permanent': 'empty',
        'temporary': 'empty',
        'internship': 'empty'
    }
    mentioned_filters = [keyword for keyword in filter_keywords.keys() if keyword in q_lower]
    if mentioned_filters:
        if 'WHERE' not in sql_upper:
            if not any(phrase in q_lower for phrase in ['what is', 'what are', 'show all', 'list all']):
                return False, f"Question mentions filter ({mentioned_filters}) but SQL has no WHERE clause"
 
    if any(dept in q_lower for dept in ['it department', 'in it', 'security department', 'production department']):
        if re.search(r"dept\s+LIKE\s+'%\w+%'", sql, re.IGNORECASE):
            return False, "Department filter using LIKE instead of exact match"
 
    if 'married' in q_lower or 'single' in q_lower:
        if "empms = 'M'" in sql or "empms = 'S'" in sql or 'empms = "M"' in sql or 'empms = "S"' in sql:
            return False, "Marital status using wrong values ('M'/'S' instead of 'Married'/'Single')"
 
    return True, "SQL looks good"
 
 
STRUCTURED_COLUMNS = [
    "dept", "empgen", "emp_no", "empph", "pan", "adn", "ifsc",
    "empname", "empemail", "empdob", "empdoj", "desg", "bn", "ban",
    "empms", "salary", "uan", "epfn", "empstatus"
]
 
# ---------------- FIX EXACT NAME MATCH TO LIKE ----------------
def fix_name_exact_to_like(sql: str) -> str:
    """Convert exact empname = 'X' to empname LIKE '%X%' for partial matching."""
    if not sql:
        return sql
 
    def replace_exact_with_like(match):
        name = match.group(1).strip().upper()
        words = name.split()
        if len(words) == 1:
            return f"empname LIKE '%{words[0]}%'"
        else:
            conditions = " AND ".join([f"empname LIKE '%{w}%'" for w in words])
            return conditions
 
    sql = re.sub(
        r"empname\s*=\s*'([^']+)'",
        replace_exact_with_like,
        sql,
        flags=re.IGNORECASE
    )
    return sql
 
# ---------------- STRIP HALLUCINATED COLUMNS ----------------
VALID_EMP_COLUMNS = {
    'id', 'userid', 'emp_no', 'empname', 'empgen', 'empph', 'empemail',
    'empdob', 'empdoj', 'dept', 'desg', 'empty', 'salary', 'pan', 'adn',
    'bn', 'ban', 'ifsc', 'uan', 'epfn', 'empms', 'empstatus', 'rm',
    'work_location', 'blood', 'job_level', 'dl', 'exit_dt', 'reason',
    'sbn', 'sban', 'sifsc', 'esin', 'salf', 'sald', 'status',
    'docs_uploaded', 'pdf', 'pic', 's3_pic', 'pvc', 'resume',
    'adr_file', 'pan_file', 'ban_file', 'edu_file', 'exp_file',
    'passport', 'service_provider', 'sp_owner', 'adr_verify',
    'dl_verify', 'servicetagid', 'userid1', 'servicetagid1'
}
 
def strip_hallucinated_columns(sql: str) -> str:
    """Remove non-existent columns from SELECT to prevent MySQL 'Unknown column' errors."""
    if not sql:
        return ""
 
    sql_upper = sql.upper()
 
    # Never touch aggregate/distinct queries
    if any(kw in sql_upper for kw in ['COUNT(', 'DISTINCT', 'AVG(', 'SUM(', 'MAX(', 'MIN(']):
        return sql
 
    # Never touch SELECT *
    if re.search(r'SELECT\s+\*', sql_upper):
        return sql
 
    select_match = re.search(r"SELECT\s+(.*?)\s+FROM", sql, re.IGNORECASE)
    if not select_match:
        return sql
 
    select_clause = select_match.group(1).strip()
    raw_cols = [c.strip() for c in select_clause.split(',')]
 
    valid_cols = []
    removed_cols = []
 
    for col in raw_cols:
        base_col = col.split()[0].strip().lower()
        base_col_clean = re.sub(r'[^a-z0-9_]', '', base_col)
        if base_col_clean in VALID_EMP_COLUMNS:
            valid_cols.append(col)
        else:
            removed_cols.append(col)
 
    if removed_cols:
        print(f"🔧 Stripped hallucinated columns: {removed_cols}")
 
    if not valid_cols:
        valid_cols = ['empname']
 
    new_select = ', '.join(valid_cols)
 
    # Safe rebuild using string slice (avoids regex DOTALL issues)
    from_match = re.search(r'\bFROM\b', sql, re.IGNORECASE)
    if from_match:
        from_part = sql[from_match.start():]
        return f"SELECT {new_select} {from_part}"
 
    return sql
 
# ---------------- SANITIZE SQL ----------------
def sanitize_sql(sql: str) -> str:
    """Sanitize SQL to use exact matching for structured columns."""
    # FIX: Guard against None input
    if not sql:
        return ""
 
    for col in STRUCTURED_COLUMNS:
        pattern = rf"UPPER\({col}\)\s+LIKE\s+'%(.+?)%'"
        match = re.search(pattern, sql, re.IGNORECASE)
        if match:
            value = match.group(1).upper()
            sql = re.sub(
                pattern,
                f"UPPER(TRIM({col})) = '{value}'",
                sql,
                flags=re.IGNORECASE
            )
 
    if re.search(r"SELECT\s+desg\s+FROM", sql, re.I):
        sql = re.sub(r"SELECT\s+desg", "SELECT DISTINCT desg", sql, flags=re.I)
 
    if re.search(r"SELECT\s+dept\s+FROM", sql, re.I):
        sql = re.sub(r"SELECT\s+dept", "SELECT DISTINCT dept", sql, flags=re.I)
 
    if re.search(r"\bdept\b", sql, re.I):
        if "GROUP BY" not in sql.upper():
            if "WHERE" in sql.upper():
                sql += " AND TRIM(dept) != '' AND dept != '--select--'"
            else:
                sql += " WHERE TRIM(dept) != '' AND dept != '--select--'"
        else:
            dept_filter = "TRIM(dept) != '' AND dept != '--select--'"
            if "WHERE" in sql.upper():
                sql = re.sub(
                    r"(\bGROUP\s+BY\b)",
                    f"AND {dept_filter} \\1",
                    sql,
                    flags=re.IGNORECASE
                )
            else:
                sql = re.sub(
                    r"(\bGROUP\s+BY\b)",
                    f"WHERE {dept_filter} \\1",
                    sql,
                    flags=re.IGNORECASE
                )
 
    return sql
 
# ---------------- ENSURE NAME IN SELECT ----------------
def ensure_name_in_select(sql: str, requested_fields: str) -> str:
    if not sql:
        return sql
    sql_upper = sql.upper()
    if any(keyword in sql_upper for keyword in ["DISTINCT", "COUNT(", "GROUP BY", "AVG(", "SUM(", "MAX(", "MIN("]):
        return sql
    select_match = re.search(r"SELECT\s+(.*?)\s+FROM", sql, re.IGNORECASE)
    if not select_match:
        return sql
    selected_cols = select_match.group(1).lower()
    if "empname" in selected_cols:
        return sql
    person_fields = {
        "empph", "empemail", "empdob", "empdoj",
        "pan", "adn", "bn", "ban", "ifsc",
        "uan", "epfn", "salary", "empms"
    }
    if any(field in selected_cols for field in person_fields):
        return re.sub(
            r"SELECT\s+(.*?)\s+FROM",
            r"SELECT empname, \1 FROM",
            sql,
            flags=re.IGNORECASE
        )
    return sql
 
def fix_group_by_missing_column(sql: str) -> str:
    if not sql or "GROUP BY" not in sql.upper():
        return sql
    group_match = re.search(r"GROUP\s+BY\s+(\w+)", sql, re.IGNORECASE)
    if not group_match:
        return sql
    group_col = group_match.group(1)
    select_match = re.search(r"SELECT\s+(.*?)\s+FROM", sql, re.IGNORECASE)
    if not select_match:
        return sql
    select_clause = select_match.group(1)
    if group_col.lower() not in select_clause.lower():
        new_select = f"{group_col}, {select_clause}"
        sql = re.sub(
            r"SELECT\s+(.*?)\s+FROM",
            f"SELECT {new_select} FROM",
            sql,
            flags=re.IGNORECASE
        )
        print(f"🔧 Fixed GROUP BY: Added '{group_col}' to SELECT clause")
    return sql
 
def fix_redundant_group_by(sql: str) -> str:
    if not sql or 'GROUP BY' not in sql.upper():
        return sql
    group_match = re.search(r'GROUP\s+BY\s+dept\b', sql, re.IGNORECASE)
    if not group_match:
        return sql
    has_exact_dept_filter = re.search(
        r"UPPER\s*\(\s*TRIM\s*\(\s*dept\s*\)\s*\)\s*=\s*'[^']+'",
        sql, re.IGNORECASE
    )
    if not has_exact_dept_filter:
        return sql
    sql = re.sub(r'\s*GROUP\s+BY\s+dept\s*', ' ', sql, flags=re.IGNORECASE).strip()
    select_match = re.search(r'SELECT\s+(.*?)\s+FROM', sql, re.IGNORECASE)
    if select_match:
        select_clause = select_match.group(1).strip()
        new_select = re.sub(r'^\s*dept\s*,\s*', '', select_clause, flags=re.IGNORECASE)
        new_select = re.sub(r'\s*,\s*dept\s*$', '', new_select, flags=re.IGNORECASE)
        new_select = new_select.strip()
        if new_select and new_select != select_clause:
            sql = re.sub(
                r'SELECT\s+.*?\s+FROM',
                f'SELECT {new_select} FROM',
                sql,
                flags=re.IGNORECASE
            )
    print(f"🔧 Fixed redundant GROUP BY dept")
    return sql
 
# ---------------- FIX COUNT ----------------
def fix_count_query(sql: str, question: str) -> str:
    if not sql:
        return sql
    if "GROUP BY" in sql.upper():
        return sql
    sql_upper = sql.upper()
    if "COUNT(" in sql_upper:
        is_entity, entity_col, _ = is_entity_type_query(question)
        if is_entity and entity_col:
            return re.sub(
                r"SELECT\s+COUNT\s*\([^)]*\)\s*FROM",
                f"SELECT COUNT(DISTINCT {entity_col}) FROM",
                sql,
                flags=re.IGNORECASE
            )
        select_part = sql_upper.split("FROM")[0]
        if "," in select_part:
            return re.sub(
                r"SELECT.*FROM",
                "SELECT COUNT(*) FROM",
                sql,
                flags=re.IGNORECASE
            )
    return sql
 
def fix_multi_intent_sql(sql: str, question: str) -> str:
    if not sql:
        return sql
    is_entity, entity_col, extract_domain = is_entity_type_query(question)
    if is_entity and entity_col:
        where_match = re.search(r"FROM\s+emp(.*)", sql, re.IGNORECASE | re.DOTALL)
        where_clause = where_match.group(1).strip() if where_match else ""
        if extract_domain and entity_col == 'empemail':
            return f"SELECT DISTINCT SUBSTRING_INDEX({entity_col}, '@', -1) as email_domain FROM emp {where_clause}"
        if "WHERE" in where_clause.upper():
            where_clause += f" AND TRIM({entity_col}) != '' AND {entity_col} != '--select--'"
        else:
            where_clause = f" WHERE TRIM({entity_col}) != '' AND {entity_col} != '--select--'"
        return f"SELECT DISTINCT {entity_col} FROM emp {where_clause} ORDER BY {entity_col}"
 
    match = re.search(
        r"SELECT\s+COUNT\s*\(\s*\*\s*\)\s*,\s*(\w+)\s+FROM\s+emp(.*?)GROUP\s+BY\s+\1",
        sql, re.IGNORECASE | re.DOTALL
    )
    if match:
        column = match.group(1)
        where_clause = match.group(2).strip()
        return f"SELECT {column} FROM emp {where_clause} ORDER BY {column}"
 
    match2 = re.search(
        r"SELECT\s+COUNT\s*\(\s*DISTINCT\s+(\w+)\s*\)\s*,\s*\1\s+FROM\s+emp(.*?)GROUP\s+BY\s+\1",
        sql, re.IGNORECASE | re.DOTALL
    )
    if match2:
        column = match2.group(1)
        where_clause = match2.group(2).strip()
        if "WHERE" in where_clause.upper():
            where_clause += f" AND TRIM({column}) != '' AND {column} != '--select--'"
        else:
            where_clause = f" WHERE TRIM({column}) != '' AND {column} != '--select--'"
        return f"SELECT DISTINCT {column} FROM emp {where_clause} ORDER BY {column}"
 
    return sql
 
# ---------------- GENERATE COUNT FROM DETAILS SQL ----------------
def generate_count_from_details_sql(details_sql: str) -> str:
    if not details_sql:
        return "SELECT COUNT(*) FROM emp"
    sql_upper = details_sql.upper()
    select_match = re.search(r"SELECT\s+(.*?)\s+FROM", details_sql, re.IGNORECASE)
    if not select_match:
        return "SELECT COUNT(*) FROM emp"
    select_clause = select_match.group(1).strip()
    from_onwards = re.search(r"FROM\s+emp(.*)", details_sql, re.IGNORECASE | re.DOTALL)
    where_clause = from_onwards.group(1) if from_onwards else ""
    where_clause = re.sub(r"ORDER\s+BY.*", "", where_clause, flags=re.IGNORECASE)
    where_clause = re.sub(r"LIMIT\s+\d+.*", "", where_clause, flags=re.IGNORECASE)
    where_clause = where_clause.strip()
    distinct_match = re.search(r"DISTINCT\s+(\w+)", select_clause, re.IGNORECASE)
    if distinct_match and "," not in select_clause:
        distinct_col = distinct_match.group(1)
        return f"SELECT COUNT(DISTINCT {distinct_col}) FROM emp {where_clause}"
    if "GROUP BY" in sql_upper:
        group_match = re.search(r"GROUP\s+BY\s+(\w+)", details_sql, re.IGNORECASE)
        if group_match:
            group_col = group_match.group(1)
            where_for_count = re.search(r"WHERE\s+(.*?)\s+GROUP\s+BY", details_sql, re.IGNORECASE)
            if where_for_count:
                where_clause = f"WHERE {where_for_count.group(1)}"
            else:
                where_clause = ""
            return f"SELECT COUNT(DISTINCT {group_col}) FROM emp {where_clause}"
    return f"SELECT COUNT(*) FROM emp {where_clause}"
 
# ---------------- IS COUNT ONLY QUERY ----------------
def is_count_only_query(sql: str) -> bool:
    if not sql:
        return False
    sql_upper = sql.upper().strip()
    select_match = re.search(r"SELECT\s+(.*?)\s+FROM", sql_upper)
    if not select_match:
        return False
    select_clause = select_match.group(1).strip()
    if "COUNT(" in select_clause and "," not in select_clause:
        return True
    return False
 
# ---------------- NORMALIZE QUESTION FOR LLM ----------------
def normalize_question_for_llm(question: str) -> str:
    synonym_map = {
        'mobile': 'phone', 'mobile number': 'phone number',
        'contact': 'phone', 'contact number': 'phone number',
        'mail': 'email', 'mail address': 'email address', 'e-mail': 'email',
        'joined date': 'date of joining', 'joining date': 'date of joining',
        'join date': 'date of joining', 'doj': 'date of joining',
        'birth date': 'date of birth', 'birthday': 'date of birth', 'dob': 'date of birth',
        'job': 'designation', 'job title': 'designation',
        'position': 'designation', 'role': 'designation',
        'pay': 'salary', 'ctc': 'salary', 'compensation': 'salary',
        'pan card': 'pan', 'pan number': 'pan',
        'aadhaar': 'aadhar', 'adhaar': 'aadhar',
        'aadhaar number': 'aadhar number', 'aadhar card': 'aadhar',
        'bank account': 'bank account number',
        'marriage status': 'marital status',
        'martial status': 'marital status',
        'marrital status': 'marital status',
    }
    normalized = question
    for synonym, standard in synonym_map.items():
        pattern = r'\b' + re.escape(synonym) + r'\b'
        normalized = re.sub(pattern, standard, normalized, flags=re.IGNORECASE)
    if DEBUG and normalized.lower() != question.lower():
        print(f"📝 Normalized: '{question}' → '{normalized}'")
    return normalized
 
# ---------------- NORMALIZE SLASH DATES ----------------
def normalize_dates_in_question(question: str) -> str:
    def convert_date(match):
        d, m, y = match.group(1), match.group(2), match.group(3)
        try:
            day, month, year = int(d), int(m), int(y)
            if 1 <= day <= 31 and 1 <= month <= 12 and 2000 <= year <= 2099:
                return f"{year}-{month:02d}-{day:02d}"
        except ValueError:
            pass
        return match.group(0)
    pattern = r'\b(\d{1,2})[/\-](\d{1,2})[/\-](20\d{2})\b'
    normalized = re.sub(pattern, convert_date, question)
    if DEBUG and normalized != question:
        print(f"📅 Date normalized: '{question}' → '{normalized}'")
    return normalized
 
# ---------------- GENERATE SQL ----------------
def generate_sql(question: str) -> str:
    normalized_question = normalize_question_for_llm(question)
    normalized_question = normalize_dates_in_question(normalized_question)
 
    try:
        db = get_db()
        cur = db.cursor()
        cur.execute("SELECT DISTINCT empms FROM emp WHERE empms IS NOT NULL AND empms != '' AND empms != '--select--' LIMIT 5")
        empms_samples = [row[0] for row in cur.fetchall()]
        cur.execute("SELECT DISTINCT empgen FROM emp WHERE empgen IS NOT NULL AND empgen != '' LIMIT 5")
        empgen_samples = [row[0] for row in cur.fetchall()]
        cur.execute("SELECT DISTINCT empty FROM emp WHERE empty IS NOT NULL AND empty != '' AND empty != '--select--' LIMIT 8")
        empty_samples = [row[0] for row in cur.fetchall()]
        cur.execute("SELECT DISTINCT dept FROM emp WHERE dept IS NOT NULL AND dept != '' AND dept != '--select--' LIMIT 10")
        dept_samples = [row[0] for row in cur.fetchall()]
        cur.close()
        db.close()
        samples_text = f"""
ACTUAL DATABASE VALUES (use these EXACT values, not abbreviations):
- empms (marital status): {empms_samples}
  ⚠️ Use "Married" or "Single", NOT "M" or "S"
- empgen (gender): {empgen_samples}
  ⚠️ Use "M" or "F"
- empty (employee type): {empty_samples}
  ⚠️ Use full names like "Permanent", "Temporary", etc.
- dept (departments): {dept_samples}
  ⚠️ Use exact department names
"""
    except Exception as e:
        print(f"⚠️ Could not fetch DB samples: {e}")
        samples_text = ""
 
    prompt = f"""You are a strict MySQL query generator for the 'emp' employee database table.
Your ONLY job is to generate SQL for questions that can be answered using the exact columns listed below.
 
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DATABASE SCHEMA — ONLY THESE COLUMNS EXIST:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Table: emp
  emp_no    → Employee ID number
  empname   → Employee full name (SURNAME FIRSTNAME format, uppercase)
  empgen    → Gender (exactly 'M' or 'F')
  empph     → Phone number (only ONE phone column exists — empph)
  empemail  → Email address
  empdob    → Date of birth (YYYY-MM-DD)
  empdoj    → Date of joining (YYYY-MM-DD)
  dept      → Department name
  desg      → Designation / Job title
  empty     → Employee type (e.g. Permanent, Temporary, Internship)
  salary    → Salary amount
  pan       → PAN card number
  adn       → Aadhaar number
  bn        → Bank name
  ban       → Bank account number
  ifsc      → IFSC code
  uan       → Universal Account Number (PF related)
  epfn      → EPF number
  empms     → Marital status (exactly 'Married' or 'Single')
  empstatus → Employee status (0=Active/Working, 1=Resigned, 2=Terminated)
 
⚠️ THERE IS ONLY ONE PHONE COLUMN: empph
   NEVER use empph2, empph3, empph4 or any numbered variant — they do NOT exist.
   NEVER invent column names. Only use columns listed above.
 
DATE FORMAT RULE (CRITICAL):
- All dates in MySQL MUST use YYYY-MM-DD format
- BETWEEN '2025-10-12' AND '2026-05-12'  ← CORRECT
- BETWEEN '12/10/2025' AND '12/05/2026'  ← WRONG
- For year only: YEAR(empdoj) = 2024
- For month+year: YEAR(empdoj) = 2024 AND MONTH(empdoj) = 3
- For date range: empdoj BETWEEN 'YYYY-MM-DD' AND 'YYYY-MM-DD'
 
{samples_text}
 
CRITICAL COLUMN DISTINCTION (DO NOT CONFUSE):
- desg = Designation/Job Title (e.g., "WEB DEVELOPER", "SENIOR DESIGN ENGINEER")
- empty = Employee Type (e.g., "Permanent", "Temporary", "Internship")
 
When user asks "employee type", "employment type" → Use 'empty' column
When user asks "designation", "job", "position", "role" → Use 'desg' column
 
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🚫 OUT-OF-SCOPE RULE:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
The database does NOT contain: loans, bonuses, leave, attendance, performance,
training, certification, insurance, assets, projects, grievances, appraisals,
emergency contacts, salary structure/type, or any column NOT listed above.
 
Output EXACTLY this for out-of-scope:
SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1
 
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STRICT RULES (NEVER VIOLATE):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. ALWAYS use "FROM emp" in every query
2. ONLY generate SELECT queries
3. ONLY select columns the user explicitly asked for
4. NEVER select extra columns the user did not ask for
5. NEVER invent column names — only use columns from schema above
6. NEVER use empph2, empph3, empname2 or any numbered column variants
7. For "details of X" → use: SELECT empname, dept, desg, empph, empemail, empdoj FROM emp WHERE empname LIKE '%X%'
 
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
NAME MATCHING RULES (CRITICAL):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ALWAYS use LIKE with % wildcards for name matching — NEVER use exact equals:
- WRONG: WHERE empname = 'Konathala'  ← exact match will fail, names are stored in full uppercase
- RIGHT: WHERE empname LIKE '%KONATHALA%'
 
Split multi-word names and match each word separately:
- "gowri" → WHERE empname LIKE '%GOWRI%'
- "gowri lakshmi" → WHERE empname LIKE '%GOWRI%' AND empname LIKE '%LAKSHMI%'
- "konathala gowri lakshmi" → WHERE empname LIKE '%KONATHALA%' AND empname LIKE '%GOWRI%' AND empname LIKE '%LAKSHMI%'
- "starts with A" → empname LIKE 'A%'
- "ends with Kumar" → empname LIKE '%KUMAR'
 
DETAILS QUERIES — when user says "details of X", "X details", "show details of X":
→ ALWAYS generate: SELECT empname, dept, desg, empph, empemail, empdoj FROM emp WHERE empname LIKE '%X%'
→ NEVER add empph2, empph3 or any other invented columns
 
DESIGNATION MATCHING:
WHERE REPLACE(UPPER(desg), ' ', '') LIKE REPLACE(UPPER('%web developer%'), ' ', '')
 
DEPARTMENT MATCHING (always exact match, never LIKE):
WHERE UPPER(TRIM(dept)) = 'IT'  ← correct
WHERE dept LIKE '%IT%'  ← WRONG
 
DEPARTMENT vs DESIGNATION (CRITICAL):
"QC employees", "IT employees", "Security employees" → these mean DEPARTMENT filter
→ Use: WHERE UPPER(TRIM(dept)) = 'QC'
→ NEVER use: WHERE REPLACE(UPPER(desg), ' ', '') LIKE '%QC%'
 
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INTENT RULES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
COUNT ONLY → SELECT COUNT(*) FROM emp [WHERE ...]
COUNT OF CATEGORIES → SELECT COUNT(DISTINCT column) FROM emp
LIST ONLY → SELECT column FROM emp [WHERE ...]
AGGREGATE → SELECT AVG/SUM/MAX/MIN(salary) FROM emp [WHERE ...]
GROUP BY → SELECT dept, COUNT(*) FROM emp WHERE dept != '' AND dept != '--select--' GROUP BY dept
GENDER COUNT → SELECT empgen, COUNT(*) FROM emp [WHERE ...] GROUP BY empgen
 
MARITAL STATUS:
  "not married" / "unmarried" / "single" → empms = 'Single'
  "married" → empms = 'Married'
  NEVER use empms = 'M' or empms = 'S'
 
EMPLOYEE STATUS:
  "active" / "currently working" → empstatus = 0
  "resigned" → empstatus = 1
  "terminated" / "fired" → empstatus = 2
  "resigned and terminated" → empstatus IN (1, 2)
  NEVER use empstatus = 'active'
 
EMAIL DOMAINS → SELECT DISTINCT SUBSTRING_INDEX(empemail, '@', -1) as email_domain FROM emp
 
MULTIPLE DEPARTMENTS with "and" or "including":
  → SELECT dept, COUNT(*) FROM emp WHERE UPPER(TRIM(dept)) IN ('DEPT1', 'DEPT2') GROUP BY dept
 
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
VERBAL SYNONYMS — SAME MEANING, DIFFERENT WORDS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"headcount" / "strength" / "total" / "how many" / "count" → COUNT(*)
"show" / "list" / "display" / "give me" / "tell me" → SELECT empname FROM emp
"joined" / "joining date" / "date of joining" / "doj" → empdoj
"birth date" / "dob" / "birthday" / "born on" → empdob
"mobile" / "phone" / "contact" / "contact number" → empph
"mail" / "email" / "e-mail" / "email address" → empemail
"designation" / "job" / "role" / "position" / "job title" → desg
"employee type" / "employment type" / "emp type" → empty
"salary" / "pay" / "ctc" / "compensation" / "wage" → salary
"pan card" / "pan number" → pan
"aadhar" / "aadhaar" / "aadhar card" → adn
"bank account" / "account number" → ban
"marital status" / "marriage status" / "martial status" → empms
"active employee" / "working employee" / "current employee" → empstatus = 0
"ex-employee" / "resigned" / "left" / "quit" → empstatus = 1
"fired" / "dismissed" / "terminated" → empstatus = 2
"male and female" / "gender wise" / "gender split" / "male vs female" → GROUP BY empgen
"details" / "info" / "information" / "profile" → SELECT empname, dept, desg, empph, empemail, empdoj
 
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXAMPLES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Q: "details of konathala"
A: SELECT empname, dept, desg, empph, empemail, empdoj FROM emp WHERE empname LIKE '%KONATHALA%'
 
Q: "konathala details"
A: SELECT empname, dept, desg, empph, empemail, empdoj FROM emp WHERE empname LIKE '%KONATHALA%'
 
Q: "show the details of sheetal"
A: SELECT empname, dept, desg, empph, empemail, empdoj FROM emp WHERE empname LIKE '%SHEETAL%'
 
Q: "details of harsha"
A: SELECT empname, dept, desg, empph, empemail, empdoj FROM emp WHERE empname LIKE '%HARSHA%'
 
Q: "harsha details"
A: SELECT empname, dept, desg, empph, empemail, empdoj FROM emp WHERE empname LIKE '%HARSHA%'
 
Q: "details of gowri"
A: SELECT empname, dept, desg, empph, empemail, empdoj FROM emp WHERE empname LIKE '%GOWRI%'
 
Q: "info of susantha"
A: SELECT empname, dept, desg, empph, empemail, empdoj FROM emp WHERE empname LIKE '%SUSANTHA%'
 
Q: "profile of abhilash"
A: SELECT empname, dept, desg, empph, empemail, empdoj FROM emp WHERE empname LIKE '%ABHILASH%'
 
Q: "what is the gender of harsha"
A: SELECT empgen FROM emp WHERE empname LIKE '%HARSHA%'
 
Q: "employee type of konathala"
A: SELECT empty FROM emp WHERE empname LIKE '%KONATHALA%'
 
Q: "employment type of konathala"
A: SELECT empty FROM emp WHERE empname LIKE '%KONATHALA%'
 
Q: "what is the designation of konathala"
A: SELECT desg FROM emp WHERE empname LIKE '%KONATHALA%'
 
Q: "job of konathala"
A: SELECT desg FROM emp WHERE empname LIKE '%KONATHALA%'
 
Q: "permanent employees"
A: SELECT empname FROM emp WHERE empty = 'Permanent'
 
Q: "temporary employees"
A: SELECT empname FROM emp WHERE empty = 'Temporary'
 
Q: "internship employees"
A: SELECT empname FROM emp WHERE empty = 'Internship'
 
Q: "web developer employees"
A: SELECT empname FROM emp WHERE REPLACE(UPPER(desg), ' ', '') LIKE '%WEBDEVELOPER%'
 
Q: "show the pan and aadhaar of konathala"
A: SELECT pan, adn FROM emp WHERE empname LIKE '%KONATHALA%'
 
Q: "female employee count in production department"
A: SELECT COUNT(*) FROM emp WHERE empgen = 'F' AND UPPER(TRIM(dept)) = 'PRODUCTION'
 
Q: "female employee names and designations who joined in 2024"
A: SELECT empname, desg FROM emp WHERE empgen = 'F' AND YEAR(empdoj) = 2024
 
Q: "how many employees are there in IT department"
A: SELECT COUNT(*) FROM emp WHERE UPPER(TRIM(dept)) = 'IT'
 
Q: "overall strength"
A: SELECT COUNT(*) FROM emp
 
Q: "headcount"
A: SELECT COUNT(*) FROM emp
 
Q: "total employees"
A: SELECT COUNT(*) FROM emp
 
Q: "how many departments are there and what are those"
A: SELECT DISTINCT dept FROM emp
 
Q: "how many types of emails are there"
A: SELECT COUNT(DISTINCT SUBSTRING_INDEX(empemail, '@', -1)) FROM emp
 
Q: "how many types of departments are there"
A: SELECT COUNT(DISTINCT dept) FROM emp
 
Q: "how many types of designations are there"
A: SELECT COUNT(DISTINCT desg) FROM emp
 
Q: "how many types of email are there and what are those"
A: SELECT DISTINCT SUBSTRING_INDEX(empemail, '@', -1) as email_domain FROM emp
 
Q: "department wise head count"
A: SELECT dept, COUNT(*) FROM emp WHERE dept != '' AND dept != '--select--' GROUP BY dept
 
Q: "number of people in each department"
A: SELECT dept, COUNT(*) FROM emp WHERE dept != '' AND dept != '--select--' GROUP BY dept
 
Q: "bank details of gowri"
A: SELECT bn, ban, ifsc FROM emp WHERE empname LIKE '%GOWRI%'
 
Q: "how many employees are married"
A: SELECT COUNT(*) FROM emp WHERE empms = 'Married'
 
Q: "how many employees are single"
A: SELECT COUNT(*) FROM emp WHERE empms = 'Single'
 
Q: "how many employees are not married"
A: SELECT COUNT(*) FROM emp WHERE empms = 'Single'
 
Q: "employees who are not married"
A: SELECT empname FROM emp WHERE empms = 'Single'
 
Q: "how many employees have bank account in kmb"
A: SELECT COUNT(*) FROM emp WHERE UPPER(bn) LIKE '%KMB%'
 
Q: "employees with kmb bank account and their names"
A: SELECT empname FROM emp WHERE UPPER(bn) LIKE '%KMB%'
 
Q: "what is the average salary"
A: SELECT AVG(salary) FROM emp
 
Q: "what is the maximum salary"
A: SELECT MAX(salary) FROM emp
 
Q: "employee with highest salary"
A: SELECT empname FROM emp ORDER BY salary DESC LIMIT 1
 
Q: "average salary in IT department"
A: SELECT AVG(salary) FROM emp WHERE UPPER(TRIM(dept)) = 'IT'
 
Q: "employees without uan"
A: SELECT empname FROM emp WHERE uan IS NULL OR uan = '' OR uan = '0'
 
Q: "how many employees without uan"
A: SELECT COUNT(*) FROM emp WHERE uan IS NULL OR uan = '' OR uan = '0'
 
Q: "employees with no salary"
A: SELECT empname FROM emp WHERE salary IS NULL OR salary = 0
 
Q: "employees without salary"
A: SELECT empname FROM emp WHERE salary IS NULL OR salary = 0
 
Q: "average age of employees"
A: SELECT AVG(YEAR(CURDATE()) - YEAR(empdob)) FROM emp
 
Q: "employees above 40 years old"
A: SELECT empname FROM emp WHERE YEAR(CURDATE()) - YEAR(empdob) > 40
 
Q: "employees born before 1990"
A: SELECT empname FROM emp WHERE YEAR(empdob) < 1990
 
Q: "who took loan from the company"
A: SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1
 
Q: "employee attendance details"
A: SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1
 
Q: "employees with good performance"
A: SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1
 
Q: "employee bonus"
A: SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1
 
Q: "what type of salary does IT department follow"
A: SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1
 
Q: "salary structure of employees"
A: SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1
 
Q: "how many employees in IT and production department"
A: SELECT dept, COUNT(*) FROM emp WHERE UPPER(TRIM(dept)) IN ('IT', 'PRODUCTION') AND dept != '' AND dept != '--select--' GROUP BY dept
 
Q: "employees in IT and security department"
A: SELECT dept, COUNT(*) FROM emp WHERE UPPER(TRIM(dept)) IN ('IT', 'SECURITY') AND dept != '' AND dept != '--select--' GROUP BY dept
 
Q: "employees in store including those in house keeping"
A: SELECT empname FROM emp WHERE UPPER(TRIM(dept)) IN ('STORE', 'HOUSE KEEPING')
 
Q: "employees in store and house keeping show their names and departments"
A: SELECT empname, dept FROM emp WHERE UPPER(TRIM(dept)) IN ('STORE', 'HOUSE KEEPING')
 
Q: "count of employees in design and QC"
A: SELECT dept, COUNT(*) FROM emp WHERE UPPER(TRIM(dept)) IN ('DESIGN', 'QC') AND dept != '' AND dept != '--select--' GROUP BY dept
 
Q: "how many employees are active"
A: SELECT COUNT(*) FROM emp WHERE empstatus = 0
 
Q: "how many employees resigned"
A: SELECT COUNT(*) FROM emp WHERE empstatus = 1
 
Q: "how many employees were terminated"
A: SELECT COUNT(*) FROM emp WHERE empstatus = 2
 
Q: "active employees in IT department"
A: SELECT empname FROM emp WHERE empstatus = 0 AND UPPER(TRIM(dept)) = 'IT'
 
Q: "how many active employees in IT"
A: SELECT COUNT(*) FROM emp WHERE empstatus = 0 AND UPPER(TRIM(dept)) = 'IT'
 
Q: "how many male and female employees are in IT"
A: SELECT empgen, COUNT(*) FROM emp WHERE UPPER(TRIM(dept)) = 'IT' GROUP BY empgen
 
Q: "how many male vs female employees are in IT"
A: SELECT empgen, COUNT(*) FROM emp WHERE UPPER(TRIM(dept)) = 'IT' GROUP BY empgen
 
Q: "how many male and female employees"
A: SELECT empgen, COUNT(*) FROM emp GROUP BY empgen
 
Q: "gender wise count"
A: SELECT empgen, COUNT(*) FROM emp GROUP BY empgen
 
Q: "male vs female count"
A: SELECT empgen, COUNT(*) FROM emp GROUP BY empgen
 
Q: "male and female count"
A: SELECT empgen, COUNT(*) FROM emp GROUP BY empgen
 
Q: "gender split"
A: SELECT empgen, COUNT(*) FROM emp GROUP BY empgen
 
Q: "how many male employees"
A: SELECT COUNT(*) FROM emp WHERE empgen = 'M'
 
Q: "how many female employees"
A: SELECT COUNT(*) FROM emp WHERE empgen = 'F'
 
Q: "employees who resigned last month"
A: SELECT empname FROM emp WHERE empstatus = 1 AND YEAR(empdoj) = YEAR(CURDATE()) AND MONTH(empdoj) = MONTH(CURDATE()) - 1
 
Q: "how many employees resigned in 2024"
A: SELECT COUNT(*) FROM emp WHERE empstatus = 1 AND YEAR(empdoj) = 2024
 
Q: "terminated employees in production"
A: SELECT empname FROM emp WHERE empstatus = 2 AND UPPER(TRIM(dept)) = 'PRODUCTION'
 
Q: "department wise active employee count"
A: SELECT dept, COUNT(*) FROM emp WHERE empstatus = 0 AND dept != '' AND dept != '--select--' GROUP BY dept
 
Q: "resigned and terminated employees from security"
A: SELECT empname FROM emp WHERE empstatus IN (1, 2) AND UPPER(TRIM(dept)) = 'SECURITY'
 
Q: "resigned employees from security department"
A: SELECT empname FROM emp WHERE empstatus = 1 AND UPPER(TRIM(dept)) = 'SECURITY'
 
Q: "how many QC employees are there and what are their names"
A: SELECT empname FROM emp WHERE UPPER(TRIM(dept)) = 'QC'
 
Q: "QC employees"
A: SELECT empname FROM emp WHERE UPPER(TRIM(dept)) = 'QC'
 
Q: "production employees"
A: SELECT empname FROM emp WHERE UPPER(TRIM(dept)) = 'PRODUCTION'
 
Q: "employees without email"
A: SELECT empname FROM emp WHERE empemail IS NULL OR TRIM(empemail) = ''
 
Q: "employees with no phone number"
A: SELECT empname FROM emp WHERE empph IS NULL OR TRIM(empph) = '' OR empph = '0'
 
Q: "employees without UAN"
A: SELECT empname FROM emp WHERE uan IS NULL OR TRIM(uan) = '' OR uan = '0'
 
Q: "employees without bank details"
A: SELECT empname FROM emp WHERE ban IS NULL OR TRIM(ban) = '' OR ban = '0'
 
Q: "employees whose name starts with A"
A: SELECT empname FROM emp WHERE empname LIKE 'A%'
 
Q: "employees whose name ends with Kumar"
A: SELECT empname FROM emp WHERE empname LIKE '%KUMAR'
 
Q: "employees earning more than 80000"
A: SELECT empname FROM emp WHERE salary > 80000
 
Q: "employees with salary between 30000 and 60000"
A: SELECT empname FROM emp WHERE salary BETWEEN 30000 AND 60000
 
Q: "who earns more than 1 lakh"
A: SELECT empname FROM emp WHERE salary > 100000
 
Q: "top 5 highest paid employees"
A: SELECT empname, salary FROM emp ORDER BY salary DESC LIMIT 5
 
Q: "highest salary employee in IT"
A: SELECT empname FROM emp WHERE UPPER(TRIM(dept)) = 'IT' ORDER BY salary DESC LIMIT 1
 
Q: "employees not in IT department"
A: SELECT empname FROM emp WHERE UPPER(TRIM(dept)) != 'IT'
 
Q: "employees except security department"
A: SELECT empname FROM emp WHERE UPPER(TRIM(dept)) != 'SECURITY'
 
Q: "all departments except IT"
A: SELECT DISTINCT dept FROM emp WHERE UPPER(TRIM(dept)) != 'IT' AND TRIM(dept) != '' AND dept != '--select--'
 
Q: "employees joined between 2025-10-12 and 2026-05-12"
A: SELECT empname FROM emp WHERE empdoj BETWEEN '2025-10-12' AND '2026-05-12'
 
Q: "how many employees joined between 2025-01-01 and 2025-12-31"
A: SELECT COUNT(*) FROM emp WHERE empdoj BETWEEN '2025-01-01' AND '2025-12-31'
 
Q: "show employee name and designation of all managers"
A: SELECT empname, desg FROM emp WHERE REPLACE(UPPER(desg), ' ', '') LIKE '%MANAGER%'
 
Q: "who are the managers"
A: SELECT empname, desg FROM emp WHERE REPLACE(UPPER(desg), ' ', '') LIKE '%MANAGER%'
 
Q: "employees who are not married in production"
A: SELECT empname FROM emp WHERE empms = 'Single' AND UPPER(TRIM(dept)) = 'PRODUCTION'
 
Q: "unmarried employees in IT"
A: SELECT empname FROM emp WHERE empms = 'Single' AND UPPER(TRIM(dept)) = 'IT'
 
Q: "who has been working in IT the longest"
A: SELECT empname FROM emp WHERE UPPER(TRIM(dept)) = 'IT' AND empstatus = 0 ORDER BY empdoj ASC LIMIT 1
 
Q: "longest serving employee"
A: SELECT empname FROM emp WHERE empstatus = 0 ORDER BY empdoj ASC LIMIT 1
 
Q: "employees above 35 years old"
A: SELECT empname FROM emp WHERE YEAR(CURDATE()) - YEAR(empdob) > 35

Q: "employees above 40 years"
A: SELECT empname FROM emp WHERE YEAR(CURDATE()) - YEAR(empdob) > 40

Q: "average age of employees"
A: SELECT AVG(YEAR(CURDATE()) - YEAR(empdob)) FROM emp

Q: "average age in IT department"
A: SELECT AVG(YEAR(CURDATE()) - YEAR(empdob)) FROM emp WHERE UPPER(TRIM(dept)) = 'IT'

Q: "employees born in 1995"
A: SELECT empname FROM emp WHERE YEAR(empdob) = 1995

Q: "employees born before 1990"
A: SELECT empname FROM emp WHERE YEAR(empdob) < 1990

Q: "employees joined in Q1 2024"
A: SELECT empname FROM emp WHERE empdoj BETWEEN '2024-01-01' AND '2024-03-31'

Q: "employees joined in Q2 2025"
A: SELECT empname FROM emp WHERE empdoj BETWEEN '2025-04-01' AND '2025-06-30'

Q: "employees joined in Q3 2024"
A: SELECT empname FROM emp WHERE empdoj BETWEEN '2024-07-01' AND '2024-09-30'

Q: "employees joined in Q4 2024"
A: SELECT empname FROM emp WHERE empdoj BETWEEN '2024-10-01' AND '2024-12-31'

Q: "count male employees in each department"
A: SELECT dept, COUNT(*) FROM emp WHERE empgen = 'M' AND dept != '' AND dept != '--select--' GROUP BY dept

Q: "female employees department wise"
A: SELECT dept, COUNT(*) FROM emp WHERE empgen = 'F' AND dept != '' AND dept != '--select--' GROUP BY dept

Q: "employee number of harsha"
A: SELECT emp_no FROM emp WHERE empname LIKE '%HARSHA%'

Q: "epf number of konathala"
A: SELECT epfn FROM emp WHERE empname LIKE '%KONATHALA%'

Q: "narada details"
A: SELECT empname, dept, desg, empph, empemail, empdoj FROM emp WHERE empname LIKE '%NARADA%'

Q: "show me narada details"
A: SELECT empname, dept, desg, empph, empemail, empdoj FROM emp WHERE empname LIKE '%NARADA%'

Q: "prasanna profile"
A: SELECT empname, dept, desg, empph, empemail, empdoj FROM emp WHERE empname LIKE '%PRASANNA%'

Q: "varshitha information"
A: SELECT empname, dept, desg, empph, empemail, empdoj FROM emp WHERE empname LIKE '%VARSHITHA%'

Q: "employees with salary above average"
A: SELECT empname, salary FROM emp WHERE salary > (SELECT AVG(salary) FROM emp) ORDER BY salary DESC

Now generate SQL for this question:
Question: {normalized_question}
 
SQL (single line, starting with SELECT, no explanation, no markdown):"""
 
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1, "top_p": 0.9}
            },
            timeout=120
        )
        if response.status_code != 200:
            print(f"❌ Ollama error: {response.status_code}")
            return None
        text = response.json().get("response", "")
        for line in text.splitlines():
            line = line.strip()
            if line.upper().startswith("SELECT"):
                if " FROM " in line.upper():
                    return line
        print(f"⚠️  No valid SQL found in response")
        return None
    except requests.exceptions.Timeout:
        print(f"❌ Ollama timeout")
        return None
    except requests.exceptions.ConnectionError:
        print(f"❌ Ollama not running at {OLLAMA_URL}")
        return None
    except Exception as e:
        print(f"❌ Ollama request failed: {e}")
        return None
 
# ---------------- EXECUTE SQL WITH RETRY ----------------
def execute_sql_with_retry(sql: str, question: str, norm_q: str, requested_fields: str, filter_signature: str):
    try:
        db = get_db()
        cur = db.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        cols = [c[0] for c in cur.description]
        if DEBUG:
            print("🧪 SQL EXECUTION RESULT")
            print("   SQL:", sql)
            print("   Columns:", cols)
            print("   Rows:")
            for r in rows:
                print("    ", r)
        cur.close()
        db.close()
        if rows:
            return rows, cols, sql, "success"
        else:
            return rows, cols, sql, "no_results"
    except Exception as e:
        print(f"⚠️  SQL execution failed: {e}")
        print(f"   Failed SQL: {sql}")
        print(f"🔄 Retrying with fresh SQL generation...")
        new_sql = generate_sql(question)
        if new_sql and new_sql != sql:
            try:
                db = get_db()
                cur = db.cursor()
                cur.execute(new_sql)
                rows = cur.fetchall()
                cols = [c[0] for c in cur.description]
                cur.close()
                db.close()
                if rows:
                    save_to_cache(question, norm_q, new_sql, requested_fields, filter_signature)
                    return rows, cols, new_sql, "retry_success"
                else:
                    return rows, cols, new_sql, "retry_no_results"
            except Exception as e2:
                print(f"❌ Retry also failed: {e2}")
                return None, None, new_sql, "retry_failed"
        return None, None, sql, "failed"
 
# ---------------- ENSURE DETAILS SQL ----------------
def ensure_details_sql(sql: str, requested_fields: str) -> str:
    if not sql:
        return sql
    if "COUNT(" not in sql.upper():
        return sql
    sql_clean = re.sub(r"ORDER\s+BY.*", "", sql, flags=re.IGNORECASE)
    sql_clean = re.sub(r"LIMIT\s+\d+.*", "", sql_clean, flags=re.IGNORECASE)
    where_match = re.search(r"FROM\s+emp(.*)", sql_clean, re.IGNORECASE)
    where_clause = where_match.group(1) if where_match else ""
    fields = [f for f in requested_fields.split(",") if f and f != "COUNT"]
    if not fields:
        fields = ["empname"]
    select_cols = ", ".join(fields)
    return f"SELECT {select_cols} FROM emp {where_clause}"
 
# ---------------- FORMAT ANSWER ----------------
def format_answer(cols, rows, sql="", question=""):
    if not rows:
        return "No matching records found."
 
    if rows and cols and str(rows[0][0]) == 'OUT_OF_SCOPE':
        return "This information is not available in the employee database. I can only answer questions about employee details such as name, department, designation, salary, joining date, bank details, PAN, Aadhaar, UAN, marital status, and contact information."
 
    is_entity, entity_col, extract_domain = is_entity_type_query(question)
 
    if is_count_only_query(sql):
        return str(rows[0][0])
 
    if len(rows) == 1 and len(cols) == 1:
        col_name = str(cols[0]).lower()
        if any(agg in col_name for agg in ['avg(', 'sum(', 'max(', 'min(', 'count(']):
            val = rows[0][0]
            if val is not None:
                if isinstance(val, float):
                    return f"{val:.2f}"
                return str(val)
            return "0"
 
    if "GROUP BY" in sql.upper() and len(cols) == 2:
        if any("count" in str(c).lower() for c in cols):
            count_col_idx = None
            group_col_idx = None
            for i, col in enumerate(cols):
                if "count" in str(col).lower():
                    count_col_idx = i
                else:
                    group_col_idx = i
            if count_col_idx is not None and group_col_idx is not None:
                result = []
                for r in rows:
                    group_val = str(r[group_col_idx]).strip()
                    count_val = str(r[count_col_idx])
                    if group_val and group_val != "--select--" and group_val != "0":
                        # Translate M/F to Male/Female for gender grouping
                        if cols[group_col_idx].lower() == 'empgen':
                            group_display = "Male" if group_val == "M" else "Female" if group_val == "F" else group_val
                        else:
                            group_display = group_val
                        result.append(f"{group_display}: {count_val}")
                if DEBUG:
                    print("   GROUP BY COUNT FORMAT:", result)
                return "\n".join(result)
 
    if len(rows) == 1 and len(cols) == 1:
        val = str(rows[0][0])
        if cols[0].lower() == "empgen":
            return "Male" if val == "M" else "Female" if val == "F" else val
        return val
 
    if DEBUG:
        print("🧪 FORMAT ANSWER DEBUG")
        print("   Columns:", cols)
        print("   Raw rows:", rows)
        print("   Is entity query:", is_entity)
 
    if len(cols) == 1 and (cols[0].lower() in ENTITY_COLUMNS or cols[0].lower() == 'email_domain'):
        cleaned = []
        for r in rows:
            v = str(r[0]).strip()
            if v and v != "--select--" and v != "0":
                cleaned.append(v)
        if DEBUG:
            print("   ENTITY LIST CLEANED:", cleaned)
        return "\n".join(cleaned)
 
    if len(cols) == 2 and "empname" in [c.lower() for c in cols]:
        name_index = [c.lower() for c in cols].index("empname")
        value_index = 1 - name_index
        result = []
        for r in rows:
            val = r[value_index]
            # Skip empty/zero values — same logic as multi-column block
            if val is None or str(val).strip() in ("", "0"):
                result.append(f"{r[name_index]}")
            else:
                result.append(f"{r[name_index]} – {val}")
    return "\n".join(result)
 
    if "empname" in [c.lower() for c in cols]:
        name_index = [c.lower() for c in cols].index("empname")
        result = []
        for r in rows:
            block = []
            block.append(str(r[name_index]))
            for i, col in enumerate(cols):
                if i == name_index:
                    continue
                val = r[i]
                if val is None or str(val).strip() == "" or str(val).strip() == "0":
                    continue
                block.append(f"{col.upper()}: {val}")
            if DEBUG:
                print("   PERSON BLOCK:", block)
            result.append("\n".join(block))
        return "\n\n".join(result)
 
    if DEBUG:
        print("   FALLBACK FORMAT USED")
    return "\n\n".join(
        ", ".join(str(v) for v in row)
        for row in rows
    )
 
 
# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")
 
@app.route("/ask", methods=["POST"])
def ask():
    raw_q = request.json.get("question", "").strip()
    valid, msg = is_valid_question(raw_q)
    if not valid:
        return jsonify({"answer": msg})
    if not raw_q:
        return jsonify({"answer": "Please ask a question."})
 
    norm_q = normalize_question(raw_q)
    requested_fields = extract_requested_fields(raw_q)
    filters = extract_filters(raw_q)
 
    print(f"\n{'='*80}")
    print(f"🔍 Question: {raw_q}")
    print(f"📊 Fields: {requested_fields}")
    print(f"🔧 Filters: {filters}")
    print(f"{'='*80}")
 
    bypass_cache, bypass_reason = should_bypass_cache(raw_q)
    if bypass_cache:
        print(f"⚠️  BYPASSING CACHE: {bypass_reason}")
 
    is_entity, entity_col, extract_domain = is_entity_type_query(raw_q)
 
    if is_entity and entity_col:
        print(f"🎯 Entity type query: {entity_col}")
        has_list_intent = any(phrase in raw_q.lower() for phrase in ['what are those', 'what are they',
                                                                       'show them', 'list them', 'and what are'])
        sql = generate_sql(raw_q)
        if not sql:
            return jsonify({"answer": "I couldn't generate a query. Please rephrase.", "sql": "NO_SQL", "source": "generation_failed"})
        if 'OUT_OF_SCOPE' in sql.upper():
            return jsonify({
                "answer": "This information is not available in the employee database. I can only answer questions about employee details such as name, department, designation, salary, joining date, bank details, PAN, Aadhaar, UAN, marital status, and contact information.",
                "sql": sql, "source": "out_of_scope"
            })
        sql = fix_multi_intent_sql(sql, raw_q)
        sql = sanitize_sql(sql)
        if not sql:
            return jsonify({"answer": "I couldn't generate a valid query. Please rephrase.", "sql": "NO_SQL", "source": "pipeline_failed"})
 
        if has_list_intent:
            rows, cols, _, status = execute_sql_with_retry(sql, raw_q, norm_q, requested_fields, filters)
            if status in ["success", "no_results"]:
                if extract_domain:
                    count_sql = "SELECT COUNT(DISTINCT SUBSTRING_INDEX(empemail, '@', -1)) FROM emp"
                else:
                    count_sql = f"SELECT COUNT(DISTINCT {entity_col}) FROM emp"
                where_match = re.search(r"WHERE\s+(.*?)(?:ORDER BY|$)", sql, re.IGNORECASE)
                if where_match:
                    count_sql += f" WHERE {where_match.group(1)}"
                count_rows, _, _, _ = execute_sql_with_retry(count_sql, raw_q, norm_q, "COUNT", filters)
                count = count_rows[0][0] if count_rows else 0
                answer = f"{count}\n\n{format_answer(cols, rows, sql, raw_q)}"
                save_to_cache(raw_q, norm_q, sql, requested_fields, filters)
                return jsonify({"answer": answer, "sql": sql, "source": "entity_type_list"})
        else:
            rows, cols, _, status = execute_sql_with_retry(sql, raw_q, norm_q, requested_fields, filters)
            if status in ["success", "no_results"]:
                if rows and not bypass_cache:
                    save_to_cache(raw_q, norm_q, sql, requested_fields, filters)
                return jsonify({"answer": format_answer(cols, rows, sql, raw_q), "sql": sql, "source": "entity_type_count"})
 
    if detect_multi_intent(raw_q) and not is_entity:
        print(f"🎯 Multi-intent: COUNT + DETAILS")
        detail_fields = requested_fields.replace("COUNT,", "").replace(",COUNT", "").replace("COUNT", "")
        details_sql = generate_sql(raw_q)
        if not details_sql:
            return jsonify({"answer": "I couldn't generate a query. Please rephrase.", "sql": "NO_SQL", "source": "generation_failed"})
        if 'OUT_OF_SCOPE' in details_sql.upper():
            return jsonify({
                "answer": "This information is not available in the employee database. I can only answer questions about employee details such as name, department, designation, salary, joining date, bank details, PAN, Aadhaar, UAN, marital status, and contact information.",
                "sql": details_sql, "source": "out_of_scope"
            })
        details_sql = ensure_details_sql(details_sql, detail_fields)
        details_sql = fix_name_exact_to_like(details_sql)
        details_sql = strip_hallucinated_columns(details_sql)
        details_sql = sanitize_sql(details_sql)
        details_sql = ensure_name_in_select(details_sql, detail_fields)
        details_sql = fix_redundant_group_by(details_sql)
        details_sql = fix_count_query(details_sql, raw_q)
        details_sql = fix_multi_intent_sql(details_sql, raw_q)
        if not details_sql:
            return jsonify({"answer": "I couldn't generate a valid query. Please rephrase.", "sql": "NO_SQL", "source": "pipeline_failed"})
        rows, cols, _, status = execute_sql_with_retry(details_sql, raw_q, norm_q, detail_fields, filters)
        if status in ["success", "no_results"]:
            count_sql = generate_count_from_details_sql(details_sql)
            count_rows, _, _, _ = execute_sql_with_retry(count_sql, raw_q, norm_q, "COUNT", filters)
            count = count_rows[0][0] if count_rows else 0
            answer = f"{count}\n\n{format_answer(cols, rows, details_sql, raw_q)}"
            if not bypass_cache:
                save_to_cache(raw_q, norm_q, details_sql, requested_fields, filters)
            return jsonify({"answer": answer, "sql": details_sql, "source": "multi_intent"})
 
    cached_sql, cache_type = None, None
    if not bypass_cache:
        cached_sql, cache_type = search_cache(norm_q, requested_fields, filters)
    else:
        print(f"   Skipping cache lookup")
 
    if cached_sql:
        print(f"📦 Using cached SQL ({cache_type})")
        rows, cols, sql, status = execute_sql_with_retry(cached_sql, raw_q, norm_q, requested_fields, filters)
        if status in ["success", "no_results"]:
            if rows and not bypass_cache:
                save_to_cache(raw_q, norm_q, sql, requested_fields, filters)
            return jsonify({"answer": format_answer(cols, rows, sql, raw_q), "sql": sql, "source": f"cache_{cache_type}"})
 
    print(f"⚡ Generating fresh SQL from model...")
    multi_depts = detect_multiple_departments(raw_q)
    if multi_depts:
        print(f"🎯 Multiple departments: {multi_depts}")
        dept_list = "', '".join(multi_depts)
        sql = f"SELECT dept, COUNT(*) FROM emp WHERE UPPER(TRIM(dept)) IN ('{dept_list}') AND dept != '' AND dept != '--select--' GROUP BY dept"
        print(f"   Generated SQL: {sql}")
    else:
        sql = generate_sql(raw_q)
 
    if sql and 'OUT_OF_SCOPE' in sql.upper():
        print(f"🚫 OUT_OF_SCOPE detected")
        return jsonify({
            "answer": "This information is not available in the employee database. I can only answer questions about employee details such as name, department, designation, salary, joining date, bank details, PAN, Aadhaar, UAN, marital status, and contact information.",
            "sql": sql, "source": "out_of_scope"
        })
 
    if not sql or not is_safe_sql(sql):
        return jsonify({"answer": "I couldn't understand your question. Please rephrase it.", "sql": sql or "NO_SQL", "source": "generation_failed"})
 
    is_valid_cols, col_error = validate_sql_columns(sql, raw_q)
    if not is_valid_cols:
        print(f"⚠️  Invalid column selection: {col_error} — Regenerating...")
        sql = generate_sql(raw_q)
        is_valid_cols, col_error = validate_sql_columns(sql, raw_q)
        if not is_valid_cols:
            return jsonify({"answer": "I couldn't generate the right query. Please try rephrasing.", "sql": sql, "source": "validation_failed"})
 
    is_confident, confidence_reason = check_sql_confidence(sql, raw_q)
    if not is_confident:
        print(f"⚠️  Low confidence: {confidence_reason} — Regenerating...")
        sql = generate_sql(raw_q)
        is_confident, confidence_reason = check_sql_confidence(sql, raw_q)
        if not is_confident:
            print(f"❌ Still low confidence: {confidence_reason}")
            return jsonify({"answer": "I'm not confident about this query. Could you rephrase your question more clearly?", "sql": sql, "source": "low_confidence"})
    else:
        if DEBUG:
            print(f"✅ Confidence check passed: {confidence_reason}")
 
    # Full pipeline — fix_name_exact_to_like and strip_hallucinated_columns MUST run before sanitize_sql
    sql = fix_name_exact_to_like(sql)
    sql = strip_hallucinated_columns(sql)
    sql = sanitize_sql(sql)
    sql = ensure_name_in_select(sql, requested_fields)
    sql = fix_group_by_missing_column(sql)
    sql = fix_redundant_group_by(sql)
    sql = fix_count_query(sql, raw_q)
    sql = fix_multi_intent_sql(sql, raw_q)
 
    if not sql:
        return jsonify({"answer": "I couldn't generate a valid query. Please rephrase.", "sql": "NO_SQL", "source": "pipeline_failed"})
 
    rows, cols, _, status = execute_sql_with_retry(sql, raw_q, norm_q, requested_fields, filters)
 
    if rows and not bypass_cache:
        save_to_cache(raw_q, norm_q, sql, requested_fields, filters)
 
    print(f"📊 Results: {len(rows) if rows else 0} rows")
    print(f"{'='*80}\n")
 
    return jsonify({"answer": format_answer(cols, rows, sql, raw_q), "sql": sql, "source": "model_fresh"})
 
 
# ---------------- UTILITY ROUTES ----------------
@app.route("/cache/stats", methods=["GET"])
def cache_stats():
    try:
        df = pd.read_csv(CACHE_FILE)
        return jsonify({
            "total_entries": len(df),
            "total_success_count": int(df["success_count"].sum()) if "success_count" in df.columns else 0,
            "unique_fields": df["requested_fields"].nunique() if "requested_fields" in df.columns else 0
        })
    except:
        return jsonify({"error": "Cache stats unavailable"})
 
@app.route("/cache/clear", methods=["POST"])
def clear_cache():
    try:
        if os.path.exists(CACHE_FILE):
            os.remove(CACHE_FILE)
        init_cache()
        return jsonify({"message": "Cache cleared successfully"})
    except Exception as e:
        return jsonify({"error": str(e)})
 
# ---------------- RUN ----------------
if __name__ == "__main__":
    print("\n" + "="*80)
    print("🚀 Employee AI Assistant - Production Ready")
    print("="*80)
    print(f"📊 Cache file: {CACHE_FILE}")
    print(f"🤖 Model: {OLLAMA_MODEL}")
    print(f"🔗 Ollama URL: {OLLAMA_URL}")
    print("="*80 + "\n")
    app.run(debug=False, host='0.0.0.0', port=5001)