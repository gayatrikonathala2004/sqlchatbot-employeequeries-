from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import mysql.connector
import torch
import os
import re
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
SIM_THRESHOLD = 0.90  # Increased from 0.85 for stricter matching (prevents false positives)
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1:8b-instruct-q4_K_M"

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
    elif "male" in q:
        filters.append("empgen=M")

    dept_match = re.search(r'\b(it|security|production|facility|design|qc|management|maintenance|store|house keeping|kitchen|sales|civil|medical|logistics|iot|precision manufacturing|pso armed|driver)\b', q, re.IGNORECASE)
    if dept_match:
        filters.append(f"dept={dept_match.group().upper()}")

    # Extract year
    year_match = re.search(r'20\d{2}', q)
    if year_match:
        filters.append(f"year={year_match.group()}")
    
    # Extract ALL months mentioned (not just first) for better cache differentiation
    months_full = ['january', 'february', 'march', 'april', 'may', 'june',
                   'july', 'august', 'september', 'october', 'november', 'december']
    months_short = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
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
    
    # Add month filter based on how many months found
    if len(mentioned_months) == 1:
        filters.append(f"month={mentioned_months[0]}")
    elif len(mentioned_months) > 1:
        # Multiple months = month range
        filters.append(f"month_range={'-'.join(sorted(mentioned_months))}")
    
    # Extract specific names mentioned (for person-specific queries)
    # Common names in your database
    common_names = ['harsha', 'gowri', 'konathala', 'varshitha', 'joshitha', 
                    'prasanna', 'abhilash', 'narada', 'susantha']
    for name in common_names:
        if name in q:
            filters.append(f"name={name}")
            break
    
    # Extract marital status
    if 'married' in q and 'unmarried' not in q:
        filters.append("empms=Married")
    elif 'single' in q or 'unmarried' in q:
        filters.append("empms=Single")
    
    # Extract employee type
    emp_types = ['permanent', 'temporary', 'internship', 'part-time', 'full-time']
    for emp_type in emp_types:
        if emp_type in q:
            filters.append(f"emptype={emp_type}")
            break
    
    # Extract date range indicator (for cache differentiation)
    # FIX: Proper operator precedence with parentheses
    if 'between' in q or ('from' in q and 'to' in q):
        filters.append("daterange=true")

    if any(word in q for word in ['active', 'working', 'currently working']):
        filters.append("empstatus=0")
    elif any(word in q for word in ['resigned', 'resignation']):
        filters.append("empstatus=1")
    elif any(word in q for word in ['terminated', 'termination', 'fired', 'dismissed']):
        filters.append("empstatus=2")
    
    return ";".join(sorted(filters))

# ---------------- DETECT MULTIPLE DEPARTMENTS ----------------
def detect_multiple_departments(question: str) -> list:
    """
    Detect if user asks about multiple specific departments.
    Returns: list of department names, or empty list if not applicable
    """
    q = question.lower()
    
    # All possible departments in your database
    all_depts = {
        'it': 'IT',
        'security': 'SECURITY',
        'production': 'PRODUCTION',
        'facility': 'FACILITY',
        'design': 'DESIGN',
        'qc': 'QC',
        'management': 'MANAGEMENT',
        'maintenance': 'MAINTENANCE',
        'store': 'STORE',
        'house keeping': 'HOUSE KEEPING',
        'kitchen': 'KITCHEN',
        'sales': 'SALES',
        'civil': 'CIVIL',
        'medical': 'MEDICAL',
        'logistics': 'LOGISTICS',
        'iot': 'IOT',
        'precision manufacturing': 'PRECISION MANUFACTURING',
        'pso armed': 'PSO ARMED',
        'driver': 'DRIVER'
    }
    
    # Find all departments mentioned in the question
    mentioned = []
    for dept_key, dept_upper in all_depts.items():
        if dept_key in q:
            # Make sure it's a word boundary match (not part of another word)
            if re.search(r'\b' + re.escape(dept_key) + r'\b', q):
                mentioned.append(dept_upper)
    
    # Only return if:
    # 1. Multiple departments found
    # 2. Question has "and" (indicates listing multiple departments)
    # 3. Question is asking for count/employees
    if len(mentioned) >= 2 and ' and ' in q:
        if any(word in q for word in ['how many', 'count', 'employees', 'employee']):
            return mentioned
    
    return []

# ---------------- DETECT CACHE-BYPASS QUERIES ----------------
def should_bypass_cache(question: str) -> tuple:
    """
    Detect if query should bypass cache due to:
    1. Relative/dynamic dates (last month, yesterday, this year)
    2. Date ranges (between X and Y, from X to Y)
    3. Complex temporal queries that change over time
    
    Returns: (should_bypass, reason)
    """
    q = question.lower()
    
    # Relative date indicators (time-dependent - should NOT cache)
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
    
    # Date range indicators (between, from-to)
    date_range_patterns = [
        r'between\s+\w+\s+and\s+\w+',  # between january and march
        r'from\s+\w+\s+to\s+\w+',       # from jan to mar
        r'in\s+\w+\s+and\s+\w+',        # in january and february
    ]
    
    for pattern in date_range_patterns:
        if re.search(pattern, q):
            return True, "date_range"
    
    # Month-specific queries (need exact month match in cache)
    months = ['january', 'february', 'march', 'april', 'may', 'june',
              'july', 'august', 'september', 'october', 'november', 'december',
              'jan', 'feb', 'mar', 'apr', 'may', 'jun',
              'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
    
    mentioned_months = [month for month in months if month in q]
    if mentioned_months:
        # If query has month, it needs exact match, not semantic similarity
        return True, f"month_specific:{','.join(mentioned_months)}"
    
    return False, ""


# ---------------- INIT CSV CACHE ----------------
def init_cache():
    """Initialize cache file with proper structure."""
    if not os.path.exists(CACHE_FILE):
        df = pd.DataFrame(columns=[
            "user_question",
            "normalized_question", 
            "embedding",
            "generated_sql",
            "requested_fields",
            "filter_signature",
            "success_count",
            "timestamp"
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
    """Get database connection with error handling."""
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

# ---------------- NEW: DETECT ENTITY TYPE QUERIES ----------------
def is_entity_type_query(question: str) -> tuple:
    """
    Detect if the question is asking about types/categories of entities (not employees).
    Returns: (is_entity_query, entity_column, extract_domain)
    """
    q = question.lower()
    
    # Email domain types - trigger on "types of email" OR "email types" OR count questions about emails
    if any(phrase in q for phrase in ['types of email', 'email types', 'email domains', 'kinds of email',
                                       'different types of email', 'different email']):
        return True, 'empemail', True
    
    # Department types - trigger on asking about department types/categories
    if any(phrase in q for phrase in ['types of department', 'department types', 'kinds of department',
                                       'different departments', 'different types of department']):
        return True, 'dept', False
    
    # Designation types
    if any(phrase in q for phrase in ['types of designation', 'designation types', 'kinds of designation',
                                       'different designations', 'different types of designation']):
        return True, 'desg', False
    
    # Employee type categories
    if any(phrase in q for phrase in ['types of employee type', 'employee type categories', 
                                       'employment types', 'different employee types']):
        return True, 'empty', False
    
    # Special: "how many X are there" queries for entity counts
    # These ask for count of categories, not count of people
    if 'how many' in q or 'count' in q or 'number of' in q:
        # Check if asking about entity categories
        if any(phrase in q for phrase in ['departments', 'designations', 'employee types']):
            # If also has "and what are" or similar, it's multi-intent
            has_list_intent = any(phrase in q for phrase in ['what are those', 'what are they', 
                                                               'show them', 'list them', 'and what are'])
            
            if 'department' in q:
                return has_list_intent, 'dept', False
            elif 'designation' in q:
                return has_list_intent, 'desg', False
            elif 'employee type' in q or 'employment type' in q:
                return has_list_intent, 'empty', False
    
    return False, None, False

# ---------------- IMPROVED MULTI-INTENT DETECTION ----------------
def detect_multi_intent(question):
    """Detect if question requires both count and details."""
    q = question.lower()

    # Count indicators (more comprehensive)
    count_indicators = [
        "count", "how many", "total", "number of", "headcount",
        "overall strength", "total number", "total count"
    ]
    
    # Detail indicators (what to show along with count)
    detail_indicators = [
        "name", "names", "designation", "phone", "details", "joining", 
        "pan", "aadhar", "adhaar", "email", "show", "display", "list",
        "who are", "what are", "which are"
    ]

    has_count = any(indicator in q for indicator in count_indicators)
    has_details = any(indicator in q for indicator in detail_indicators)

    # Special case: "how many X are there and what/who are those"
    if has_count and ("what are" in q or "who are" in q or "which are" in q):
        return True

    return has_count and has_details

# ---------------- EXTRACT REQUESTED FIELDS (IMPROVED) ----------------
def extract_requested_fields(question: str) -> str:
    """
    Determine what fields the user is asking for.
    COUNT is now treated as an additional flag, not a replacement.
    """
    q = question.lower()
    fields = set()
    
    # Check for count intent (more comprehensive)
    count_words = [
        'count', 'how many', 'headcount', 'total number', 
        'number of', 'overall strength', 'total count', 'total'
    ]
    is_count = any(word in q for word in count_words)
    
    # Special cases
    if any(phrase in q for phrase in ['all details', 'full details', 'complete details', 
                                       'everything', 'complete information', 'full information']):
        return '*'
    
    # Bank details (composite)
    if 'bank details' in q or 'bank information' in q:
        fields.update(['bn', 'ban', 'ifsc'])
    
    # Individual field detection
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
        'empty': ['employee type', 'emp type', 'type'],
        'bn': ['bank name'],
        'ban': ['bank account', 'account number'],
        'ifsc': ['ifsc', 'ifsc code'],
        'uan': ['uan', 'uan number'],
        'epfn': ['epf', 'epf number']
    }
    
    for field, keywords in field_keywords.items():
        if any(keyword in q for keyword in keywords):
            fields.add(field)
    
    # Add COUNT as additional flag if detected
    if is_count:
        fields.add("COUNT")
    
    # Default to empname if no specific field detected but asking about employees
    if not fields and any(word in q for word in ['employee', 'person', 'who', 'whose']):
        fields.add('empname')
    
    return ','.join(sorted(fields)) if fields else ''

# ---------------- NORMALIZE QUESTION ----------------
def normalize_question(q: str) -> str:
    """Normalize question for consistent cache matching."""
    q = q.lower()
    q = re.sub(r"[^\w\s]", "", q)
    q = " ".join(q.split())
    return q

def is_valid_question(q: str) -> tuple:
    q_lower = q.lower().strip()

    # 🚫 Reject very small questions
    if len(q_lower) < 3:
        return False, "Please enter a complete question."

    words = q_lower.split()
    if len(words) == 1 and len(words[0]) < 3:
        return False, "Please ask a complete question."

    # 🚫 Reject write / update / delete / modify requests
    # Note: "distinct" is NOT included - it's a legitimate SQL read operation
    forbidden_intents = [
        "update", "change", "modify", "edit", "delete","alter",
        "remove", "insert", "add new", "create new", "replace",
        "set", "correct", "fix"
    ]

    if any(word in q_lower for word in forbidden_intents):
        return False, "This assistant supports only read-only employee data queries."

    return True, ""

# ---------------- SEARCH CACHE ----------------
def search_cache(norm_q, requested_fields, filter_signature):
    if not os.path.exists(CACHE_FILE):
        return None, None

    try:
        df = pd.read_csv(CACHE_FILE)

        df_filtered = df[
            (df["requested_fields"] == requested_fields) &
            (df["filter_signature"] == filter_signature)
        ]

        if df_filtered.empty:
            return None, None

        # EXACT MATCH (always preferred)
        exact = df_filtered[df_filtered["normalized_question"] == norm_q]

        if not exact.empty:
            return exact.iloc[0]["generated_sql"], "exact"

        # For temporal/date queries, require EXACT match only (no semantic matching)
        # Check if filter signature contains temporal indicators
        has_temporal_filter = any(indicator in filter_signature for indicator in 
                                  ['year=', 'month=', 'daterange=', 'relative_date='])
        
        if has_temporal_filter:
            # Temporal queries require exact match - no semantic similarity
            if DEBUG:
                print(f"   🕐 Temporal query detected - requiring exact match only")
            return None, None

        # CRITICAL CHANGE FOR 100% ACCURACY:
        # Disable semantic matching entirely to prevent ALL cache-related errors
        # Trade-off: Lower cache hit rate (~30% vs ~60%), but ZERO wrong answers
        #
        # The problem: Semantic similarity cannot determine if two queries need different SQL
        # Example:
        #   Q1: "how many employees joined in 2024" (50 employees)
        #   Q2: "how many employees joined in january 2024" (15 employees)  
        #   Similarity: 0.91 → would hit cache → WRONG RESULT (returns 50 instead of 15)
        #
        # Solution: Only allow EXACT question matches
        # This means users must ask questions the exact same way to hit cache,
        # but guarantees 100% correct results
        
        if DEBUG:
            print(f"   ℹ️  No exact match found - will generate fresh SQL for accuracy")
        
        return None, None
        
        # REMOVED: Semantic matching code
        # If you want to re-enable it (not recommended), uncomment below:
        """
        # SEMANTIC MATCH (for non-temporal queries only)
        q_emb = embedder.encode(norm_q, convert_to_tensor=True)

        stored_embs = torch.tensor(
            np.vstack(df_filtered["embedding"].apply(eval).values),
            dtype=q_emb.dtype
        )

        scores = util.cos_sim(q_emb, stored_embs)[0]
        best_idx = int(scores.argmax())
        best_score = float(scores[best_idx])

        # Use stricter threshold for better accuracy
        if best_score >= SIM_THRESHOLD:
            if DEBUG:
                print(f"   📊 Semantic match found (score: {best_score:.3f})")
            return df_filtered.iloc[best_idx]["generated_sql"], "semantic"

        return None, None
        """

    except Exception as e:
        if DEBUG:
            print(f"   ⚠️  Cache search error: {e}")
        return None, None

# ---------------- SAVE TO CACHE ----------------
def save_to_cache(raw_q: str, norm_q: str, sql: str, requested_fields: str, filter_signature: str):
    """Save successful query to cache."""
    try:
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
    """Verify SQL is a safe SELECT query."""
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
    """
    Validate that SQL doesn't select random columns the user didn't ask for.
    Returns: (is_valid, error_message)
    """
    if not sql:
        return True, ""
    
    sql_lower = sql.lower()
    q_lower = question.lower()
    
    # Extract SELECT clause
    select_match = re.search(r"select\s+(.*?)\s+from", sql_lower, re.IGNORECASE)
    if not select_match:
        return True, ""
    
    select_clause = select_match.group(1).strip()
    
    # Allow aggregate functions, DISTINCT, and wildcards
    if any(keyword in select_clause for keyword in ['count(', 'avg(', 'sum(', 'max(', 'min(', 
                                                      'distinct', '*', 'substring_index']):
        return True, ""
    
    # Check if selecting multiple person-detail columns without user asking for them
    # This catches cases like: "how many types of emails" → SELECT empname, empemail, empty
    selected_cols = [col.strip() for col in select_clause.split(',')]
    
    # If selecting 2+ columns, make sure user asked for those fields
    if len(selected_cols) >= 2:
        # Common columns that shouldn't appear together unless explicitly requested
        unwanted_combos = [
            (['empname', 'empemail', 'empty'], 'types of email'),
            (['empname', 'empemail'], 'email'),
            (['empname', 'empty'], 'employee type'),
            (['empname', 'dept'], 'department')
        ]
        
        for cols, topic in unwanted_combos:
            # If SQL selects these columns but question is just asking about the topic count
            if all(col in select_clause for col in cols):
                # And question has "how many" but doesn't ask for "names" or "details"
                if topic in q_lower and 'how many' in q_lower:
                    if not any(word in q_lower for word in ['name', 'names', 'details', 'list', 'show who']):
                        return False, f"Query selecting too many columns ({cols}) for a count question"
    
    return True, ""


# ---------------- SQL CONFIDENCE CHECK ----------------
def check_sql_confidence(sql: str, question: str) -> tuple:
    """
    Check if the generated SQL makes sense for the question.
    Returns: (is_confident, reason)
    
    This catches common LLM mistakes like:
    - User asks "how many" but SQL doesn't have COUNT
    - User mentions filter (IT, female) but SQL has no WHERE clause
    - User asks about department but SQL selects unrelated columns
    """
    if not sql:
        return False, "No SQL generated"
    
    sql_upper = sql.upper()
    q_lower = question.lower()
    
    # Check for OUT_OF_SCOPE - this is always valid
    if 'OUT_OF_SCOPE' in sql_upper:
        return True, "Out of scope query"
    
    # ========== CHECK 1: COUNT INTENT WITHOUT COUNT/DISTINCT ==========
    # If question has "how many", "count", "total number", etc.
    # Then SQL should have COUNT( or DISTINCT
    count_words = ['how many', 'count', 'total number', 'number of', 'overall strength']
    has_count_intent = any(word in q_lower for word in count_words)
    
    if has_count_intent:
        # SQL should have COUNT( or DISTINCT (for entity types)
        if 'COUNT(' not in sql_upper and 'DISTINCT' not in sql_upper:
            # Exception: GROUP BY queries are okay
            if 'GROUP BY' not in sql_upper:
                return False, "Question asks for count but SQL has no COUNT or DISTINCT"
    
    # ========== CHECK 2: ENTITY QUESTION WITH EMPLOYEE COLUMNS ==========
    # If user asks about entity types (departments, emails, designations)
    # SQL should NOT select employee detail columns like empname, pan, etc.
    entity_keywords = ['how many departments', 'how many types of email', 'how many designations',
                       'types of department', 'types of email', 'types of designation']
    
    if any(keyword in q_lower for keyword in entity_keywords):
        # Check if SQL is selecting employee columns
        employee_cols = ['empname', 'empph', 'pan', 'adn', 'empty', 'empms']
        select_match = re.search(r"SELECT\s+(.*?)\s+FROM", sql_upper)
        
        if select_match:
            select_clause = select_match.group(1)
            # If selecting employee detail columns for entity query, suspicious
            if any(col.upper() in select_clause for col in employee_cols):
                # Unless it's a multi-intent query asking for employee names too
                if not any(word in q_lower for word in ['names', 'their names', 'employee names', 'who are']):
                    return False, "Entity query selecting employee columns instead of entity columns"
    
    # ========== CHECK 3: FILTER WORDS WITHOUT WHERE CLAUSE ==========
    # If question mentions filters (IT, female, married, 2024, etc.)
    # SQL should have WHERE clause
    filter_keywords = {
        'it': 'dept',
        'security': 'dept',
        'production': 'dept',
        'female': 'empgen',
        'male': 'empgen',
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
        # SQL should have WHERE clause
        if 'WHERE' not in sql_upper:
            # Exception: If it's just asking "what is IT department" (informational)
            if not any(phrase in q_lower for phrase in ['what is', 'what are', 'show all', 'list all']):
                return False, f"Question mentions filter ({mentioned_filters}) but SQL has no WHERE clause"
    
    # ========== CHECK 4: DEPARTMENT FILTER WITH LIKE INSTEAD OF EXACT ==========
    # Department should use exact match, not LIKE
    if any(dept in q_lower for dept in ['it department', 'in it', 'security department', 'production department']):
        if 'dept LIKE' in sql_upper or 'dept LIKE' in sql:
            # Check if it's using LIKE '%IT%' pattern
            if re.search(r"dept\s+LIKE\s+'%\w+%'", sql, re.IGNORECASE):
                return False, "Department filter using LIKE instead of exact match"
    
    # ========== CHECK 5: MARITAL STATUS WITH WRONG VALUES ==========
    # If asking about married/single, should use 'Married'/'Single', not 'M'/'S'
    if 'married' in q_lower or 'single' in q_lower:
        if "empms = 'M'" in sql or "empms = 'S'" in sql or 'empms = "M"' in sql or 'empms = "S"' in sql:
            return False, "Marital status using wrong values ('M'/'S' instead of 'Married'/'Single')"
    
    # If all checks pass
    return True, "SQL looks good"



STRUCTURED_COLUMNS = [
    "dept",
    "empgen",
    "emp_no",
    "empph",
    "pan",
    "adn",
    "ifsc",
    "empname",
    "empemail",
    "empdob",
    "empdoj",
    "desg",
    "bn",
    "ban",
    "empms",
    "salary",
    "uan",
    "epfn",
    "empstatus"
]

def sanitize_sql(sql: str) -> str:
    """Sanitize SQL to use exact matching for structured columns."""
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

    return sql

# helper function to display name along with the query 
def ensure_name_in_select(sql: str, requested_fields: str) -> str:
    if not sql:
        return sql

    sql_upper = sql.upper()

    # ❌ NEVER touch DISTINCT / COUNT / GROUP / AGGREGATE queries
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
    """
    Fix GROUP BY queries that are missing the grouped column in SELECT.
    Example: SELECT COUNT(*) FROM emp WHERE ... GROUP BY dept
    Should be: SELECT dept, COUNT(*) FROM emp WHERE ... GROUP BY dept
    """
    if not sql or "GROUP BY" not in sql.upper():
        return sql
    
    # Extract the GROUP BY column
    group_match = re.search(r"GROUP\s+BY\s+(\w+)", sql, re.IGNORECASE)
    if not group_match:
        return sql
    
    group_col = group_match.group(1)
    
    # Check if SELECT clause already has this column
    select_match = re.search(r"SELECT\s+(.*?)\s+FROM", sql, re.IGNORECASE)
    if not select_match:
        return sql
    
    select_clause = select_match.group(1)
    
    # If the grouped column is NOT in SELECT, add it
    if group_col.lower() not in select_clause.lower():
        # Add the column at the beginning of SELECT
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
    """
    Remove GROUP BY when WHERE already filters to a single specific department.
    
    Problem: LLM generates GROUP BY dept even when WHERE has UPPER(TRIM(dept)) = 'IT'
    This causes MySQL to return only 1 arbitrary row per group instead of all rows.
    
    Example (WRONG):
      SELECT dept, empname FROM emp WHERE empstatus = 2 AND UPPER(TRIM(dept)) = 'IT' GROUP BY dept
      → Returns 1 row (MySQL picks arbitrary empname per group)
    
    Example (FIXED):
      SELECT empname FROM emp WHERE empstatus = 2 AND UPPER(TRIM(dept)) = 'IT'
      → Returns all 3 matching rows correctly
    """
    if not sql or 'GROUP BY' not in sql.upper():
        return sql
    
    # Only fix if GROUP BY is on dept (not on other columns)
    group_match = re.search(r'GROUP\s+BY\s+dept\b', sql, re.IGNORECASE)
    if not group_match:
        return sql
    
    # Only fix if WHERE already has an exact single-dept match
    # (i.e., not an IN clause with multiple departments)
    has_exact_dept_filter = re.search(
        r"UPPER\s*\(\s*TRIM\s*\(\s*dept\s*\)\s*\)\s*=\s*'[^']+'",
        sql, re.IGNORECASE
    )
    
    if not has_exact_dept_filter:
        return sql
    
    # At this point: WHERE filters to 1 dept, GROUP BY dept is redundant
    # Step 1: Remove GROUP BY dept
    sql = re.sub(r'\s*GROUP\s+BY\s+dept\s*', ' ', sql, flags=re.IGNORECASE).strip()
    
    # Step 2: Remove 'dept' from SELECT clause (it's redundant since WHERE pins it)
    # But only remove it if there are other columns in SELECT
    select_match = re.search(r'SELECT\s+(.*?)\s+FROM', sql, re.IGNORECASE)
    if select_match:
        select_clause = select_match.group(1).strip()
        # Remove leading 'dept,' 
        new_select = re.sub(r'^\s*dept\s*,\s*', '', select_clause, flags=re.IGNORECASE)
        # Remove trailing ', dept'
        new_select = re.sub(r'\s*,\s*dept\s*$', '', new_select, flags=re.IGNORECASE)
        new_select = new_select.strip()
        
        # Only update if we actually removed dept AND other columns remain
        if new_select and new_select != select_clause:
            sql = re.sub(
                r'SELECT\s+.*?\s+FROM',
                f'SELECT {new_select} FROM',
                sql,
                flags=re.IGNORECASE
            )
    
    print(f"🔧 Fixed redundant GROUP BY dept (WHERE already constrains to single dept)")
    return sql

# ---------------- FIX COUNT (UPDATED) ----------------
def fix_count_query(sql: str, question: str) -> str:
    """
    Fix count queries intelligently based on question intent.
    - Entity type queries: Use COUNT(DISTINCT column)
    - Employee count queries: Use COUNT(*)
    """
    if "GROUP BY" in sql.upper():
        return sql

    sql_upper = sql.upper()

    if "COUNT(" in sql_upper:
        # Check if this is an entity type query
        is_entity, entity_col, _ = is_entity_type_query(question)
        
        if is_entity and entity_col:
            # Convert to COUNT(DISTINCT entity_column)
            return re.sub(
                r"SELECT\s+COUNT\s*\([^)]*\)\s*FROM",
                f"SELECT COUNT(DISTINCT {entity_col}) FROM",
                sql,
                flags=re.IGNORECASE
            )
        
        # For employee counts, ensure it's COUNT(*)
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
    """Fix SQL for multi-intent queries (count + list)."""
    if not sql:
        return sql

    # Check if this is an entity type query
    is_entity, entity_col, extract_domain = is_entity_type_query(question)
    
    if is_entity and entity_col:
        # For entity type queries with multi-intent, just return DISTINCT values
        where_match = re.search(r"FROM\s+emp(.*)", sql, re.IGNORECASE | re.DOTALL)
        where_clause = where_match.group(1).strip() if where_match else ""
        
        # Special handling for email domain extraction
        if extract_domain and entity_col == 'empemail':
            # Extract domain from email
            return f"SELECT DISTINCT SUBSTRING_INDEX({entity_col}, '@', -1) as email_domain FROM emp {where_clause}"
        
        # For other entity columns, just get distinct values
        if "WHERE" in where_clause.upper():
            where_clause += f" AND TRIM({entity_col}) != '' AND {entity_col} != '--select--'"
        else:
            where_clause = f" WHERE TRIM({entity_col}) != '' AND {entity_col} != '--select--'"
        
        return f"SELECT DISTINCT {entity_col} FROM emp {where_clause} ORDER BY {entity_col}"

    # Remove COUNT(*) if empname or other identity column exists
    match = re.search(
        r"SELECT\s+COUNT\s*\(\s*\*\s*\)\s*,\s*(\w+)\s+FROM\s+emp(.*?)GROUP\s+BY\s+\1",
        sql,
        re.IGNORECASE | re.DOTALL
    )

    if match:
        column = match.group(1)
        where_clause = match.group(2).strip()

        return f"SELECT {column} FROM emp {where_clause} ORDER BY {column}"

    # Existing DISTINCT logic (keep your original logic safe)
    match2 = re.search(
        r"SELECT\s+COUNT\s*\(\s*DISTINCT\s+(\w+)\s*\)\s*,\s*\1\s+FROM\s+emp(.*?)GROUP\s+BY\s+\1",
        sql,
        re.IGNORECASE | re.DOTALL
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
    """
    Generate proper COUNT SQL by analyzing the details SQL.
    Preserves DISTINCT, WHERE, and other logic from details query.
    """
    if not details_sql:
        return "SELECT COUNT(*) FROM emp"
    
    sql_upper = details_sql.upper()
    
    # Parse the SELECT clause
    select_match = re.search(r"SELECT\s+(.*?)\s+FROM", details_sql, re.IGNORECASE)
    if not select_match:
        return "SELECT COUNT(*) FROM emp"
    
    select_clause = select_match.group(1).strip()
    
    # Extract FROM ... onwards (everything after SELECT clause)
    from_onwards = re.search(r"FROM\s+emp(.*)", details_sql, re.IGNORECASE | re.DOTALL)
    where_clause = from_onwards.group(1) if from_onwards else ""
    
    # Remove ORDER BY and LIMIT from where_clause (they don't affect count)
    where_clause = re.sub(r"ORDER\s+BY.*", "", where_clause, flags=re.IGNORECASE)
    where_clause = re.sub(r"LIMIT\s+\d+.*", "", where_clause, flags=re.IGNORECASE)
    where_clause = where_clause.strip()
    
    # CASE 1: If details SQL has DISTINCT on a single column
    # Example: SELECT DISTINCT dept FROM emp
    distinct_match = re.search(r"DISTINCT\s+(\w+)", select_clause, re.IGNORECASE)
    if distinct_match and "," not in select_clause:
        distinct_col = distinct_match.group(1)
        # Use COUNT(DISTINCT column)
        return f"SELECT COUNT(DISTINCT {distinct_col}) FROM emp {where_clause}"
    
    # CASE 2: If details SQL has GROUP BY
    # Example: SELECT dept, COUNT(*) FROM emp GROUP BY dept
    # In this case, we want COUNT of groups, not total COUNT
    if "GROUP BY" in sql_upper:
        # Extract the GROUP BY column
        group_match = re.search(r"GROUP\s+BY\s+(\w+)", details_sql, re.IGNORECASE)
        if group_match:
            group_col = group_match.group(1)
            # Count distinct groups
            where_for_count = re.search(r"WHERE\s+(.*?)\s+GROUP\s+BY", details_sql, re.IGNORECASE)
            if where_for_count:
                where_clause = f"WHERE {where_for_count.group(1)}"
            else:
                where_clause = ""
            return f"SELECT COUNT(DISTINCT {group_col}) FROM emp {where_clause}"
    
    # CASE 3: Regular row count with same WHERE clause
    return f"SELECT COUNT(*) FROM emp {where_clause}"


# ---------------- IS COUNT ONLY QUERY ----------------
def is_count_only_query(sql: str) -> bool:
    """Check if SQL is a COUNT-only query (returns just a number)."""
    if not sql:
        return False
    
    sql_upper = sql.upper().strip()
    
    # Check if SELECT clause contains ONLY COUNT
    select_match = re.search(r"SELECT\s+(.*?)\s+FROM", sql_upper)
    if not select_match:
        return False
    
    select_clause = select_match.group(1).strip()
    
    # It's a count-only if:
    # 1. Contains COUNT(
    # 2. No commas (no other columns)
    # 3. Or just COUNT(*) or COUNT(DISTINCT ...)
    if "COUNT(" in select_clause and "," not in select_clause:
        return True
    
    return False

# ---------------- NORMALIZE QUESTION FOR LLM ----------------
def normalize_question_for_llm(question: str) -> str:
    """
    Normalize user question by replacing synonyms with standard database terms.
    This helps the smaller LLM model understand better.
    
    Examples:
      "mobile" → "phone"
      "mail" → "email"
      "joined date" → "date of joining"
    """
    q_lower = question.lower()
    
    # Define synonym mappings (user term → database term)
    synonym_map = {
        # Phone synonyms
        'mobile': 'phone',
        'mobile number': 'phone number',
        'contact': 'phone',
        'contact number': 'phone number',
        
        # Email synonyms
        'mail': 'email',
        'mail address': 'email address',
        'e-mail': 'email',
        
        # Date synonyms
        'joined date': 'date of joining',
        'joining date': 'date of joining',
        'join date': 'date of joining',
        'doj': 'date of joining',
        'birth date': 'date of birth',
        'birthday': 'date of birth',
        'dob': 'date of birth',
        
        # Designation synonyms
        'job': 'designation',
        'job title': 'designation',
        'position': 'designation',
        'role': 'designation',
        
        # Other common synonyms
        'pay': 'salary',
        'ctc': 'salary',
        'compensation': 'salary',
        'pan card': 'pan',
        'pan number': 'pan',
        'aadhaar': 'aadhar',
        'adhaar': 'aadhar',
        'aadhaar number': 'aadhar number',
        'aadhar card': 'aadhar',
        'bank account': 'bank account number',
        'marriage status': 'marital status',
        'martial status': 'marital status',  # common typo
        'marrital status': 'marital status',  # common typo
    }
    
    # Replace synonyms (case-insensitive)
    normalized = question
    for synonym, standard in synonym_map.items():
        # Use word boundaries to avoid partial matches
        # e.g., don't replace "mobile" in "automobile"
        pattern = r'\b' + re.escape(synonym) + r'\b'
        normalized = re.sub(pattern, standard, normalized, flags=re.IGNORECASE)
    
    if DEBUG and normalized.lower() != question.lower():
        print(f"📝 Question normalized:")
        print(f"   Original: {question}")
        print(f"   Normalized: {normalized}")
    
    return normalized

# ---------------- GENERATE SQL ----------------
def generate_sql(question: str) -> str:
    """Generate SQL using LLM with comprehensive prompt."""
    
    # Normalize question BEFORE sending to LLM
    normalized_question = normalize_question_for_llm(question)
    
    # Get sample values from database for key columns
    try:
        db = get_db()
        cur = db.cursor()
        
        # Get samples for structured columns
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
  empph     → Phone number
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

{samples_text}

CRITICAL COLUMN DISTINCTION (DO NOT CONFUSE):
- desg = Designation/Job Title (e.g., "WEB DEVELOPER", "SENIOR DESIGN ENGINEER", "QC ENGINEER")
- empty = Employee Type/Employment Type (e.g., "Permanent", "Temporary", "Internship", "Full-Time")

When user asks "employee type", "employment type", "emp type" → Use 'empty' column, NOT 'desg'
When user asks "designation", "job", "position", "role" → Use 'desg' column, NOT 'empty'

WRONG: "employee type of konathala" → SELECT desg FROM emp WHERE empname LIKE '%KONATHALA%'
RIGHT: "employee type of konathala" → SELECT empty FROM emp WHERE empname LIKE '%KONATHALA%'

WRONG: "designation of konathala" → SELECT empty FROM emp WHERE empname LIKE '%KONATHALA%'
RIGHT: "designation of konathala" → SELECT desg FROM emp WHERE empname LIKE '%KONATHALA%'

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🚫 OUT-OF-SCOPE RULE — MOST IMPORTANT:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
The database does NOT contain: loans, bonuses, leave, attendance, performance, 
training, certification, insurance, assets, projects, grievances, appraisals,
emergency contacts, or any column NOT listed above.

If the user asks about ANY concept that does NOT map to a column above,
you MUST output EXACTLY this one line and nothing else:
SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1

Examples of out-of-scope questions:
- "who took loan from the company" → SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1
- "employees with good performance" → SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1
- "how many employees took leave" → SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1
- "employees attending training" → SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1
- "employee bonus details" → SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1

DO NOT guess. DO NOT pick random columns. DO NOT use pan, uan, or adn as a proxy for "loan".
If the concept is not in the schema, output OUT_OF_SCOPE.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STRICT RULES (NEVER VIOLATE):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. ALWAYS use "FROM emp" in every query
2. ONLY generate SELECT queries
3. ONLY select columns the user explicitly asked for
4. NEVER select extra columns the user did not ask for
5. NEVER guess what a question means if you are not sure — output OUT_OF_SCOPE
6. Use exact column names from schema above only

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INTENT RULES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
COUNT ONLY → "how many", "count", "number of", "overall strength", "total"
  → SELECT COUNT(*) FROM emp [WHERE ...]

COUNT OF CATEGORIES → "how many types of X", "how many departments", "how many designations"
  → SELECT COUNT(DISTINCT column) FROM emp

LIST ONLY → "show", "list", "what are", "who are", "display"
  → SELECT column FROM emp [WHERE ...]

COUNT + LIST (categories) → "how many X and what are those", "how many departments and show"
  → SELECT DISTINCT column FROM emp   (the COUNT is computed separately, just return the list SQL)

COUNT + LIST (employees) → "how many employees and their names"
  → SELECT empname FROM emp [WHERE ...]   (COUNT computed separately)

AGGREGATE → "average salary", "total salary", "highest salary", "lowest salary"
  → SELECT AVG/SUM/MAX/MIN(salary) FROM emp [WHERE ...]

GROUP BY → "department wise count", "count per department", "each department count"
  → SELECT dept, COUNT(*) FROM emp WHERE dept != '' AND dept != '--select--' GROUP BY dept

MULTIPLE SPECIFIC DEPARTMENTS → "employees in IT and production", "count in IT and security"
  → SELECT dept, COUNT(*) FROM emp WHERE UPPER(TRIM(dept)) IN ('IT', 'PRODUCTION') GROUP BY dept
      When user mentions 2+ specific departments with "and", use GROUP BY to show separate counts

MARITAL STATUS → Always use full words: empms = 'Married' or empms = 'Single'
  NEVER use empms = 'M' or empms = 'S'

EMPLOYEE STATUS → Always use numeric values: empstatus = 0 (active), empstatus = 1 (resigned), empstatus = 2 (terminated)
  "active employees" → WHERE empstatus = 0
  "resigned employees" → WHERE empstatus = 1
  "terminated employees" → WHERE empstatus = 2
  NEVER use empstatus = 'active' or empstatus = 'resigned' (use numbers only)

EMAIL DOMAINS → "types of email", "email domains"
  → SELECT DISTINCT SUBSTRING_INDEX(empemail, '@', -1) as email_domain FROM emp

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
NAME MATCHING:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Split name into words and match each word separately:
- "gowri" → WHERE empname LIKE '%GOWRI%'
- "gowri lakshmi" → WHERE empname LIKE '%GOWRI%' AND empname LIKE '%LAKSHMI%'
- "konathala gowri lakshmi" → WHERE empname LIKE '%KONATHALA%' AND empname LIKE '%GOWRI%' AND empname LIKE '%LAKSHMI%'

DESIGNATION MATCHING (spaces may or may not exist in data):
WHERE REPLACE(UPPER(desg), ' ', '') LIKE REPLACE(UPPER('%web developer%'), ' ', '')

DEPARTMENT MATCHING (always exact match):
WHERE UPPER(TRIM(dept)) = 'IT'  ← correct
WHERE dept LIKE '%IT%'  ← WRONG, never do this

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚠️ WHAT NOT TO DO — LEARN FROM THESE MISTAKES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WRONG: SELECT empname, pan FROM emp WHERE uan IS NOT NULL
  → This is WRONG for "who took loan" - pan and uan are NOT loan data
RIGHT: SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1

WRONG: SELECT empname, dept FROM emp
  → This is WRONG for "how many departments" - user wants COUNT, not employee list
RIGHT: SELECT COUNT(DISTINCT dept) FROM emp

WRONG: SELECT COUNT(*) FROM emp WHERE dept LIKE '%IT%'
  → This is WRONG - dept should be exact match, not LIKE
RIGHT: SELECT COUNT(*) FROM emp WHERE UPPER(TRIM(dept)) = 'IT'

WRONG: SELECT empname FROM emp WHERE empms = 'M'
  → This is WRONG - 'M' is gender, not marital status
RIGHT: SELECT empname FROM emp WHERE empms = 'Married'

WRONG: SELECT empname, empemail, empty FROM emp
  → This is WRONG for "how many types of emails" - don't list employees
RIGHT: SELECT COUNT(DISTINCT SUBSTRING_INDEX(empemail, '@', -1)) FROM emp

WRONG: SELECT desg FROM emp WHERE empname LIKE '%KONATHALA%'
  → This is WRONG for "employee type of konathala" - desg is designation, not employee type
RIGHT: SELECT empty FROM emp WHERE empname LIKE '%KONATHALA%'

WRONG: SELECT * FROM emp
  → This is WRONG unless user asks for "all details" or "everything"
RIGHT: SELECT specific_columns FROM emp

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXAMPLES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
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

Q: "who took loan from the company"
A: SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1

Q: "how many employees take loan"
A: SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1

Q: "employee attendance details"
A: SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1

Q: "employees with good performance"
A: SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1

Q: "employee bonus"
A: SELECT 'OUT_OF_SCOPE' as result FROM emp LIMIT 1

Q: "how many employees in IT and production department"
A: SELECT dept, COUNT(*) FROM emp WHERE UPPER(TRIM(dept)) IN ('IT', 'PRODUCTION') AND dept != '' AND dept != '--select--' GROUP BY dept

Q: "employees in IT and security department"
A: SELECT dept, COUNT(*) FROM emp WHERE UPPER(TRIM(dept)) IN ('IT', 'SECURITY') AND dept != '' AND dept != '--select--' GROUP BY dept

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

Q: "employees who resigned last month"
A: SELECT empname FROM emp WHERE empstatus = 1 AND YEAR(empdoj) = YEAR(CURDATE()) AND MONTH(empdoj) = MONTH(CURDATE()) - 1

Q: "how many employees resigned in 2024"
A: SELECT COUNT(*) FROM emp WHERE empstatus = 1 AND YEAR(empdoj) = 2024

Q: "terminated employees in production"
A: SELECT empname FROM emp WHERE empstatus = 2 AND UPPER(TRIM(dept)) = 'PRODUCTION'

Q: "department wise active employee count"
A: SELECT dept, COUNT(*) FROM emp WHERE empstatus = 0 AND dept != '' AND dept != '--select--' GROUP BY dept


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
                "options": {
                    "temperature": 0.1,
                    "top_p": 0.9
                }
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
    
    except Exception as e:
        print(f"❌ Ollama request failed: {e}")
        return None

# ---------------- EXECUTE SQL WITH RETRY ----------------
def execute_sql_with_retry(sql: str, question: str, norm_q: str, requested_fields: str, filter_signature: str):
    """Execute SQL and retry with model if it fails."""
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
    
# ----------- ensure deatils of sql--------------------
def ensure_details_sql(sql: str, requested_fields: str) -> str:
    if not sql:
        return sql

    # If SQL is already a non-count query → leave it
    if "COUNT(" not in sql.upper():
        return sql

    # ✅ Remove ORDER BY and LIMIT safely
    sql_clean = re.sub(r"ORDER\s+BY.*", "", sql, flags=re.IGNORECASE)
    sql_clean = re.sub(r"LIMIT\s+\d+.*", "", sql_clean, flags=re.IGNORECASE)

    where_match = re.search(r"FROM\s+emp(.*)", sql_clean, re.IGNORECASE)
    where_clause = where_match.group(1) if where_match else ""

    fields = [f for f in requested_fields.split(",") if f and f != "COUNT"]

    if not fields:
        fields = ["empname"]

    select_cols = ", ".join(fields)

    return f"SELECT {select_cols} FROM emp {where_clause}"



# ---------------- FORMAT ANSWER (UPDATED) ----------------
def format_answer(cols, rows, sql="", question=""):
    """Format answer with special handling for entity type queries."""
    if not rows:
        return "No matching records found."

    # ---------------- OUT OF SCOPE ----------------
    if rows and cols and str(rows[0][0]) == 'OUT_OF_SCOPE':
        return "This information is not available in the employee database. I can only answer questions about employee details such as name, department, designation, salary, joining date, bank details, PAN, Aadhaar, UAN, marital status, and contact information."

    # Check if this is an entity type query
    is_entity, entity_col, extract_domain = is_entity_type_query(question)

    # ---------------- COUNT ONLY ----------------
    if is_count_only_query(sql):
        return str(rows[0][0])
    
    # ---------------- AGGREGATE FUNCTIONS (AVG, SUM, MAX, MIN) ----------------
    if len(rows) == 1 and len(cols) == 1:
        col_name = str(cols[0]).lower()
        # Check if it's an aggregate function result
        if any(agg in col_name for agg in ['avg(', 'sum(', 'max(', 'min(', 'count(']):
            # Just return the numeric value
            val = rows[0][0]
            if val is not None:
                # Format numbers nicely
                if isinstance(val, float):
                    return f"{val:.2f}"
                return str(val)
            return "0"
    
    # ---------------- GROUP BY WITH COUNT (e.g., department wise headcount) ----------------
    if "GROUP BY" in sql.upper() and len(cols) == 2:
        # Check if one column is a COUNT
        if any("count" in str(c).lower() for c in cols):
            # Determine which column is the group and which is count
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
                    # Skip empty/invalid groups
                    if group_val and group_val != "--select--" and group_val != "0":
                        result.append(f"{group_val}: {count_val}")
                
                if DEBUG:
                    print("   GROUP BY COUNT FORMAT:", result)
                
                return "\n".join(result)

    # ---------------- SINGLE RESULT → VALUE ONLY ----------------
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

    # ---------------- ENTITY LIST (DEPARTMENTS, DESIGNATIONS, EMAIL DOMAINS) ----------------
    if len(cols) == 1 and (cols[0].lower() in ENTITY_COLUMNS or cols[0].lower() == 'email_domain'):
        cleaned = []
        for r in rows:
            v = str(r[0]).strip()
            if v and v != "--select--" and v != "0":
                cleaned.append(v)

        if DEBUG:
            print("   ENTITY LIST CLEANED:", cleaned)

        return "\n".join(cleaned)

    # ---------------- SINGLE FIELD + MULTIPLE EMPLOYEES ----------------
    if len(cols) == 2 and "empname" in [c.lower() for c in cols]:

        name_index = [c.lower() for c in cols].index("empname")
        value_index = 1 - name_index

        result = []
        for r in rows:
            if DEBUG:
                print(f"   EMP ROW → {r[name_index]} = {r[value_index]}")

            result.append(f"{r[name_index]} – {r[value_index]}")

        return "\n".join(result)

    # ---------------- MULTI COLUMN PERSON DETAILS ----------------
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

    # ---------------- FALLBACK ----------------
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

    # CHECK: Should this query bypass cache?
    bypass_cache, bypass_reason = should_bypass_cache(raw_q)
    
    if bypass_cache:
        print(f"⚠️  BYPASSING CACHE: {bypass_reason}")
        print(f"   Reason: Query contains time-dependent or highly specific filters")
    
    # CHECK: Is this an entity type query?
    is_entity, entity_col, extract_domain = is_entity_type_query(raw_q)
    
    if is_entity and entity_col:
        print(f"🎯 Entity type query detected: {entity_col} (extract_domain: {extract_domain})")
        
        # Determine if this is count-only or count+list
        has_list_intent = any(phrase in raw_q.lower() for phrase in ['what are those', 'what are they', 
                                                                       'show them', 'list them', 'and what are'])
        
        # Generate SQL
        sql = generate_sql(raw_q)
        
        # Check for OUT_OF_SCOPE
        if sql and 'OUT_OF_SCOPE' in sql.upper():
            print(f"🚫 OUT_OF_SCOPE query detected in entity section")
            return jsonify({
                "answer": "This information is not available in the employee database. I can only answer questions about employee details such as name, department, designation, salary, joining date, bank details, PAN, Aadhaar, UAN, marital status, and contact information.",
                "sql": sql,
                "source": "out_of_scope"
            })
        
        if sql:
            sql = fix_multi_intent_sql(sql, raw_q)
            sql = sanitize_sql(sql)
            
            # If count+list: execute list query and get count separately
            if has_list_intent:
                # Execute for list
                rows, cols, _, status = execute_sql_with_retry(
                    sql, raw_q, norm_q, requested_fields, filters
                )
                
                if status in ["success", "no_results"]:
                    # Get count separately
                    if extract_domain:
                        count_sql = f"SELECT COUNT(DISTINCT SUBSTRING_INDEX(empemail, '@', -1)) FROM emp"
                    else:
                        count_sql = f"SELECT COUNT(DISTINCT {entity_col}) FROM emp"
                    
                    # Add WHERE clause from original SQL if exists
                    where_match = re.search(r"WHERE\s+(.*?)(?:ORDER BY|$)", sql, re.IGNORECASE)
                    if where_match:
                        count_sql += f" WHERE {where_match.group(1)}"
                    
                    count_rows, _, _, _ = execute_sql_with_retry(
                        count_sql, raw_q, norm_q, "COUNT", filters
                    )
                    
                    count = count_rows[0][0] if count_rows else 0
                    
                    # Format: Count first, then list
                    answer = f"{count}\n\n{format_answer(cols, rows, sql, raw_q)}"
                    
                    save_to_cache(raw_q, norm_q, sql, requested_fields, filters)
                    
                    return jsonify({
                        "answer": answer,
                        "sql": sql,
                        "source": "entity_type_list"
                    })
            else:
                # Count-only: just execute the count query
                rows, cols, _, status = execute_sql_with_retry(
                    sql, raw_q, norm_q, requested_fields, filters
                )
                
                if status in ["success", "no_results"]:
                    if rows:
                        # Don't cache time-dependent queries
                        if not bypass_cache:
                            save_to_cache(raw_q, norm_q, sql, requested_fields, filters)
                    
                    return jsonify({
                        "answer": format_answer(cols, rows, sql, raw_q),
                        "sql": sql,
                        "source": "entity_type_count"
                    })

    # MULTI-INTENT HANDLING (for employee queries)
    if detect_multi_intent(raw_q) and not is_entity:
        print(f"🎯 Multi-intent detected: COUNT + DETAILS (employees)")
        
        # Remove COUNT from fields to get details SQL
        detail_fields = requested_fields.replace("COUNT,", "").replace(",COUNT", "").replace("COUNT", "")
        
        # Generate details SQL
        details_sql = generate_sql(raw_q)
        
        # Check for OUT_OF_SCOPE
        if details_sql and 'OUT_OF_SCOPE' in details_sql.upper():
            print(f"🚫 OUT_OF_SCOPE query detected in multi-intent section")
            return jsonify({
                "answer": "This information is not available in the employee database. I can only answer questions about employee details such as name, department, designation, salary, joining date, bank details, PAN, Aadhaar, UAN, marital status, and contact information.",
                "sql": details_sql,
                "source": "out_of_scope"
            })
        
        if details_sql:
            details_sql = ensure_details_sql(details_sql, detail_fields)
            details_sql = sanitize_sql(details_sql)
            details_sql = ensure_name_in_select(details_sql, detail_fields)
            details_sql = fix_redundant_group_by(details_sql)
            details_sql = fix_count_query(details_sql, raw_q)
            details_sql = fix_multi_intent_sql(details_sql, raw_q)
            
            rows, cols, _, status = execute_sql_with_retry(
                details_sql, raw_q, norm_q, detail_fields, filters
            )
            
            if status in ["success", "no_results"]:
                # Generate proper COUNT SQL from details SQL
                count_sql = generate_count_from_details_sql(details_sql)

                count_rows, _, _, _ = execute_sql_with_retry(
                    count_sql, raw_q, norm_q, "COUNT", filters
                )

                count = count_rows[0][0] if count_rows else 0

                # Format: Count first, then details
                answer = f"{count}\n\n{format_answer(cols, rows, details_sql, raw_q)}"
                
                # Don't cache time-dependent queries
                if not bypass_cache:
                    save_to_cache(raw_q, norm_q, details_sql, requested_fields, filters)
                
                return jsonify({
                    "answer": answer,
                    "sql": details_sql,
                    "source": "multi_intent"
                })

    # Normal flow: Try cache (unless bypassing)
    cached_sql, cache_type = None, None
    
    if not bypass_cache:
        cached_sql, cache_type = search_cache(norm_q, requested_fields, filters)
    else:
        print(f"   Skipping cache lookup")
    
    if cached_sql:
        print(f"📦 Using cached SQL ({cache_type})")
        rows, cols, sql, status = execute_sql_with_retry(
            cached_sql, raw_q, norm_q, requested_fields, filters
        )
        
        if status in ["success", "no_results"]:
            # Update cache success count (we shouldn't reach here if bypassing, but check anyway)
            if rows and not bypass_cache:
                save_to_cache(raw_q, norm_q, sql, requested_fields, filters)
            
            return jsonify({
                "answer": format_answer(cols, rows, sql, raw_q),
                "sql": sql,
                "source": f"cache_{cache_type}"
            })

# Generate new SQL
    print(f"⚡ Generating fresh SQL from model...")
    
    # CRITICAL: Check for multiple departments BEFORE generating SQL
    multi_depts = detect_multiple_departments(raw_q)
    
    if multi_depts:
        print(f"🎯 Multiple departments detected: {multi_depts}")
        print(f"   Forcing GROUP BY query...")
        
        # Build department list for IN clause
        dept_list = "', '".join(multi_depts)
        
        # Force GROUP BY SQL
        sql = f"SELECT dept, COUNT(*) FROM emp WHERE UPPER(TRIM(dept)) IN ('{dept_list}') AND dept != '' AND dept != '--select--' GROUP BY dept"
        print(f"   Generated SQL: {sql}")
    else:
        # Normal SQL generation from LLM
        sql = generate_sql(raw_q)
    
    # CRITICAL: Check for OUT_OF_SCOPE immediately
    if sql and 'OUT_OF_SCOPE' in sql.upper():
        print(f"🚫 OUT_OF_SCOPE query detected")
        return jsonify({
            "answer": "This information is not available in the employee database...",
            "sql": sql,
            "source": "out_of_scope"
        })
    
    # Validate SQL safety and column selection
    if not sql or not is_safe_sql(sql):
        return jsonify({
            "answer": "I couldn't understand your question. Please rephrase it.",
            "sql": sql or "NO_SQL",
            "source": "generation_failed"
        })
    
    # Check if SQL selects random columns user didn't ask for
    is_valid_cols, col_error = validate_sql_columns(sql, raw_q)
    if not is_valid_cols:
        print(f"⚠️  Invalid column selection: {col_error}")
        print(f"   Regenerating SQL...")
        # Try one more time with stricter prompt
        sql = generate_sql(raw_q)
        is_valid_cols, col_error = validate_sql_columns(sql, raw_q)
        if not is_valid_cols:
            return jsonify({
                "answer": "I couldn't generate the right query for your question. Please try rephrasing it.",
                "sql": sql,
                "source": "validation_failed"
            })
    
    # NEW: Check SQL confidence (does it make sense for the question?)
    is_confident, confidence_reason = check_sql_confidence(sql, raw_q)
    if not is_confident:
        print(f"⚠️  Low confidence SQL: {confidence_reason}")
        print(f"   SQL: {sql}")
        print(f"   Regenerating with stricter validation...")
        
        # Try regenerating once
        sql = generate_sql(raw_q)
        is_confident, confidence_reason = check_sql_confidence(sql, raw_q)
        
        if not is_confident:
            print(f"❌ Still low confidence after retry: {confidence_reason}")
            return jsonify({
                "answer": "I'm not confident about this query. Could you rephrase your question more clearly?",
                "sql": sql,
                "source": "low_confidence"
            })
        else:
            print(f"✅ Retry successful: {confidence_reason}")
    else:
        if DEBUG:
            print(f"✅ SQL confidence check passed: {confidence_reason}")
    
    sql = sanitize_sql(sql)
    sql = ensure_name_in_select(sql, requested_fields)
    sql = fix_group_by_missing_column(sql)
    sql = fix_redundant_group_by(sql) 
    sql = fix_count_query(sql, raw_q)
    sql = fix_multi_intent_sql(sql, raw_q)

    rows, cols, _, status = execute_sql_with_retry(
        sql, raw_q, norm_q, requested_fields, filters
    )

    # Don't cache time-dependent queries (most important fix!)
    if rows and not bypass_cache:
        save_to_cache(raw_q, norm_q, sql, requested_fields, filters)

    print(f"📊 Results: {len(rows) if rows else 0} rows")
    print(f"{'='*80}\n")

    return jsonify({
        "answer": format_answer(cols, rows, sql, raw_q),
        "sql": sql,
        "source": "model_fresh"
    })

# ---------------- UTILITY ROUTES ----------------
@app.route("/cache/stats", methods=["GET"])
def cache_stats():
    """Return cache statistics."""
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
    """Clear the cache file."""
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