from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import sqlite3
import anthropic
import os
from dotenv import load_dotenv

load_dotenv()
from sklearn.linear_model import LinearRegression
import numpy as np

app = FastAPI(title="Finance Management API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = "finance.db"


# ── Database Setup ─────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS transactions (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            type      TEXT    NOT NULL CHECK(type IN ('income','expense')),
            amount    REAL    NOT NULL,
            desc      TEXT    NOT NULL,
            category  TEXT    NOT NULL,
            date      TEXT    NOT NULL,
            created   TEXT    DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS budgets (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            category  TEXT    UNIQUE NOT NULL,
            limit_amt REAL    NOT NULL
        );
    """)
    conn.commit()
    conn.close()


init_db()


# ── Pydantic Models ────────────────────────────────────────────────────────────
class TransactionIn(BaseModel):
    type: str
    amount: float
    desc: str
    category: str
    date: str


class BudgetIn(BaseModel):
    category: str
    limit_amt: float


class AIQuery(BaseModel):
    question: str
    transactions: list = []
    summary: dict = {}
    budgets: list = []


# ── Transactions ───────────────────────────────────────────────────────────────
@app.get("/transactions")
def list_transactions():
    conn = get_db()
    rows = conn.execute("SELECT * FROM transactions ORDER BY date DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.post("/transactions", status_code=201)
def add_transaction(txn: TransactionIn):
    if txn.type not in ("income", "expense"):
        raise HTTPException(400, "type must be 'income' or 'expense'")
    if txn.amount <= 0:
        raise HTTPException(400, "amount must be positive")
    conn = get_db()
    cur = conn.execute(
        "INSERT INTO transactions (type,amount,desc,category,date) VALUES (?,?,?,?,?)",
        (txn.type, txn.amount, txn.desc, txn.category, txn.date),
    )
    conn.commit()
    row = conn.execute("SELECT * FROM transactions WHERE id=?", (cur.lastrowid,)).fetchone()
    conn.close()
    return dict(row)


@app.delete("/transactions/{txn_id}")
def delete_transaction(txn_id: int):
    conn = get_db()
    affected = conn.execute("DELETE FROM transactions WHERE id=?", (txn_id,)).rowcount
    conn.commit()
    conn.close()
    if not affected:
        raise HTTPException(404, "Not found")
    return {"deleted": txn_id}

@app.get("/predict-expense")
def predict_expense():
    conn = get_db()
    rows = conn.execute(
        "SELECT date, amount FROM transactions WHERE type='expense' ORDER BY date"
    ).fetchall()
    conn.close()

    if len(rows) < 2:
        return {"prediction": "Not enough data"}

    X = np.array(range(len(rows))).reshape(-1,1)
    y = np.array([r["amount"] for r in rows])

    model = LinearRegression()
    model.fit(X, y)

    next_val = model.predict([[len(rows)]])[0]

    return {"predicted_expense": round(float(next_val),2)}

# ── Summary ────────────────────────────────────────────────────────────────────
@app.get("/summary")
def get_summary():
    conn = get_db()

    rows = conn.execute(
        "SELECT type, SUM(amount) as total FROM transactions GROUP BY type"
    ).fetchall()

    monthly_rows = conn.execute(
        "SELECT substr(date,1,7) as month, type, SUM(amount) as total FROM transactions GROUP BY month, type"
    ).fetchall()

    category_rows = conn.execute(
        "SELECT category, SUM(amount) as total FROM transactions WHERE type='expense' GROUP BY category"
    ).fetchall()

    conn.close()

    income = expense = 0.0
    for r in rows:
        if r["type"] == "income":
            income = r["total"]
        else:
            expense = r["total"]

    monthly = {}
    for r in monthly_rows:
        m = r["month"]
        if m not in monthly:
            monthly[m] = {"income": 0, "expense": 0}
        monthly[m][r["type"]] = r["total"]

    category_totals = {r["category"]: r["total"] for r in category_rows}

    return {
        "income": round(income, 2),
        "expense": round(expense, 2),
        "balance": round(income - expense, 2),
        "savings_rate": round((income - expense) / income * 100, 1) if income else 0,
        "monthly": monthly,
        "category_totals": category_totals
    }


# ── Budgets ────────────────────────────────────────────────────────────────────
@app.get("/budgets")
def list_budgets():
    conn = get_db()
    rows = conn.execute("SELECT * FROM budgets ORDER BY category").fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.post("/budgets", status_code=201)
def set_budget(b: BudgetIn):
    conn = get_db()
    conn.execute(
        """INSERT INTO budgets (category, limit_amt) VALUES (?,?)
           ON CONFLICT(category) DO UPDATE SET limit_amt=excluded.limit_amt""",
        (b.category, b.limit_amt),
    )
    conn.commit()
    row = conn.execute("SELECT * FROM budgets WHERE category=?", (b.category,)).fetchone()
    conn.close()
    return dict(row)


@app.delete("/budgets/{category}")
def delete_budget(category: str):
    conn = get_db()
    affected = conn.execute("DELETE FROM budgets WHERE category=?", (category,)).rowcount
    conn.commit()
    conn.close()
    if not affected:
        raise HTTPException(404, "Not found")
    return {"deleted": category}


# ── AI Advisor ─────────────────────────────────────────────
from pydantic import BaseModel
import random

class AIQuery(BaseModel):
    question: str
    transactions: list = []
    summary: dict = {}
    budgets: list = []

@app.post("/ai/advice")
def ai_advice(query: AIQuery):
    q = query.question.lower().strip()

    # ❌ Ignore nonsense input
    if len(q) < 3 or not any(c.isalpha() for c in q):
        return {
            "advice": "Please ask a meaningful financial question.\n\nTry something like:\n- How can I save money?\n- Where am I overspending?"
        }

    summary = query.summary
    txns = query.transactions
    budgets = query.budgets

    income = summary.get("income", 0)
    expenses = summary.get("expenses", 0)
    balance = summary.get("balance", 0)
    savings = summary.get("savings_rate", 0)
    categories = summary.get("category_totals", {})

    # ───────── SAVINGS LOGIC ─────────
    if "save" in q or "saving" in q:

        if "how" in q:
            return {
                "advice": f"""
Your current savings rate is {savings}%.

Here are some practical steps to improve it:

1. Follow the 50-30-20 rule (Needs-Wants-Savings)
2. Reduce unnecessary spending like food delivery or shopping
3. Track daily expenses to identify leaks
4. Set a fixed monthly savings goal

Try to reach at least 20% savings for financial stability.
"""
            }

        if savings < 20:
            return {
                "advice": f"""
Your savings rate is currently low at {savings}%.

This means you are spending most of your income.

Focus on:
- Cutting unnecessary expenses
- Avoiding impulse purchases
- Increasing savings gradually

Aim for at least 20% savings.
"""
            }
        else:
            return {
                "advice": f"""
Great job!

Your savings rate is {savings}%, which is healthy.

Now you can:
- Start investing
- Build an emergency fund
- Plan long-term goals

Keep maintaining this discipline.
"""
            }

    # ───────── SPENDING LOGIC ─────────
    elif "spending" in q or "overspending" in q:

        if not categories:
            return {
                "advice": "No spending data available.\n\nAdd some transactions to get better insights."
            }

        top_cat = max(categories, key=categories.get)
        amt = categories[top_cat]

        return {
            "advice": f"""
You are spending the most on **{top_cat}**.

Total spent: ₹{amt}

This category is consuming the largest portion of your expenses.

Suggestions:
- Try setting a strict budget for this category
- Reduce non-essential spending
- Monitor this weekly

Optimizing this alone can improve your savings significantly.
"""
        }

    # ───────── BUDGET LOGIC ─────────
    elif "budget" in q:

        if not budgets:
            return {
                "advice": "You haven't set any budgets yet.\n\nStart by assigning monthly limits to categories like Food, Shopping, etc."
            }

        messages = []

        for b in budgets:
            cat = b.get("category")
            limit = b.get("limit_amt", 0)
            spent = categories.get(cat, 0)

            if spent > limit:
                messages.append(f"{cat}: Exceeded by ₹{spent - limit}")
            elif spent > 0.8 * limit:
                messages.append(f"{cat}: Almost reaching limit")

        if messages:
            return {
                "advice": "Here is your budget status:\n\n" + "\n".join(messages) + "\n\nTry to control these categories."
            }
        else:
            return {
                "advice": "All your budgets are under control.\n\nYou're managing your spending well."
            }

    # ───────── FINANCIAL HEALTH ─────────
    elif "health" in q or "track" in q:

        if balance < 0:
            return {
                "advice": f"""
Your balance is negative (₹{balance}).

This means you are spending more than you earn.

Immediate actions:
- Reduce expenses
- Avoid unnecessary purchases
- Focus on essential spending only
"""
            }

        elif savings < 10:
            return {
                "advice": f"""
Your savings rate is only {savings}%.

This is quite low and risky long-term.

You should:
- Reduce expenses
- Increase savings priority
- Avoid luxury spending
"""
            }

        else:
            return {
                "advice": f"""
You are financially stable.

Summary:
- Income: ₹{income}
- Expenses: ₹{expenses}
- Savings Rate: {savings}%

Keep maintaining this balance and consider investing.
"""
            }

    # ───────── DEFAULT SMART RESPONSE ─────────
    else:

        suggestions = []

        if savings < 20:
            suggestions.append(f"Your savings rate is low ({savings}%). Try improving it.")

        if expenses > income:
            suggestions.append("You are spending more than your income.")

        if categories:
            top_cat = max(categories, key=categories.get)
            suggestions.append(f"Reduce spending in {top_cat} category.")

        if not suggestions:
            return {
                "advice": "You are doing well financially.\n\nKeep tracking your expenses and stay consistent."
            }

        return {
            "advice": "Here are some suggestions for you:\n\n" + "\n".join(f"- {s}" for s in suggestions)
        }

# ── Health ─────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok"}

