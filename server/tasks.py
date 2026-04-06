from __future__ import annotations

import random
from datetime import date, datetime, timedelta
from typing import Any, Callable, Dict

try:
    from faker import Faker
except Exception:  # pragma: no cover
    Faker = None


_rng = random.Random(42)
_fake = Faker() if Faker is not None else None
if _fake is not None:
    _fake.seed_instance(42)


def _chunked(rows, size=5000):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def seed_easy(conn):
    categories = [(i, f"Category {i}") for i in range(1, 201)]
    conn.executemany("INSERT INTO categories(id, name) VALUES (?, ?)", categories)

    products = []
    for i in range(1, 5001):
        products.append((i, _rng.randint(1, 200), f"Product {i}", round(_rng.uniform(3, 900), 2)))
    for batch in _chunked(products):
        conn.executemany("INSERT INTO products(id, category_id, name, price) VALUES (?, ?, ?, ?)", batch)

    customers = []
    for i in range(1, 10001):
        name = _fake.name() if _fake else f"Customer {i}"
        email = f"customer{i}@example.com"
        country = _rng.choice(["US", "IN", "DE", "UK", "BR", "CA"])
        customers.append((i, name, email, country))
    for batch in _chunked(customers):
        conn.executemany("INSERT INTO customers(id, name, email, country) VALUES (?, ?, ?, ?)", batch)

    orders = []
    base = date(2021, 1, 1)
    for i in range(1, 50001):
        orders.append((i, _rng.randint(1, 10000), (base + timedelta(days=_rng.randint(0, 1500))).isoformat()))
    for batch in _chunked(orders):
        conn.executemany("INSERT INTO orders(id, customer_id, order_date) VALUES (?, ?, ?)", batch)

    order_items = []
    for i in range(1, 200001):
        pid = _rng.randint(1, 5000)
        qty = _rng.randint(1, 5)
        unit_price = round(_rng.uniform(3, 900), 2)
        order_items.append((i, _rng.randint(1, 50000), pid, qty, unit_price))
    for batch in _chunked(order_items):
        conn.executemany(
            "INSERT INTO order_items(id, order_id, product_id, quantity, unit_price) VALUES (?, ?, ?, ?, ?)",
            batch,
        )


def seed_medium(conn):
    departments = [(i, f"Department {i}") for i in range(1, 51)]
    conn.executemany("INSERT INTO departments(id, name) VALUES (?, ?)", departments)

    job_roles = [(i, f"Role {i}") for i in range(1, 201)]
    conn.executemany("INSERT INTO job_roles(id, name) VALUES (?, ?)", job_roles)

    employees = []
    for i in range(1, 5001):
        manager_id = None if i <= 50 else _rng.randint(1, i - 1)
        fname = _fake.first_name() if _fake else f"E{i}"
        lname = _fake.last_name() if _fake else "User"
        employees.append((i, _rng.randint(1, 50), _rng.randint(1, 200), manager_id, fname, lname))
    for batch in _chunked(employees):
        conn.executemany(
            "INSERT INTO employees(id, department_id, role_id, manager_id, first_name, last_name) VALUES (?, ?, ?, ?, ?, ?)",
            batch,
        )

    salaries = []
    for i in range(1, 20001):
        salaries.append((i, _rng.randint(1, 5000), 2020 + (i % 5), round(_rng.uniform(40000, 250000), 2)))
    for batch in _chunked(salaries):
        conn.executemany("INSERT INTO salaries(id, employee_id, year, salary) VALUES (?, ?, ?, ?)", batch)

    reviews = []
    for i in range(1, 10001):
        reviews.append((i, _rng.randint(1, 5000), round(_rng.uniform(1.0, 5.0), 1), f"Review {i}"))
    for batch in _chunked(reviews):
        conn.executemany("INSERT INTO performance_reviews(id, employee_id, rating, notes) VALUES (?, ?, ?, ?)", batch)


def seed_hard(conn):
    users = []
    for i in range(1, 10001):
        users.append((i, f"user{i}@mail.com", _rng.choice(["US", "IN", "DE", "BR", "CA"])))
    for batch in _chunked(users):
        conn.executemany("INSERT INTO users(id, email, country) VALUES (?, ?, ?)", batch)

    sessions = []
    start = datetime(2024, 1, 1)
    for i in range(1, 20001):
        s = start + timedelta(minutes=_rng.randint(0, 300000))
        e = s + timedelta(minutes=_rng.randint(1, 120))
        sessions.append((i, _rng.randint(1, 10000), s.isoformat(), e.isoformat()))
    for batch in _chunked(sessions):
        conn.executemany("INSERT INTO sessions(id, user_id, started_at, ended_at) VALUES (?, ?, ?, ?)", batch)

    events = []
    for i in range(1, 100001):
        events.append(
            (
                i,
                _rng.randint(1, 20000),
                _rng.randint(1, 10000),
                _rng.choice(["view", "search", "click", "cart", "purchase"]),
                round(_rng.uniform(1, 1000), 2),
            )
        )
    for batch in _chunked(events):
        conn.executemany("INSERT INTO events(id, session_id, user_id, event_type, value) VALUES (?, ?, ?, ?, ?)", batch)

    funnels = [(i, f"funnel_{i}", _rng.choice(["A", "B", "C"])) for i in range(1, 501)]
    conn.executemany("INSERT INTO funnels(id, name, stage) VALUES (?, ?, ?)", funnels)

    experiments = [(i, f"ab_test_{i}", _rng.choice(["control", "variant"])) for i in range(1, 51)]
    conn.executemany("INSERT INTO ab_tests(id, experiment, variant) VALUES (?, ?, ?)", experiments)

    customers = []
    for i in range(1, 10001):
        customers.append((i, f"cust{i}@mail.com", _rng.choice(["US", "IN", "DE", "BR", "CA"])))
    for batch in _chunked(customers):
        conn.executemany("INSERT INTO customers(id, email, country) VALUES (?, ?, ?)", batch)

    orders = []
    base = date(2023, 1, 1)
    for i in range(1, 50001):
        orders.append((i, _rng.randint(1, 10000), (base + timedelta(days=_rng.randint(0, 800))).isoformat()))
    for batch in _chunked(orders):
        conn.executemany("INSERT INTO orders(id, customer_id, order_date) VALUES (?, ?, ?)", batch)

    order_items = []
    for i in range(1, 200001):
        order_items.append((i, _rng.randint(1, 50000), _rng.randint(1, 5000), _rng.randint(1, 5), round(_rng.uniform(2, 900), 2)))
    for batch in _chunked(order_items):
        conn.executemany(
            "INSERT INTO order_items(id, order_id, product_id, quantity, unit_price) VALUES (?, ?, ?, ?, ?)",
            batch,
        )


EASY_DDL = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, email TEXT, country TEXT);
CREATE TABLE categories (id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE products (id INTEGER PRIMARY KEY, category_id INTEGER, name TEXT, price REAL,
    FOREIGN KEY (category_id) REFERENCES categories(id));
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT,
    FOREIGN KEY (customer_id) REFERENCES customers(id));
CREATE TABLE order_items (id INTEGER PRIMARY KEY, order_id INTEGER, product_id INTEGER, quantity INTEGER, unit_price REAL,
    FOREIGN KEY (order_id) REFERENCES orders(id),
    FOREIGN KEY (product_id) REFERENCES products(id));
"""

MEDIUM_DDL = """
CREATE TABLE departments (id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE job_roles (id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE employees (
    id INTEGER PRIMARY KEY,
    department_id INTEGER,
    role_id INTEGER,
    manager_id INTEGER,
    first_name TEXT,
    last_name TEXT,
    FOREIGN KEY (department_id) REFERENCES departments(id),
    FOREIGN KEY (role_id) REFERENCES job_roles(id),
    FOREIGN KEY (manager_id) REFERENCES employees(id)
);
CREATE TABLE salaries (id INTEGER PRIMARY KEY, employee_id INTEGER, year INTEGER, salary REAL,
    FOREIGN KEY (employee_id) REFERENCES employees(id));
CREATE TABLE performance_reviews (id INTEGER PRIMARY KEY, employee_id INTEGER, rating REAL, notes TEXT,
    FOREIGN KEY (employee_id) REFERENCES employees(id));
"""

HARD_DDL = """
CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT, country TEXT);
CREATE TABLE sessions (id INTEGER PRIMARY KEY, user_id INTEGER, started_at TEXT, ended_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users(id));
CREATE TABLE events (id INTEGER PRIMARY KEY, session_id INTEGER, user_id INTEGER, event_type TEXT, value REAL,
    FOREIGN KEY (session_id) REFERENCES sessions(id),
    FOREIGN KEY (user_id) REFERENCES users(id));
CREATE TABLE funnels (id INTEGER PRIMARY KEY, name TEXT, stage TEXT);
CREATE TABLE ab_tests (id INTEGER PRIMARY KEY, experiment TEXT, variant TEXT);
CREATE TABLE customers (id INTEGER PRIMARY KEY, email TEXT, country TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT,
    FOREIGN KEY (customer_id) REFERENCES customers(id));
CREATE TABLE order_items (id INTEGER PRIMARY KEY, order_id INTEGER, product_id INTEGER, quantity INTEGER, unit_price REAL,
    FOREIGN KEY (order_id) REFERENCES orders(id));
"""

TASKS: Dict[str, Dict[str, Any]] = {
    "easy": {
        "description": "Fix a broken JOIN condition in e-commerce revenue query.",
        "broken_query": "SELECT c.id, c.name, SUM(oi.quantity * oi.unit_price) AS total_sales FROM customers c JOIN orders o ON c.id = o.customer_idx JOIN order_items oi ON oi.order_id = o.id GROUP BY c.id, c.name ORDER BY total_sales DESC LIMIT 20;",
        "gold_query": "SELECT c.id, c.name, SUM(oi.quantity * oi.unit_price) AS total_sales FROM customers c JOIN orders o ON c.id = o.customer_id JOIN order_items oi ON oi.order_id = o.id GROUP BY c.id, c.name ORDER BY total_sales DESC LIMIT 20;",
        "schema_ddl": EASY_DDL,
        "seed_data": seed_easy,
        "gold_result": None,
        "baseline_cost": None,
        "max_steps": 10,
    },
    "medium": {
        "description": "Rewrite correlated subquery to JOIN for salary analytics.",
        "broken_query": "SELECT e.id, e.first_name, e.last_name, (SELECT AVG(s.salary) FROM salaries s WHERE s.employee_id = e.id) AS avg_salary FROM employees e WHERE (SELECT AVG(pr.rating) FROM performance_reviews pr WHERE pr.employee_id = e.id) >= 4.0 ORDER BY avg_salary DESC LIMIT 30;",
        "gold_query": "SELECT e.id, e.first_name, e.last_name, AVG(s.salary) AS avg_salary FROM employees e JOIN salaries s ON s.employee_id = e.id JOIN performance_reviews pr ON pr.employee_id = e.id GROUP BY e.id, e.first_name, e.last_name HAVING AVG(pr.rating) >= 4.0 ORDER BY avg_salary DESC LIMIT 30;",
        "schema_ddl": MEDIUM_DDL,
        "seed_data": seed_medium,
        "gold_result": None,
        "baseline_cost": None,
        "max_steps": 12,
    },
    "hard": {
        "description": "Fix N+1 correlated aggregation, add missing index on orders(customer_id), and optimize GROUP BY.",
        "broken_query": "SELECT c.id, c.country, (SELECT SUM(oi2.quantity * oi2.unit_price) FROM orders o2 JOIN order_items oi2 ON oi2.order_id = o2.id WHERE o2.customer_id = c.id) AS total_sales, COUNT(oi.id) AS item_count FROM customers c JOIN orders o ON o.customer_id = c.id JOIN order_items oi ON oi.order_id = o.id GROUP BY c.id, c.country, oi.product_id ORDER BY item_count DESC LIMIT 50;",
        "gold_query": "SELECT c.id, c.country, SUM(oi.quantity * oi.unit_price) AS total_sales, COUNT(oi.id) AS item_count FROM customers c JOIN orders o ON o.customer_id = c.id JOIN order_items oi ON oi.order_id = o.id GROUP BY c.id, c.country ORDER BY item_count DESC LIMIT 50;",
        "schema_ddl": HARD_DDL,
        "seed_data": seed_hard,
        "gold_result": None,
        "baseline_cost": None,
        "max_steps": 15,
        "required_index": ("orders", "customer_id"),
    },
}


def get_task(level: str) -> Dict[str, Any]:
    key = (level or "easy").lower()
    if key not in TASKS:
        raise ValueError(f"Unknown task level: {level}")
    return TASKS[key]
