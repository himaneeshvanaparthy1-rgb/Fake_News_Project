import sqlite3
import os
import json

DB_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(DB_DIR, 'history.db')

def get_db_connection():
    """Establishes a connection to the SQLite database with row factory."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the database schema if it doesn't already exist."""
    os.makedirs(DB_DIR, exist_ok=True)
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS article_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            text TEXT,
            prediction TEXT,
            confidence REAL,
            trust_score INTEGER,
            sentiment REAL,
            readability REAL,
            keywords TEXT,
            entities TEXT,
            suspicious_clauses TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def save_prediction(title, text, prediction, confidence, trust_score, sentiment, readability, keywords, entities, suspicious_clauses):
    """Saves a new prediction and its full analytics suite to the database."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO article_history (
            title, text, prediction, confidence, trust_score, sentiment, readability, keywords, entities, suspicious_clauses
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        title,
        text,
        prediction,
        confidence,
        trust_score,
        sentiment,
        readability,
        json.dumps(keywords),
        json.dumps(entities),
        json.dumps(suspicious_clauses)
    ))
    conn.commit()
    new_id = cursor.lastrowid
    conn.close()
    return new_id

def get_history(search_query=None, limit=50):
    """Retrieves prediction history with optional search filtering."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    if search_query:
        # Search title, text, or prediction
        query = '''
            SELECT * FROM article_history 
            WHERE title LIKE ? OR text LIKE ? OR prediction LIKE ? 
            ORDER BY created_at DESC 
            LIMIT ?
        '''
        like_pattern = f'%{search_query}%'
        cursor.execute(query, (like_pattern, like_pattern, like_pattern, limit))
    else:
        query = 'SELECT * FROM article_history ORDER BY created_at DESC LIMIT ?'
        cursor.execute(query, (limit,))
        
    rows = cursor.fetchall()
    conn.close()
    
    results = []
    for row in rows:
        item = dict(row)
        # Decode JSON stored columns
        try:
            item['keywords'] = json.loads(item['keywords']) if item['keywords'] else []
            item['entities'] = json.loads(item['entities']) if item['entities'] else []
            item['suspicious_clauses'] = json.loads(item['suspicious_clauses']) if item['suspicious_clauses'] else []
        except Exception:
            item['keywords'] = []
            item['entities'] = []
            item['suspicious_clauses'] = []
        results.append(item)
    return results

def get_prediction_by_id(prediction_id):
    """Retrieves a single prediction entry by its ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM article_history WHERE id = ?', (prediction_id,))
    row = cursor.fetchone()
    conn.close()
    
    if row:
        item = dict(row)
        try:
            item['keywords'] = json.loads(item['keywords']) if item['keywords'] else []
            item['entities'] = json.loads(item['entities']) if item['entities'] else []
            item['suspicious_clauses'] = json.loads(item['suspicious_clauses']) if item['suspicious_clauses'] else []
        except Exception:
            item['keywords'] = []
            item['entities'] = []
            item['suspicious_clauses'] = []
        return item
    return None

def delete_prediction_by_id(prediction_id):
    """Deletes a prediction entry from history."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('DELETE FROM article_history WHERE id = ?', (prediction_id,))
    conn.commit()
    conn.close()
    return True
