import sqlite3

conn = sqlite3.connect(
    "predictions.db",
    check_same_thread=False
)

cursor = conn.cursor()

cursor.execute("""

CREATE TABLE IF NOT EXISTS predictions(

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    timestamp TEXT,

    prediction TEXT,

    confidence REAL

)

""")

conn.commit()

# =====================================

def save_prediction(
    timestamp,
    prediction,
    confidence
):

    cursor.execute(
        """
        INSERT INTO predictions
        (
            timestamp,
            prediction,
            confidence
        )

        VALUES (?, ?, ?)
        """,
        (
            timestamp,
            prediction,
            float(confidence)
        )
    )

    conn.commit()

# =====================================

def get_predictions():

    cursor.execute(
        """
        SELECT *
        FROM predictions
        ORDER BY id DESC
        """
    )

    return cursor.fetchall()