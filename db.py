import duckdb
import json

# Connect to DuckDB database
conn = duckdb.connect("faces.db")

# Install and load VSS extension
# conn.execute("INSTALL vss;")
conn.execute("LOAD vss;")

# Create table if not exists
conn.execute(
    """
CREATE TABLE IF NOT EXISTS faces (
    file_hash VARCHAR,
    embedding FLOAT[512],
    facial_area JSON
);
"""
)

# Enable experimental persistence for HNSW indexes
conn.execute("SET hnsw_enable_experimental_persistence = true;")

# Create HNSW index on embedding for faster similarity search
conn.execute(
    "CREATE INDEX IF NOT EXISTS idx_faces_embedding ON faces USING HNSW (embedding);"
)


def store_face_data(data):
    """
    Store face data in the database.

    Args:
        data (dict): Dictionary with 'embeddings' and 'file_hash'.
                     'embeddings' is a list of dicts with 'embedding' (list of floats) and 'facial_area'.
    """
    file_hash = data["file_hash"]
    embeddings = data["embeddings"]

    for emb_data in embeddings:
        embedding = emb_data["embedding"]
        facial_area = json.dumps(
            emb_data["facial_area"]
        )  # Assuming facial_area is serializable

        conn.execute(
            """
        INSERT INTO faces (file_hash, embedding, facial_area)
        VALUES (?, ?, ?)
        """,
            (file_hash, embedding, facial_area),
        )


def find_nearest_faces(target_embedding, threshold=0.8):
    """
    Find faces with similarity greater than or equal to the threshold.

    Args:
        target_embedding (list): List of floats representing the target embedding.
        threshold (float): Minimum similarity score to include.

    Returns:
        list: List of tuples (file_hash, similarity_score, facial_area)
    """
    result = conn.execute(
        """
    SELECT file_hash, array_cosine_similarity(embedding, CAST(? AS FLOAT[512])) AS similarity, facial_area
    FROM faces
    WHERE array_cosine_similarity(embedding, CAST(? AS FLOAT[512])) >= ?
    ORDER BY similarity DESC
    """,
        (target_embedding, target_embedding, threshold),
    ).fetchall()

    # Parse facial_area back to dict
    parsed_result = []
    for row in result:
        file_hash, similarity, facial_area_json = row
        facial_area = json.loads(facial_area_json)
        parsed_result.append((file_hash, similarity, facial_area))

    return parsed_result


# Example usage (commented out)
# data = {
#     "embeddings": [
#         {"embedding": [0.1, 0.2, ...], "facial_area": {"x": 10, "y": 20, "w": 50, "h": 50}},
#         ...
#     ],
#     "file_hash": "abc123"
# }
# store_face_data(data)
# nearest = find_nearest_faces([0.1, 0.2, ...], 5)
