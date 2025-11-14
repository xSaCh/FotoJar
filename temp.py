# Store embeddings from pickle file into the database

import pickle as pkl
import db
import numpy as np

with open("new_embeddings.pkl_750", "rb") as f:
    embeddings = pkl.load(f)

# DATA Model [{"hash": file hash, "emds": [{'embedding': [...], 'facial_area': ...}}], ...]

for k, emb in embeddings.items():
    for ee in range(len(emb["emds"])):
        emb["emds"][ee]["embedding"] = emb["emds"][ee]["embedding"] / np.linalg.norm(
            emb["emds"][ee]["embedding"]
        )
    val = {"file_hash": emb["hash"], "embeddings": emb["emds"]}
    db.store_face_data(val)
