import pickle as pkl
import db
from deepface import DeepFace
import hashlib
import os


def centroid(embeddings):
    """
    Compute the centroid (mean) of a list of embeddings.

    Args:
        embeddings (list of list): List of embedding vectors.

    Returns:
        list: The centroid embedding.
    """
    if not embeddings:
        return []
    dim = len(embeddings[0])
    result = [0.0] * dim
    for emb in embeddings:
        for i in range(dim):
            result[i] += emb[i]
    for i in range(dim):
        result[i] /= len(embeddings)
    return result


def geometric_median(embeddings, max_iter=100, tol=1e-6):
    """
    Compute the geometric median of a list of embeddings using Weiszfeld's algorithm.

    Args:
        embeddings (list of list): List of embedding vectors.
        max_iter (int): Maximum number of iterations.
        tol (float): Tolerance for convergence.

    Returns:
        list: The geometric median embedding.
    """
    if not embeddings:
        return []
    dim = len(embeddings[0])
    # Start with centroid
    current = centroid(embeddings)
    for _ in range(max_iter):
        weighted_sum = [0.0] * dim
        total_weight = 0.0
        for emb in embeddings:
            dist = sum((a - b) ** 2 for a, b in zip(current, emb)) ** 0.5
            if dist == 0:
                # If exactly at a point, return it
                return emb
            weight = 1.0 / dist
            total_weight += weight
            for i in range(dim):
                weighted_sum[i] += weight * emb[i]
        new_current = [weighted_sum[i] / total_weight for i in range(dim)]
        # Check convergence
        diff = sum((a - b) ** 2 for a, b in zip(current, new_current)) ** 0.5
        if diff < tol:
            break
        current = new_current
    return current


# images = os.listdir("lgn")
# imgs_hash = {}
# for i in images:
#     try:
#         hasher = hashlib.sha256()
#         with open(f"lgn/{i}", "rb") as fh:
#             for chunk in iter(lambda: fh.read(8192), b""):
#                 hasher.update(chunk)
#         file_hash = hasher.hexdigest()
#         imgs_hash[file_hash] = i
#     except Exception as e:
#         print(f"Error processing {i}: {e}")

# with open("hash", "wb") as f:
#     pkl.dump(imgs_hash, f)
with open("hash", "rb") as f:
    imgs_hash = pkl.load(f)

target_imgs = [f"target/{tar}" for tar in os.listdir("target")]
emd = []
emds = []
e = DeepFace.represent(
    target_imgs,
    model_name="Facenet512",
    detector_backend="mtcnn",
    enforce_detection=True,
)
if len(target_imgs) == 1:
    e = [e]
for tar in e:
    for t in tar:
        emds.append(t["embedding"])


# fuse multiple embeddings into single embedding `emd`
# print(emds)
emb = centroid(emds)
# emb = emds[0]
res = db.find_nearest_faces(emb, threshold=0.6)
imgs = [(f"lgn/{imgs_hash[res[i][0]]}", res[i][1], res[i][2]) for i in range(len(res))]
imgs.sort(key=lambda x: x[1], reverse=True)

from PIL import ImageOps, Image, ImageDraw

for img in imgs:
    try:
        imgO = Image.open(img[0])
        imgOps = ImageOps.exif_transpose(imgO)

        draw = ImageDraw.Draw(imgOps)
        facial_area = img[2]
        x, y, w, h = (
            facial_area["x"],
            facial_area["y"],
            facial_area["w"],
            facial_area["h"],
        )
        draw.rectangle([x, y, x + w, y + h], outline="red", width=3)

        imgOps.save(f"show/{img[1]}_{os.path.basename(img[0])}")
        print(f"Displayed {img[1]} with facial area {img[0]}")
    except Exception as e:
        print(f"Error displaying {img}: {e}")
