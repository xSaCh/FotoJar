import os
import pickle
import sys
import tensorflow as tf
import numpy as np
from deepface import DeepFace
from scipy.spatial.distance import cosine
from PIL import Image, ImageDraw, ExifTags
from tqdm import tqdm
import hashlib

MODEL_NAME = "Facenet512"
# DETECTOR_BACKEND = "mtcnn"
DETECTOR_BACKEND = "retinaface"


def remove_same_images(images, embeddings_file="embeddings.pkl"):
    embeddings = {}
    if embeddings_file is not None:
        with open(embeddings_file, "rb") as f:
            embeddings = pickle.load(f)

    imgs_hash = {}
    for i in images:
        try:
            hasher = hashlib.sha256()
            with open(i, "rb") as fh:
                for chunk in iter(lambda: fh.read(8192), b""):
                    hasher.update(chunk)
            file_hash = hasher.hexdigest()
            imgs_hash[file_hash] = i
        except Exception as e:
            print(f"Error processing {i}: {e}")
    embs_files_hash = set(map(lambda x: embeddings[x]["hash"], embeddings))
    imgs_files_hash = set(imgs_hash.keys())
    not_in_embeddings = imgs_files_hash - embs_files_hash
    # unique_images = [imgs_hash[h] for h in not_in_embeddings]
    unique_images = [(imgs_hash[h], h) for h in not_in_embeddings]
    return unique_images


def precompute_embeddings(image_dir="idk/", output_file="embeddings.pkl"):
    """
    Precompute face embeddings for all images in the directory.
    Stores embeddings in a pickle file with image paths as keys.
    """
    embeddings = {}
    if not os.path.exists(image_dir):
        print(
            f"Image directory '{image_dir}' does not exist. Please create it and add images."
        )
        return

    imgs = os.listdir(image_dir)
    imgs = [
        os.path.join(image_dir, img)
        for img in imgs
        if img.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    # imgs = remove_same_images(imgs, embeddings_file=output_file)
    imgs = remove_same_images(imgs, embeddings_file=None)

    # tqdm iterator for progress reporting (keep the original list intact)
    class TqdmList(list):
        def __iter__(self):
            # iterate the base list but show a tqdm progress bar; yielded items remain the original type (str)
            return iter(
                tqdm(
                    super().__iter__(),
                    desc="Processing images ",
                    total=super().__len__(),
                )
            )

    BATCH_SIZE = 50
    for batch_start in range(0, len(imgs), BATCH_SIZE):
        batch_pair = imgs[batch_start : batch_start + BATCH_SIZE]
        batch = list(map(lambda x: x[0], batch_pair))
        batch_tqdm = TqdmList(batch)
        try:
            embs = DeepFace.represent(
                batch_tqdm,
                model_name=MODEL_NAME,
                detector_backend=DETECTOR_BACKEND,
                enforce_detection=False,
            )
            # ensure embs is iterable aligned with batch
            if not isinstance(embs, (list, tuple)):
                embs = [embs]

            for img_path, emb_item in zip(batch_tqdm, embs):
                print(f"Emb item for {img_path}: {emb_item}")
                values = {"hash": batch_pair[batch.index(img_path)][1]}
                embeddings[img_path] = values | {"emds": emb_item}

            print(f"Processed batch of {len(batch)} images (starting: {batch[0]})")
            with open(f"{output_file}_{batch_start}", "wb") as f:
                pickle.dump(embeddings, f)

        except Exception as e:
            print(f"Error processing batch starting with {batch[0]}: {e}")
    # imgs_tqdm = TqdmList(imgs)

    # embs = DeepFace.represent(
    #     imgs_tqdm,
    #     model_name=MODEL_NAME,
    #     detector_backend=DETECTOR_BACKEND,
    #     enforce_detection=False,
    # )
    # for i in range(len(imgs)):
    #     embeddings[imgs[i]] = embs[i]

    # with open(output_file, "wb") as f:
    #     pickle.dump(embeddings, f)
    # return
    for img_file in os.listdir(image_dir):
        img_path = os.path.join(image_dir, img_file)
        if not img_file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        try:
            # Extract embeddings using FaceNet model
            emb = DeepFace.represent(
                img_path,
                model_name=MODEL_NAME,
                detector_backend=DETECTOR_BACKEND,
                enforce_detection=False,
            )
            embeddings[img_path] = [
                {
                    "embedding": np.array(e["embedding"]).flatten(),
                    "facial_area": e["facial_area"],
                }
                for e in emb
            ]
            print(f"Processed {img_path}: {len(emb)} face(s)")
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

    with open(output_file, "wb") as f:
        pickle.dump(embeddings, f)
    print(f"Embeddings saved to {output_file}")


def search_person(
    reference_img="reference.jpg", embeddings_file="embeddings.pkl", threshold=0.45
):
    """
    Search for images containing the person from the reference image.
    """
    if not os.path.exists(embeddings_file):
        print(f"Embeddings file '{embeddings_file}' not found. Run precompute first.")
        return []

    with open(embeddings_file, "rb") as f:
        embeddings = pickle.load(f)

    try:
        ref_emb = np.array(
            DeepFace.represent(
                reference_img,
                model_name=MODEL_NAME,
                detector_backend=DETECTOR_BACKEND,
                enforce_detection=True,
            )[0]["embedding"]
        ).flatten()
    except Exception as e:
        print(f"Error processing reference image {reference_img}: {e}")
        return []

    matches = []
    print(type(embeddings))
    for img_path, emb_list in embeddings.items():
        print(f"Comparing with {img_path}...")
        # print([emb.keys() for emb in emb_list])
        # print("emb_list", emb_list)
        similarities = [
            1 - cosine(ref_emb, face["embedding"]) for face in emb_list["emds"]
        ]
        max_sim = max(similarities) if similarities else 0
        if max_sim > threshold:
            matches.append((img_path, max_sim))

    matches.sort(key=lambda x: x[1], reverse=True)
    print("Matching images (sorted by similarity):")
    for img, sim in matches:
        print(f"{img}: {sim:.3f}")
    return matches


def show_faces(embeddings_file="embeddings.pkl"):
    """
    Load embeddings and display each image with face rectangles drawn using PIL.
    """
    if not os.path.exists(embeddings_file):
        print(f"Embeddings file '{embeddings_file}' not found.")
        return

    with open(embeddings_file, "rb") as f:
        embeddings = pickle.load(f)

    from PIL import ImageOps
    from tqdm import tqdm

    for img_path, face_list in embeddings.items():
        try:
            imgO = Image.open(img_path)
            img = ImageOps.exif_transpose(imgO)

            draw = ImageDraw.Draw(img)
            for face in face_list:
                facial_area = face["facial_area"]
                print(facial_area)
                x, y, w, h = (
                    facial_area["x"],
                    facial_area["y"],
                    facial_area["w"],
                    facial_area["h"],
                )
                draw.rectangle([x, y, x + w, y + h], outline="red", width=3)
            # img.show()  # Display the image with rectangles
            img.save(f"show/output_{os.path.basename(img_path)}")
            print(f"Displayed {img_path} with {len(face_list)} face(s)")
        except Exception as e:
            print(f"Error displaying {img_path}: {e}")


PATH = "lgn/"
EMBDS = "new_embeddings.pkl_750"


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <command>")
        print("Commands: precompute, search, show_faces")
        return

    command = sys.argv[1]
    if command == "precompute":
        precompute_embeddings(image_dir=PATH, output_file=EMBDS)
    elif command == "search":
        search_person(embeddings_file=EMBDS)
    elif command == "show_faces":
        show_faces(embeddings_file=EMBDS)
    else:
        print("Unknown command. Use 'precompute', 'search', or 'show_faces'.")


if __name__ == "__main__":
    main()
