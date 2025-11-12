from deepface import DeepFace
from PIL import Image, ImageDraw, ImageOps
import os


def showt(img_path, df_column):
    imgO = Image.open(img_path)
    img = ImageOps.exif_transpose(imgO)
    draw = ImageDraw.Draw(img)
    x, y, w, h = (
        df_column["target_x"],
        df_column["target_y"],
        df_column["target_w"],
        df_column["target_h"],
    )
    draw.rectangle([x, y, x + w, y + h], outline="red", width=3)
    # img.show()  # Display the image with rectangles
    img.save(f"show/output_{os.path.basename(img_path)}")


def s(df):
    print(f"Found {len(df)} matching faces.")
    for i in range(len(df)):
        # showt(df.iloc[i]["identity"], df.iloc[i])
        showt(df[i]["identity"], df[i])


dfs = DeepFace.find(
    img_path="reference.jpg",
    db_path="lgn",
    # model_name="Facenet",
    model_name="Facenet512",
    # detector_backend="yolov11m",
    detector_backend="mtcnn",
    enforce_detection=False,
    batched=True,
)
print(len(dfs))
s(dfs[0])
