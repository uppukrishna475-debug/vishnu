
from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import joblib
import numpy as np

app = FastAPI()

# Project paths
BASE_DIR = Path(__file__).resolve().parent

# Load ML model
model_path = BASE_DIR / "iris_pipeline.pkl"
model = joblib.load(model_path)

# HTML templates
templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)

# CSS files
app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static"
)


# Home page
@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


# Prediction
@app.post("/predict")
async def predict(
    request: Request,
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...)
):

    input_data = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    prediction = model.predict(input_data)[0]

    flower_names = {
        0: "Iris Setosa",
        1: "Iris Versicolor",
        2: "Iris Virginica"
    }

    try:
        result = flower_names.get(int(prediction), str(prediction))
    except (ValueError, TypeError):
        result = str(prediction)

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "prediction": result
        }
    )
