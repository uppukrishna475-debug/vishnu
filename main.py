
from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import joblib
import pandas as pd

app = FastAPI()

# Project paths
BASE_DIR = Path(__file__).resolve().parent

# Load ML model artifacts
model_path = BASE_DIR / "iris_model.pkl"
scaler_path = BASE_DIR / "iris_scaler.pkl"
model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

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
        context={"measurements": {}}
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

    input_data = pd.DataFrame([{
        "sepal length (cm)": sepal_length,
        "sepal width (cm)": sepal_width,
        "petal length (cm)": petal_length,
        "petal width (cm)": petal_width
    }])

    scaled_input = scaler.transform(input_data)
    prediction = model.predict(scaled_input)[0]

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
            "prediction": result,
            "measurements": {
                "sepal_length": sepal_length,
                "sepal_width": sepal_width,
                "petal_length": petal_length,
                "petal_width": petal_width,
            },
        }
    )
