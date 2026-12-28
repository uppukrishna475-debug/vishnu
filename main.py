
from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

from pathlib import Path
import joblib
import numpy as np


# Create FastAPI application
app = FastAPI()


# Get project directory
BASE_DIR = Path(__file__).resolve().parent


# Load trained ML pipeline
model_path = BASE_DIR / "iris_pipeline.pkl"

model = joblib.load(model_path)

print("Iris pipeline loaded successfully!")
print("Model type:", type(model))


# Configure HTML templates
templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)


# Configure static files (CSS)
app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static"
)


# Target names mapping
target_names = {
    0: "Iris Setosa",
    1: "Iris Versicolor",
    2: "Iris Virginica"
}


# Home page
@app.get("/")
def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "prediction": None,
            "error": None
        }
    )


# Prediction page
@app.post("/predict")
def predict(
    request: Request,

    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...)
):

    try:

        # Convert input into NumPy array
        data = np.array([[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]])

        # Predict using ML pipeline
        result = model.predict(data)

        # Convert numeric output into flower name
        prediction = target_names[int(result[0])]

        # Display prediction
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "prediction": prediction,
                "error": None
            }
        )

    except Exception as e:

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "prediction": None,
                "error": str(e)
            }
        )
