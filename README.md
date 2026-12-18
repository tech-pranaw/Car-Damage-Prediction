# Vehicle Damage Detection

A deep learning project that classifies vehicle photos by damage location and condition. It includes model training notebooks, a Streamlit upload interface, and a FastAPI prediction endpoint.

## Predictions

The classifier returns one of six labels:

- Front Breakage
- Front Crushed
- Front Normal
- Rear Breakage
- Rear Crushed
- Rear Normal

The application code uses a ResNet-50 model with a six-class output layer. Uploaded images are converted to RGB, resized to 224 × 224, and normalized with ImageNet statistics before inference.

## Project layout

```text
training/
  damage_prediction.ipynb       # Model training workflow
  hyperparameter_tuning.ipynb    # Hyperparameter experiments
  dataset/                       # Training data (if available locally)
  saved_model.pth                # Training checkpoint
streamlit-app/
  app.py                         # Browser-based image upload app
  model/                         # Checkpoint used by the app
fastapi-server/
  server.py                      # HTTP prediction API
  model/                         # Checkpoint used by the API
```

## Requirements

Python and PyTorch with TorchVision are required. The Streamlit and FastAPI apps each have a `requirements.txt`; install the one for the app you plan to run. The checked-in requirements pin CUDA-enabled PyTorch builds, so use a compatible Windows/CUDA environment or adjust the Torch and TorchVision entries for your platform.

## Run the Streamlit app

From the project root, install the Streamlit app dependencies and launch the app:

```powershell
python -m pip install -r streamlit-app/requirements.txt
Set-Location streamlit-app
streamlit run app.py
```

Open the local URL printed by Streamlit and upload a JPG or PNG image. The trained checkpoint must be present at `streamlit-app/model/saved_model.pth`.

## Run the FastAPI service

Install its dependencies, then start the server from the API directory:

```powershell
python -m pip install -r fastapi-server/requirements.txt
Set-Location fastapi-server
uvicorn server:app --reload
```

Send an image as multipart form data in the `file` field to `POST /predict`. For example, with `curl`:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@vehicle.jpg"
```

A successful response looks like:

```json
{"prediction": "Front Crushed"}
```

The interactive API documentation is available at `http://127.0.0.1:8000/docs`. The checkpoint must be present at `fastapi-server/model/saved_model.pth`.

## Training

Open `training/damage_prediction.ipynb` to review the model training workflow and `training/hyperparameter_tuning.ipynb` for tuning experiments. Training data is expected under `training/dataset/`. The inference apps use their own copies of the trained checkpoint in their respective `model/` folders.
