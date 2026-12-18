# Vehicle Damage Detection

A Streamlit app that uses a ResNet-50 model to classify vehicle images by damage location and condition.

## Prediction classes

- Front Breakage
- Front Crushed
- Front Normal
- Rear Breakage
- Rear Crushed
- Rear Normal

## Project structure

```text
streamlit-app/
├── app.py
├── model_helper.py
├── requirements.txt
└── model/
    └── saved_model.pth
