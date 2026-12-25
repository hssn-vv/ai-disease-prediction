# AI Disease Prediction

A Python program that suggests a likely disease from the symptoms you select. It was built for a university AI lab. It is for learning only and is not a medical diagnosis tool.

## What it does

- Predicts with a Decision Tree and a k-nearest neighbours model, then uses the one that is more confident
- Also compares your symptoms with each row of the dataset
- Gives a severity level from symptom weights
- Shows a description and precautions for the result
- Runs in the browser or in the terminal

## Run it

```
pip install -r requirements.txt
python gui_app.py    # then open http://127.0.0.1:8000
python app.py        # terminal version
```

## About the accuracy

Both models score 100% on the test split. This does not mean they are that good. The dataset has 4,920 rows but only 304 different ones, so the test set repeats rows the models were trained on. The data covers 41 diseases and 131 symptoms.
