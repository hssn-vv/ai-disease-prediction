

import os
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report


BASE_DIR = Path(__file__).resolve().parent
MPL_CONFIG_DIR = BASE_DIR / ".matplotlib_cache"
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib.pyplot as plt

DATASET_FILE = BASE_DIR / "dataset.csv"
SEVERITY_FILE = BASE_DIR / "Symptom-severity.csv"
DESCRIPTION_FILE = BASE_DIR / "symptom_Description.csv"
PRECAUTION_FILE = BASE_DIR / "symptom_precaution.csv"


def clean_text(value):
    """Clean text so symptoms match across all CSV files."""
    if pd.isna(value):
        return ""
    return str(value).strip().lower().replace(" ", "_")


def display_text(value):
    """Convert internal symptom format into readable text."""
    return str(value).replace("_", " ").title()


class DiseasePredictionSystem:
    def __init__(self):
        self.raw_df = None
        self.severity_df = None
        self.description_df = None
        self.precaution_df = None

        self.all_symptoms = []
        self.symptom_weights = {}

        self.label_encoder = LabelEncoder()
        self.dt_model = DecisionTreeClassifier(random_state=42)
        self.knn_model = KNeighborsClassifier(n_neighbors=5)

        self.dt_accuracy = 0
        self.knn_accuracy = 0
        self.classification_report_text = ""

        self.load_dataset()
        self.prepare_symptom_weights()
        self.preprocess_and_train()

    def load_dataset(self):
        """Load all four CSV dataset files."""
        self.raw_df = pd.read_csv(DATASET_FILE)
        self.severity_df = pd.read_csv(SEVERITY_FILE)
        self.description_df = pd.read_csv(DESCRIPTION_FILE)
        self.precaution_df = pd.read_csv(PRECAUTION_FILE)

    def prepare_symptom_weights(self):
        """Create dictionary from Symptom-severity.csv."""
        temp = self.severity_df.copy()
        temp["Symptom"] = temp["Symptom"].apply(clean_text)
        self.symptom_weights = dict(zip(temp["Symptom"], temp["weight"]))

    def preprocess_and_train(self):
        
        df = self.raw_df.copy()
        df = df.dropna(how="all")
        df["Disease"] = df["Disease"].astype(str).str.strip()

        symptom_columns = [col for col in df.columns if col.startswith("Symptom_")]

        symptom_set = set()

        for col in symptom_columns:
            df[col] = df[col].apply(clean_text)
            symptom_set.update([symptom for symptom in df[col].unique() if symptom != ""])

        self.all_symptoms = sorted(list(symptom_set))

        encoded_rows = []

        for _, row in df.iterrows():
            present_symptoms = set()

            for col in symptom_columns:
                symptom = row[col]
                if symptom != "":
                    present_symptoms.add(symptom)

            encoded_row = {
                symptom: 1 if symptom in present_symptoms else 0
                for symptom in self.all_symptoms
            }

            encoded_row["Disease"] = row["Disease"]
            encoded_rows.append(encoded_row)

        encoded_df = pd.DataFrame(encoded_rows)

        X = encoded_df[self.all_symptoms]
        y = self.label_encoder.fit_transform(encoded_df["Disease"])

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y
        )

        self.dt_model.fit(X_train, y_train)
        self.knn_model.fit(X_train, y_train)

        dt_predictions = self.dt_model.predict(X_test)
        knn_predictions = self.knn_model.predict(X_test)

        # Model test accuracy is fixed overall performance on held-out test data.
        # It is not used to choose the final disease for each user prediction.
        self.dt_accuracy = accuracy_score(y_test, dt_predictions)
        self.knn_accuracy = accuracy_score(y_test, knn_predictions)

        self.classification_report_text = classification_report(
            y_test,
            dt_predictions,
            target_names=self.label_encoder.classes_,
            zero_division=0
        )

    def dataset_match_prediction(self, selected_symptoms):
    
        df = self.raw_df.copy()
        symptom_columns = [col for col in df.columns if col.startswith("Symptom_")]

        best_disease = "No clear dataset match"
        best_score = 0
        best_matched_symptoms = set()
        best_total_symptoms = 0

        for _, row in df.iterrows():
            disease = str(row["Disease"]).strip()
            disease_symptoms = set()

            for col in symptom_columns:
                symptom = clean_text(row[col])
                if symptom != "":
                    disease_symptoms.add(symptom)

            if len(disease_symptoms) == 0:
                continue

            matched = selected_symptoms.intersection(disease_symptoms)
            score = len(matched) / len(disease_symptoms)

            if score > best_score:
                best_score = score
                best_disease = disease
                best_matched_symptoms = matched
                best_total_symptoms = len(disease_symptoms)

        if best_score == 0:
            return {
                "disease": "No clear dataset match",
                "score": 0,
                "matched_symptoms": [],
                "total_symptoms": 0
            }

        return {
            "disease": best_disease,
            "score": best_score,
            "matched_symptoms": sorted(list(best_matched_symptoms)),
            "total_symptoms": best_total_symptoms
        }

    def calculate_severity(self, selected_symptoms):
        total_score = 0
        used_weights = {}

        for symptom in selected_symptoms:
            weight = int(self.symptom_weights.get(symptom, 0))
            total_score += weight
            used_weights[symptom] = weight

        if total_score <= 8:
            level = "Low"
        elif total_score <= 16:
            level = "Moderate"
        elif total_score <= 25:
            level = "High"
        else:
            level = "Very High"

        return {
            "score": total_score,
            "level": level,
            "weights": used_weights
        }

    def predict(self, selected_symptoms):
        input_data = {
            symptom: 1 if symptom in selected_symptoms else 0
            for symptom in self.all_symptoms
        }

        input_df = pd.DataFrame([input_data], columns=self.all_symptoms)

        dt_encoded = self.dt_model.predict(input_df)[0]
        knn_encoded = self.knn_model.predict(input_df)[0]

        dt_result = self.label_encoder.inverse_transform([dt_encoded])[0]
        knn_result = self.label_encoder.inverse_transform([knn_encoded])[0]

        # Prediction confidence is calculated separately for every user prediction.
        # It comes from each model's highest predict_proba value for this input.
        dt_confidence = float(max(self.dt_model.predict_proba(input_df)[0]))
        knn_confidence = float(max(self.knn_model.predict_proba(input_df)[0]))

        dataset_match = self.dataset_match_prediction(selected_symptoms)
        severity = self.calculate_severity(selected_symptoms)

        if dt_confidence > knn_confidence:
            final_result = dt_result
            selected_model = "Decision Tree"
            prediction_confidence = dt_confidence
            final_reason = "Final disease selected from Decision Tree because Decision Tree had higher prediction confidence."
        elif knn_confidence > dt_confidence:
            final_result = knn_result
            selected_model = "k-NN"
            prediction_confidence = knn_confidence
            final_reason = "Final disease selected from k-NN because k-NN had higher prediction confidence."
        elif dataset_match["score"] >= 0.50:
            final_result = dataset_match["disease"]
            selected_model = "Dataset Match"
            prediction_confidence = dataset_match["score"]
            final_reason = "Decision Tree and k-NN had equal prediction confidence, so the final disease was selected from dataset match because its match score was at least 50%."
        else:
            final_result = dt_result
            selected_model = "Decision Tree"
            prediction_confidence = dt_confidence
            final_reason = "Decision Tree and k-NN had equal prediction confidence, but dataset match score was below 50%, so Decision Tree was used as fallback."

        return {
            "decision_tree": dt_result,
            "decision_tree_confidence": dt_confidence,
            "knn": knn_result,
            "knn_confidence": knn_confidence,
            "dataset_match": dataset_match,
            "severity": severity,
            "selected_model": selected_model,
            "prediction_confidence": prediction_confidence,
            "final_disease": final_result,
            "final_reason": final_reason
        }

    def get_description(self, disease):
        disease_col = self.description_df["Disease"].astype(str).str.strip().str.lower()
        row = self.description_df[disease_col == disease.strip().lower()]

        if row.empty:
            return "No description found for this disease."

        return str(row.iloc[0]["Description"])

    def get_precautions(self, disease):
        """Get disease precautions from symptom_precaution.csv."""
        disease_col = self.precaution_df["Disease"].astype(str).str.strip().str.lower()
        row = self.precaution_df[disease_col == disease.strip().lower()]

        if row.empty:
            return ["No precautions found for this disease."]

        precautions = []

        for col in ["Precaution_1", "Precaution_2", "Precaution_3", "Precaution_4"]:
            value = row.iloc[0].get(col, "")

            if pd.notna(value) and str(value).strip() != "":
                precautions.append(str(value).strip())

        return precautions if precautions else ["No precautions found for this disease."]

    def get_dataset_summary(self):
        return {
            "records": len(self.raw_df),
            "diseases": self.raw_df["Disease"].nunique(),
            "symptoms": len(self.all_symptoms),
            "severity_records": len(self.severity_df),
            "description_records": len(self.description_df),
            "precaution_records": len(self.precaution_df),
        }

    def show_accuracy_graph(self):
        names = ["Decision Tree", "k-NN"]
        scores = [self.dt_accuracy * 100, self.knn_accuracy * 100]

        plt.figure(figsize=(7, 5))
        plt.bar(names, scores)
        plt.title("Model Accuracy Comparison")
        plt.xlabel("AI Algorithm")
        plt.ylabel("Accuracy (%)")
        plt.ylim(0, 100)

        for index, score in enumerate(scores):
            plt.text(index, min(score + 1, 99), f"{score:.2f}%", ha="center")

        plt.tight_layout()
        plt.show()

    def show_disease_distribution(self):
        plt.figure(figsize=(10, 6))
        self.raw_df["Disease"].value_counts().plot(kind="bar")
        plt.title("Disease Distribution in dataset.csv")
        plt.xlabel("Disease")
        plt.ylabel("Number of Records")
        plt.tight_layout()
        plt.show()

    def show_severity_graph(self):
        top = self.severity_df.sort_values("weight", ascending=False).head(20)

        plt.figure(figsize=(10, 6))
        plt.bar(top["Symptom"], top["weight"])
        plt.title("Top Symptom Severity Weights")
        plt.xlabel("Symptoms")
        plt.ylabel("Severity Weight")
        plt.xticks(rotation=75)
        plt.tight_layout()
        plt.show()
