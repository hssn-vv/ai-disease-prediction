"""
tui_app.py

Separate Terminal User Interface for the AI-Based Disease Prediction System.

Run:
python tui_app.py
or
python3 tui_app.py
"""

from model_backend import DiseasePredictionSystem, display_text


def show_menu():
    print("\n" + "=" * 75)
    print("AI-BASED DISEASE PREDICTION SYSTEM - TUI")
    print("=" * 75)
    print("1. Search symptoms")
    print("2. Add symptom by number")
    print("3. Show selected symptoms")
    print("4. Predict disease")
    print("5. Show model accuracy")
    print("6. Clear selected symptoms")
    print("7. Exit")


def main():
    system = DiseasePredictionSystem()
    selected_symptoms = set()
    current_results = system.all_symptoms[:30]

    print("\nSystem loaded successfully.")
    print(f"dataset.csv records: {len(system.raw_df)}")
    print(f"Total diseases: {system.raw_df['Disease'].nunique()}")
    print(f"Total symptoms: {len(system.all_symptoms)}")
    print("Description file and precaution file are also loaded.")
    print("Symptom severity file is used for severity score.")

    while True:
        show_menu()
        choice = input("\nEnter choice: ").strip()

        if choice == "1":
            keyword = input("Enter symptom keyword, e.g., fever, cough, pain: ").strip().lower()

            current_results = [
                symptom for symptom in system.all_symptoms
                if keyword in symptom.lower() or keyword in display_text(symptom).lower()
            ]

            if not current_results:
                print("No symptoms found.")
            else:
                print("\nMatching Symptoms:")
                for index, symptom in enumerate(current_results[:30], start=1):
                    print(f"{index}. {display_text(symptom)}")

        elif choice == "2":
            if not current_results:
                print("Search symptoms first.")
                continue

            try:
                number = int(input("Enter symptom number from search list: "))
                if number < 1 or number > min(len(current_results), 30):
                    print("Invalid number.")
                    continue

                symptom = current_results[number - 1]
                selected_symptoms.add(symptom)
                print(f"Added: {display_text(symptom)}")

            except ValueError:
                print("Please enter a valid number.")

        elif choice == "3":
            if not selected_symptoms:
                print("No symptoms selected.")
            else:
                print("\nSelected Symptoms:")
                for symptom in sorted(selected_symptoms):
                    print(f"- {display_text(symptom)}")

        elif choice == "4":
            if not selected_symptoms:
                print("Please select at least one symptom first.")
                continue

            result = system.predict(selected_symptoms)
            final_disease = result["final_disease"]
            dataset_match = result["dataset_match"]
            severity = result["severity"]

            print("\nPrediction Results:")
            print(f"Decision Tree Prediction: {result['decision_tree']}")
            print(f"k-NN Prediction: {result['knn']}")
            print(f"Best Dataset Match: {dataset_match['disease']} ({dataset_match['score'] * 100:.2f}% symptom match)")
            print(f"Final Disease Result: {final_disease}")
            print(f"Reason: {result['final_reason']}")

            print("\nSeverity Result:")
            print(f"Severity Score: {severity['score']}")
            print(f"Severity Level: {severity['level']}")

            print("\nDisease Description:")
            print(system.get_description(final_disease))

            print("\nPrecautions:")
            for index, precaution in enumerate(system.get_precautions(final_disease), start=1):
                print(f"{index}. {precaution}")

            print("\nEducational Note: This is not a real medical diagnosis system.")

        elif choice == "5":
            print(f"\nDecision Tree Accuracy: {system.dt_accuracy * 100:.2f}%")
            print(f"k-NN Accuracy: {system.knn_accuracy * 100:.2f}%")

        elif choice == "6":
            selected_symptoms.clear()
            print("Selected symptoms cleared.")

        elif choice == "7":
            print("Exiting system.")
            break

        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()