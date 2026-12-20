import json

import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

model_path = "sentiment_model.joblib"


# Define a callable class
class SentimentAnalyzer:
    def __init__(self):
        try:
            # Load the model using joblib
            self.model = joblib.load(model_path)
        except FileNotFoundError:
            print("Model file not found. Training the model...")
            self.train_and_save_model()

    def __call__(self, text):
        print(f"Analyzing text: {text}")

        # The pipeline vectorizes the complete review before predicting.
        prediction = self.model.predict([text])
        confidence_scores = self.model.predict_proba([text])
        print(f"Prediction: {prediction}, Confidence Scores: {confidence_scores}")

        class_index = list(self.model.classes_).index(prediction[0])
        result = {
            "label": "Positive" if prediction[0] == 1 else "Negative",
            "confidence": float(confidence_scores[0][class_index]),
        }
        return result

    # Model creation
    def train_and_save_model(self):

        with open("data.json", "r") as file:
            data = json.load(file)

        # Create a pipeline with a vectorizer
        X = data["review"]
        y = data["label"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

        # Convert the full review text into TF-IDF features, then classify it.
        model = Pipeline(
            [
                ("vectorizer", TfidfVectorizer(ngram_range=(1, 2))),
                ("classifier", LogisticRegression(solver="lbfgs")),
            ]
        )
        model.fit(X_train, y_train)

        # Save model using joblib instead of pickle
        joblib.dump(model, "sentiment_model.joblib", compress=3)


if __name__ == "__main__":
    model_trainer = SentimentAnalyzer()
