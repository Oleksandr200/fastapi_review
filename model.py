import joblib
from trainer import Trainer

model_path = "sentiment_model.joblib"


# Define a callable class
class SentimentAnalyzer:
    def __init__(self):
        try:
            # Load the model using joblib
            self.model = joblib.load(model_path)
        except FileNotFoundError:
            print("Model file not found. Training the model...")
            Trainer().train_and_save_model()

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
