"""Wrap the Two-Stage Generative-AI Fusion IDS model as an MLflow pyfunc."""
import mlflow.pyfunc


class CloudIDSModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from src.predictor import Predictor

        self.predictor = Predictor(context.artifacts["model_dir"])

    def predict(self, context, model_input, params=None):
        if hasattr(model_input, "to_dict"):
            records = model_input.to_dict(orient="records")
        else:
            records = list(model_input)
        out = self.predictor.predict_batch(records)
        return out["predicted_labels"]
