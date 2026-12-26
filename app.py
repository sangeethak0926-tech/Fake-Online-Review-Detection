
from flask import Flask, render_template, request, send_file
import pandas as pd
import joblib
import os
from scipy.sparse import hstack, csr_matrix
from io import BytesIO

app = Flask(__name__)

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")

# Load trained model files
model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "rating_scaler.pkl"))


# ---------------- PREDICTION FUNCTION ----------------

def predict_review(review_text, rating):

    if pd.isna(review_text):
        review_text = ""

    text_vector = vectorizer.transform([str(review_text)])

    rating_scaled = scaler.transform(
        pd.DataFrame({"rating": [float(rating)]})
    )

    features = hstack([
        text_vector,
        csr_matrix(rating_scaled)
    ]).tocsr()

    prediction = model.predict(features)[0]

    probabilities = model.predict_proba(features)[0]

    # Training labels: CG = 0 (Fake), OR = 1 (Genuine)
    fake_probability = probabilities[0]
    genuine_probability = probabilities[1]

    if prediction == 0:
        result = "FAKE REVIEW"
        confidence = fake_probability * 100
    else:
        result = "GENUINE REVIEW"
        confidence = genuine_probability * 100

    return result, round(confidence, 2)


# ---------------- HOME PAGE ----------------

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    confidence = None
    review = ""
    rating = ""

    if request.method == "POST":

        review = request.form.get("review", "").strip()
        rating = request.form.get("rating", "").strip()

        try:

            if not review:
                raise ValueError("Please enter a review.")

            rating_value = float(rating)

            if not 1 <= rating_value <= 5:
                raise ValueError("Rating must be between 1 and 5.")

            result, confidence = predict_review(
                review,
                rating_value
            )

        except Exception as error:
            result = f"Error: {error}"

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        review=review,
        rating=rating
    )


# ---------------- BATCH CSV UPLOAD ----------------

@app.route("/batch", methods=["GET", "POST"])
def batch():

    message = None
    download_ready = False

    if request.method == "POST":

        file = request.files.get("file")

        if file is None or file.filename == "":
            message = "Please select a CSV file."

        elif not file.filename.lower().endswith(".csv"):
            message = "Please upload a CSV file only."

        else:

            try:

                df = pd.read_csv(file)

                # Remove spaces from column names
                df.columns = (
                    df.columns.astype(str).str.strip()
                )

                # Detect review text column
                text_column = next(
                    (
                        col for col in df.columns
                        if col.lower() in [
                            "text_",
                            "review_text",
                            "text"
                        ]
                    ),
                    None
                )

                # Detect rating column
                rating_column = next(
                    (
                        col for col in df.columns
                        if col.lower() == "rating"
                    ),
                    None
                )

                if text_column is None or rating_column is None:

                    raise ValueError(
                        "Required columns not found. "
                        f"Available columns: {df.columns.tolist()}"
                    )

                if df.empty:
                    raise ValueError("The CSV file is empty.")

                # Validate ratings
                df[rating_column] = pd.to_numeric(
                    df[rating_column],
                    errors="coerce"
                )

                if df[rating_column].isna().any():
                    raise ValueError(
                        "Rating column contains empty or invalid values."
                    )

                if not df[rating_column].between(1, 5).all():
                    raise ValueError(
                        "Ratings must be between 1 and 5."
                    )

                # Predict each review
                predictions = []
                confidences = []

                for _, row in df.iterrows():

                    prediction, confidence = predict_review(
                        row[text_column],
                        row[rating_column]
                    )

                    predictions.append(prediction)
                    confidences.append(confidence)

                # Add results to original CSV
                df["prediction"] = predictions
                df["confidence"] = confidences

                # Create downloadable report
                output = BytesIO()

                df.to_csv(output, index=False)

                output.seek(0)

                app.config["batch_output"] = output.getvalue()

                download_ready = True

                fake_count = predictions.count("FAKE REVIEW")
                genuine_count = predictions.count("GENUINE REVIEW")

                message = (
                    f"Analysis completed successfully! "
                    f"Total Reviews: {len(df)} | "
                    f"Fake: {fake_count} | "
                    f"Genuine: {genuine_count}"
                )

            except Exception as error:

                app.config.pop("batch_output", None)

                message = f"Error: {error}"

    return render_template(
        "batch.html",
        message=message,
        download_ready=download_ready
    )


# ---------------- DOWNLOAD REPORT ----------------

@app.route("/download")
def download():

    output = app.config.get("batch_output")

    if output is None:
        return "Please upload and analyze a CSV file first.", 400

    return send_file(
        BytesIO(output),
        mimetype="text/csv",
        as_attachment=True,
        download_name="review_detection_report.csv"
    )


# ---------------- RUN APPLICATION ----------------

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
