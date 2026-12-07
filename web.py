from flask import Flask, request, render_template
import joblib
import pandas as pd 

app = Flask(__name__)
model = joblib.load("enterprise_revenue_model.joblib")

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            company = pd.DataFrame([{
                "employees": float(request.form["employees"]),
                "legal_units_count": float(request.form["legal_units_count"]),
                "direct_subsidiaries_count": float(request.form["direct_subsidiaries_count"]),
                "max_hierarchy_depth": float(request.form["max_hierarchy_depth"]),
                "company_type": request.form["company_type"],
                "enterprise_group_jurisdiction": request.form["enterprise_group_jurisdiction"],
                "is_standalone_entity": request.form["is_standalone_entity"] == "True",
            }])
            prediction = float(model.predict(company)[0])
        except ValueError:
            error = "Please enter valid numeric values."

    return render_template("predict.html", prediction=prediction, error=error)

if __name__ == "__main__":
    app.run()