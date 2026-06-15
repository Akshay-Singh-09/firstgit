from flask import Flask, render_template, request
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

dataset = pd.read_csv("data.csv")

model = RandomForestClassifier(n_estimators=100)
x = dataset[["Age","Fatigue","Coughing","Shortness_Breath","Weight_Loss","Smoking_History"]]
y = dataset["Cancer_Diagnosis"]
print("Model Training started")
model.fit(x,y)
print("Model Training completed")


app = Flask(__name__)


@app.route("/", methods = ["GET","POST"])
def homepage():
    if request.method == "POST":
        Age = int(request.form.get("Age"))
        Fatigue = int(request.form.get("Fatigue"))
        Coughing = int(request.form.get("Coughing"))
        Shortness_Breath = int(request.form.get("Shortness_Breath"))
        Weight_Loss = int(request.form.get("Weight_Loss"))
        Smoking_History = int(request.form.get("Smoking_History"))
        rawresult = model.predict([[Age,Fatigue, Coughing, Shortness_Breath, Weight_Loss, Smoking_History]])
        result = rawresult[0]
        Cancer_Diagnosis = result
        
        datas = {"Age":Age,"Fatigue":Fatigue,"Coughing":Coughing,"Shortness_Breath":Shortness_Breath,"Weight_Loss":Weight_Loss,"Smoking_History":Weight_Loss,"Cancer_Diagnosis":Cancer_Diagnosis}
        
        ds = pd.DataFrame(datas)
        ds.to_csv("patients.csv", index=False, header=False)
        print("data saved")
        return render_template("index.html" , result = result)
    
    
    return render_template("index.html")



if __name__ == "__main__":
    app.run(debug=True, port=4567)