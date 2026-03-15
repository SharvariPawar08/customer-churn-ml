import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# simple sample dataset
data = {
    "tenure":[1,2,3,4,5,6,7,8],
    "monthly_charges":[20,30,40,50,60,70,80,90],
    "churn":[0,0,0,1,0,1,1,1]
}

df = pd.DataFrame(data)

X = df.drop("churn", axis=1)
y = df["churn"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = RandomForestClassifier()
model.fit(X_train,y_train)

pred = model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,pred))