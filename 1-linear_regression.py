import pandas as pd
import seaborn as sns

df= pd.read_csv("C:\\DATA_SCIENTIST\\INSURANCE_PJ\\insurance.csv")


# df.info()  # just to know about the whole details of the data_set

# df.shape    # heer we have check the shape means the row * column =total number of the data items 




# # visualize
#sns.scatterplot(x=df["bmi"], y=df["charges"], hue=df["smoker"])



## Data Preprocessing 

X = df.drop(columns=["charges", "region"])
y = df["charges"]   ## label value or Target value 


X["sex"] = X["sex"].map({"female": 1, "male": 0})
X["smoker"] = X["smoker"].map({"yes": 1, "no": 0})

X.head()

# # Train Test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42) 

X_train.head()
# X_test.head()



# # Train Model
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

# Predict values
y_pred = model.predict(X_test)

print(y_pred)

y_test 


# # Evaluate 
from sklearn.metrics import r2_score

r2 = r2_score(y_test, y_pred)
print("r-squared:", r2)

n = X_test.shape[0]
p = X_test.shape[1]

adjusted_r2 = 1 - ((1-r2) * (n-1) / (n-p-1))
print("adjusted r^2:", adjusted_r2)

X_test.shape  

