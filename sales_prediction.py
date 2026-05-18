import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

data = {
    'Month_Number': [1,2,3,4,5,6,7,8,9,10,11,12],
    'Sales': [2000,2500,3000,3500,4000,4200,4500,4800,5000,5300,5600,6000]
}
df = pd.DataFrame(data)

X = df[['Month_Number']]
y = df['Sales']

model = LinearRegression()
model.fit(X, y)

future_months = pd.DataFrame({
    'Month_Number': [13,14,15]
})

predictions = model.predict(future_months)

future_df = pd.DataFrame({
    'Month_Number': [13,14,15],
    'Predicted_Sales': predictions
})

print(future_df)

future_df.to_csv("predicted_sales.csv", index=False)

plt.plot(df['Month_Number'], df['Sales'], marker='o', label='Historical Sales')
plt.plot(future_df['Month_Number'], future_df['Predicted_Sales'], marker='o', linestyle='--', label='Predicted Sales')

plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Sales Prediction")
plt.legend()

plt.show()

print("Prediction completed successfully")