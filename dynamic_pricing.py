# Dynamic Pricing Engine for Ecommerce
# Done by : 1st Year Diploma Student
# Topic   : Machine Learning

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("Starting Dynamic Pricing Engine Project...")
print("-------------------------------------------")

# ---- STEP 1: CREATE DATA ----
# I am making ecommerce product data
# It has product details like demand, stock, competitor price etc.

np.random.seed(5)
n = 3000

category   = np.random.choice(['Electronics', 'Clothes', 'Books', 'Sports'], n)
demand     = np.random.uniform(0.1, 1.0, n)      # how much people want it
stock      = np.random.randint(10, 300, n)         # how many items left
base_price = np.random.uniform(200, 10000, n)
comp_price = base_price * np.random.uniform(0.9, 1.1, n)   # competitor price
is_weekend = np.random.choice([0, 1], n)
is_sale    = np.random.choice([0, 1], n, p=[0.8, 0.2])

# formula to calculate best price
# high demand = charge more
# high stock = charge less (need to sell)
# sale day = give discount
best_price = (
    base_price
    * (1 + 0.2 * demand)
    * (1 - 0.1 * (stock / 300))
    * (0.9 if is_sale.any() else 1.0)
    * np.random.uniform(0.95, 1.05, n)
)

df = pd.DataFrame({
    'category'  : category,
    'demand'    : demand.round(2),
    'stock'     : stock,
    'base_price': base_price.round(2),
    'comp_price': comp_price.round(2),
    'is_weekend': is_weekend,
    'is_sale'   : is_sale,
    'best_price': best_price.round(2)
})

print(f"Total products in dataset : {len(df)}")
print(f"\nFirst 5 rows of data:")
print(df.head())
print()


# ---- STEP 2: SOME GRAPHS ----

plt.figure(figsize=(12, 4))

# graph 1 - price by category
plt.subplot(1, 3, 1)
cat_avg = df.groupby('category')['best_price'].mean()
plt.bar(cat_avg.index, cat_avg.values, color=['blue','green','orange','red'])
plt.title('Average Price by Category')
plt.ylabel('Price (Rs)')
plt.xticks(rotation=15)

# graph 2 - demand vs price
plt.subplot(1, 3, 2)
sample = df.sample(500)
plt.scatter(sample['demand'], sample['best_price'], alpha=0.4, color='purple', s=10)
plt.title('Demand vs Best Price')
plt.xlabel('Demand Score')
plt.ylabel('Best Price (Rs)')

# graph 3 - stock vs price
plt.subplot(1, 3, 3)
plt.scatter(sample['stock'], sample['best_price'], alpha=0.4, color='teal', s=10)
plt.title('Stock vs Best Price')
plt.xlabel('Stock Available')
plt.ylabel('Best Price (Rs)')

plt.tight_layout()
plt.savefig('pricing_graphs.png')
plt.close()
print("Graphs saved as pricing_graphs.png")


# ---- STEP 3: PREPARE DATA ----

# convert category text to numbers
df['cat_num'] = pd.Categorical(df['category']).codes

features = ['demand', 'stock', 'base_price', 'comp_price',
            'is_weekend', 'is_sale', 'cat_num']

X = df[features]
y = df['best_price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training size : {len(X_train)}")
print(f"Testing size  : {len(X_test)}")
print()


# ---- STEP 4: TRAIN MODELS ----

# Model 1 - Linear Regression
print("Training Linear Regression...")
m1 = LinearRegression()
m1.fit(X_train, y_train)
p1  = m1.predict(X_test)
mae1 = mean_absolute_error(y_test, p1)
r1   = r2_score(y_test, p1)
print(f"Linear Regression - MAE: Rs {mae1:.2f}  |  R2 Score: {r1:.4f}")

# Model 2 - Random Forest
print("Training Random Forest...")
m2 = RandomForestRegressor(n_estimators=50, random_state=42)
m2.fit(X_train, y_train)
p2  = m2.predict(X_test)
mae2 = mean_absolute_error(y_test, p2)
r2   = r2_score(y_test, p2)
print(f"Random Forest     - MAE: Rs {mae2:.2f}  |  R2 Score: {r2:.4f}")
print()

# random forest is better
print("Random Forest is better so using that as final model")
print()


# ---- STEP 5: ACTUAL VS PREDICTED GRAPH ----

plt.figure(figsize=(6, 5))
plt.scatter(y_test[:300], p2[:300], alpha=0.5, color='blue', s=15)
mn = min(y_test.min(), p2.min())
mx = max(y_test.max(), p2.max())
plt.plot([mn, mx], [mn, mx], 'r--')
plt.title(f'Actual vs Predicted Price\nR2 = {r2:.4f}')
plt.xlabel('Actual Price (Rs)')
plt.ylabel('Predicted Price (Rs)')
plt.tight_layout()
plt.savefig('actual_vs_predicted.png')
plt.close()
print("Graph saved as actual_vs_predicted.png")
print()


# ---- STEP 6: PREDICT PRICE FOR NEW PRODUCT ----

print("-------------------------------------------")
print("Price Recommendation for new products:")
print("-------------------------------------------")

# product 1 - high demand low stock
new1 = pd.DataFrame([[0.9, 20, 5000, 5100, 1, 1, 0]], columns=features)
price1 = m2.predict(new1)[0]
print(f"Product 1 (High demand, Low stock, Festival sale)")
print(f"  Base Price        : Rs 5000")
print(f"  Recommended Price : Rs {price1:.2f}")
print(f"  Action            : {'INCREASE price' if price1 > 5000 else 'DECREASE price'}")
print()

# product 2 - low demand high stock
new2 = pd.DataFrame([[0.2, 250, 800, 780, 0, 0, 1]], columns=features)
price2 = m2.predict(new2)[0]
print(f"Product 2 (Low demand, High stock, Normal day)")
print(f"  Base Price        : Rs 800")
print(f"  Recommended Price : Rs {price2:.2f}")
print(f"  Action            : {'INCREASE price' if price2 > 800 else 'DECREASE price - give discount'}")
print()

# product 3 - medium
new3 = pd.DataFrame([[0.5, 100, 2000, 1950, 1, 0, 2]], columns=features)
price3 = m2.predict(new3)[0]
print(f"Product 3 (Medium demand, Medium stock, Weekend)")
print(f"  Base Price        : Rs 2000")
print(f"  Recommended Price : Rs {price3:.2f}")
print(f"  Action            : {'INCREASE price' if price3 > 2000 else 'DECREASE price'}")

print()
print("-------------------------------------------")
print("Project Complete!")
print(f"Best Model : Random Forest Regressor")
print(f"MAE        : Rs {mae2:.2f}")
print(f"R2 Score   : {r2:.4f}")
print("-------------------------------------------")
