# Dynamic-Pricing-Engine
# Project 2 - Dynamic Pricing Engine for Ecommerce

## What is this project?
This project is about automatically finding the best price
for products on an ecommerce website using Machine Learning.
I made this project as part of my AI internship program.

## Why I chose this topic
I noticed that Amazon and Flipkart keep changing prices
every day. I wanted to understand how they do it and
make a simple version of it.

## How it works
1. Created product data with demand, stock, base price
2. Made graphs to understand which factors affect price
3. Trained Linear Regression and Random Forest models
4. Random Forest worked better
5. System recommends best price for any new product

## How to run
pip install -r requirements.txt
python dynamic_pricing.py

## Tools Used
- Python
- pandas
- numpy
- matplotlib
- scikit-learn

## Result
- Random Forest R2 Score : around 0.98
- Predictions are very accurate