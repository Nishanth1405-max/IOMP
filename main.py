import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter.scrolledtext import ScrolledText
import threading
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from sklearn import metrics
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import lightgbm as lgb
import xgboost as xg
import catboost as cb

from keras.models import Sequential, load_model
from keras.layers import Dense, LSTM, Dropout, Bidirectional, Conv2D, MaxPooling2D, Flatten
from keras.callbacks import ModelCheckpoint
from math import sqrt

# ---------------- GLOBAL VARIABLES ---------------- #
dataset = None
center = None
le = LabelEncoder()
sc1 = MinMaxScaler(feature_range=(0, 1))
sc2 = MinMaxScaler(feature_range=(0, 1))

mae, rmse, rmsle = [], [], []

# ---------------- GUI FUNCTIONS ---------------- #

def log(msg):
    output_box.insert(tk.END, msg + "\n")
    output_box.see(tk.END)

# ---------------- LOAD DATA ---------------- #

def load_data():
    global dataset, center
    try:
        dataset = pd.read_csv("Dataset/train.csv")
        center = pd.read_csv("Dataset/fulfilment_center_info.csv")
        dataset.fillna(0, inplace=True)
        center.fillna(0, inplace=True)
        dataset = dataset.merge(center, on="center_id", how="left")
        log("Dataset Loaded Successfully")
        log("Total Records: " + str(dataset.shape[0]))
    except Exception as e:
        messagebox.showerror("Error", str(e))

# ---------------- EDA ---------------- #

def show_eda():
    if dataset is None:
        messagebox.showerror("Error", "Load dataset first")
        return

    dataset.hist(figsize=(12,8))
    plt.show()

    plt.figure(figsize=(14,6))
    sns.heatmap(dataset.corr(), cmap='coolwarm')
    plt.title("Correlation Matrix")
    plt.show()

    log("EDA Graphs Displayed")

# ---------------- METRICS ---------------- #

def calculateMetrics(name, predict, y_test):
    predict = predict.reshape(-1,1)
    predict = sc2.inverse_transform(predict)
    y_test_inv = sc2.inverse_transform(y_test)

    predict = predict.ravel()
    y_test_inv = y_test_inv.ravel()

    rvalue = np.sqrt(metrics.mean_squared_log_error(y_test_inv, predict))
    mse_value = mean_squared_error(y_test_inv, predict)
    rmse_value = sqrt(mse_value)
    mae_value = mean_absolute_error(y_test_inv, predict)

    mae.append(mae_value)
    rmse.append(rmse_value)
    rmsle.append(rvalue)

    log(f"\n{name} Results:")
    log("MAE  : " + str(mae_value))
    log("RMSE : " + str(rmse_value))
    log("RMSLE: " + str(rvalue))

    plt.figure()
    plt.plot(y_test_inv, color='red', label="Actual")
    plt.plot(predict, color='green', label="Predicted")
    plt.title(name + " Prediction")
    plt.legend()
    plt.show()

# ---------------- TRAIN MODELS ---------------- #

def train_models():
    if dataset is None:
        messagebox.showerror("Error", "Load dataset first")
        return

    def run():
        global mae, rmse, rmsle
        mae, rmse, rmsle = [], [], []

        lag_data = dataset.copy()
        Y = lag_data['num_orders'].values.reshape(-1,1)
        lag_data.drop(['id','num_orders'], axis=1, inplace=True)

        lag_data['center_type'] = le.fit_transform(lag_data['center_type'].astype(str))

        X = lag_data.values
        X = sc1.fit_transform(X)
        Y = sc2.fit_transform(Y)

        X_train, X_test, y_train, y_test = train_test_split(X,Y,test_size=0.2)

        log("Training Started...")

        # Random Forest
        rf = RandomForestRegressor(n_estimators=50)
        rf.fit(X_train, y_train.ravel())
        pred = rf.predict(X_test)
        calculateMetrics("Random Forest", pred, y_test)

        # Gradient Boosting
        gb = GradientBoostingRegressor()
        gb.fit(X_train, y_train.ravel())
        pred = gb.predict(X_test)
        calculateMetrics("Gradient Boosting", pred, y_test)

        # LightGBM
        lgbm = lgb.LGBMRegressor()
        lgbm.fit(X_train, y_train.ravel())
        pred = lgbm.predict(X_test)
        calculateMetrics("LightGBM", pred, y_test)

        # CatBoost
        cat = cb.CatBoostRegressor(verbose=0)
        cat.fit(X_train, y_train.ravel())
        pred = cat.predict(X_test)
        calculateMetrics("CatBoost", pred, y_test)

        # XGBoost
        xgb = xg.XGBRegressor()
        xgb.fit(X_train, y_train.ravel())
        pred = xgb.predict(X_test)
        calculateMetrics("XGBoost", pred, y_test)

        # LSTM
        X_train_l = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_test_l = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

        lstm = Sequential()
        lstm.add(LSTM(50, return_sequences=True, input_shape=(X_train_l.shape[1],1)))
        lstm.add(Dropout(0.3))
        lstm.add(LSTM(50))
        lstm.add(Dense(1))
        lstm.compile(optimizer='adam', loss='mse')
        lstm.fit(X_train_l, y_train, epochs=5, batch_size=8, verbose=0)

        pred = lstm.predict(X_test_l)
        calculateMetrics("LSTM", pred, y_test)

        log("\nAll Models Trained Successfully")

    threading.Thread(target=run).start()

# ---------------- TEST PREDICTION ---------------- #

def test_prediction():
    try:
        test = pd.read_csv("Dataset/testData.csv")
        test.fillna(0, inplace=True)
        center = pd.read_csv("Dataset/fulfilment_center_info.csv")
        test = test.merge(center, on="center_id", how="left")

        test['center_type'] = le.transform(test['center_type'].astype(str))
        temp = test.values

        test.drop(['id'], axis=1, inplace=True)

        X = sc1.transform(test.values)
        X = X.reshape(X.shape[0], X.shape[1],1)

        model = Sequential()
        model.add(LSTM(50, input_shape=(X.shape[1],1)))
        model.add(Dense(1))
        model.compile(optimizer='adam', loss='mse')

        pred = model.predict(X)
        pred = sc2.inverse_transform(pred)

        log("\nTest Predictions:")
        for i in range(min(10,len(pred))):
            log(str(temp[i]) + " ==> " + str(pred[i][0]))

    except Exception as e:
        messagebox.showerror("Error", str(e))

# ---------------- GUI DESIGN ---------------- #

root = tk.Tk()
root.title("Food Demand Forecasting System")
root.geometry("1200x700")
root.configure(bg="#1e1e1e")

title = tk.Label(root, text="Food Demand Prediction Using ML & DL",
                 font=("Arial", 22, "bold"), bg="#1e1e1e", fg="white")
title.pack(pady=15)

btn_frame = tk.Frame(root, bg="#1e1e1e")
btn_frame.pack(pady=10)

btn_style = {"font":("Arial",14,"bold"), "width":20, "height":2, "bg":"#00adb5", "fg":"white"}

tk.Button(btn_frame, text="Load Dataset", command=load_data, **btn_style).grid(row=0,column=0,padx=10,pady=10)
tk.Button(btn_frame, text="Show EDA", command=show_eda, **btn_style).grid(row=0,column=1,padx=10,pady=10)
tk.Button(btn_frame, text="Train Models", command=train_models, **btn_style).grid(row=1,column=0,padx=10,pady=10)
tk.Button(btn_frame, text="Test Prediction", command=test_prediction, **btn_style).grid(row=1,column=1,padx=10,pady=10)

output_box = ScrolledText(root, height=18, font=("Consolas",12))
output_box.pack(fill="both", expand=True, padx=20, pady=20)

root.mainloop()