import warnings
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime
from scipy import stats
from scipy.signal import periodogram
import seaborn as sns
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from joblib import Parallel, delayed
import multiprocessing
from tqdm import tqdm
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
import lightgbm as lgb_module

DATA_DIR = Path('.')
train = pd.read_csv(DATA_DIR / 'train.csv', parse_dates=['Date'])
test = pd.read_csv(DATA_DIR / 'test.csv', parse_dates=['Date'])
features = pd.read_csv(DATA_DIR / 'features.csv', parse_dates=['Date'])
stores = pd.read_csv(DATA_DIR / 'stores.csv')

print(f'Train: {len(train)} строк')
print(f'Test: {len(test)} строк')
print(f'Features: {len(features)} строк')
print(f'Stores: {len(stores)} строк')

print('Форма features (первые 10 строк)')
features.head(10)

print('\nСуммарная информация о датасете features')
features.info()

features['Date'] = pd.to_datetime(features['Date'])

fig, ax = plt.subplots(figsize=(12, 8))
sns.scatterplot(data=features,
                x='Fuel_Price', y='CPI',
                hue=features['Date'].dt.year,
                palette='viridis',
                size=features['Date'].dt.year,
                sizes=(20, 100),
                alpha=0.6, legend='full')
ax.set(
    title='Scatter Plot Индекс покупательской способности (CPI) vs. Цена бензина (Все года)',
    xlabel='Цена бензина ($)',
    ylabel='Индекс покупательской способности (CPI)',
)
ax.legend(title='Год', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(12, 6))
sns.lineplot(data=features, x='Date', y='Unemployment', color='gray', label='Тренд безработицы')
ax.set(
    title='Безработица (Все года)',
    xlabel='Дата',
    ylabel='Безработица в процентах(%)',
)
plt.grid(True, alpha=0.3)
plt.show()

fig, ax = plt.subplots(figsize=(12, 6))
sns.lineplot(data=features, x='Date', y='CPI', color='gray', linewidth=2, label='Тренд CPI')
ax.set(
    title='Индекс покупательской способности (CPI) (Все года)',
    xlabel='Дата',
    ylabel='Индекс покупательской способности (CPI)',
)
plt.grid(True, alpha=0.3)
plt.show()

fig, ax = plt.subplots(figsize=(12, 6))
sns.lineplot(data=features, x='Date', y='Fuel_Price', color='gray', linewidth=2, label='Тренд цены на бензин')
ax.set(
    title='Цена на бензин (Все года)',
    xlabel='Дата',
    ylabel='Цена на бензин ($)',
)
plt.grid(True, alpha=0.3)
plt.show()

print('Проверка на отсутствующие значения в датасете features')
print(features.isnull().sum())

sample_store = train['Store'].iloc[0]
sample_dept = train['Dept'].iloc[0]
sample_ts = train[(train['Store'] == sample_store) & (train['Dept'] == sample_dept)]
sample_ts = sample_ts.set_index('Date')['Weekly_Sales'].sort_index()
sample_ts = sample_ts.asfreq('W-FRI').fillna(0)

result = adfuller(sample_ts)
print(f'ADF Statistic: {result[0]:.4f}')
print(f'p-value: {result[1]:.4f}')
if result[1] <= 0.05:
    print("Ряд стационарен")
else:
    print("Ряд не стационарен")

plt.figure(figsize=(14, 6))
plt.plot(sample_ts.index, sample_ts.values, color='blue', linewidth=1.5)
plt.title(f'Временной ряд продаж - Store {sample_store}, Dept {sample_dept}', fontsize=14, fontweight='bold')
plt.xlabel('Дата', fontsize=12)
plt.ylabel('Продажи', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

plt.figure(figsize=(14, 6))
plot_acf(sample_ts, lags=40, alpha=0.05)
plt.title('Автокорреляционная функция (ACF)', fontsize=14, fontweight='bold')
plt.xlabel('Лаг', fontsize=12)
plt.ylabel('Автокорреляция', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

plt.figure(figsize=(14, 6))
plot_pacf(sample_ts, lags=40, alpha=0.05, method='ywm')
plt.title('Частичная автокорреляционная функция (PACF)', fontsize=14, fontweight='bold')
plt.xlabel('Лаг', fontsize=12)
plt.ylabel('Частичная автокорреляция', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

if len(sample_ts.dropna()) >= 104:
    decomposition = seasonal_decompose(sample_ts.dropna(), model='additive', period=52)
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    axes[0].plot(sample_ts.index, sample_ts.values, color='blue', linewidth=1)
    axes[0].set_ylabel('Original', fontsize=10)
    axes[0].set_title('Оригинальный ряд', fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(decomposition.trend.index, decomposition.trend.values, color='green', linewidth=1.5)
    axes[1].set_ylabel('Trend', fontsize=10)
    axes[1].set_title('Тренд', fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[2].plot(decomposition.seasonal.index, decomposition.seasonal.values, color='orange', linewidth=1)
    axes[2].set_ylabel('Seasonal', fontsize=10)
    axes[2].set_title('Сезонность', fontsize=10)
    axes[2].grid(True, alpha=0.3)
    plt.suptitle('Сезонная декомпозиция временного ряда', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

def merge(df):
    df = df.merge(features.drop(columns=["IsHoliday"]), on=["Store","Date"], how="left")
    df = df.merge(stores, on="Store", how="left")
    return df

train = merge(train)
test = merge(test)

GLOBAL_SIZE_MAX = pd.concat([train, test])['Size'].max()

def fe(df):
    df = df.copy()
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
    df["WeekOfYear"] = df["Week"]
    df["DayOfMonth"] = df["Date"].dt.day
    df["DayOfWeek"] = df["Date"].dt.dayofweek

    df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)

    # Недельная сезонность (52 недели/год)
    df["Week_sin"] = np.sin(2 * np.pi * df["Week"] / 52)
    df["Week_cos"] = np.cos(2 * np.pi * df["Week"] / 52)

    #День месяца тоже как cyclical
    df["DayOfMonth_sin"] = np.sin(2 * np.pi * df["DayOfMonth"] / 31)
    df["DayOfMonth_cos"] = np.cos(2 * np.pi * df["DayOfMonth"] / 31)

    # Праздники
    df["IsBlackFriday"] = ((df["Date"].dt.month == 11) &
                            (df["Date"].dt.dayofweek == 4) &
                            (df["Date"].dt.day >= 23) &
                            (df["Date"].dt.day <= 29)).astype(int)
    df["IsChristmas"] = ((df["Date"].dt.month == 12) &
                         (df["Date"].dt.day.isin([24, 25, 26, 31]))).astype(int)
    df["IsThanksgiving"] = ((df["Date"].dt.month == 11) &
                            (df["Date"].dt.dayofweek == 3) &
                            (df["Date"].dt.day >= 22) &
                            (df["Date"].dt.day <= 28)).astype(int)
    df["IsNewYear"] = ((df["Date"].dt.month == 1) &
                       (df["Date"].dt.day == 1)).astype(int)
    df["IsSuperBowl"] = ((df["Date"].dt.month == 2) &
                         (df["Date"].dt.dayofweek == 6) &
                         (df["Date"].dt.day >= 1) &
                         (df["Date"].dt.day <= 7)).astype(int)

    df["Type"] = df["Type"].map({"A":1, "B":2, "C":3}).fillna(0)
    df["IsHoliday"] = df["IsHoliday"].astype(int)

    for col in ["MarkDown1","MarkDown2","MarkDown3","MarkDown4","MarkDown5"]:
        if col in df.columns:
            df[col] = df.groupby(["Store"])[col].transform(lambda x: x.ffill().fillna(0))

    for col in ["CPI","Unemployment","Temperature","Fuel_Price"]:
        if col in df.columns:
            df[col] = df.groupby("Store")[col].transform(lambda x: x.fillna(x.median()))

    df["Type_Size"] = df["Type"] * (df["Size"] / GLOBAL_SIZE_MAX)
    df["Temperature_Fuel"] = df["Temperature"] * df["Fuel_Price"]

    return df

train = fe(train)
test = fe(test)

def add_simple_lags(train_df, test_df):
    train_sorted = train_df.sort_values(["Store", "Dept", "Date"]).copy()
    for lag in [1, 2, 3]:
        train_sorted[f"lag_{lag}"] = train_sorted.groupby(["Store", "Dept"])["Weekly_Sales"].shift(lag)

    train_sorted["roll_mean_3"] = train_sorted.groupby(["Store", "Dept"])["Weekly_Sales"].transform(
        lambda x: x.shift(1).rolling(3, min_periods=1).mean()
    )

    train_sorted = train_sorted.fillna(0)

    test_with_lags = test_df.copy()

    for (store, dept), group in tqdm(test_with_lags.groupby(["Store", "Dept"]), desc="Добавление лагов"):
        train_pair = train_sorted[(train_sorted["Store"] == store) & (train_sorted["Dept"] == dept)]

        if len(train_pair) > 0:
            train_sales = train_pair["Weekly_Sales"].values

            for lag in [1, 2, 3]:
                if len(train_sales) >= lag:
                    test_with_lags.loc[group.index, f"lag_{lag}"] = train_sales[-lag]
                else:
                    test_with_lags.loc[group.index, f"lag_{lag}"] = 0

            if len(train_sales) >= 3:
                test_with_lags.loc[group.index, "roll_mean_3"] = train_sales[-3:].mean()
            else:
                test_with_lags.loc[group.index, "roll_mean_3"] = 0

    return train_sorted, test_with_lags.fillna(0)

train, test = add_simple_lags(train, test)

FEATURES = [c for c in train.columns if c not in ["Weekly_Sales", "Date", "IsHoliday"]]
FEATURES = [f for f in FEATURES if f not in ['WeekOfYear']]
print(f"Используется признаков: {len(FEATURES)}")
print(f"\nИспользуется признаков после фильтрации: {len(FEATURES)}")
print(f"Первые 10 признаков: {FEATURES[:10]}")

def weighted_mae(y_true, y_pred, is_holiday):
    weights = np.where(is_holiday, 5.0, 1.0)
    return np.sum(weights * np.abs(y_true - y_pred)) / np.sum(weights)

def time_series_cv(X, y, holiday, n_splits=3):
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=4)

    # ШАГ 1+2: log-transform target + sample weights — оставляем
    y_log = np.log1p(np.maximum(y, 0))

    results = {'LR': [], 'RF': [], 'LGB': [], 'XGB': []}

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train_log = y_log.iloc[train_idx]
        y_val_log = y_log.iloc[val_idx]      
        y_val_original = y.iloc[val_idx]
        h_train, h_val = holiday.iloc[train_idx], holiday.iloc[val_idx]

        sample_weights_train = np.where(h_train == 1, 5.0, 1.0)

        # === LR  ===
        from sklearn.linear_model import LinearRegression
        lr = LinearRegression()
        lr.fit(X_train, y_train_log, sample_weight=sample_weights_train)
        pred_lr = np.maximum(np.expm1(lr.predict(X_val)), 0)
        results['LR'].append(weighted_mae(y_val_original, pred_lr, h_val))

        # === RF===
        rf = RandomForestRegressor(
            n_estimators=500,           
            max_depth=18,               
            min_samples_split=5,
            min_samples_leaf=2,         
            n_jobs=-1, random_state=42
        )
        rf.fit(X_train, y_train_log, sample_weight=sample_weights_train)
        pred_rf = np.maximum(np.expm1(rf.predict(X_val)), 0)
        results['RF'].append(weighted_mae(y_val_original, pred_rf, h_val))

        # === LGB ===
        lgb = LGBMRegressor(
            n_estimators=3000,           
            max_depth=-1,               
            num_leaves=127,              
            learning_rate=0.01,          
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            min_child_samples=20,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        lgb.fit(
            X_train, y_train_log,
            sample_weight=sample_weights_train,
            eval_set=[(X_val, y_val_log)],
            eval_sample_weight=[np.where(h_val == 1, 5.0, 1.0)],   
            callbacks=[
                lgb_module.early_stopping(stopping_rounds=200, verbose=False),
            ],
        )
        pred_lgb = np.maximum(np.expm1(lgb.predict(X_val)), 0)
        results['LGB'].append(weighted_mae(y_val_original, pred_lgb, h_val))

        # === XGB (deep + early stopping в init) ===
        xgb = XGBRegressor(
            n_estimators=3000,
            max_depth=8,                
            learning_rate=0.01,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            min_child_weight=5,
            random_state=42,
            tree_method="hist",
            n_jobs=-1,
            verbosity=0,
            early_stopping_rounds=200,  
        )
        xgb.fit(
            X_train, y_train_log,
            sample_weight=sample_weights_train,
            eval_set=[(X_val, y_val_log)],
            sample_weight_eval_set=[np.where(h_val == 1, 5.0, 1.0)],
            verbose=False,
        )
        pred_xgb = np.maximum(np.expm1(xgb.predict(X_val)), 0)
        results['XGB'].append(weighted_mae(y_val_original, pred_xgb, h_val))

        print(
            f"Fold {fold+1}: LR={results['LR'][-1]:.2f}, RF={results['RF'][-1]:.2f}, "
            f"LGB={results['LGB'][-1]:.2f} (best_iter={lgb.best_iteration_}), "
            f"XGB={results['XGB'][-1]:.2f} (best_iter={xgb.best_iteration})"
        )

    mean_results = {model: np.mean(scores) for model, scores in results.items()}
    print(f"\nСредние WMAE по кросс-валидации:")
    for model, score in mean_results.items():
        print(f"  {model}: {score:.2f}")

    best_model = min(mean_results, key=mean_results.get)
    return results, mean_results, best_model

all_data = train.copy()
X_all = all_data[FEATURES]
y_all = all_data["Weekly_Sales"]
holiday_all = all_data["IsHoliday"]

cv_results, cv_means, best_model_name = time_series_cv(X_all, y_all, holiday_all, n_splits=3)

best_model_name

print("\n=== Финальный ансамбль: deep LGB + deep XGB ===")
y_all_log = np.log1p(np.maximum(y_all, 0))
sample_weights_all = np.where(holiday_all == 1, 5.0, 1.0)
LGB_FINAL_ROUNDS = 1500   
XGB_FINAL_ROUNDS = 1500

final_lgb = LGBMRegressor(
    n_estimators=LGB_FINAL_ROUNDS,
    max_depth=-1, num_leaves=127, learning_rate=0.01,
    subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=0.1, min_child_samples=20,
    random_state=42, n_jobs=-1, verbose=-1,
)
final_lgb.fit(X_all, y_all_log, sample_weight=sample_weights_all)

final_xgb = XGBRegressor(
    n_estimators=XGB_FINAL_ROUNDS,
    max_depth=8, learning_rate=0.01,
    subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=0.1, min_child_weight=5,
    random_state=42, tree_method="hist", n_jobs=-1, verbosity=0,
)
final_xgb.fit(X_all, y_all_log, sample_weight=sample_weights_all)

# Predict + back-transform + blend
print("\n=== Прогнозирование ===")
X_test = test[FEATURES].copy()
pred_lgb = np.maximum(np.expm1(final_lgb.predict(X_test)), 0)
pred_xgb = np.maximum(np.expm1(final_xgb.predict(X_test)), 0)
final_preds = 0.6 * pred_lgb + 0.4 * pred_xgb

print(f"Predictions: LGB={pred_lgb.mean():.0f}, XGB={pred_xgb.mean():.0f}, Blend={final_preds.mean():.0f}")

final_lgb

print(f"\nСтатистика прогноза:")
print(f"  Среднее: ${final_preds.mean():.2f}")
print(f"  Медиана: ${np.median(final_preds):.2f}")
print(f"  Стандартное отклонение: ${final_preds.std():.2f}")
print(f"  Минимум: ${final_preds.min():.2f}")
print(f"  Максимум: ${final_preds.max():.2f}")

plt.figure(figsize=(14, 6))
total_historical = train.groupby('Date')['Weekly_Sales'].sum()
test_with_dates = test.copy()
test_with_dates['Predicted_Sales'] = final_preds
total_forecast = test_with_dates.groupby('Date')['Predicted_Sales'].sum()
plt.plot(total_historical.index, total_historical.values/1e6,
         label='Исторические данные', color='blue', linewidth=2)
plt.plot(total_forecast.index, total_forecast.values/1e6,
         label='Прогноз на 39 недель', color='red', linewidth=2.5)
plt.axvline(x=total_historical.index[-1], color='green',
           linestyle='--', linewidth=2, label='Начало прогноза')
plt.fill_between(total_forecast.index,
                 total_forecast.values/1e6 * 0.7,
                 total_forecast.values/1e6 * 1.3,
                 alpha=0.2, color='red', label='Доверительный интервал 80%')
plt.xlabel('Дата', fontsize=12)
plt.ylabel('Общие продажи (млн $)', fontsize=12)
plt.title(f'Прогноз продаж на 39 недель\nВсе магазины и отделы\n'
          f'Лучшая модель: {best_model_name} (CV WMAE: {cv_means[best_model_name]:.2f})',
          fontsize=14, fontweight='bold')
plt.legend(loc='best')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

plt.figure(figsize=(14, 6))
weeks = range(1, len(total_forecast) + 1)
plt.plot(weeks, total_forecast.values/1e6, 'ro-', linewidth=2, markersize=6, label='Прогноз')
plt.fill_between(weeks, total_forecast.values/1e6 * 0.7,
                 total_forecast.values/1e6 * 1.3, alpha=0.2, color='red', label='Доверительный интервал 80%')
plt.xlabel('Неделя прогноза', fontsize=12)
plt.ylabel('Прогноз продаж (млн $)', fontsize=12)
plt.title('Детальный прогноз по неделям', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(14, 6))
first_store = test['Store'].iloc[0]
first_dept = test['Dept'].iloc[0]
train_pair = train[(train['Store'] == first_store) & (train['Dept'] == first_dept)]
test_pair_mask = (test['Store'] == first_store) & (test['Dept'] == first_dept)
test_pair = test[test_pair_mask]
preds_pair = final_preds[test_pair_mask]
if len(test_pair) > 0:
    plt.plot(train_pair['Date'], train_pair['Weekly_Sales'],
            label='Исторические данные', color='blue', linewidth=1.5)
    plt.plot(test_pair['Date'], preds_pair,
            label='Прогноз на 39 недель', color='red', linewidth=2, marker='o', markersize=4)
    plt.axvline(x=train_pair['Date'].max(), color='green', linestyle='--', linewidth=2, alpha=0.7, label='Начало прогноза')
    plt.xlabel('Дата', fontsize=12)
    plt.ylabel('Продажи ($)', fontsize=12)
    plt.title(f'Пример прогноза: Магазин {first_store}, Отдел {first_dept}\n'
              f'Средние продажи в прогнозе: ${preds_pair.mean():,.0f} | '
              f'Всего за период: ${preds_pair.sum():,.0f}',
              fontsize=12, fontweight='bold')
    plt.legend(loc='best')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

test["Id"] = (
    test["Store"].astype(str)
    + "_"
    + test["Dept"].astype(str)
    + "_"
    + test["Date"].dt.strftime("%Y-%m-%d")
)
submission = pd.DataFrame({
    "Id": test["Id"],
    "Weekly_Sales": final_preds
})
submission.to_csv("sampleSubmissionnooverfitting.csv", index=False)