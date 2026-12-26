#models


import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import lightgbm as lgb

CAT_COLS = ['country', 'store', 'product']
NUM_COLS = ['month', 'dayofweek', 'dayofyear', 'is_weekend']

#baseline 2

def train_ridge(train_df, val_df, alpha=1.0):
    #Trains the Ridge model using a log1p-transformed target and converts validation predictions back to the original scale.
    X_tr = pd.get_dummies(train_df[CAT_COLS + NUM_COLS], columns=CAT_COLS)
    X_va = pd.get_dummies(val_df[CAT_COLS + NUM_COLS], columns=CAT_COLS)
    X_va = X_va.reindex(columns=X_tr.columns, fill_value=0)

    y_tr = np.log1p(train_df['num_sold'])

    model = Ridge(alpha=alpha)
    model.fit(X_tr, y_tr)
    return np.expm1(model.predict(X_va))

#baseline 3 

def train_lgbm(train_df, val_df, n_estimators=500, learning_rate=0.05, num_cols=None, decay=None):
    # Use the default feature list if none is given
    num_cols = NUM_COLS if num_cols is None else num_cols
    X_tr = train_df[CAT_COLS + num_cols].copy()
    X_va = val_df[CAT_COLS + num_cols].copy()

    # Convert categorical columns and align validation categories with training
    for c in CAT_COLS:
        X_tr[c] = X_tr[c].astype('category')
        X_va[c] = pd.Categorical(X_va[c], categories=X_tr[c].cat.categories)

    # Train on the log of the target
    y_tr = np.log1p(train_df['num_sold'])

    # Optional recency weights: the latest year gets weight 1,
    # each earlier year is multiplied by decay once more
    if decay is None:
        weights = None
    else:
        weights = decay ** (train_df['year'].max() - train_df['year'])

    model = lgb.LGBMRegressor(n_estimators=n_estimators, learning_rate=learning_rate, verbose=-1)
    model.fit(X_tr, y_tr, sample_weight=weights)

    # Convert predictions back to the original scale
    return np.expm1(model.predict(X_va))


def fit_predict_lgbm(train_df, test_df, n_estimators=500, learning_rate=0.05, num_cols=None):
    # Use the default feature list if none is given
    num_cols = NUM_COLS if num_cols is None else num_cols
    X_tr = train_df[CAT_COLS + num_cols].copy()
    X_te = test_df[CAT_COLS + num_cols].copy()

    # Convert categorical columns and align test categories with training
    for c in CAT_COLS:
        X_tr[c] = X_tr[c].astype('category')
        X_te[c] = pd.Categorical(X_te[c], categories=X_tr[c].cat.categories)

    # Train on the log of the target
    y_tr = np.log1p(train_df['num_sold'])

    model = lgb.LGBMRegressor(n_estimators=n_estimators, learning_rate=learning_rate, verbose=-1)
    model.fit(X_tr, y_tr)

    # Convert predictions back to the original scale
    return np.expm1(model.predict(X_te))