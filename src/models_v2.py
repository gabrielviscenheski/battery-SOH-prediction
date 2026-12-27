"""Model factories for the V2 experimental pipeline."""
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

def make_model(name, seed):
    if name == 'LinearRegression':
        estimator = LinearRegression()
    elif name == 'RandomForest':
        estimator = RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                                          random_state=seed, n_jobs=-1)
    elif name == 'MLP':
        # No random-cycle validation. Early stopping is disabled because
        # sklearn's internal validation split would mix cycles by battery.
        estimator = MLPRegressor(hidden_layer_sizes=(32,16), activation='relu',
                                 solver='adam', alpha=1.0, learning_rate_init=0.001,
                                 max_iter=250, tol=0.001, n_iter_no_change=20, early_stopping=False, random_state=seed)
    else:
        raise ValueError(name)
    steps = [('imputer', SimpleImputer(strategy='median'))]
    if name != 'RandomForest':
        steps.append(('scaler', StandardScaler()))
    steps.append(('model', estimator))
    return Pipeline(steps)

