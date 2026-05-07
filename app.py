"""
Flask Backend - Statistical Analysis
Provides REST API endpoints for statistical computations using Python.
"""

from flask import Flask, jsonify, send_from_directory, request, session
from flask_cors import CORS
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score
import json
import os
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__, static_folder='static')
app.secret_key = 'mindlens_secret_key_2026'
CORS(app)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Global dataframe holder
df = None
DATA_PATH = os.path.join(UPLOAD_FOLDER, 'current_dataset.csv')

def get_df():
    global df
    if df is not None:
        return df
    return None

# --- Helper ---
def safe_json(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return round(float(obj), 4)
    if isinstance(obj, np.ndarray):
        return [safe_json(x) for x in obj]
    if isinstance(obj, dict):
        return {k: safe_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [safe_json(x) for x in obj]
    return obj

def smart_histogram(series, max_bins=20):
    """Generate histogram with integer bins for integer-valued data."""
    s = series.dropna()
    is_integer = (s == s.astype(int)).all()
    if is_integer:
        lo, hi = int(s.min()), int(s.max())
        n_unique = hi - lo + 1
        if n_unique <= max_bins:
            bins = np.arange(lo, hi + 2) - 0.5  # center bins on integers
            hist, edges = np.histogram(s, bins=bins)
            labels = [str(int(edges[i] + 0.5)) for i in range(len(hist))]
        else:
            step = max(1, int(np.ceil(n_unique / max_bins)))
            bins = np.arange(lo, hi + step + 1, step) - 0.5
            hist, edges = np.histogram(s, bins=bins)
            labels = [f"{int(edges[i]+0.5)}-{int(edges[i+1]+0.5)}" for i in range(len(hist))]
    else:
        hist, edges = np.histogram(s, bins=max_bins)
        labels = [f"{edges[i]:.1f}-{edges[i+1]:.1f}" for i in range(len(hist))]
    return hist, edges, labels

# ===================== ROUTES =====================

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('static', path)


# Upload CSV
@app.route('/api/upload', methods=['POST'])
def upload_csv():
    global df
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    if not file.filename.endswith('.csv'):
        return jsonify({'error': 'Only CSV files are supported'}), 400
    file.save(DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    return jsonify(safe_json({
        'success': True,
        'filename': file.filename,
        'rows': len(df),
        'columns': len(df.columns),
        'column_names': list(df.columns),
        'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': df.select_dtypes(exclude=[np.number]).columns.tolist(),
    }))


# Check if dataset is loaded
@app.route('/api/status')
def status():
    d = get_df()
    if d is None:
        return jsonify({'loaded': False})
    return jsonify(safe_json({
        'loaded': True,
        'rows': len(d),
        'columns': len(d.columns),
        'column_names': list(d.columns),
        'numeric_columns': d.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': d.select_dtypes(exclude=[np.number]).columns.tolist(),
    }))


# 1. Dataset Overview
@app.route('/api/overview')
def overview():
    d = get_df()
    if d is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    numeric_cols = d.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = d.select_dtypes(exclude=[np.number]).columns.tolist()
    sample = d.head(10).to_dict(orient='records')
    return jsonify(safe_json({
        'rows': len(d),
        'columns': len(d.columns),
        'column_names': list(d.columns),
        'numeric_columns': numeric_cols,
        'categorical_columns': categorical_cols,
        'sample_data': sample,
        'missing_values': d.isnull().sum().to_dict(),
        'dtypes': {col: str(dtype) for col, dtype in d.dtypes.items()}
    }))


# 2. Descriptive Statistics for a single column
@app.route('/api/descriptive')
def descriptive():
    d = get_df()
    if d is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    col = request.args.get('col', '')
    if col and col in d.columns:
        # Single column mode
        series = d[col]
        if series.dtype in ['object', 'str', 'string']:
            vc = series.value_counts()
            return jsonify(safe_json({
                'column': col,
                'type': 'categorical',
                'count': int(series.count()),
                'unique': int(series.nunique()),
                'top': str(vc.index[0]) if len(vc) > 0 else None,
                'top_freq': int(vc.iloc[0]) if len(vc) > 0 else 0,
                'labels': vc.index.tolist(),
                'counts': vc.values.tolist(),
                'percentages': (vc / len(d) * 100).values.tolist(),
                'missing': int(series.isnull().sum()),
            }))
        else:
            s = series.dropna()
            q1 = float(s.quantile(0.25))
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            hist, edges, hist_labels = smart_histogram(s)
            return jsonify(safe_json({
                'column': col,
                'type': 'numeric',
                'mean': float(s.mean()),
                'median': float(s.median()),
                'mode': float(s.mode().iloc[0]) if not s.mode().empty else None,
                'std': float(s.std()),
                'variance': float(s.var()),
                'min': float(s.min()),
                'max': float(s.max()),
                'range': float(s.max() - s.min()),
                'q1': q1,
                'q3': q3,
                'iqr': iqr,
                'skewness': float(s.skew()),
                'kurtosis': float(s.kurtosis()),
                'count': int(s.count()),
                'missing': int(series.isnull().sum()),
                'cv': float(s.std() / s.mean() * 100) if s.mean() != 0 else 0,
                'hist_counts': hist.tolist(),
                'hist_labels': hist_labels,
            }))
    # Return list of columns
    numeric = d.select_dtypes(include=[np.number]).columns.tolist()
    categorical = d.select_dtypes(exclude=[np.number]).columns.tolist()
    return jsonify(safe_json({
        'numeric_columns': numeric,
        'categorical_columns': categorical,
        'all_columns': list(d.columns)
    }))


# 3. Frequency Tables (Categorical)
@app.route('/api/frequency')
def frequency():
    d = get_df()
    if d is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    cat_cols = d.select_dtypes(exclude=[np.number]).columns.tolist()
    result = {}
    for col in cat_cols:
        counts = d[col].value_counts()
        pct = d[col].value_counts(normalize=True) * 100
        result[col] = {
            'labels': counts.index.tolist(),
            'counts': counts.values.tolist(),
            'percentages': pct.values.tolist()
        }
    # Also add numeric columns with few unique values
    for col in d.select_dtypes(include=[np.number]).columns:
        if d[col].nunique() <= 20:
            vc = d[col].value_counts().sort_index()
            result[col] = {
                'labels': vc.index.tolist(),
                'counts': vc.values.tolist(),
                'percentages': (vc / len(d) * 100).values.tolist()
            }
    return jsonify(safe_json(result))


# 4. Histograms data
@app.route('/api/histograms')
def histograms():
    d = get_df()
    if d is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    numeric_cols = d.select_dtypes(include=[np.number]).columns.tolist()
    result = {}
    for col in numeric_cols:
        hist, bin_edges, bin_labels = smart_histogram(d[col])
        result[col] = {
            'counts': hist.tolist(),
            'bin_edges': bin_edges.tolist(),
            'bin_labels': bin_labels
        }
    return jsonify(safe_json(result))


# 5. Correlation Matrix
@app.route('/api/correlation')
def correlation():
    d = get_df()
    if d is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    numeric = d.select_dtypes(include=[np.number])
    corr = numeric.corr()
    return jsonify(safe_json({
        'columns': corr.columns.tolist(),
        'matrix': corr.values.tolist()
    }))


# 6. Box plot data
@app.route('/api/boxplots')
def boxplots():
    d = get_df()
    if d is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    numeric_cols = d.select_dtypes(include=[np.number]).columns.tolist()
    result = {}
    for col in numeric_cols:
        s = d[col].dropna()
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        whisker_low = float(s[s >= q1 - 1.5*iqr].min())
        whisker_high = float(s[s <= q3 + 1.5*iqr].max())
        outliers = s[(s < q1 - 1.5*iqr) | (s > q3 + 1.5*iqr)].tolist()
        result[col] = {
            'min': whisker_low,
            'q1': q1,
            'median': float(s.median()),
            'q3': q3,
            'max': whisker_high,
            'outliers': outliers[:50],
            'mean': float(s.mean())
        }
    return jsonify(safe_json(result))


# 7. Probability Distributions
@app.route('/api/distributions')
def distributions():
    d = get_df()
    if d is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    result = {}
    numeric_cols = d.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols[:5]:
        s = d[col].dropna()
        mu, sigma = float(s.mean()), float(s.std())
        sample_size = min(500, len(s))
        stat_val, p_val = stats.shapiro(s.sample(sample_size, random_state=42))
        x = np.linspace(float(s.min()) - 1, float(s.max()) + 1, 100)
        pdf = stats.norm.pdf(x, mu, sigma)
        result[col] = {
            'type': 'normal',
            'mu': mu,
            'sigma': sigma,
            'shapiro_stat': float(stat_val),
            'shapiro_p': float(p_val),
            'is_normal': bool(p_val > 0.05),
            'x': x.tolist(),
            'pdf': pdf.tolist(),
            'actual_values': s.tolist()
        }
    return jsonify(safe_json(result))


# 10. Simple Linear Regression
@app.route('/api/regression')
def regression():
    d = get_df()
    if d is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    numeric_cols = d.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        return jsonify({'error': 'Need at least 2 numeric columns for regression'}), 400

    x_col = numeric_cols[0]
    y_col = numeric_cols[1]
    clean = d[[x_col, y_col]].dropna()
    x = clean[x_col].values
    y = clean[y_col].values
    n = len(x)

    # Compute calculation columns
    x2 = x ** 2
    y2 = y ** 2
    xy = x * y

    # Summations
    sum_x = float(np.sum(x))
    sum_y = float(np.sum(y))
    sum_x2 = float(np.sum(x2))
    sum_y2 = float(np.sum(y2))
    sum_xy = float(np.sum(xy))

    # Slope and intercept from formulas
    slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x ** 2)
    intercept = (sum_y - slope * sum_x) / n

    # Predicted values and R²
    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0

    # Pearson r
    r = float(np.sqrt(abs(r2))) * (1 if slope >= 0 else -1)

    # Build sample table (first 15 rows) with calculation columns
    sample_size = min(15, n)
    table_rows = []
    for i in range(sample_size):
        table_rows.append({
            'x': round(float(x[i]), 2),
            'y': round(float(y[i]), 2),
            'x2': round(float(x2[i]), 2),
            'y2': round(float(y2[i]), 2),
            'xy': round(float(xy[i]), 2),
        })

    return jsonify(safe_json({
        'x_col': x_col,
        'y_col': y_col,
        'n': n,
        'table_rows': table_rows,
        'summations': {
            'sum_x': round(sum_x, 2),
            'sum_y': round(sum_y, 2),
            'sum_x2': round(sum_x2, 2),
            'sum_y2': round(sum_y2, 2),
            'sum_xy': round(sum_xy, 2),
        },
        'slope': round(slope, 2),
        'intercept': round(intercept, 2),
        'r': round(r, 2),
        'r2': round(r2, 2),
        'equation': f'ŷ = {slope:.2f}x + {intercept:.2f}',
        'x_values': x.tolist(),
        'y_actual': y.tolist(),
        'y_predicted': y_pred.tolist(),
    }))


# 11. Grouped analysis
@app.route('/api/grouped')
def grouped():
    d = get_df()
    if d is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    result = {}
    cat_cols = d.select_dtypes(exclude=[np.number]).columns.tolist()
    numeric_cols = d.select_dtypes(include=[np.number]).columns.tolist()
    for cat in cat_cols[:3]:
        means = d.groupby(cat)[numeric_cols[:5]].mean()
        result[f'by_{cat}'] = {
            'labels': means.index.tolist(),
            'data': means.to_dict()
        }
    return jsonify(safe_json(result))


# 14. Dynamic visualization data
@app.route('/api/viz_data')
def viz_data():
    d = get_df()
    if d is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    col = request.args.get('col', '')
    col2 = request.args.get('col2', '')
    group_by = request.args.get('group', '')

    if col not in d.columns:
        return jsonify({'error': 'Invalid column'}), 400

    result = {'col': col}

    if group_by and group_by in d.columns:
        grouped = d.groupby(group_by)[col].mean()
        result['labels'] = [str(x) for x in grouped.index.tolist()]
        result['values'] = grouped.values.tolist()
        result['type'] = 'grouped'
    elif col2 and col2 in d.columns:
        clean = d[[col, col2]].dropna()
        result['x'] = clean[col].tolist()
        result['y'] = clean[col2].tolist()
        try:
            r, p = stats.pearsonr(clean[col], clean[col2])
            result['correlation'] = float(r)
            result['p_value'] = float(p)
        except:
            result['correlation'] = 0
            result['p_value'] = 1
        result['type'] = 'scatter'
    else:
        vals = d[col]
        if vals.dtype in ['object', 'str', 'string']:
            vc = vals.value_counts()
            result['labels'] = vc.index.tolist()
            result['values'] = vc.values.tolist()
            result['type'] = 'categorical'
        else:
            result['values'] = vals.dropna().tolist()
            hist, edges, hist_labels = smart_histogram(vals)
            result['hist_counts'] = hist.tolist()
            result['hist_labels'] = hist_labels
            result['type'] = 'numeric'
    return jsonify(safe_json(result))


# Prediction endpoint
@app.route('/api/predict', methods=['POST'])
def predict():
    d = get_df()
    if d is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    data = request.get_json()
    try:
        # Feature columns for prediction (exclude targets)
        numeric_features = ['age', 'daily_social_media_hours', 'sleep_hours',
                           'screen_time_before_sleep', 'academic_performance',
                           'physical_activity', 'stress_level']
        # Only use features that exist in the dataset
        numeric_features = [c for c in numeric_features if c in d.columns]

        # Encode gender input
        gender_val = data.get('gender', 'male')
        gender_encoded = 1 if gender_val == 'male' else 0

        # Build input vector
        input_vals = [float(data.get(c, d[c].mean())) for c in numeric_features]
        input_with_gender = input_vals + [gender_encoded]
        feature_cols_full = numeric_features + ['gender_encoded']

        result = {
            'input': {c: round(float(data.get(c, d[c].mean())), 2) for c in numeric_features},
        }
        result['input']['gender'] = gender_val

        # Prepare training data with gender encoded
        train = d.copy()
        train['gender_encoded'] = (train['gender'] == 'male').astype(int)

        # 1. Predict anxiety_level (numeric)
        if 'anxiety_level' in d.columns:
            clean_anx = train[feature_cols_full + ['anxiety_level']].dropna()
            X_anx = clean_anx[feature_cols_full].values
            y_anx = clean_anx['anxiety_level'].values
            lr = LinearRegression()
            lr.fit(X_anx, y_anx)
            pred_anxiety = float(lr.predict([input_with_gender])[0])
            result['anxiety_level'] = {
                'predicted': round(pred_anxiety, 2),
                'r2': round(float(lr.score(X_anx, y_anx)), 2),
            }

        # 2. Predict depression_risk (categorical)
        if 'depression_risk' in d.columns:
            clean_dep = train[feature_cols_full + ['depression_risk']].dropna()
            le = LabelEncoder()
            y_dep = le.fit_transform(clean_dep['depression_risk'])
            X_dep = clean_dep[feature_cols_full].values
            log_reg = LogisticRegression(max_iter=1000)
            log_reg.fit(X_dep, y_dep)
            pred_class = le.inverse_transform(log_reg.predict([input_with_gender]))[0]
            proba = log_reg.predict_proba([input_with_gender])[0]
            result['depression_risk'] = {
                'predicted_class': str(pred_class),
                'probabilities': {str(cls): round(float(p) * 100, 1) for cls, p in zip(le.classes_, proba)}
            }

        return jsonify(safe_json(result))
    except Exception as e:
        return jsonify({'error': str(e)}), 400


# Prediction info endpoint
@app.route('/api/predict_info')
def predict_info():
    d = get_df()
    if d is None:
        return jsonify({'error': 'No dataset loaded'}), 400

    # Specific feature columns (exclude targets: anxiety_level, depression_risk)
    numeric_features = ['age', 'daily_social_media_hours', 'sleep_hours',
                       'screen_time_before_sleep', 'academic_performance',
                       'physical_activity', 'stress_level']
    numeric_features = [c for c in numeric_features if c in d.columns]

    features_info = {}
    for c in numeric_features:
        s = d[c].dropna()
        is_integer = (s == s.astype(int)).all()
        features_info[c] = {
            'min': float(s.min()),
            'max': float(s.max()),
            'mean': round(float(s.mean()), 2),
            'step': 1 if is_integer else round(float((s.max() - s.min()) / 50), 2),
            'is_integer': bool(is_integer),
        }

    # Gender options
    gender_options = []
    if 'gender' in d.columns:
        gender_options = sorted(d['gender'].dropna().unique().tolist())

    return jsonify(safe_json({
        'features': numeric_features,
        'features_info': features_info,
        'gender_options': gender_options,
        'targets': {
            'anxiety_level': 'anxiety_level' in d.columns,
            'depression_risk': 'depression_risk' in d.columns,
        }
    }))


if __name__ == '__main__':
    print("Starting Statistical Analysis Server...")
    print("Open http://localhost:5000 in your browser")
    app.run(debug=True, port=5000)
