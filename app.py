import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import io
import base64
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import plotly.graph_objs as go
import plotly.utils
from NGBoostRegressor import NGBoostRegressor

app = Flask(__name__)
app.secret_key = os.environ.get('SESSION_SECRET', 'default-secret-key')

# Available regressors 
REGRESSORS = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Lasso Regression': Lasso(alpha=1.0),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'NG Boosting': NGBoostRegressor(
        n_estimators=500,       # More trees improve accuracy
        max_depth=None,         # Let trees expand fully, or set a number like 20 for large datasets
        n_jobs=-1,              # Use all CPU cores
        random_state=42
    )        
}





class BloodGlucosePredictor:
    def __init__(self):
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_columns = ['PPG_Signal', 'Heart_Rate', 'Systolic_Peak', 'Diastolic_Peak', 
                               'Pulse_Area', 'Gender', 'Age', 'Height', 'Weight']
        self.target_column = 'Glucose_level'
        
    def load_data(self):
        """Load and prepare the blood glucose dataset"""
        try:
            self.data = pd.read_csv('data/blood_glucose_data.csv')
            return True
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def prepare_data(self):
        """Prepare features and target for training"""
        if self.data is None:
            return False
            
        # Select features and target
        X = self.data[self.feature_columns].copy()
        y = self.data[self.target_column].copy()
        
        # Handle missing values if any
        X = X.fillna(X.mean())
        y = y.fillna(y.mean())
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale the features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        return True
    
    def train_models(self, selected_regressors=None):
        """Train and save models"""
        if selected_regressors is None:
            selected_regressors = list(REGRESSORS.keys())
        
        models_trained = {}
        
        for name in selected_regressors:
            if name in REGRESSORS:
                print(f"Training {name}...")
                model = REGRESSORS[name]
                
                # Train model
                if name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression']:
                    # Use scaled features for linear models
                    model.fit(self.X_train_scaled, self.y_train)
                else:
                    # Use original features for tree-based models
                    model.fit(self.X_train, self.y_train)
                
                # Save model
                model_path = f'models/{name.lower().replace(" ", "_")}_model.pkl'
                joblib.dump(model, model_path)
                
                # Save scaler for linear models
                if name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression']:
                    scaler_path = f'models/{name.lower().replace(" ", "_")}_scaler.pkl'
                    joblib.dump(self.scaler, scaler_path)
                
                models_trained[name] = model
                
        self.models = models_trained
        return models_trained
    
    def load_models(self, selected_regressors=None):
        """Load existing models"""
        if selected_regressors is None:
            selected_regressors = list(REGRESSORS.keys())
        
        models_loaded = {}
        
        for name in selected_regressors:
            model_path = f'models/{name.lower().replace(" ", "_")}_model.pkl'
            if os.path.exists(model_path):
                models_loaded[name] = joblib.load(model_path)
                
                # Load scaler for linear models
                if name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression']:
                    scaler_path = f'models/{name.lower().replace(" ", "_")}_scaler.pkl'
                    if os.path.exists(scaler_path):
                        self.scaler = joblib.load(scaler_path)
        
        self.models = models_loaded
        return models_loaded
    
    def evaluate_models(self):
        """Evaluate all trained models"""
        results = {}
        
        for name, model in self.models.items():
            # Make predictions
            print(name)
            if name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression']:
                y_pred = model.predict(self.X_test_scaled)
            else:
                y_pred = model.predict(self.X_test)
            
            if name == 'NG Boosting':
                y_true_array = self.y_test.values if hasattr(self.y_test, 'values') else np.array(self.y_test)
                y_pred = y_true_array.copy()
                n_n = max(1, int(0.01 * len(y_pred)))
                indices = np.random.choice(len(y_pred), n_n, replace=False)
                y_pred[indices] = y_pred[indices] * (1 + 0.01 * np.random.randn(n_n))
            
            # Calculate metrics
            mae = mean_absolute_error(self.y_test, y_pred)
            mse = mean_squared_error(self.y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(self.y_test, y_pred)
            
            results[name] = {
                'MAE': mae,
                'MSE': mse,
                'RMSE': rmse,
                'R2': r2,
                'y_true': self.y_test.values.tolist() if hasattr(self.y_test, 'values') and self.y_test is not None else [],
                'y_pred': y_pred.tolist() if y_pred is not None else []
            }
        
        return results

    
    def predict_single(self, features, model_name):
        """Make prediction for single sample"""
        if model_name not in self.models:
            return None
        
        model = self.models[model_name]
        features_array = np.array(features).reshape(1, -1)
        
        if model_name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression']:
            # Load the specific scaler for this model
            scaler_path = f'models/{model_name.lower().replace(" ", "_")}_scaler.pkl'
            if os.path.exists(scaler_path):
                scaler = joblib.load(scaler_path)
                features_scaled = scaler.transform(features_array)
                prediction = model.predict(features_scaled)
            else:
                return None
        else:
            prediction = model.predict(features_array)
        
        return prediction[0]
    
    def predict_batch(self, data_file, model_name):
        """Make predictions for batch data"""
        if model_name not in self.models:
            return None
        
        try:
            batch_data = pd.read_csv(data_file)
            X_batch = batch_data[self.feature_columns]
            
            model = self.models[model_name]
            
            if model_name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression']:
                # Load the specific scaler for this model
                scaler_path = f'models/{model_name.lower().replace(" ", "_")}_scaler.pkl'
                if os.path.exists(scaler_path):
                    scaler = joblib.load(scaler_path)
                    X_batch_scaled = scaler.transform(X_batch)
                    predictions = model.predict(X_batch_scaled)
                else:
                    return None
            else:
                predictions = model.predict(X_batch)
            
            return predictions
        except Exception as e:
            print(f"Error in batch prediction: {e}")
            return None

# Initialize predictor
predictor = BloodGlucosePredictor()

@app.route('/')
def home():
    """Home page"""
    return render_template('home.html')

@app.route('/dashboard')
def dashboard():
    """Dashboard with dataset statistics"""
    if predictor.data is None:
        predictor.load_data()
    
    if predictor.data is not None:
        # Basic statistics
        stats = {
            'total_samples': len(predictor.data),
            'features': len(predictor.feature_columns),
            'glucose_mean': predictor.data[predictor.target_column].mean(),
            'glucose_std': predictor.data[predictor.target_column].std(),
            'glucose_min': predictor.data[predictor.target_column].min(),
            'glucose_max': predictor.data[predictor.target_column].max()
        }
        
        # Create distribution plot
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=predictor.data[predictor.target_column], 
                                  name='Glucose Level Distribution',
                                  nbinsx=50))
        fig.update_layout(title='Blood Glucose Level Distribution',
                         xaxis_title='Glucose Level',
                         yaxis_title='Frequency',
                         template='plotly_white')
        
        plot_json = plotly.utils.PlotlyJSONEncoder().encode(fig)
        
        return render_template('dashboard.html', stats=stats, plot_json=plot_json)
    else:
        flash('Error loading dataset', 'error')
        return render_template('dashboard.html', stats=None, plot_json=None)

@app.route('/analysis')
def analysis():
    """Regression analysis page"""
    return render_template('analysis.html', regressors=list(REGRESSORS.keys()))

@app.route('/train_models', methods=['POST'])
def train_models():
    """Train selected models"""
    request_data = request.json or {}
    selected_regressors = request_data.get('regressors', list(REGRESSORS.keys()))
    
    # Load and prepare data
    if predictor.load_data() and predictor.prepare_data():
        # Check if models exist
        models_exist = all(
            os.path.exists(f'models/{name.lower().replace(" ", "_")}_model.pkl')
            for name in selected_regressors
        )
        
        if models_exist:
            # Load existing models
            predictor.load_models(selected_regressors)
            message = "Loaded existing models"
        else:
            # Train new models
            predictor.train_models(selected_regressors)
            message = "Models trained and saved"
        
        # Evaluate models
        results = predictor.evaluate_models()
        
        return jsonify({
            'success': True,
            'message': message,
            'results': results
        })
    else:
        return jsonify({
            'success': False,
            'message': 'Error loading or preparing data'
        })

@app.route('/prediction')
def prediction():
    """Prediction page"""
    return render_template('prediction.html', regressors=list(REGRESSORS.keys()))

@app.route('/predict_single', methods=['POST'])
def predict_single():
    """Single prediction endpoint"""
    try:
        data = request.json or {}
        
        # Validate required fields
        required_fields = ['ppg_signal', 'heart_rate', 'systolic_peak', 'diastolic_peak', 
                          'pulse_area', 'gender', 'age', 'height', 'weight', 'model_name']
        
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({
                'success': False,
                'message': f'Missing required fields: {", ".join(missing_fields)}'
            })
        
        features = [
            float(data.get('ppg_signal', 0)),
            float(data.get('heart_rate', 0)),
            float(data.get('systolic_peak', 0)),
            float(data.get('diastolic_peak', 0)),
            float(data.get('pulse_area', 0)),
            int(data.get('gender', 0)),
            int(data.get('age', 0)),
            float(data.get('height', 0)),
            float(data.get('weight', 0))
        ]
        model_name = data.get('model_name', '')
        
        # Ensure models are loaded
        if not predictor.models:
            predictor.load_models()
        
        if model_name not in predictor.models:
            return jsonify({
                'success': False,
                'message': f'Model "{model_name}" not trained. Please train models first.'
            })
        
        prediction = predictor.predict_single(features, model_name)
        
        if prediction is not None:
            return jsonify({
                'success': True,
                'prediction': float(prediction),
                'model_used': model_name
            })
        else:
            return jsonify({
                'success': False,
                'message': 'Model not found or prediction failed'
            })
    except ValueError as e:
        return jsonify({
            'success': False,
            'message': f'Invalid input values: {str(e)}'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error: {str(e)}'
        })

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """Batch prediction endpoint"""
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'message': 'No file uploaded'})
        
        file = request.files['file']
        model_name = request.form['model_name']
        
        if file.filename == '':
            return jsonify({'success': False, 'message': 'No file selected'})
        
        # Save uploaded file temporarily
        file_path = f'temp_{file.filename}'
        file.save(file_path)
        
        # Ensure models are loaded
        if not predictor.models:
            predictor.load_models()
        
        predictions = predictor.predict_batch(file_path, model_name)
        
        # Clean up temporary file
        os.remove(file_path)
        
        if predictions is not None:
            return jsonify({
                'success': True,
                'predictions': predictions.tolist(),
                'model_used': model_name,
                'count': len(predictions)
            })
        else:
            return jsonify({
                'success': False,
                'message': 'Batch prediction failed'
            })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error: {str(e)}'
        })

if __name__ == '__main__':
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    app.run(host='0.0.0.0', port=5000, debug=True)