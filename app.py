from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# --- CONFIGURATION ---
SALARY_PER_TEACHER = 324000  # SG-11 Annual Salary
BENEFITS_PCT = 0.20          # 20% Benefits
MOOE_PER_HEAD = 12000        # Maintenance & Operations

# --- LOAD MODELS ---
try:
    with open('teacher_models.pkl', 'rb') as f:
        model_data = pickle.load(f)
        
    # We use Linear Regression for the count so it extrapolates trends correctly
    count_model = model_data['linear_regression']
    status_model = model_data['logistic_regression']
    le_region = model_data['le_region']
    le_level = model_data['le_level']
except Exception as e:
    print(f"Error loading models: {e}")
    # You might want to handle this gracefully in a real app

@app.route('/', methods=['GET', 'POST'])
def index():
    report = None
    
    # Dropdown lists
    regions = sorted(le_region.classes_)
    levels = sorted(le_level.classes_)
    
    # Defaults
    sel_region = regions[0]
    sel_level = levels[0]
    sel_year = 2025

    if request.method == 'POST':
        try:
            sel_region = request.form['region']
            sel_level = request.form['level']
            sel_year = int(request.form['year'])
            
            # Encode inputs
            region_code = le_region.transform([sel_region])[0]
            level_code = le_level.transform([sel_level])[0]
            
            # Create feature array
            features = np.array([[sel_year, region_code, level_code]])
            
            # 1. Predict Count (Linear Regression)
            pred_count = int(count_model.predict(features)[0])
            
            # 2. Predict Status (Logistic Regression)
            pred_class = status_model.predict(features)[0]
            status_text = "High Capacity" if pred_class == 1 else "Low Capacity"
            
            # 3. Calculate Budget
            total_salary = pred_count * SALARY_PER_TEACHER
            total_benefits = total_salary * BENEFITS_PCT
            total_mooe = pred_count * MOOE_PER_HEAD
            grand_total = total_salary + total_benefits + total_mooe
            
            report = {
                'year': sel_year,
                'count': f"{pred_count:,}",
                'status': status_text,
                'salary': f"₱ {total_salary:,.2f}",
                'benefits': f"₱ {total_benefits:,.2f}",
                'mooe': f"₱ {total_mooe:,.2f}",
                'total': f"₱ {grand_total:,.2f}"
            }
            
        except Exception as e:
            report = {'error': str(e)}

    return render_template('index.html', 
                           regions=regions, 
                           levels=levels, 
                           report=report,
                           sel_region=sel_region,
                           sel_level=sel_level,
                           sel_year=sel_year)

if __name__ == '__main__':
    app.run(debug=True)