from flask import Flask, render_template, request
import pickle
import pandas as pd  # Still required for creating the input table

app = Flask(__name__)

# --- CONFIGURATION ---
SALARY_PER_TEACHER = 324000
BENEFITS_PCT = 0.20
MOOE_PER_HEAD = 12000

# --- LOAD MODELS ---
try:
    with open('teacher_models.pkl', 'rb') as f:
        model_data = pickle.load(f)
        
    count_model = model_data['count_model']   # Now a Linear Regression Pipeline
    status_model = model_data['status_model'] # Now a Logistic Regression Pipeline
    
    # Dropdown options are now stored directly as lists
    regions = model_data['regions']
    levels = model_data['levels']
    
    print("✅ Models loaded successfully.")

except Exception as e:
    print(f"❌ Error loading models: {e}")
    count_model = None
    regions = []
    levels = []

@app.route('/', methods=['GET', 'POST'])
def index():
    report = None
    
    # Defaults
    sel_region = regions[0] if regions else ""
    sel_level = levels[0] if levels else ""
    sel_year = 2025

    if request.method == 'POST' and count_model:
        try:
            sel_region = request.form['region']
            sel_level = request.form['level']
            sel_year = int(request.form['year'])
            
            # --- PREDICTION ---
            # We just create a DataFrame with the raw strings ("NCR", "Elementary").
            # The Pipeline handles all the math/encoding automatically!
            input_data = pd.DataFrame({
                'Year': [sel_year],
                'Region': [sel_region],
                'Level': [sel_level]
            })
            
            # 1. Predict Count (Linear Regression Extrapolates Automatically)
            pred_count = int(count_model.predict(input_data)[0])
            
            # 2. Predict Status
            pred_class = status_model.predict(input_data)[0]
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