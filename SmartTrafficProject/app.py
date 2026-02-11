from flask import Flask, request, render_template
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# تحديد المسارات
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "notebooks/best_traffic_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "notebooks/scaler.pkl"))
df_processed = pd.read_csv(os.path.join(BASE_DIR, "data/Processed_Traffic_Volume.csv"))
df_names = pd.read_csv(os.path.join(BASE_DIR, "data/Metro_Interstate_Traffic_Volume_with_Locations.csv"))

weather_translation = {
    'Clear': 'صحو / صافي', 'Clouds': 'غائم', 'Rain': 'أمطار', 
    'Drizzle': 'رذاذ', 'Thunderstorm': 'عواصف', 'Snow': 'ثلوج', 
    'Mist': 'ضباب', 'Fog': 'ضباب كثيف', 'Haze': 'غبار', 
    'Smoke': 'دخان', 'Squall': 'عواصف شديدة'
}
months_map = {i: m for i, m in enumerate(["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"], 1)}

@app.route("/", methods=["GET", "POST"])
def index():
    prediction_text = None
    status_class = "secondary"
    
    if request.method == "POST":
        loc_name = request.form["location"]
        month = int(request.form["month"])
        hour = int(request.form["hour"])
        holiday_val = 1 if request.form["holiday"] == "Yes" else 0

        # جلب الـ ID الخاص بالموقع
        loc_info = df_names[df_names['location'] == loc_name].iloc[0]
        l_idx = loc_info['location_index']

        # فلترة البيانات التاريخية للحصول على متوسط الحالة الجوية لهذا الموقع وهذه الساعة
        match = df_processed[
            (df_processed['location_index'] == l_idx) & 
            (df_processed['hour'] == hour)
        ]

        if not match.empty:
            r = match.mean(numeric_only=True)
            # بناء القاموس بالأعمدة الـ 13 التي تدرب عليها الموديل
            input_dict = {
                'holiday': holiday_val,
                'temp': r['temp'],
                'rain_1h': r['rain_1h'],
                'snow_1h': r['snow_1h'],
                'clouds_all': r['clouds_all'],
                'weather_main': int(round(r['weather_main'])),
                'weather_description': int(round(r['weather_description'])),
                'location': r['location'],
                'hour': hour,
                'day': 15, # قيمة افتراضية لوسط الشهر
                'month': month,
                'weekday': 4 if holiday_val == 0 else 6, # 4 للخميس و 6 للجمعة
                'location_index': l_idx
            }
        else:
            # بيانات احتياطية في حال عدم وجود تطابق
            input_dict = {
                'holiday': holiday_val, 'temp': 285.0, 'rain_1h': 0.0, 'snow_1h': 0.0, 
                'clouds_all': 20, 'weather_main': 1, 'weather_description': 19, 
                'location': 8, 'hour': hour, 'location_index': l_idx, 'day': 15, 'month': month, 'weekday': 1
            }

        # تحويل القاموس إلى DataFrame
        input_df = pd.DataFrame([input_dict])
        
        # ⭐ الحل الجذري للخطأ: إعادة ترتيب الأعمدة لتطابق ما تدرب عليه الـ Scaler بالضبط
        if hasattr(scaler, 'feature_names_in_'):
            input_df = input_df[scaler.feature_names_in_]

        # تحجيم الميزات (Scaling)
        scaled_features = scaler.transform(input_df)
        
        # التنبؤ باستخدام الموديل (الشبكة العصبية MLP)
        prediction = model.predict(scaled_features)[0]
        
        # منطق الإدارة (Clipping Logic): منع التوقعات الشاذة في الفجر
        if hour <= 5:
            prediction = min(prediction, 1200)

        final_val = int(max(0, prediction))

        # تصنيف الحالة المرورية
        if final_val < 1800:
            prediction_text = f"في {loc_name}: الطريق سالك حالياً 🟢 (التدفق: {final_val})"
            status_class = "success"
        elif 1800 <= final_val < 4000:
            prediction_text = f"في {loc_name}: زحام متوسط 🟡 (التدفق: {final_val})"
            status_class = "warning"
        else:
            prediction_text = f"في {loc_name}: زحام شديد 🔴 (التدفق: {final_val})"
            status_class = "danger"

    return render_template("index.html", 
                           locations=sorted(df_names['location'].unique()), 
                           months=months_map, 
                           weathers=weather_translation.values(),
                           prediction=prediction_text, 
                           status=status_class)

if __name__ == "__main__":
    app.run(debug=True)