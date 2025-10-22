import numpy as np
import pandas as pd
import joblib
import os 
from flask import Flask, request, render_template, jsonify
import requests # Diperlukan untuk memanggil ESP32

app = Flask(__name__)
MODEL_FILE = 'copd_risk_model.pkl'
CSV_FILE = 'prediction_log.csv' # Nama file untuk menyimpan log

ESP32_API_URL = 'http://192.168.18.228/measure' 

try:
    loaded_model = joblib.load(MODEL_FILE)
    print(f"Model '{MODEL_FILE}' berhasil dimuat.")
except FileNotFoundError:
    print(f"Error: File '{MODEL_FILE}' tidak ditemukan.")
    exit()

gender_map = {
    'Pria': 0,
    'Wanita': 1
}
activity_map = {
    'Tinggi': 'High',
    'Sedang': 'Moderate',
    'Rendah': 'Low'
}
smoking_map = {
    'Perokok Aktif (Current)': 'Current',
    'Mantan Perokok (Former)': 'Former',
    'Tidak Pernah Merokok (Never)': 'Never'
}
model_columns = [
    'age', 'bmi', 'gendera', 'heart_rate', 
    'sp_o2', 'predicted_activity_level', 'predicted_smoking_status'
]

@app.route('/')
def home():
    """Menampilkan halaman utama (index.html)."""
    return render_template('index.html')

@app.route('/get_sensor_data', methods=['GET'])
def get_sensor_data():
    """Memanggil ESP32 API untuk mendapatkan data HR dan SpO2."""
    try:
        response = requests.get(ESP32_API_URL, timeout=15) # Timeout 15 detik untuk pengukuran
        
        if response.status_code != 200:
            return jsonify({'status': 'error', 'message': f'ESP32 error: HTTP {response.status_code}'}), 503
        
        sensor_result = response.json()
        
        if 'HeartRate' in sensor_result and 'SPO2' in sensor_result:
            return jsonify({
                'status': 'success',
                'HeartRate': sensor_result['HeartRate'],
                'SPO2': sensor_result['SPO2']
            })
        else:
            return jsonify({'status': 'error', 'message': 'Respons JSON dari ESP32 tidak valid.'}), 500
            
    except requests.exceptions.Timeout:
        return jsonify({'status': 'error', 'message': 'Permintaan ke ESP32 time-out (Gagal merespons dalam 15 detik).'}), 504
    except requests.exceptions.RequestException as e:
        return jsonify({'status': 'error', 'message': f'Koneksi ke ESP32 gagal. Cek alamat IP: {e}'}), 503


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        age = data['age']
        bmi = data['bmi']
        gendera = gender_map.get(data['gender'])
        
        heart_rate = data['heart_rate'] 
        sp_o2 = data['spo2']
        
        predicted_activity_level = activity_map.get(data['activity'])
        predicted_smoking_status = data['smoking_status'] 

        input_data = pd.DataFrame([[
            age, bmi, gendera, heart_rate, sp_o2, 
            predicted_activity_level, predicted_smoking_status
        ]], columns=model_columns)
        
        prob_copd = loaded_model.predict_proba(input_data)[0][1]
        resiko_copd_persen = prob_copd * 100
        if prob_copd >= 0.7:
            resiko_copd = f"{resiko_copd_persen:.2f}% (Resiko Tinggi)"
        elif prob_copd < 0.7 and prob_copd >= 0.4:
            resiko_copd = f"{resiko_copd_persen:.2f}% (Resiko Sedang)"
        else:
            resiko_copd = f"{resiko_copd_persen:.2f}% (Resiko Rendah)"
        response_data = {
            'status': 'success',
            'nama': data['nama'],
            'age': age,
            'bmi': bmi,
            'gendera': gendera, 
            'heart_rate': heart_rate,
            'sp_o2': sp_o2,
            'predicted_activity_level': predicted_activity_level,
            'predicted_smoking_status': predicted_smoking_status,
            'prediction_result': resiko_copd
        }
        return jsonify(response_data)

    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Terjadi kesalahan saat prediksi: {str(e)}'}), 400

@app.route('/save_csv', methods=['POST'])
def save_csv():
    """Menerima data JSON dan menyimpannya ke file CSV log."""
    try:
        data = request.get_json()
        
        nama_pasien = data.pop('nama')
        
        df_new_row = pd.DataFrame([data])
        df_new_row.index = [nama_pasien]
        df_new_row.index.name = 'Nama'
        
        file_exists = os.path.isfile(CSV_FILE)
        
        df_new_row.to_csv(
            CSV_FILE, 
            mode='a', 
            header=not file_exists, 
            index=True
        )
        
        return jsonify({'status': 'success', 'message': f'Data pasien {nama_pasien} berhasil disimpan ke {CSV_FILE}!'})
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Gagal menyimpan data ke CSV: {str(e)}'}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0')