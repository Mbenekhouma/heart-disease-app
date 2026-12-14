import numpy as np

CAT = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
TARGET = 'HeartDisease'
ZERO_COLS = ['Cholesterol', 'RestingBP']   # un 0 est impossible : valeur manquante

def zeros_to_nan(df):
    df = df.copy()
    df[ZERO_COLS] = df[ZERO_COLS].replace(0, np.nan)
    return df