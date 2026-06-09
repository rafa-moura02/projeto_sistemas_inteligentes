from pickle import load
import numpy as np

nova_amostra = [
    7.4, 0.70, 0.00, 1.9, 0.076,
    11.0, 34.0, 0.9978, 3.51, 0.56, 9.4, 0
]

scaler     = load(open('wine_scaler.pkl', 'rb'))
wine_model = load(open('wine_model.pkl',  'rb'))

nova_amostra_norm = scaler.transform([nova_amostra])

qualidade_predita = wine_model.predict(nova_amostra_norm)
probabilidades    = wine_model.predict_proba(nova_amostra_norm)
classes           = wine_model.classes_

print("=" * 50)
print("INFERÊNCIA – Wine Quality")
print("=" * 50)
print(f"Qualidade predita : {qualidade_predita[0]}")
print(f"Confiança         : {np.max(probabilidades[0]):.2%}")
print("\nGrau de certeza por classe:")
for cls, prob in zip(classes, probabilidades[0]):
    marcador = " <-- predita" if cls == qualidade_predita[0] else ""
    print(f"  Qualidade {cls}: {prob:.4f}{marcador}")
