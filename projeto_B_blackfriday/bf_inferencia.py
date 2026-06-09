from pickle import load
import numpy as np

nova_venda = [1, 2, 3, 1, 4, 15000, 2, 1, 0]

def inferir(nome_target, scaler, modelo, nova_instancia):
    nova_norm = scaler.transform([nova_instancia])
    predito   = modelo.predict(nova_norm)
    proba     = modelo.predict_proba(nova_norm)
    classes   = modelo.classes_

    print(f"\n{'='*50}")
    print(f"TARGET: {nome_target}")
    print(f"{'='*50}")
    print(f"Predição  : {predito[0]}")
    print(f"Confiança : {np.max(proba[0]):.2%}")
    print("Grau de certeza por classe:")
    for cls, prob in zip(classes, proba[0]):
        marcador = " <-- predito" if cls == predito[0] else ""
        print(f"  {cls}: {prob:.4f}{marcador}")

print("=" * 50)
print("INFERÊNCIA – Black Friday Sales")
print("=" * 50)

inferir("Product_Category",
        load(open('bf_product_category_scaler.pkl', 'rb')),
        load(open('bf_product_category_model.pkl',  'rb')),
        nova_venda)

inferir("Payment_Method",
        load(open('bf_payment_method_scaler.pkl', 'rb')),
        load(open('bf_payment_method_model.pkl',  'rb')),
        nova_venda)

inferir("Age_Group",
        load(open('bf_age_group_scaler.pkl', 'rb')),
        load(open('bf_age_group_model.pkl',  'rb')),
        nova_venda)
