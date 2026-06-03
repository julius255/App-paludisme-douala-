import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# PARAMÈTRES DU MODÈLE (issus de ton mémoire)
# --------------------------------------------------
Nh = 100_000
Nv = 200_000
sigma_h = 1/12
sigma_v = 1/10
gamma_h_ref = 1/7          # valeur de référence
gamma_a = 1/30
p_sym = 0.555
mu_v_ref = 1/14            # valeur de référence
omega = 1/180
beta1 = 0.30
beta2 = 0.25
a = 0.015
b = 0.0002
c = 0.012
d = 0.0001

# Normalisation Douala
T_moy = 27.6
T_std = 1.12
P_moy = 316.0
P_std = 217.3

# --------------------------------------------------
# FONCTIONS
# --------------------------------------------------
def calcul_R0(T, P, gamma_h, mu_v):
    T_norm = (T - T_moy) / T_std
    P_norm = (P - P_moy) / P_std
    beta_hv = max(0.05, beta1 + a*T_norm + b*P_norm)
    beta_vh = max(0.05, beta2 + c*T_norm + d*P_norm)
    R0 = np.sqrt((beta_hv * beta_vh * (Nv/Nh)) / (gamma_h * mu_v))
    return R0

def simulation_seiar(T, P, gamma_h, mu_v, duree_jours=365):
    T_norm = (T - T_moy) / T_std
    P_norm = (P - P_moy) / P_std
    beta_hv = max(0.05, beta1 + a*T_norm + b*P_norm)
    beta_vh = max(0.05, beta2 + c*T_norm + d*P_norm)

    # Conditions initiales (équilibre)
    Sh, Eh, Ih, Ah, Rh = 43607, 3256, 1054, 3618, 48465
    Sv, Ev, Iv = 192886, 2964, 4150

    dt = 0.5
    pas = int(duree_jours / dt)
    t = np.linspace(0, duree_jours, pas)
    I_history = []

    for _ in t:
        lam_h = beta_hv * (Iv / Nv)
        lam_v = beta_vh * (Ih / Nh)

        dSh = -lam_h*Sh + omega*Rh
        dEh = lam_h*Sh - sigma_h*Eh
        dIh = p_sym*sigma_h*Eh - gamma_h*Ih
        dAh = (1-p_sym)*sigma_h*Eh - gamma_a*Ah
        dRh = gamma_h*Ih + gamma_a*Ah - omega*Rh
        dSv = mu_v*Nv - lam_v*Sv - mu_v*Sv
        dEv = lam_v*Sv - sigma_v*Ev - mu_v*Ev
        dIv = sigma_v*Ev - mu_v*Iv

        Sh += dSh*dt; Eh += dEh*dt; Ih += dIh*dt
        Ah += dAh*dt; Rh += dRh*dt
        Sv += dSv*dt; Ev += dEv*dt; Iv += dIv*dt
        I_history.append(Ih)

    return t, np.array(I_history)

# --------------------------------------------------
# INTERFACE STREAMLIT
# --------------------------------------------------
st.set_page_config(page_title="Paludisme Douala", layout="centered")
st.title("🦟 Prédiction du paludisme - Douala")
st.markdown("**Modèle SEIAR hôte–vecteur avec facteurs climatiques** (Mémoire DIPET II)")

# --- Entrées utilisateur ---
col1, col2 = st.columns(2)
with col1:
    T = st.number_input("🌡️ Température (°C)", min_value=20.0, max_value=35.0, value=27.6, step=0.1)
with col2:
    P = st.number_input("☔ Précipitations (mm/mois)", min_value=0.0, max_value=800.0, value=316.0, step=10.0)

scenario = st.selectbox("📌 Scénario d'intervention", [
    "S1 - Référence",
    "S2 - Précipitations +20%",
    "S3 - Température +1.5°C",
    "S4 - Réduction vectorielle (+50% mortalité moustiques)",
    "S5 - Amélioration thérapeutique (+30% guérison)",
    "S6 - Approche intégrée (S4+S5)"
])

# Application du scénario sur gamma_h et mu_v
gamma_h = gamma_h_ref
mu_v = mu_v_ref
if scenario == "S2 - Précipitations +20%":
    P = P * 1.2
elif scenario == "S3 - Température +1.5°C":
    T = T + 1.5
elif scenario == "S4 - Réduction vectorielle (+50% mortalité moustiques)":
    mu_v = mu_v_ref * 1.5
elif scenario == "S5 - Amélioration thérapeutique (+30% guérison)":
    gamma_h = gamma_h_ref * 1.3
elif scenario == "S6 - Approche intégrée (S4+S5)":
    mu_v = mu_v_ref * 1.5
    gamma_h = gamma_h_ref * 1.3

# --- Bouton de prédiction ---
if st.button("🚀 Prédire l'évolution", type="primary"):
    with st.spinner("Simulation en cours... (quelques secondes)"):
        R0 = calcul_R0(T, P, gamma_h, mu_v)
        t, Ih = simulation_seiar(T, P, gamma_h, mu_v, duree_jours=365)

    # Affichage R0
    st.subheader("📊 Nombre de reproduction de base")
    col1, col2 = st.columns(2)
    col1.metric("R₀ (conditions choisies)", f"{R0:.2f}")
    if R0 > 1:
        col2.warning("⚠️ Transmission active (R₀ > 1)")
    else:
        col2.success("✅ Risque faible (R₀ < 1)")

    # Graphique
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, Ih, color='red', linewidth=2)
    ax.set_xlabel("Jours")
    ax.set_ylabel("Cas symptomatiques (Ih)")
    ax.set_title("Évolution des cas sur 1 an")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

    # Incidence pour 1000 hab
    incidence_max = (np.max(Ih) / Nh) * 1000
    st.info(f"📈 Pic d'incidence estimé : **{incidence_max:.1f} cas pour 1000 habitants**")

    # Comparaison avec données observées (optionnel)
    st.caption(f"Paramètres utilisés : γh = {gamma_h:.3f} j⁻¹, μv = {mu_v:.3f} j⁻¹")
