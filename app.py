import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import hashlib
import requests

# -------------------- CONFIG PAGE --------------------
st.set_page_config(page_title="Paludisme Douala - App Prédictive", layout="wide")

# -------------------- FICHIER UTILISATEURS --------------------
USERS_FILE = "users.csv"

def hash_password(pwd):
    return hashlib.sha256(pwd.encode()).hexdigest()

def init_users():
    try:
        df = pd.read_csv(USERS_FILE)
    except FileNotFoundError:
        df = pd.DataFrame(columns=["username", "password"])
        df.to_csv(USERS_FILE, index=False)
    return df

def register_user(username, password):
    df = init_users()
    if username in df["username"].values:
        return False
    new_row = pd.DataFrame([[username, hash_password(password)]], columns=df.columns)
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(USERS_FILE, index=False)
    return True

def login_user(username, password):
    df = init_users()
    if df.empty:
        return False
    user_row = df[df["username"] == username]
    if user_row.empty:
        return False
    return user_row.iloc[0]["password"] == hash_password(password)

# -------------------- AUTHENTIFICATION --------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.sidebar.title("🔐 Accès à l'application")
    choice = st.sidebar.radio("Choisir une action", ["Se connecter", "S'inscrire"])
    username = st.sidebar.text_input("Nom d'utilisateur")
    password = st.sidebar.text_input("Mot de passe", type="password")
    if st.sidebar.button("Valider"):
        if choice == "S'inscrire":
            if register_user(username, password):
                st.sidebar.success("Inscription réussie ! Connectez-vous maintenant.")
            else:
                st.sidebar.error("Ce nom d'utilisateur existe déjà.")
        else:
            if login_user(username, password):
                st.session_state.logged_in = True
                st.session_state.username = username
                st.rerun()
            else:
                st.sidebar.error("Identifiant ou mot de passe incorrect")
    st.stop()  # Bloque l'affichage tant que non connecté

# -------------------- MODÈLE SEIAR (paramètres modifiables) --------------------
# Valeurs par défaut
Nh = 100_000
Nv = 200_000
sigma_h = 1/12
sigma_v = 1/10
gamma_h_ref = 1/7
gamma_a = 1/30
p_sym = 0.555
mu_v_ref = 1/14
omega = 1/180
beta1_ref = 0.30
beta2_ref = 0.25
a = 0.015
b = 0.0002
c = 0.012
d = 0.0001

# Normalisation Douala
T_moy = 27.6
T_std = 1.12
P_moy = 316.0
P_std = 217.3

# -------------------- PARAMÈTRES AVANCÉS (modifiables par l'utilisateur) --------------------
# Initialisation des valeurs par défaut dans session_state
if "gamma_h" not in st.session_state:
    st.session_state.gamma_h = gamma_h_ref
if "mu_v" not in st.session_state:
    st.session_state.mu_v = mu_v_ref
if "beta1" not in st.session_state:
    st.session_state.beta1 = beta1_ref
if "beta2" not in st.session_state:
    st.session_state.beta2 = beta2_ref

with st.sidebar.expander("⚙️ Paramètres avancés (experts)"):
    st.markdown("Ces valeurs modifient la dynamique du modèle.")
    st.session_state.gamma_h = st.slider("Taux de guérison symptomatique (γh)", 0.05, 0.3, st.session_state.gamma_h, 0.005)
    st.session_state.mu_v = st.slider("Taux de mortalité des moustiques (μv)", 0.02, 0.2, st.session_state.mu_v, 0.005)
    st.session_state.beta1 = st.slider("Taux transmission moustique→humain (β1)", 0.1, 0.5, st.session_state.beta1, 0.01)
    st.session_state.beta2 = st.slider("Taux transmission humain→moustique (β2)", 0.1, 0.5, st.session_state.beta2, 0.01)
    
    if st.button("Réinitialiser aux valeurs du mémoire"):
        st.session_state.gamma_h = gamma_h_ref
        st.session_state.mu_v = mu_v_ref
        st.session_state.beta1 = beta1_ref
        st.session_state.beta2 = beta2_ref
        st.rerun()

# Ensuite, dans les fonctions, utiliser ces valeurs :
gamma_h = st.session_state.gamma_h
mu_v = st.session_state.mu_v
beta1 = st.session_state.beta1
beta2 = st.session_state.beta2
# -------------------- FONCTIONS --------------------
def calcul_R0(T, P, gamma_h, mu_v, beta1, beta2):
    T_norm = (T - T_moy) / T_std
    P_norm = (P - P_moy) / P_std
    beta_hv = max(0.05, beta1 + a*T_norm + b*P_norm)
    beta_vh = max(0.05, beta2 + c*T_norm + d*P_norm)
    R0 = np.sqrt((beta_hv * beta_vh * (Nv/Nh)) / (gamma_h * mu_v))
    return R0

def simulation_seiar(T, P, gamma_h, mu_v, beta1, beta2, duree_jours=365):
    T_norm = (T - T_moy) / T_std
    P_norm = (P - P_moy) / P_std
    beta_hv = max(0.05, beta1 + a*T_norm + b*P_norm)
    beta_vh = max(0.05, beta2 + c*T_norm + d*P_norm)
    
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

# -------------------- INTERFACE PRINCIPALE --------------------
st.title("🦟 Prédiction du paludisme - Douala")
st.markdown(f"**Bienvenue {st.session_state.username}** | Modèle SEIAR hôte–vecteur avec facteurs climatiques")

col1, col2 = st.columns(2)
with col1:
    T = st.number_input("🌡️ Température moyenne (°C)", min_value=20.0, max_value=35.0, value=27.6, step=0.1)
with col2:
    P = st.number_input("☔ Précipitations mensuelles (mm)", min_value=0.0, max_value=800.0, value=316.0, step=10.0)

scenario = st.selectbox("📌 Scénario d'intervention", [
    "S1 - Référence",
    "S2 - Précipitations +20%",
    "S3 - Température +1.5°C",
    "S4 - Réduction vectorielle (+50% mortalité moustiques)",
    "S5 - Amélioration thérapeutique (+30% guérison)",
    "S6 - Approche intégrée (S4+S5)"
])

# Application du scénario (modifie T, P, gamma_h, mu_v)
gamma_h_eff = gamma_h
mu_v_eff = mu_v
beta1_eff = beta1
beta2_eff = beta2
T_eff = T
P_eff = P

if scenario == "S2 - Précipitations +20%":
    P_eff = P * 1.2
elif scenario == "S3 - Température +1.5°C":
    T_eff = T + 1.5
elif scenario == "S4 - Réduction vectorielle (+50% mortalité moustiques)":
    mu_v_eff = mu_v * 1.5
elif scenario == "S5 - Amélioration thérapeutique (+30% guérison)":
    gamma_h_eff = gamma_h * 1.3
elif scenario == "S6 - Approche intégrée (S4+S5)":
    mu_v_eff = mu_v * 1.5
    gamma_h_eff = gamma_h * 1.3

if st.button("🚀 Prédire l'évolution", type="primary"):
    with st.spinner("Simulation en cours..."):
        R0 = calcul_R0(T_eff, P_eff, gamma_h_eff, mu_v_eff, beta1_eff, beta2_eff)
        t, Ih = simulation_seiar(T_eff, P_eff, gamma_h_eff, mu_v_eff, beta1_eff, beta2_eff)
    
    st.subheader("📊 Résultats")
    colA, colB = st.columns(2)
    colA.metric("Nombre de reproduction R₀", f"{R0:.2f}")
    if R0 > 1:
        colB.warning("⚠️ Transmission active (R₀ > 1)")
    else:
        colB.success("✅ Risque faible (R₀ < 1)")
    
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(t, Ih, color='red', linewidth=2)
    ax.set_xlabel("Jours")
    ax.set_ylabel("Cas symptomatiques (Ih)")
    ax.set_title(f"Évolution des cas sur 1 an - {scenario}")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    
    incidence_max = (np.max(Ih) / Nh) * 1000
    st.info(f"📈 Pic d'incidence estimé : **{incidence_max:.1f} cas pour 1000 habitants**")
    st.caption(f"Paramètres utilisés : γh = {gamma_h_eff:.3f} j⁻¹, μv = {mu_v_eff:.3f} j⁻¹, β1 = {beta1_eff:.2f}, β2 = {beta2_eff:.2f}")

# -------------------- FORMULAIRE DE CONTACT (Formspree) --------------------
with st.expander("📧 Contacter l'administrateur (moi)"):
    st.markdown("Laissez-moi un message. Je le lirai lors de ma prochaine connexion.")
    nom_contact = st.text_input("Votre nom")
    email_contact = st.text_input("Votre email (optionnel)")
    msg_contact = st.text_area("Message")
    if st.button("Envoyer le message"):
        if not msg_contact.strip():
            st.error("Veuillez écrire un message.")
        else:
            # Stockage dans un fichier CSV
            import pandas as pd
            from datetime import datetime
            new_msg = pd.DataFrame([{
                "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "nom": nom_contact,
                "email": email_contact,
                "message": msg_contact
            }])
            try:
                old_df = pd.read_csv("messages.csv")
                df_all = pd.concat([old_df, new_msg], ignore_index=True)
            except:
                df_all = new_msg
            df_all.to_csv("messages.csv", index=False)
            st.success("✅ Message enregistré ! L'administrateur vous répondra.")

# Ajoute ceci après la partie contact, ou dans la barre latérale
if st.sidebar.checkbox("📬 Admin - Voir les messages (mot de passe)"):
    pwd_admin = st.sidebar.text_input("Mot de passe admin", type="password")
    if pwd_admin == "ton_mot_de_passe_admin":  # change le mot de passe
        try:
            df_msg = pd.read_csv("messages.csv")
            st.dataframe(df_msg)
        except:
            st.info("Aucun message pour l'instant.")
