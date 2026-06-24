import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# 1. Paramètres physiques et géométriques (Invariants)
theta = 2.0      # Vitesse de rappel
sigma = 0.3      # Volatilité du bruit
gamma = 0.5      # Paramètre de pénalisation du coût collectif (interaction)

T = 1.0
x_min, x_max = -2.0, 2.0

# 2. Architecture du réseau PINN
class MFG_PINN(nn.Module):
    def __init__(self):
        super(MFG_PINN, self).__init__()
        # Le réseau prend (t, x) en entrée et sort (v, m)
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 2)  # Sorties cojointes : [v, m]
        )
        
    def forward(self, t, x):
        tx = torch.cat([t, x], dim=1)
        out = self.net(tx)
        v = out[:, 0:1]
        m = torch.nn.functional.softplus(out[:, 1:2]) # Densité m toujours positive
        return v, m

# 3. Fonctions de coût et densités initiales
def interaction_cost(x, m):
    # Coût de congestion : pénalise les états x fortement peuplés par la masse m
    return gamma * m + 0.1 * x**2

def m0_density(x):
    # Distribution initiale de la population : Gaussienne centrée en -1.0
    return torch.exp(-(x + 1.0)**2 / (2 * 0.2**2)) / (0.2 * np.sqrt(2 * np.pi))

def g_terminal_cost(x):
    # Coût terminal à l'instant T (parabole de ciblage)
    return 0.5 * x**2

# 4. Entraînement du PINN
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = MFG_PINN().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

epochs = 1500  # Nombre d'itérations pour la convergence des nappes
batch_size = 1000

print(f"Machine d'exécution détectée : {device}")
print("Début de l'entraînement du PINN...")

for epoch in range(epochs + 1):
    optimizer.zero_grad()
    
    # --- Points de collocation à l'intérieur du domaine ---
    t_coll = torch.rand(batch_size, 1, requires_grad=True).to(device) * T
    x_coll = (torch.rand(batch_size, 1, requires_grad=True).to(device) * (x_max - x_min)) + x_min
    
    # Évaluation du modèle
    v, m = model(t_coll, x_coll)
    
    # Gradients pour HJB
    dv_dt = torch.autograd.grad(v, t_coll, torch.ones_like(v), create_graph=True)[0]
    dv_dx = torch.autograd.grad(v, x_coll, torch.ones_like(v), create_graph=True)[0]
    dv_dxx = torch.autograd.grad(dv_dx, x_coll, torch.ones_like(dv_dx), create_graph=True)[0]
    
    # Gradients pour FPK
    dm_dt = torch.autograd.grad(m, t_coll, torch.ones_like(m), create_graph=True)[0]
    dm_dx = torch.autograd.grad(m, x_coll, torch.ones_like(m), create_graph=True)[0]
    dm_dxx = torch.autograd.grad(dm_dx, x_coll, torch.ones_like(dm_dx), create_graph=True)[0]
    
    # Contrôle optimal (Transport à rebours de HJB)
    u_opt = -theta * dv_dx
    
    # Perte de l'équation HJB
    loss_HJB = torch.mean((dv_dt + 0.5 * (sigma**2) * dv_dxx + theta * (u_opt - x_coll) * dv_dx + 0.5 * u_opt**2 + interaction_cost(x_coll, m))**2)
    
    # Perte de l'équation FPK développée analytiquement
    du_dx = -theta * dv_dxx
    dflux_dx_analytique = theta * ((du_dx - 1.0) * m + (u_opt - x_coll) * dm_dx)
    loss_FPK = torch.mean((dm_dt - 0.5 * (sigma**2) * dm_dxx + dflux_dx_analytique)**2)
    
    # --- Conditions aux limites (Initiales & Terminales) ---
    x_bound = (torch.rand(500, 1).to(device) * (x_max - x_min)) + x_min
    
    # Condition initiale (t=0) pour la densité m
    _, m_t0 = model(torch.zeros_like(x_bound), x_bound)
    loss_m0 = torch.mean((m_t0 - m0_density(x_bound))**2)
    
    # Condition terminale (t=T) pour la fonction de valeur v
    v_tT, _ = model(torch.full_like(x_bound, T), x_bound)
    loss_vT = torch.mean((v_tT - g_terminal_cost(x_bound))**2)
    
    # Perte totale avec pondération sur les conditions aux limites
    total_loss = loss_HJB + loss_FPK + 20.0 * loss_m0 + 20.0 * loss_vT
    
    total_loss.backward()
    optimizer.step()
    
    if epoch % 500 == 0:
        print(f"Epoch {epoch:4d} | Loss HJB: {loss_HJB.item():.4f} | Loss FPK: {loss_FPK.item():.4f} | Total Loss: {total_loss.item():.4f}")

# 5. Post-traitement et Génération des Nappes 3D
print("\nCalcul et génération des nappes tridimensionnelles...")
t_space = np.linspace(0, T, 100)
x_space = np.linspace(x_min, x_max, 100)
T_mesh, X_mesh = np.meshgrid(t_space, x_space)

t_flat = torch.tensor(T_mesh.flatten(), dtype=torch.float32).unsqueeze(1).to(device)
x_flat = torch.tensor(X_mesh.flatten(), dtype=torch.float32).unsqueeze(1).to(device)
x_flat.requires_grad = True

v_pred, m_pred = model(t_flat, x_flat)
dv_dx_pred = torch.autograd.grad(v_pred, x_flat, torch.ones_like(v_pred))[0]
u_pred = -theta * dv_dx_pred  # Transport optimal extrait

# Reshape pour l'affichage de la grille
V_grid = v_pred.detach().cpu().numpy().reshape(T_mesh.shape)
M_grid = m_pred.detach().cpu().numpy().reshape(T_mesh.shape)
U_grid = u_pred.detach().cpu().numpy().reshape(T_mesh.shape)

# Tracé des graphiques 3D
fig = plt.figure(figsize=(20, 6))

# Graphique 1 : Densité m(t,x)
ax1 = fig.add_subplot(1, 3, 1, projection='3d')
surf1 = ax1.plot_surface(T_mesh, X_mesh, M_grid, cmap='viridis', edgecolor='none')
ax1.set_title('Nappe de Densité de Population $m(t,x)$', fontsize=11, fontweight='bold')
ax1.set_xlabel('Temps $t$')
ax1.set_ylabel('État $x$')
fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=10)

# Graphique 2 : Coût / Fonction de valeur v(t,x)
ax2 = fig.add_subplot(1, 3, 2, projection='3d')
surf2 = ax2.plot_surface(T_mesh, X_mesh, V_grid, cmap='plasma', edgecolor='none')
ax2.set_title('Nappe de la Fonction de Coût $v(t,x)$', fontsize=11, fontweight='bold')
ax2.set_xlabel('Temps $t$')
ax2.set_ylabel('État $x$')
fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=10)

# Graphique 3 : Transport / Contrôle optimal u*(t,x)
ax3 = fig.add_subplot(1, 3, 3, projection='3d')
surf3 = ax3.plot_surface(T_mesh, X_mesh, U_grid, cmap='coolwarm', edgecolor='none')
ax3.set_title('Nappe du Transport Optimal $u^*(t,x)$', fontsize=11, fontweight='bold')
ax3.set_xlabel('Temps $t$')
ax3.set_ylabel('État $x$')
fig.colorbar(surf3, ax=ax3, shrink=0.5, aspect=10)

plt.tight_layout()
plt.show()