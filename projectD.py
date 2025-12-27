import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import time


#parameters
L = 40              
N_STEPS = 15000    
J = 1.0
kB = 1.0
T_sub = 1.5        
T_super = 3.0      
phi = 0.5          

#initialize grid
def init_lattice(L, phi):
    n = int(L*L*phi)
    arr = np.full(L*L, -1)
    arr[:n] = 1
    np.random.shuffle(arr)
    return arr.reshape(L, L)

#kawasaki dynamics
def simulate_kawasaki(T, steps, label):
    lattice = init_lattice(L, phi)
    snaps = []
    energies = []
   
    save_times = [0, int(steps*0.1), steps-1]
   
    beta = 1.0 / (kB * T)
   
    start_time = time.time()
   
    for t in range(steps):

        if t in save_times:
            snaps.append(lattice.copy())
       
        if t % 100 == 0:
            kern = np.roll(lattice, 1, 0) + np.roll(lattice, -1, 0) + \
                   np.roll(lattice, 1, 1) + np.roll(lattice, -1, 1)
            E = -J * np.sum(lattice * kern) / 2
            energies.append(E)

        #perform L*L swaps each monte carlo step
        for i in range(L*L):
            x1, y1 = np.random.randint(0, L, 2)
            x2, y2 = np.random.randint(0, L, 2)
           
            s1 = lattice[x1, y1]
            s2 = lattice[x2, y2]
           
            if s1 != s2:
                nb1 = lattice[(x1+1)%L, y1] + lattice[(x1-1)%L, y1] + \
                      lattice[x1, (y1+1)%L] + lattice[x1, (y1-1)%L]
                nb2 = lattice[(x2+1)%L, y2] + lattice[(x2-1)%L, y2] + \
                      lattice[x2, (y2+1)%L] + lattice[x2, (y2-1)%L]
               
                dE = 2 * J * (s1 * nb1 + s2 * nb2)
               
                if dE <= 0 or np.random.rand() < np.exp(-dE * beta):
                    lattice[x1, y1] = s2
                    lattice[x2, y2] = s1
                   
    if len(snaps) < 3:
        snaps.append(lattice.copy())
       
    return snaps, energies

#run simulation
snaps_sub, E_sub = simulate_kawasaki(T_sub, N_STEPS, "Separating")
snaps_super, E_super = simulate_kawasaki(T_super, N_STEPS, "Mixed")

#plot schematic
fig1, ax1 = plt.subplots(figsize=(5, 5))
grid_small = np.array([[-1, -1, 1, -1], [-1, 1, -1, -1], [1, -1, 1, 1], [-1, -1, -1, -1]])
cmap = plt.cm.colors.ListedColormap(['white', 'tomato'])
ax1.imshow(grid_small, cmap=cmap)
ax1.set_xticks(np.arange(-0.5, 4, 1)); ax1.set_yticks(np.arange(-0.5, 4, 1))
ax1.set_xticklabels([]); ax1.set_yticklabels([])
ax1.grid(color='black', linestyle='-', linewidth=2)
ax1.add_patch(FancyArrowPatch((1, 1), (2, 1), connectionstyle="arc3,rad=.3",
                               arrowstyle='simple,head_width=10,head_length=10', color='blue', lw=2))
ax1.add_patch(FancyArrowPatch((2, 1), (1, 1), connectionstyle="arc3,rad=.3",
                               arrowstyle='simple,head_width=10,head_length=10', color='blue', lw=2))
ax1.text(1.5, 0.3, "Swap!", color='blue', fontsize=14, ha='center', weight='bold')
plt.savefig("Fig1_Schematic.png")


#plot morphology
fig2, axes = plt.subplots(1, 3, figsize=(12, 4))
titles = ["(A) Start (Mixed)", "(B) Early (Clusters)", "(C) Late (Separated)"]
for i, ax in enumerate(axes):
    data = snaps_sub[i] if i < len(snaps_sub) else np.zeros((L,L))
    ax.imshow(data, cmap='Greens', interpolation='nearest')
    ax.set_title(titles[i])
    ax.axis('off')
plt.tight_layout()
plt.savefig("Fig2_Morphology.png")


#plot kinetics
plt.figure(figsize=(7, 5))
plt.plot(E_sub, label='Separating (T=1.5)', color='blue', linewidth=2)
plt.plot(E_super, label='Mixed (T=3.0)', color='orange', linewidth=2, alpha=0.7)
plt.xlabel("Simulation Steps (x100)")
plt.ylabel("System Energy")
plt.title("Speed of Demixing")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("Fig3_Kinetics.png")
