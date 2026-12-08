# -*- coding: utf-8 -*-
"""Reconstructed from Lab 03 report: three Mamdani fuzzy inference models."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

def triangle(x, c, h):
    return np.maximum(0, 1 - np.abs(np.asarray(x) - c) / h)

def gaussian(x, c, sigma):
    return np.exp(-0.5 * ((np.asarray(x) - c) / sigma)**2)

def mamdani(a, b, rules, z, width):
    aggregate = np.zeros_like(z)
    for i, j, center in rules:
        strength = min(a[i], b[j])
        aggregate = np.maximum(aggregate, np.minimum(strength, triangle(z, center, width)))
    total = aggregate.sum()
    return float(np.sum(z * aggregate) / total) if total else np.nan

# 1. Surface approximation: nine rules, including both A/HA rules.
x1_centers = [0, 2, 4]
x2_centers = [0, 1, 2, 3, 4]
y_centers = [-10, -5, 0, 5, 10]
y_grid = np.linspace(-10, 10, 1001)
surface_rules = [(0,0,-10),(0,4,0),(0,3,10),(2,0,5),(2,4,-10),
                 (1,2,0),(1,3,5),(0,1,-5),(1,3,0)]

def surface_model(x1, x2):
    return mamdani(triangle(x1,x1_centers,2), gaussian(x2,x2_centers,.45),
                   surface_rules,y_grid,5)

# 2. Mixer control: hot and cold valve output angles (simulation only).
mixer_table = [[(90,0),(60,-30),(-60,60)],
               [(60,0),(60,-30),(60,-60)],
               [(30,30),(0,0),(-30,-30)],
               [(30,30),(0,0),(-30,0)],
               [(0,30),(0,60),(-60,60)]]
angle_grid = np.linspace(-90,90,1001)

def mixer_model(t,p):
    a = triangle(t,[0,15,30,45,60],15)
    b = triangle(p,[0,3,6],3)
    return tuple(mamdani(a,b,[(i,j,pair[k]) for i,row in enumerate(mixer_table)
                             for j,pair in enumerate(row)],angle_grid,30)
                 for k in range(2))

# 3. Air conditioner control (simulation only).
ac_table = [[60,60,30],[60,30,0],[30,0,-30],[0,-30,-60],[-30,-60,-60]]
ac_rules = [(i,j,value) for i,row in enumerate(ac_table) for j,value in enumerate(row)]

def ac_model(t,v):
    return mamdani(triangle(t,[12,17,22,27,32],5), triangle(v,[-1,0,1],1),
                   ac_rules,angle_grid,30)

def save(fig,name):
    fig.tight_layout()
    fig.savefig(ROOT / name,dpi=180)

def plot_surface(ax,x,y,z,title,xlabel,ylabel,zlabel):
    ax.plot_surface(x,y,z,cmap='viridis')
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel,zlabel=zlabel)

def main():
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,grid,centers,func,width,names,label in [
        (axes[0],np.linspace(0,4,401),x1_centers,triangle,2,['L','A','H'],'x1'),
        (axes[1],np.linspace(0,4,401),x2_centers,gaussian,.45,['L','LA','A','HA','H'],'x2'),
        (axes[2],y_grid,y_centers,triangle,5,['L','LA','A','HA','H'],'y')]:
        for c,name in zip(centers,names): ax.plot(grid,func(grid,c,width),label=name)
        ax.set(xlabel=label,ylabel='Membership'); ax.legend(fontsize=8); ax.grid(alpha=.2)
    save(fig,'membership_functions.png')
    x1,x2=np.meshgrid(np.linspace(0,4,41),np.linspace(0,4,41))
    exact=(x1**2-8)*np.cos(x2)
    approx=np.vectorize(surface_model)(x1,x2)
    print('Surface RMSE:',np.sqrt(np.mean((exact-approx)**2)))
    fig=plt.figure(figsize=(11,5))
    plot_surface(fig.add_subplot(121,projection='3d'),x1,x2,exact,'Target function','x1','x2','y')
    plot_surface(fig.add_subplot(122,projection='3d'),x1,x2,approx,'Mamdani model','x1','x2','y')
    save(fig,'surface_approximation.png')
    t,p=np.meshgrid(np.linspace(0,60,41),np.linspace(0,6,41))
    hot,cold=np.vectorize(mixer_model,otypes=[float,float])(t,p)
    fig=plt.figure(figsize=(11,5))
    plot_surface(fig.add_subplot(121,projection='3d'),t,p,hot,'Hot valve','T (C)','p (bar)','Angle')
    plot_surface(fig.add_subplot(122,projection='3d'),t,p,cold,'Cold valve','T (C)','p (bar)','Angle')
    save(fig,'mixer_surfaces.png')
    for point in [(30,3),(60,6),(0,0),(0,6)]: print('Mixer',point,'->',tuple(round(v,1) for v in mixer_model(*point)))
    t,v=np.meshgrid(np.linspace(12,32,41),np.linspace(-1,1,41))
    angle=np.vectorize(ac_model)(t,v)
    fig=plt.figure(figsize=(7,5))
    plot_surface(fig.add_subplot(111,projection='3d'),t,v,angle,'Air conditioner','T (C)','Rate (C/min)','Angle')
    save(fig,'ac_surface.png')
    for point in [(22,0),(32,1),(12,-1),(22,-1)]: print('AC',point,'->',round(ac_model(*point),1))
    plt.show()

if __name__ == '__main__':
    main()
