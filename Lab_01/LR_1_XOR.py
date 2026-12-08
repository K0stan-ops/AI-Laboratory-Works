# -*- coding: utf-8 -*-
"""ЛР №1. Нейронна реалізація AND, OR, XOR (у методичці №2).
Запуск: python LR_1_XOR.py. У Colab можна виконати весь файл однією коміркою.
"""
from pathlib import Path
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np


def step(v):
    """Порогова активація: 1 для v >= 0, інакше 0."""
    return int(v >= 0)


def neuron(x1, x2, w1, w2, bias):
    return step(w1 * x1 + w2 * x2 + bias)


def neuron_or(x1, x2):
    return neuron(x1, x2, 1, 1, -0.5)


def neuron_and(x1, x2):
    return neuron(x1, x2, 1, 1, -1.5)


def neuron_xor(x1, x2):
    y1 = neuron_or(x1, x2)
    y2 = neuron_and(x1, x2)
    return neuron(y1, y2, 1, -1, -0.5)


def evaluate():
    rows = []
    print('x1 x2 | OR AND | v_OR v_AND v_OUT | XOR очікувано')
    for x1, x2 in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        y1, y2 = neuron_or(x1, x2), neuron_and(x1, x2)
        v_or = x1 + x2 - 0.5
        v_and = x1 + x2 - 1.5
        v_out = y1 - y2 - 0.5
        result = neuron_xor(x1, x2)
        # Незалежна еталонна перевірка всіх чотирьох комбінацій.
        expected = int(x1 != x2)
        assert y1 == int(bool(x1) or bool(x2))
        assert y2 == int(bool(x1) and bool(x2))
        assert result == expected
        rows.append(dict(x1=x1, x2=x2, OR=y1, AND=y2,
                         v_OR=v_or, v_AND=v_and, v_OUT=v_out,
                         XOR=result, expected=expected))
        print(f'{x1:2} {x2:2} | {y1:2} {y2:3} | '
              f'{v_or:4.1f} {v_and:5.1f} {v_out:5.1f} | '
              f'{result:3} {expected:9}')
    print('\nПеревірка: усі 4 комбінації правильні (100%).')
    print('Це повна перевірка таблиці істинності, а не тест навченої моделі.')
    return rows


def draw_network(output):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    positions = {'x1': (0, 1.1), 'x2': (0, -1.1),
                 'OR': (3, 1.1), 'AND': (3, -1.1), 'XOR': (6, 0)}
    labels = {'x1': '$x_1$', 'x2': '$x_2$',
              'OR': 'OR\n$b=-0.5$', 'AND': 'AND\n$b=-1.5$',
              'XOR': 'XOR\n$b=-0.5$'}
    for a, b, w in [('x1','OR','+1'),('x2','OR','+1'),
                    ('x1','AND','+1'),('x2','AND','+1'),
                    ('OR','XOR','+1'),('AND','XOR','−1')]:
        p, q = np.array(positions[a]), np.array(positions[b])
        direction = (q-p)/np.linalg.norm(q-p)
        ax.add_patch(FancyArrowPatch(p+0.48*direction, q-0.48*direction,
                                    arrowstyle='-|>', mutation_scale=14,
                                    color='#586779', linewidth=1.6))
        point = p + (0.28 if a.startswith('x') else 0.55)*(q-p)
        ax.text(point[0],point[1]+0.10,w,fontsize=11,
                bbox=dict(facecolor='white',edgecolor='none',pad=1))
    for name,(x,y) in positions.items():
        ax.add_patch(Circle((x,y),0.47,facecolor='#e8f0fa',
                            edgecolor='#24568c',linewidth=1.8))
        ax.text(x,y,labels[name],ha='center',va='center',fontsize=12)
    for x,t in [(0,'Входи'),(3,'Шар 1: два нейрони'),(6,'Шар 2: вихід')]:
        ax.text(x,1.95,t,ha='center',fontsize=12,fontweight='bold')
    ax.text(3,-2.02,'Активація кожного нейрона: H(v) = 1 при v ≥ 0; інакше 0.',
            ha='center',fontsize=11)
    ax.set(xlim=(-0.7,6.8),ylim=(-2.25,2.3)); ax.axis('off')
    fig.tight_layout(); fig.savefig(output/'network.png',dpi=200)
    plt.show(); plt.close(fig)


def draw_boundaries(output):
    fig, axes = plt.subplots(1,3,figsize=(13,4.2))
    t=np.linspace(-0.2,1.2,300)
    u,v=np.meshgrid(t,t)
    regions=[(u+v>=0.5,'OR',0.5),
             (u+v>=1.5,'AND',1.5),
             ((u+v>=0.5)&(u+v<1.5),'XOR',None)]
    points=np.array([[0,0],[0,1],[1,0],[1,1]])
    for ax,(region,title,threshold) in zip(axes,regions):
        ax.contourf(u,v,region.astype(int),levels=[-0.5,0.5,1.5],
                    colors=['#f1f4f8','#d5e6fa'])
        for limit in ([0.5,1.5] if threshold is None else [threshold]):
            ax.plot(t,limit-t,color='#d05c44',linewidth=1.6)
        for x1,x2 in points:
            result={'OR':neuron_or,'AND':neuron_and,'XOR':neuron_xor}[title](x1,x2)
            ax.scatter(x1,x2,c='#24568c' if result else 'white',
                       edgecolors='#24568c',s=85,zorder=4)
            ax.annotate(str(result),(x1,x2),xytext=(7,7),textcoords='offset points')
        ax.set(title=title,xlabel='$x_1$',ylabel='$x_2$',
               xlim=(-0.2,1.2),ylim=(-0.2,1.2),xticks=[0,1],yticks=[0,1])
        ax.set_aspect('equal');ax.grid(alpha=0.25)
    fig.suptitle('Межі рішень: зафарбована область відповідає виходу 1')
    fig.tight_layout();fig.savefig(output/'boundaries.png',dpi=200)
    plt.show();plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.4,4.3))
    ax.contourf(u,v,(u-v>=0.5).astype(int),levels=[-0.5,0.5,1.5],
                colors=['#f1f4f8','#d5e6fa'])
    ax.plot(t,t-0.5,color='#d05c44',label='$y_1-y_2-0.5=0$')
    for a,b,result,label in [(0,0,0,'(0,0)'),(1,0,1,'(0,1), (1,0)'),(1,1,0,'(1,1)')]:
        ax.scatter(a,b,c='#24568c' if result else 'white',edgecolors='#24568c',s=90,zorder=4)
        ax.annotate(label,(a,b),xytext=(-10,-20 if b else 12),
                    textcoords='offset points',ha='center',fontsize=9)
    ax.set(xlim=(-0.25,1.3),ylim=(-0.25,1.3),xlabel='$y_1=OR$',ylabel='$y_2=AND$',
           title='Простір прихованого шару\nПідписи точок: початкові входи (x₁, x₂)')
    ax.legend(loc='upper left');ax.grid(alpha=0.25)
    fig.tight_layout();fig.savefig(output/'hidden_space.png',dpi=200)
    plt.show();plt.close(fig)


def main():
    # У Colab __file__ не визначено: результати зберігаються у поточній папці.
    base = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
    output=base/'results';output.mkdir(exist_ok=True)
    rows=evaluate()
    (output/'truth_table.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    draw_network(output)
    draw_boundaries(output)
    print(f'Результати збережено: {output}')


if __name__ == '__main__':
    main()
