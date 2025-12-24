import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Чтение данных из файла
def read_data(filename):
    with open(filename, 'r') as file:
        data = file.readlines()
    
    x = []
    Bx = []
    for line in data:
        # Пропускаем пустые строки и строки с комментариями (начинающиеся с #)
        if line.strip() == '' or line.strip().startswith('#'):
            continue
        # Разделяем строку на значения (предполагаем формат: x Bx)
        values = line.split()
        x.append(float(values[0]))
        Bx.append(float(values[1]))
    
    return np.array(x), np.array(Bx)

# Построение графика
def plot_graph(x, Bx):
    plt.figure(figsize=(10, 6))
    plt.plot(x, Bx, 'b-', label='Bx(x)', linewidth=2)  # Линия
    #plt.scatter(x, Bx, color='red', s=30, label='Точки')  # Точки
    
    plt.title('Bx', fontsize=14)
    plt.xlabel('x', fontsize=12)
    plt.ylabel('Bx', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)
    
    plt.tight_layout()
    plt.show()

# Основная часть программы
if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    filename = project_root / "data" / "output" / "bx_calculated.txt"
    
    try:
        x, Bx = read_data(filename)
        plot_graph(x, Bx)
    except FileNotFoundError:
        print(f"Ошибка: файл {filename} не найден!")
    except Exception as e:
        print(f"Произошла ошибка: {e}")